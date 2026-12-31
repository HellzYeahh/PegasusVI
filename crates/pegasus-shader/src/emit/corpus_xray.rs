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

#[test]
#[ignore = "Compiler 4.0 deep forensic survey on Top-13 + sampled full corpus"]
fn c4_forensic_survey() {
    use std::collections::{BTreeMap, HashSet};
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    assert!(bytes.starts_with(b"VICPSHD1"));

    let mut slices: Vec<(String, &[u8])> = Vec::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let h = blake3::hash(slice).to_hex()[..16].to_owned();
        slices.push((h, slice));
    }
    println!("Total containers in corpus: {}", slices.len());

    let want: HashSet<&str> = P24B_TOP13.iter().map(|&(h, _, _)| h).collect();
    let mut top_map = HashMap::new();
    for &(ref h, s) in &slices {
        if want.contains(h.as_str()) {
            top_map.insert(h.clone(), s);
        }
    }

    println!("\n=== C4 FORENSICS ON TOP-13 HOT SHADERS ===");
    let mut agg_seli1: BTreeMap<String, usize> = BTreeMap::new();
    let mut sum_tramp = 0usize;
    let mut sum_merge = 0usize;
    let mut sum_same_br = 0usize;
    let mut sum_cb_inv = 0usize;
    let mut sum_cb_dup = 0usize;
    let mut sum_cb_xty = 0usize;
    let mut sum_raw_inv = 0usize;
    let mut sum_raw_dup = 0usize;
    let mut sum_raw_xty = 0usize;
    let mut sum_hnd_inv = 0usize;
    let mut sum_hnd_dup = 0usize;
    let mut sum_fmad = 0usize;
    let mut sum_fsub = 0usize;
    let mut sum_fpid = 0usize;
    let mut sum_dext = 0usize;
    let mut sum_mlcb = 0usize;
    let mut sum_mlcb_sink = 0usize;
    let mut sum_dphi = 0usize;
    let mut sum_f16_nar = 0usize;
    let mut sum_f16_sel = 0usize;

    for &(hash, stg, name) in P24B_TOP13 {
        let slice = top_map[hash];
        let (_, f) = shader::capturing_c4_forensics(|| translate(slice));
        sum_tramp += f.empty_trampolines;
        sum_merge += f.single_pred_merges;
        sum_same_br += f.same_target_condbr;
        sum_cb_inv += f.cbuf_in_loop_inv;
        sum_cb_dup += f.cbuf_dup_same_type;
        sum_cb_xty += f.cbuf_dup_xtype;
        sum_raw_inv += f.raw_ro_in_loop_inv;
        sum_raw_dup += f.raw_ro_dup_same_type;
        sum_raw_xty += f.raw_ro_dup_xtype;
        sum_hnd_inv += f.hnd_in_loop_inv;
        sum_hnd_dup += f.hnd_dup_sib;
        sum_fmad += f.mul_add_fmad;
        sum_fsub += f.mul_sub_fmad;
        sum_fpid += f.fp_identities;
        sum_dext += f.dup_extracts;
        sum_mlcb += f.multi_lane_cbuf_count;
        sum_mlcb_sink += f.multi_lane_cbuf_sinkable;
        sum_dphi += f.dead_phi_cycles;
        sum_f16_nar += f.f16_narrowable_f32_ops;
        sum_f16_sel += f.f16_i32_select_phi;
        for (k, v) in f.select_i1_patterns {
            *agg_seli1.entry(k).or_insert(0) += v;
        }
        println!(
            "{hash} {stg:<2} blks={:>3}/{:<3} trmp={:>2} mrg={:>3} eqBr={:>2} | cb(inv={:>2},dup={:>3},xty={:>2}) raw(inv={:>2},dup={:>3},xty={:>2}) hnd(inv={:>2},dup={:>2}) | fmad={:>3}/{} fpid={:>2} mlCb={:>3}/{} seli1={:>4} atm={}/{} | {name}",
            f.blocks_reached,
            f.blocks_total,
            f.empty_trampolines,
            f.single_pred_merges,
            f.same_target_condbr,
            f.cbuf_in_loop_inv,
            f.cbuf_dup_same_type,
            f.cbuf_dup_xtype,
            f.raw_ro_in_loop_inv,
            f.raw_ro_dup_same_type,
            f.raw_ro_dup_xtype,
            f.hnd_in_loop_inv,
            f.hnd_dup_sib,
            f.mul_add_fmad,
            f.mul_sub_fmad,
            f.fp_identities,
            f.multi_lane_cbuf_sinkable,
            f.multi_lane_cbuf_count,
            f.select_i1_total,
            f.atomic_add_unif_addr,
            f.atomic_total,
        );
    }
    println!(
        "TOP13 SUM: trmp={sum_tramp} mrg={sum_merge} eqBr={sum_same_br} | cb(inv={sum_cb_inv},dup={sum_cb_dup},xty={sum_cb_xty}) raw(inv={sum_raw_inv},dup={sum_raw_dup},xty={sum_raw_xty}) hnd(inv={sum_hnd_inv},dup={sum_hnd_dup}) | fmad={sum_fmad} fsub={sum_fsub} fpid={sum_fpid} dext={sum_dext} mlCb={sum_mlcb_sink}/{sum_mlcb} dphi={sum_dphi} f16(nar={sum_f16_nar},sel={sum_f16_sel})"
    );
    let mut sel_v: Vec<_> = agg_seli1.into_iter().collect();
    sel_v.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
    println!("Top select.i1 patterns (Top-13):");
    for (k, c) in sel_v.into_iter().take(12) {
        println!("  {c:5}  {k}");
    }

    // Parallel scan across ALL containers in corpus for atomics, f16, CFG, CBV/raw dups!
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let atm_shaders = AtomicUsize::new(0);
    let atm_total = AtomicUsize::new(0);
    let atm_add = AtomicUsize::new(0);
    let atm_add_u = AtomicUsize::new(0);
    let atm_add_k1 = AtomicUsize::new(0);
    let atm_add_ret = AtomicUsize::new(0);
    let atm_oth_u = AtomicUsize::new(0);
    let f16_lf16 = AtomicUsize::new(0);
    let f16_ext = AtomicUsize::new(0);
    let f16_trn = AtomicUsize::new(0);
    let f16_nar = AtomicUsize::new(0);
    let f16_sel = AtomicUsize::new(0);
    let c_trmp = AtomicUsize::new(0);
    let c_mrg = AtomicUsize::new(0);
    let c_eqbr = AtomicUsize::new(0);
    let c_fmad = AtomicUsize::new(0);
    let c_cbinv = AtomicUsize::new(0);
    let c_cbdup = AtomicUsize::new(0);
    let c_cbxty = AtomicUsize::new(0);
    let c_rawinv = AtomicUsize::new(0);
    let c_rawdup = AtomicUsize::new(0);
    let c_rawxty = AtomicUsize::new(0);
    let c_hndinv = AtomicUsize::new(0);
    let c_hnddup = AtomicUsize::new(0);
    let c_insts = AtomicUsize::new(0);
    let atomic_samples = std::sync::Mutex::new(Vec::<String>::new());

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);
    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next;
            let ok = &ok;
            let atm_shaders = &atm_shaders;
            let atm_total = &atm_total;
            let atm_add = &atm_add;
            let atm_add_u = &atm_add_u;
            let atm_add_k1 = &atm_add_k1;
            let atm_add_ret = &atm_add_ret;
            let atm_oth_u = &atm_oth_u;
            let f16_lf16 = &f16_lf16;
            let f16_ext = &f16_ext;
            let f16_trn = &f16_trn;
            let f16_nar = &f16_nar;
            let f16_sel = &f16_sel;
            let c_trmp = &c_trmp;
            let c_mrg = &c_mrg;
            let c_eqbr = &c_eqbr;
            let c_fmad = &c_fmad;
            let c_cbinv = &c_cbinv;
            let c_cbdup = &c_cbdup;
            let c_cbxty = &c_cbxty;
            let c_rawinv = &c_rawinv;
            let c_rawdup = &c_rawdup;
            let c_rawxty = &c_rawxty;
            let c_hndinv = &c_hndinv;
            let c_hnddup = &c_hnddup;
            let c_insts = &c_insts;
            let atomic_samples = &atomic_samples;
            sc.spawn(move || {
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    let (res, f) = shader::capturing_c4_forensics(|| translate(slice));
                    let Ok(host) = res else { continue };
                    ok.fetch_add(1, Ordering::Relaxed);
                    c_insts.fetch_add(f.total_insts, Ordering::Relaxed);
                    c_trmp.fetch_add(f.empty_trampolines, Ordering::Relaxed);
                    c_mrg.fetch_add(f.single_pred_merges, Ordering::Relaxed);
                    c_eqbr.fetch_add(f.same_target_condbr, Ordering::Relaxed);
                    c_fmad.fetch_add(f.mul_add_fmad + f.mul_sub_fmad, Ordering::Relaxed);
                    c_cbinv.fetch_add(f.cbuf_in_loop_inv, Ordering::Relaxed);
                    c_cbdup.fetch_add(f.cbuf_dup_same_type, Ordering::Relaxed);
                    c_cbxty.fetch_add(f.cbuf_dup_xtype, Ordering::Relaxed);
                    c_rawinv.fetch_add(f.raw_ro_in_loop_inv, Ordering::Relaxed);
                    c_rawdup.fetch_add(f.raw_ro_dup_same_type, Ordering::Relaxed);
                    c_rawxty.fetch_add(f.raw_ro_dup_xtype, Ordering::Relaxed);
                    c_hndinv.fetch_add(f.hnd_in_loop_inv, Ordering::Relaxed);
                    c_hnddup.fetch_add(f.hnd_dup_sib, Ordering::Relaxed);
                    f16_lf16.fetch_add(f.f16_legacy_to_f32, Ordering::Relaxed);
                    f16_ext.fetch_add(f.f16_fpext_count, Ordering::Relaxed);
                    f16_trn.fetch_add(f.f16_fptrunc_count, Ordering::Relaxed);
                    f16_nar.fetch_add(f.f16_narrowable_f32_ops, Ordering::Relaxed);
                    f16_sel.fetch_add(f.f16_i32_select_phi, Ordering::Relaxed);
                    if f.atomic_total > 0 {
                        atm_shaders.fetch_add(1, Ordering::Relaxed);
                        atm_total.fetch_add(f.atomic_total, Ordering::Relaxed);
                        atm_add.fetch_add(f.atomic_add_total, Ordering::Relaxed);
                        atm_add_u.fetch_add(f.atomic_add_unif_addr, Ordering::Relaxed);
                        atm_add_k1.fetch_add(f.atomic_add_unif_k1, Ordering::Relaxed);
                        atm_add_ret.fetch_add(f.atomic_add_unif_ret_used, Ordering::Relaxed);
                        atm_oth_u.fetch_add(f.atomic_other_unif_addr, Ordering::Relaxed);
                        if f.atomic_add_unif_addr > 0 {
                            let mut g = atomic_samples.lock().unwrap();
                            if g.len() < 20 {
                                g.push(format!(
                                    "{hash} {:?} tot={} add={} unif={} k1={} ret_used={}",
                                    host.stage,
                                    f.atomic_total,
                                    f.atomic_add_total,
                                    f.atomic_add_unif_addr,
                                    f.atomic_add_unif_k1,
                                    f.atomic_add_unif_ret_used,
                                ));
                            }
                        }
                    }
                }
            });
        }
    });

    println!(
        "\n=== FULL CORPUS C4 FORENSIC SURVEY ({} translated shaders) ===",
        ok.load(Ordering::Relaxed)
    );
    println!("Total DXIL insts : {}", c_insts.load(Ordering::Relaxed));
    println!(
        "CFG              : trampolines={} single_pred_merges={} same_target_condbr={}",
        c_trmp.load(Ordering::Relaxed),
        c_mrg.load(Ordering::Relaxed),
        c_eqbr.load(Ordering::Relaxed)
    );
    println!(
        "C4-1 CBV         : loop_inv={} dup_same_ty={} dup_xtype={}",
        c_cbinv.load(Ordering::Relaxed),
        c_cbdup.load(Ordering::Relaxed),
        c_cbxty.load(Ordering::Relaxed)
    );
    println!(
        "C4-1 RO RawLoad  : loop_inv={} dup_same_ty={} dup_xtype={}",
        c_rawinv.load(Ordering::Relaxed),
        c_rawdup.load(Ordering::Relaxed),
        c_rawxty.load(Ordering::Relaxed)
    );
    println!(
        "C4-1 HeapHandle  : loop_inv={} dup_sib={}",
        c_hndinv.load(Ordering::Relaxed),
        c_hnddup.load(Ordering::Relaxed)
    );
    println!("C4-3 FMad cands  : {}", c_fmad.load(Ordering::Relaxed));
    println!(
        "C4-4 f16         : legacyF16ToF32={} FpExt={} FpTrunc={} narrowable_f32={} i32_sel_phi={}",
        f16_lf16.load(Ordering::Relaxed),
        f16_ext.load(Ordering::Relaxed),
        f16_trn.load(Ordering::Relaxed),
        f16_nar.load(Ordering::Relaxed),
        f16_sel.load(Ordering::Relaxed)
    );
    println!(
        "C4-4 Atomics     : shaders={} total={} add={} add_unif_addr={} add_unif_k1={} add_unif_ret_used={} other_unif_addr={}",
        atm_shaders.load(Ordering::Relaxed),
        atm_total.load(Ordering::Relaxed),
        atm_add.load(Ordering::Relaxed),
        atm_add_u.load(Ordering::Relaxed),
        atm_add_k1.load(Ordering::Relaxed),
        atm_add_ret.load(Ordering::Relaxed),
        atm_oth_u.load(Ordering::Relaxed),
    );
    for s in atomic_samples.into_inner().unwrap() {
        println!("  [ATOMIC_UNIF] {s}");
    }
}

#[test]
#[ignore = "Compiler 4.0 per-bit ablation on Top-13 + deep IR pattern dump + atomic validation"]
fn c4_ablation_and_xray() {
    use std::collections::HashSet;
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    let want: HashSet<&str> = P24B_TOP13.iter().map(|&(h, _, _)| h).collect();
    let atomic_hashes: HashSet<&str> = [
        "53c21e950d143cc7",
        "445c61b3089eb8f0",
        "2cfa4a6ad9ef005a",
        "a1f6cdf8874960a9",
        "cf0742ec8079a6eb",
        "45f0c5430e25b956",
        "9baa8cce3a8ad332",
        "8dbbdc8470b9ab03",
        "caf96a3229145fa6",
        "0bf394f8aa729a58",
        "fd6e1cbec58e93a9",
        "c6a4ca484a40cc64",
        "92c12c7a7d607a9a",
        "2809db6c31de483d",
        "3b471c122be79b3e",
    ]
    .into_iter()
    .collect();

    let mut map = HashMap::new();
    let mut amap = HashMap::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let h = blake3::hash(slice).to_hex()[..16].to_owned();
        if want.contains(h.as_str()) {
            map.insert(h.clone(), slice.to_vec());
        }
        if atomic_hashes.contains(h.as_str()) {
            amap.insert(h, slice.to_vec());
        }
    }

    let configs: &[(&str, u32)] = &[
        ("0x00 BASE (P24)", 0x00),
        ("0x01 GVN_LICM", super::C4_GVN_LICM),
        ("0x02 LIVE_CMP", super::C4_LIVE_COMPRESS),
        ("0x04 CFG_ICACHE", super::C4_CFG_ICACHE),
        ("0x08 F16_WATM", super::C4_F16_WAVE_ATOMIC),
        ("0x0F C4_ALL", super::C4_ALL),
    ];

    println!(
        "{:<16} {:>7} {:>5} {:>5} {:>5} {:>5} {:>6} {:>5} {:>5} {:>5} {:>5} {:>5} | #1pk #8pk #19pk",
        "config",
        "insts",
        "blks",
        "raw",
        "cbuf",
        "hnd",
        "sel",
        "bc",
        "umin",
        "pkLv",
        "pkLp",
        "pkMm"
    );
    for &(label, mask) in configs {
        let (
            mut insts,
            mut blks,
            mut raw,
            mut cbuf,
            mut hnd,
            mut sel,
            mut bc,
            mut umin,
            mut pklv,
            mut pklp,
            mut pkmm,
        ) = (0usize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        let mut pks = [0usize; 13];
        super::with_c4_opt(mask, || {
            for (idx, &(hash, _, _)) in P24B_TOP13.iter().enumerate() {
                let slice = &map[hash];
                let (_, d) = shader::capturing_p24_diag(|| translate(slice));
                insts += d.total_insts;
                blks += d.blocks;
                raw += d.raw_total;
                cbuf += d.cbuf_total;
                hnd += d.heap_handles;
                sel += d.selects_total;
                bc += d.bitcasts_total;
                umin += d.umin_total;
                pklv += d.peak_live_all;
                pklp += d.peak_live_loop;
                pkmm += d.peak_live_mem;
                pks[idx] = d.peak_live_all;
            }
        });
        println!(
            "{label:<16} {insts:>7} {blks:>5} {raw:>5} {cbuf:>5} {hnd:>5} {sel:>6} {bc:>5} {umin:>5} {pklv:>5} {pklp:>5} {pkmm:>5} | {:>4} {:>4} {:>5}",
            pks[0], pks[8], pks[12]
        );
    }

    // Validate real uniform-atomic shaders in BOTH Wave32 (1M) and Wave64 (2M)!
    let val_path = Validator::default_path().expect("dxil.dll");
    let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");
    println!("\n=== Real Uniform-Atomic Shaders Validation (W32-1M + W64-2M) ===");
    for (mode_name, nv, wave, heap) in [
        ("NV_W32_1M", true, 32u32, 1_000_000u32),
        ("AMD_W64_2M", false, 64u32, 2_097_152u32),
    ] {
        set_host_nvidia(nv);
        set_host_max_wave(wave);
        crate::emit::set_view_heap_limit(heap - 1);
        crate::emit::set_view_title_limit(heap - (131_072 + 262_144 + 2));
        let mut pass = 0usize;
        let mut fail = 0usize;
        let mut converted = 0usize;
        for (h, slice) in &amap {
            let (_, (_, ops_before), _) =
                super::with_c4_opt(0, || shader::capturing_op_stats(|| translate(slice)));
            let (res, (_, ops_after), _) = super::with_c4_opt(super::C4_ALL, || {
                shader::capturing_op_stats(|| translate(slice))
            });
            let wfirst_b = ops_before
                .get("call:dx.op.waveIsFirstLane#110")
                .copied()
                .unwrap_or(0);
            let wfirst_a = ops_after
                .get("call:dx.op.waveIsFirstLane#110")
                .copied()
                .unwrap_or(0);
            if wfirst_a > wfirst_b {
                converted += wfirst_a - wfirst_b;
            }
            match res {
                Ok(mut host) => match val.validate(&mut host.dxil) {
                    Ok(()) => pass += 1,
                    Err(e) => {
                        fail += 1;
                        println!("  [{mode_name} VAL FAIL] {h}: {e}");
                    }
                },
                Err(e) => {
                    fail += 1;
                    println!("  [{mode_name} TRANS ERR] {h}: {e}");
                }
            }
        }
        println!("  {mode_name}: PASS={pass} FAIL={fail} wave_atomics_converted={converted}");
        assert_eq!(fail, 0, "{mode_name} atomic validation failed");
    }
}

#[test]
#[ignore = "Compiler 4.0 full-corpus benchmark (19K shaders) + dual-mode dxil.dll validation (W32-1M & W64-2M)"]
fn c4_corpus_benchmark_and_validate() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    assert!(bytes.starts_with(b"VICPSHD1"));

    let mut slices: Vec<(String, &[u8])> = Vec::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let h = blake3::hash(slice).to_hex()[..16].to_owned();
        slices.push((h, slice));
    }
    let total_containers = slices.len();
    println!(
        "=== COMPILER 4.0 FULL-CORPUS BENCHMARK & DUAL-MODE VALIDATION ({total_containers} containers) ==="
    );

    let val_path = Validator::default_path().expect("dxil.dll required for validation");
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);

    // -------------------------------------------------------------------------
    // PHASE 1: NVIDIA Wave32 (1M heap) — Full-Corpus BEFORE (0x00) vs AFTER (0x0F)
    //          IR Metrics + 100% Full-Corpus dxil.dll Validation
    // -------------------------------------------------------------------------
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let hot_set: std::collections::HashSet<&str> = HOT_SHADERS.iter().map(|&(h, _, _)| h).collect();
    let top13_set: std::collections::HashSet<&str> =
        P24B_TOP13.iter().map(|&(h, _, _)| h).collect();
    let tray60_set: std::collections::HashSet<&str> = TRAY12_TOP60.iter().copied().collect();

    #[derive(Default)]
    struct AggMetrics {
        shaders: AtomicUsize,
        insts_b: AtomicUsize,
        insts_a: AtomicUsize,
        blks_b: AtomicUsize,
        blks_a: AtomicUsize,
        raw_b: AtomicUsize,
        raw_a: AtomicUsize,
        cbuf_b: AtomicUsize,
        cbuf_a: AtomicUsize,
        hnd_b: AtomicUsize,
        hnd_a: AtomicUsize,
        sel_b: AtomicUsize,
        sel_a: AtomicUsize,
        bc_b: AtomicUsize,
        bc_a: AtomicUsize,
        umin_b: AtomicUsize,
        umin_a: AtomicUsize,
        pklv_b: AtomicUsize,
        pklv_a: AtomicUsize,
        pklp_b: AtomicUsize,
        pklp_a: AtomicUsize,
        pkmm_b: AtomicUsize,
        pkmm_a: AtomicUsize,
        wave_atomics: AtomicUsize,
        atomic_shaders_converted: AtomicUsize,
        lf16_b: AtomicUsize,
        lf16_a: AtomicUsize,
        half_ops_b: AtomicUsize,
        half_ops_a: AtomicUsize,
    }
    impl AggMetrics {
        #[allow(clippy::too_many_arguments)]
        fn add(
            &self,
            b: &crate::emit::bitcode::P24DiagStats,
            a: &crate::emit::bitcode::P24DiagStats,
            wave_atm: usize,
            lf16_b: usize,
            lf16_a: usize,
            half_b: usize,
            half_a: usize,
        ) {
            self.shaders.fetch_add(1, Ordering::Relaxed);
            self.insts_b.fetch_add(b.total_insts, Ordering::Relaxed);
            self.insts_a.fetch_add(a.total_insts, Ordering::Relaxed);
            self.blks_b.fetch_add(b.blocks, Ordering::Relaxed);
            self.blks_a.fetch_add(a.blocks, Ordering::Relaxed);
            self.raw_b.fetch_add(b.raw_total, Ordering::Relaxed);
            self.raw_a.fetch_add(a.raw_total, Ordering::Relaxed);
            self.cbuf_b.fetch_add(b.cbuf_total, Ordering::Relaxed);
            self.cbuf_a.fetch_add(a.cbuf_total, Ordering::Relaxed);
            self.hnd_b.fetch_add(b.heap_handles, Ordering::Relaxed);
            self.hnd_a.fetch_add(a.heap_handles, Ordering::Relaxed);
            self.sel_b.fetch_add(b.selects_total, Ordering::Relaxed);
            self.sel_a.fetch_add(a.selects_total, Ordering::Relaxed);
            self.bc_b.fetch_add(b.bitcasts_total, Ordering::Relaxed);
            self.bc_a.fetch_add(a.bitcasts_total, Ordering::Relaxed);
            self.umin_b.fetch_add(b.umin_total, Ordering::Relaxed);
            self.umin_a.fetch_add(a.umin_total, Ordering::Relaxed);
            self.pklv_b.fetch_add(b.peak_live_all, Ordering::Relaxed);
            self.pklv_a.fetch_add(a.peak_live_all, Ordering::Relaxed);
            self.pklp_b.fetch_add(b.peak_live_loop, Ordering::Relaxed);
            self.pklp_a.fetch_add(a.peak_live_loop, Ordering::Relaxed);
            self.pkmm_b.fetch_add(b.peak_live_mem, Ordering::Relaxed);
            self.pkmm_a.fetch_add(a.peak_live_mem, Ordering::Relaxed);
            self.wave_atomics.fetch_add(wave_atm, Ordering::Relaxed);
            if wave_atm > 0 {
                self.atomic_shaders_converted
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.lf16_b.fetch_add(lf16_b, Ordering::Relaxed);
            self.lf16_a.fetch_add(lf16_a, Ordering::Relaxed);
            self.half_ops_b.fetch_add(half_b, Ordering::Relaxed);
            self.half_ops_a.fetch_add(half_a, Ordering::Relaxed);
        }

        fn print(&self, title: &str) {
            let n = self.shaders.load(Ordering::Relaxed);
            let row = |name: &str, b: &AtomicUsize, a: &AtomicUsize| {
                let bv = b.load(Ordering::Relaxed);
                let av = a.load(Ordering::Relaxed);
                let diff = av as isize - bv as isize;
                let pct = if bv > 0 {
                    100.0 * diff as f64 / bv as f64
                } else {
                    0.0
                };
                println!("  {name:<22} {bv:>10} -> {av:<10} ({diff:+10}, {pct:+6.2}%)");
            };
            println!("\n--- {title} ({n} shaders) ---");
            row("Total DXIL Insts", &self.insts_b, &self.insts_a);
            row("Basic Blocks", &self.blks_b, &self.blks_a);
            row("cbufferLoadLegacy", &self.cbuf_b, &self.cbuf_a);
            row("rawBufferLoad", &self.raw_b, &self.raw_a);
            row("createHandleFromHeap", &self.hnd_b, &self.hnd_a);
            row("Select", &self.sel_b, &self.sel_a);
            row("Bitcast", &self.bc_b, &self.bc_a);
            row("UMin", &self.umin_b, &self.umin_a);
            row("Peak Live (All)", &self.pklv_b, &self.pklv_a);
            row("Peak Live (Loop)", &self.pklp_b, &self.pklp_a);
            row("Peak Live (MemStall)", &self.pkmm_b, &self.pkmm_a);
            row("legacyF16ToF32", &self.lf16_b, &self.lf16_a);
            row("Native half (.f16) ops", &self.half_ops_b, &self.half_ops_a);
            println!(
                "  Wave-Uniform Atomics   {} conversions across {} shaders",
                self.wave_atomics.load(Ordering::Relaxed),
                self.atomic_shaders_converted.load(Ordering::Relaxed)
            );
        }
    }

    let agg_all = AggMetrics::default();
    let agg_hot42 = AggMetrics::default();
    let agg_top13 = AggMetrics::default();
    let w32_ok = AtomicUsize::new(0);
    let w32_fail = AtomicUsize::new(0);
    let w32_fail_new = AtomicUsize::new(0);
    let w32_tray60_fail = AtomicUsize::new(0);
    let w32_hot42_fail = AtomicUsize::new(0);
    let w32_fails = std::sync::Mutex::new(Vec::<String>::new());
    let next = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next;
            let val_path_ref = &val_path;
            let agg_all = &agg_all;
            let agg_hot42 = &agg_hot42;
            let agg_top13 = &agg_top13;
            let hot_set = &hot_set;
            let top13_set = &top13_set;
            let tray60_set = &tray60_set;
            let w32_ok = &w32_ok;
            let w32_fail = &w32_fail;
            let w32_fail_new = &w32_fail_new;
            let w32_tray60_fail = &w32_tray60_fail;
            let w32_hot42_fail = &w32_hot42_fail;
            let w32_fails = &w32_fails;

            sc.spawn(move || {
                let mut validator = Validator::load(Some(val_path_ref)).expect("load dxil.dll");
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    let ((res_b, (_, ops_b), _), diag_b) = super::with_c4_opt(0, || {
                        shader::capturing_p24_diag(|| {
                            shader::capturing_op_stats(|| translate(slice))
                        })
                    });
                    if res_b.is_err() {
                        continue;
                    }
                    let ((res_a, (_, ops_a), _), diag_a) =
                        super::with_c4_opt(super::C4_ALL, || {
                            shader::capturing_p24_diag(|| {
                                shader::capturing_op_stats(|| translate(slice))
                            })
                        });
                    let mut host_a = match res_a {
                        Ok(h) => h,
                        Err(e) => {
                            w32_fail.fetch_add(1, Ordering::Relaxed);
                            w32_fail_new.fetch_add(1, Ordering::Relaxed);
                            let mut g = w32_fails.lock().unwrap();
                            if g.len() < 20 {
                                g.push(format!("[W32 TRANS ERR] {hash}: {e}"));
                            }
                            continue;
                        }
                    };
                    match validator.validate(&mut host_a.dxil) {
                        Ok(()) => {
                            w32_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            w32_fail.fetch_add(1, Ordering::Relaxed);
                            let mut host_b = res_b.unwrap();
                            let base_ok = validator.validate(&mut host_b.dxil).is_ok();
                            if base_ok {
                                w32_fail_new.fetch_add(1, Ordering::Relaxed);
                                let mut g = w32_fails.lock().unwrap();
                                if g.len() < 20 {
                                    g.push(format!("[W32 NEW VAL FAIL] {hash}: {e}"));
                                }
                            }
                            if tray60_set.contains(hash.as_str()) {
                                w32_tray60_fail.fetch_add(1, Ordering::Relaxed);
                            }
                            if hot_set.contains(hash.as_str()) {
                                w32_hot42_fail.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }

                    let wf_b = ops_b
                        .get("call:dx.op.waveIsFirstLane#110")
                        .copied()
                        .unwrap_or(0);
                    let wf_a = ops_a
                        .get("call:dx.op.waveIsFirstLane#110")
                        .copied()
                        .unwrap_or(0);
                    let wave_atm = wf_a.saturating_sub(wf_b);
                    let lf16_b = ops_b
                        .get("call:dx.op.legacyF16ToF32#131")
                        .copied()
                        .unwrap_or(0);
                    let lf16_a = ops_a
                        .get("call:dx.op.legacyF16ToF32#131")
                        .copied()
                        .unwrap_or(0);
                    let count_half = |m: &HashMap<String, usize>| -> usize {
                        m.iter()
                            .filter(|(k, _)| k.contains(".f16"))
                            .map(|(_, &v)| v)
                            .sum()
                    };
                    let half_b = count_half(&ops_b);
                    let half_a = count_half(&ops_a);

                    agg_all.add(&diag_b, &diag_a, wave_atm, lf16_b, lf16_a, half_b, half_a);
                    if hot_set.contains(hash.as_str()) {
                        agg_hot42.add(&diag_b, &diag_a, wave_atm, lf16_b, lf16_a, half_b, half_a);
                    }
                    if top13_set.contains(hash.as_str()) {
                        agg_top13.add(&diag_b, &diag_a, wave_atm, lf16_b, lf16_a, half_b, half_a);
                    }
                }
            });
        }
    });

    agg_top13.print("P24B TOP-13 HOT SHADERS");
    agg_hot42.print("42 GPU-WEIGHTED HOT SHADERS");
    agg_all.print("FULL GTA VI CORPUS (ALL TRANSLATED SHADERS)");

    let w32_ok_n = w32_ok.load(Ordering::Relaxed);
    let w32_fail_n = w32_fail.load(Ordering::Relaxed);
    let w32_fail_new_n = w32_fail_new.load(Ordering::Relaxed);
    println!(
        "\n[NV Wave32 1M Full-Corpus dxil.dll] PASS={w32_ok_n} FAIL_TOTAL={w32_fail_n} FAIL_NEW={w32_fail_new_n} tray60_fail={} hot42_fail={}",
        w32_tray60_fail.load(Ordering::Relaxed),
        w32_hot42_fail.load(Ordering::Relaxed),
    );
    for msg in w32_fails.into_inner().unwrap() {
        println!("  {msg}");
    }

    // -------------------------------------------------------------------------
    // PHASE 2: AMD Wave64 (2M `heap-2097152`) — 100% Full-Corpus dxil.dll Validation
    // -------------------------------------------------------------------------
    set_host_nvidia(false);
    set_host_max_wave(64);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(2_097_151);
    crate::emit::set_view_title_limit(2_097_152 - (131_072 + 262_144 + 2));

    let w64_ok = AtomicUsize::new(0);
    let w64_fail = AtomicUsize::new(0);
    let w64_fail_new = AtomicUsize::new(0);
    let w64_tray60_fail = AtomicUsize::new(0);
    let w64_hot42_fail = AtomicUsize::new(0);
    let w64_wave_atm = AtomicUsize::new(0);
    let w64_fails = std::sync::Mutex::new(Vec::<String>::new());
    let next64 = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next64;
            let val_path_ref = &val_path;
            let hot_set = &hot_set;
            let tray60_set = &tray60_set;
            let w64_ok = &w64_ok;
            let w64_fail = &w64_fail;
            let w64_fail_new = &w64_fail_new;
            let w64_tray60_fail = &w64_tray60_fail;
            let w64_hot42_fail = &w64_hot42_fail;
            let w64_wave_atm = &w64_wave_atm;
            let w64_fails = &w64_fails;

            sc.spawn(move || {
                let mut validator = Validator::load(Some(val_path_ref)).expect("load dxil.dll");
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    let (res_a, (_, ops_a), _) = super::with_c4_opt(super::C4_ALL, || {
                        shader::capturing_op_stats(|| translate(slice))
                    });
                    let mut host_a = match res_a {
                        Ok(h) => h,
                        Err(_) => continue,
                    };
                    let wf_a = ops_a
                        .get("call:dx.op.waveIsFirstLane#110")
                        .copied()
                        .unwrap_or(0);
                    if wf_a > 0 {
                        let (_, (_, ops_b), _) = super::with_c4_opt(0, || {
                            shader::capturing_op_stats(|| translate(slice))
                        });
                        let wf_b = ops_b
                            .get("call:dx.op.waveIsFirstLane#110")
                            .copied()
                            .unwrap_or(0);
                        w64_wave_atm.fetch_add(wf_a.saturating_sub(wf_b), Ordering::Relaxed);
                    }
                    match validator.validate(&mut host_a.dxil) {
                        Ok(()) => {
                            w64_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            w64_fail.fetch_add(1, Ordering::Relaxed);
                            let base_ok = super::with_c4_opt(0, || translate(slice))
                                .ok()
                                .is_some_and(|mut hb| validator.validate(&mut hb.dxil).is_ok());
                            if base_ok {
                                w64_fail_new.fetch_add(1, Ordering::Relaxed);
                                let mut g = w64_fails.lock().unwrap();
                                if g.len() < 20 {
                                    g.push(format!("[W64 NEW VAL FAIL] {hash}: {e}"));
                                }
                            }
                            if tray60_set.contains(hash.as_str()) {
                                w64_tray60_fail.fetch_add(1, Ordering::Relaxed);
                            }
                            if hot_set.contains(hash.as_str()) {
                                w64_hot42_fail.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
        }
    });

    let w64_ok_n = w64_ok.load(Ordering::Relaxed);
    let w64_fail_n = w64_fail.load(Ordering::Relaxed);
    let w64_fail_new_n = w64_fail_new.load(Ordering::Relaxed);
    println!(
        "[AMD Wave64 2M Full-Corpus dxil.dll] PASS={w64_ok_n} FAIL_TOTAL={w64_fail_n} FAIL_NEW={w64_fail_new_n} tray60_fail={} hot42_fail={} wave_atomics_converted={}",
        w64_tray60_fail.load(Ordering::Relaxed),
        w64_hot42_fail.load(Ordering::Relaxed),
        w64_wave_atm.load(Ordering::Relaxed),
    );
    for msg in w64_fails.into_inner().unwrap() {
        println!("  {msg}");
    }

    assert_eq!(
        w32_fail_new_n, 0,
        "NV Wave32 1M had NEW dxil.dll validation failures!"
    );
    assert_eq!(
        w64_fail_new_n, 0,
        "AMD Wave64 2M had NEW dxil.dll validation failures!"
    );
    assert_eq!(w32_tray60_fail.load(Ordering::Relaxed), 0);
    assert_eq!(w64_tray60_fail.load(Ordering::Relaxed), 0);
    assert_eq!(w32_hot42_fail.load(Ordering::Relaxed), 0);
    assert_eq!(w64_hot42_fail.load(Ordering::Relaxed), 0);
}

#[test]
#[ignore = "Compiler 4.1 + Pass 31 full-corpus dual-mode (1M W32 + 2M W64) benchmark & dxil.dll validation"]
fn c41_corpus_benchmark_and_validate() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let val_path = Validator::default_path().expect("dxil.dll required");
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    assert!(bytes.starts_with(b"VICPSHD1"));

    let mut slices: Vec<(String, &[u8])> = Vec::new();
    let mut mesh_over_32k_indices: Vec<usize> = Vec::new();
    let mut radv_anim_idx: Option<usize> = None;
    let mut rest = &bytes[8..];
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let hash = blake3::hash(slice).to_hex()[..16].to_owned();
        let idx = slices.len();
        if hash == "0aa7934094794dbf" {
            radv_anim_idx = Some(idx);
        }
        if let Ok(c) = Container::parse(slice)
            && let Some(dxil_part) = c.part(crate::FourCC::DXIL)
            && let Ok(progs) = native_programs(dxil_part.data)
            && let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Ms)
            && let crate::native::StageIo::Ms(ms) = &nat.io
            && let Ok(osg) = c
                .part(crate::FourCC::OSG1)
                .map_or_else(|| Ok(Vec::new()), |p| super::signature(p.data))
        {
            let psg = c
                .part(crate::FourCC::PSG1)
                .map_or_else(|| Ok(Vec::new()), |p| super::signature(p.data))
                .unwrap_or_default();
            if super::container::mesh_output_bytes(&osg, &psg, ms.max_vertices, ms.max_primitives)
                > super::container::MESH_OUTPUT_LIMIT
            {
                mesh_over_32k_indices.push(idx);
            }
        }
        slices.push((hash, slice));
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    println!(
        "=== Compiler 4.1 + Pass 31 Dual-Mode Corpus Gate ({} containers, {} threads) ===",
        slices.len(),
        n_threads
    );

    // -------------------------------------------------------------------------
    // PHASE 1: NVIDIA Wave32 (1M `heap-1000000`) — C41=0 vs C41=C41_ALL A/B + dxil.dll
    // -------------------------------------------------------------------------
    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_amd_rdna2(false);
    crate::emit::set_host_radv(false);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let w32_ok = AtomicUsize::new(0);
    let w32_fail = AtomicUsize::new(0);
    let w32_fail_new = AtomicUsize::new(0);
    let w32_mesh_folded = AtomicUsize::new(0);
    let w32_mesh_total = AtomicUsize::new(0);
    let w32_insts_off = AtomicUsize::new(0);
    let w32_insts_on = AtomicUsize::new(0);
    let w32_blks_off = AtomicUsize::new(0);
    let w32_blks_on = AtomicUsize::new(0);
    let w32_sels_off = AtomicUsize::new(0);
    let w32_sels_on = AtomicUsize::new(0);
    let w32_wave_skips = AtomicUsize::new(0);
    let w32_bytes_off = AtomicUsize::new(0);
    let w32_bytes_on = AtomicUsize::new(0);
    let w32_user_zero_ps = AtomicUsize::new(0);
    let w32_fails = std::sync::Mutex::new(Vec::<String>::new());
    let next32 = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next32;
            let val_path_ref = &val_path;
            let w32_ok = &w32_ok;
            let w32_fail = &w32_fail;
            let w32_fail_new = &w32_fail_new;
            let w32_mesh_folded = &w32_mesh_folded;
            let w32_mesh_total = &w32_mesh_total;
            let w32_insts_off = &w32_insts_off;
            let w32_insts_on = &w32_insts_on;
            let w32_blks_off = &w32_blks_off;
            let w32_blks_on = &w32_blks_on;
            let w32_sels_off = &w32_sels_off;
            let w32_sels_on = &w32_sels_on;
            let w32_wave_skips = &w32_wave_skips;
            let w32_bytes_off = &w32_bytes_off;
            let w32_bytes_on = &w32_bytes_on;
            let w32_user_zero_ps = &w32_user_zero_ps;
            let w32_fails = &w32_fails;

            sc.spawn(move || {
                let mut validator = Validator::load(Some(val_path_ref)).expect("load dxil.dll");
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    let (((res_on, (icnt_on, ops_on), _), diag_on), threads_on) =
                        super::with_c41_opt(super::C41_ALL, || {
                            shader::capturing_threads(|| {
                                shader::capturing_c4_forensics(|| {
                                    shader::capturing_op_stats(|| translate(slice))
                                })
                            })
                        });
                    let mut hs_on = match res_on {
                        Ok(h) => h,
                        Err(_) => continue,
                    };
                    let (((res_off, (icnt_off, ops_off), _), diag_off), threads_off) =
                        super::with_c41_opt(0, || {
                            shader::capturing_threads(|| {
                                shader::capturing_c4_forensics(|| {
                                    shader::capturing_op_stats(|| translate(slice))
                                })
                            })
                        });
                    let Ok(mut hs_off) = res_off else {
                        continue;
                    };

                    w32_insts_off.fetch_add(icnt_off, Ordering::Relaxed);
                    w32_insts_on.fetch_add(icnt_on, Ordering::Relaxed);
                    w32_blks_off.fetch_add(diag_off.blocks_reached, Ordering::Relaxed);
                    w32_blks_on.fetch_add(diag_on.blocks_reached, Ordering::Relaxed);
                    w32_bytes_off.fetch_add(hs_off.dxil.len(), Ordering::Relaxed);
                    w32_bytes_on.fetch_add(hs_on.dxil.len(), Ordering::Relaxed);
                    let count_selects = |ops: &HashMap<String, usize>| -> usize {
                        ops.iter()
                            .filter(|(k, _)| k.starts_with("select"))
                            .map(|(_, &v)| v)
                            .sum()
                    };
                    w32_sels_off.fetch_add(count_selects(&ops_off), Ordering::Relaxed);
                    w32_sels_on.fetch_add(count_selects(&ops_on), Ordering::Relaxed);
                    let wa_off = ops_off
                        .get("call:dx.op.waveAnyTrue#113")
                        .copied()
                        .unwrap_or(0);
                    let wa_on = ops_on
                        .get("call:dx.op.waveAnyTrue#113")
                        .copied()
                        .unwrap_or(0);
                    w32_wave_skips.fetch_add(wa_on.saturating_sub(wa_off), Ordering::Relaxed);

                    if hs_on.stage == HwStage::Ms {
                        w32_mesh_total.fetch_add(1, Ordering::Relaxed);
                        if threads_off != Some([32, 1, 1]) && threads_on == Some([32, 1, 1]) {
                            w32_mesh_folded.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if hs_on.stage == HwStage::Ps
                        && hs_on
                            .user_data
                            .iter()
                            .any(|u| u.root == crate::RootType::Other(super::USER_ZERO))
                    {
                        w32_user_zero_ps.fetch_add(1, Ordering::Relaxed);
                    }

                    match validator.validate(&mut hs_on.dxil) {
                        Ok(()) => {
                            w32_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            w32_fail.fetch_add(1, Ordering::Relaxed);
                            if validator.validate(&mut hs_off.dxil).is_ok() {
                                w32_fail_new.fetch_add(1, Ordering::Relaxed);
                                let mut g = w32_fails.lock().unwrap();
                                if g.len() < 25 {
                                    g.push(format!(
                                        "[W32 NEW FAIL] {hash} ({:?}): {e}",
                                        hs_on.stage
                                    ));
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let i_off = w32_insts_off.load(Ordering::Relaxed);
    let i_on = w32_insts_on.load(Ordering::Relaxed);
    let b_off = w32_blks_off.load(Ordering::Relaxed);
    let b_on = w32_blks_on.load(Ordering::Relaxed);
    let s_off = w32_sels_off.load(Ordering::Relaxed);
    let s_on = w32_sels_on.load(Ordering::Relaxed);
    let by_off = w32_bytes_off.load(Ordering::Relaxed);
    let by_on = w32_bytes_on.load(Ordering::Relaxed);
    let pct = |a: usize, b: usize| -> f64 {
        if a == 0 {
            0.0
        } else {
            (b as f64 - a as f64) * 100.0 / (a as f64)
        }
    };
    println!(
        "[NV Wave32 1M] PASS={} FAIL_TOTAL={} FAIL_NEW={}",
        w32_ok.load(Ordering::Relaxed),
        w32_fail.load(Ordering::Relaxed),
        w32_fail_new.load(Ordering::Relaxed),
    );
    println!(
        "  insts: {i_off} -> {i_on} ({:+.2}%) | blocks: {b_off} -> {b_on} ({:+.2}%) | selects: {s_off} -> {s_on} ({:+.2}%) | dxil_bytes: {by_off} -> {by_on} ({:+.2}%)",
        pct(i_off, i_on),
        pct(b_off, b_on),
        pct(s_off, s_on),
        pct(by_off, by_on),
    );
    println!(
        "  mesh_folded_w32: {}/{} | wave_skip_branches_added: {} | ps_user_zero_guarded: {}",
        w32_mesh_folded.load(Ordering::Relaxed),
        w32_mesh_total.load(Ordering::Relaxed),
        w32_wave_skips.load(Ordering::Relaxed),
        w32_user_zero_ps.load(Ordering::Relaxed),
    );
    for msg in w32_fails.into_inner().unwrap() {
        println!("  {msg}");
    }

    // -------------------------------------------------------------------------
    // PHASE 2: AMD Wave64 (2M `heap-2097152`) + RDNA 2 safe + RADV anim cache
    // -------------------------------------------------------------------------
    set_host_nvidia(false);
    set_host_max_wave(64);
    crate::emit::set_host_amd_rdna2(true);
    crate::emit::set_host_radv(true);
    crate::emit::set_host_native_16bit(true);
    crate::emit::set_view_heap_limit(2_097_151);
    crate::emit::set_view_title_limit(2_097_152 - (131_072 + 262_144 + 2));

    let w64_ok = AtomicUsize::new(0);
    let w64_fail = AtomicUsize::new(0);
    let w64_fail_new = AtomicUsize::new(0);
    let w64_mesh_folded = AtomicUsize::new(0);
    let w64_ps_readfirst = AtomicUsize::new(0);
    let w64_fails = std::sync::Mutex::new(Vec::<String>::new());
    let next64 = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &slices;
            let next_ref = &next64;
            let val_path_ref = &val_path;
            let w64_ok = &w64_ok;
            let w64_fail = &w64_fail;
            let w64_fail_new = &w64_fail_new;
            let w64_mesh_folded = &w64_mesh_folded;
            let w64_ps_readfirst = &w64_ps_readfirst;
            let w64_fails = &w64_fails;

            sc.spawn(move || {
                let mut validator = Validator::load(Some(val_path_ref)).expect("load dxil.dll");
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    let ((res_on, (_, ops_on), _), threads_on) =
                        super::with_c41_opt(super::C41_ALL, || {
                            shader::capturing_threads(|| {
                                shader::capturing_op_stats(|| translate(slice))
                            })
                        });
                    let mut hs_on = match res_on {
                        Ok(h) => h,
                        Err(_) => continue,
                    };
                    if hs_on.stage == HwStage::Ms && threads_on == Some([32, 1, 1]) {
                        w64_mesh_folded.fetch_add(1, Ordering::Relaxed);
                    }
                    if hs_on.stage == HwStage::Ps
                        && ops_on
                            .get("call:dx.op.waveReadLaneFirst.i32#118")
                            .copied()
                            .unwrap_or(0)
                            > 0
                    {
                        w64_ps_readfirst.fetch_add(1, Ordering::Relaxed);
                    }
                    match validator.validate(&mut hs_on.dxil) {
                        Ok(()) => {
                            w64_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            w64_fail.fetch_add(1, Ordering::Relaxed);
                            let base_ok = super::with_c41_opt(0, || {
                                super::lower::with_amd_rdna2_safe(false, || {
                                    super::lower::with_radv_anim_cache(false, || translate(slice))
                                })
                            })
                            .ok()
                            .is_some_and(|mut hb| validator.validate(&mut hb.dxil).is_ok());
                            if base_ok {
                                w64_fail_new.fetch_add(1, Ordering::Relaxed);
                                let mut g = w64_fails.lock().unwrap();
                                if g.len() < 25 {
                                    g.push(format!(
                                        "[W64 NEW FAIL] {hash} ({:?}): {e}",
                                        hs_on.stage
                                    ));
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    println!(
        "[AMD Wave64 2M] PASS={} FAIL_TOTAL={} FAIL_NEW={} mesh_folded_w64={} ps_rdna2_readfirst={}",
        w64_ok.load(Ordering::Relaxed),
        w64_fail.load(Ordering::Relaxed),
        w64_fail_new.load(Ordering::Relaxed),
        w64_mesh_folded.load(Ordering::Relaxed),
        w64_ps_readfirst.load(Ordering::Relaxed),
    );
    for msg in w64_fails.into_inner().unwrap() {
        println!("  {msg}");
    }

    // -------------------------------------------------------------------------
    // PHASE 3: Real `0aa7934094794dbf` RADV LDS cache & 50 >32KB paired mesh trim
    // -------------------------------------------------------------------------
    let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");
    if let Some(idx) = radv_anim_idx {
        let (_, slice) = slices[idx];
        let mut radv_hs = super::with_c41_opt(super::C41_ALL, || translate(slice))
            .expect("0aa7934094794dbf must translate on AMD/RADV");
        val.validate(&mut radv_hs.dxil)
            .expect("0aa7934094794dbf RADV cache must pass dxil.dll");
        assert_eq!(
            radv_hs.lds_allocated_bytes,
            4096 * 4,
            "0aa7934094794dbf must allocate 16 KiB (4,096 dwords) LDS on RADV/AMD"
        );
        println!(
            "[RADV 0aa7934094794dbf] PASS dxil.dll | lds_allocated_bytes={}",
            radv_hs.lds_allocated_bytes
        );
    }

    let empty_ps_mask = super::PixelInputMask::default();
    let mut trim_w32_pass = 0usize;
    let mut trim_w64_pass = 0usize;
    let mut trim_bytes_before = 0usize;
    let mut trim_bytes_after = 0usize;
    for &idx in &mesh_over_32k_indices {
        let (ref hash, slice) = slices[idx];
        set_host_nvidia(true);
        set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
        let untrimmed = translate(slice).expect("untrimmed >32KB mesh");
        let mut trimmed_w32 = super::translate_paired_mesh(slice, &empty_ps_mask)
            .unwrap_or_else(|e| panic!("paired mesh W32 failed on {hash}: {e}"));
        val.validate(&mut trimmed_w32.dxil)
            .unwrap_or_else(|e| panic!("paired mesh W32 dxil.dll failed on {hash}: {e}"));
        trim_bytes_before += untrimmed.dxil.len();
        trim_bytes_after += trimmed_w32.dxil.len();
        trim_w32_pass += 1;

        set_host_nvidia(false);
        set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        let mut trimmed_w64 = super::translate_paired_mesh(slice, &empty_ps_mask)
            .unwrap_or_else(|e| panic!("paired mesh W64 failed on {hash}: {e}"));
        val.validate(&mut trimmed_w64.dxil)
            .unwrap_or_else(|e| panic!("paired mesh W64 dxil.dll failed on {hash}: {e}"));
        trim_w64_pass += 1;
    }
    println!(
        "[Paired Mesh Trim (>32KB corpus)] count={} | W32_PASS={trim_w32_pass} | W64_PASS={trim_w64_pass} | dxil_bytes: {trim_bytes_before} -> {trim_bytes_after} ({:+.2}%)",
        mesh_over_32k_indices.len(),
        pct(trim_bytes_before, trim_bytes_after),
    );

    assert_eq!(
        w32_fail_new.load(Ordering::Relaxed),
        0,
        "NV Wave32 1M had NEW dxil.dll failures!"
    );
    assert_eq!(
        w64_fail_new.load(Ordering::Relaxed),
        0,
        "AMD Wave64 2M had NEW dxil.dll failures!"
    );
    assert_eq!(
        w64_mesh_folded.load(Ordering::Relaxed),
        0,
        "Wave64 AMD MUST NOT fold mesh shaders!"
    );
}

#[test]
#[ignore = "parallel dual-mode (1M W32 + 2M W64) dxil.dll validation of all 6,685 mesh shaders with fold_mesh_wave32"]
fn c41_mesh_fold_full_corpus_validate() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let val_path = Validator::default_path().expect("dxil.dll");
    let bytes = std::fs::read(&bin_path).expect("read corpus");
    let mut mesh_slices: Vec<(String, &[u8])> = Vec::new();
    let mut rest = &bytes[8..];
    while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
            break;
        };
        rest = tail;
        let Ok(c) = Container::parse(slice) else {
            continue;
        };
        let Some(dxil_part) = c.part(crate::FourCC::DXIL) else {
            continue;
        };
        let Ok(progs) = native_programs(dxil_part.data) else {
            continue;
        };
        if progs.iter().any(|p| p.stage == HwStage::Ms) {
            let hash = blake3::hash(slice).to_hex()[..16].to_owned();
            mesh_slices.push((hash, slice));
        }
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    set_host_nvidia(true);
    set_host_max_wave(32);
    crate::emit::set_host_amd_rdna2(false);
    crate::emit::set_host_radv(false);
    crate::emit::set_view_heap_limit(999_999);
    crate::emit::set_view_title_limit(1_000_000 - (131_072 + 262_144 + 2));

    let next = AtomicUsize::new(0);
    let ok_n = AtomicUsize::new(0);
    let fail_total = AtomicUsize::new(0);
    let fail_new = AtomicUsize::new(0);
    let folded_n = AtomicUsize::new(0);
    let reasons_mu =
        std::sync::Mutex::new(std::collections::BTreeMap::<&'static str, usize>::new());
    let fails_mu = std::sync::Mutex::new(Vec::<String>::new());

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let slices_ref = &mesh_slices;
            let next_ref = &next;
            let val_path_ref = &val_path;
            let ok_n = &ok_n;
            let fail_total = &fail_total;
            let fail_new = &fail_new;
            let folded_n = &folded_n;
            let reasons_mu = &reasons_mu;
            let fails_mu = &fails_mu;
            sc.spawn(move || {
                let mut validator = Validator::load(Some(val_path_ref)).expect("load dxil.dll");
                let mut local_reasons: std::collections::BTreeMap<&'static str, usize> =
                    std::collections::BTreeMap::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= slices_ref.len() {
                        break;
                    }
                    let (ref hash, slice) = slices_ref[i];
                    super::bitcode::compiler41::LAST_MESH_FOLD_REASON
                        .with(|r| *r.borrow_mut() = "not_called");
                    let (res_on, threads_on) = super::with_c41_opt(super::C41_ALL, || {
                        shader::capturing_threads(|| translate(slice))
                    });
                    let reason =
                        super::bitcode::compiler41::LAST_MESH_FOLD_REASON.with(|r| *r.borrow());
                    *local_reasons.entry(reason).or_insert(0) += 1;
                    let Ok(mut hs_on) = res_on else {
                        continue;
                    };
                    if threads_on == Some([32, 1, 1]) {
                        folded_n.fetch_add(1, Ordering::Relaxed);
                    }
                    match validator.validate(&mut hs_on.dxil) {
                        Ok(()) => {
                            ok_n.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            fail_total.fetch_add(1, Ordering::Relaxed);
                            let base_ok = super::with_c41_opt(0, || translate(slice))
                                .ok()
                                .is_some_and(|mut hb| validator.validate(&mut hb.dxil).is_ok());
                            if base_ok {
                                fail_new.fetch_add(1, Ordering::Relaxed);
                                let mut g = fails_mu.lock().unwrap();
                                if g.len() < 20 {
                                    g.push(format!("[MESH W32 NEW FAIL] {hash} ({reason}): {e}"));
                                }
                            }
                        }
                    }
                }
                let mut rg = reasons_mu.lock().unwrap();
                for (k, v) in local_reasons {
                    *rg.entry(k).or_insert(0) += v;
                }
            });
        }
    });

    println!(
        "[ALL {} MESH SHADERS NV Wave32 1M] PASS={} FAIL_TOTAL={} FAIL_NEW={} FOLDED={}/{} ({:.2}%)",
        mesh_slices.len(),
        ok_n.load(Ordering::Relaxed),
        fail_total.load(Ordering::Relaxed),
        fail_new.load(Ordering::Relaxed),
        folded_n.load(Ordering::Relaxed),
        mesh_slices.len(),
        folded_n.load(Ordering::Relaxed) as f64 * 100.0 / mesh_slices.len().max(1) as f64,
    );
    println!("  reasons: {:#?}", reasons_mu.into_inner().unwrap());
    for msg in fails_mu.into_inner().unwrap() {
        println!("  {msg}");
    }
    assert_eq!(
        fail_new.load(Ordering::Relaxed),
        0,
        "NV Wave32 1M mesh folding had NEW dxil.dll validation failures!"
    );
}

#[test]
#[ignore = "Phase 3 dual-host (NV Wave32 1M + AMD Wave64 2M) retail hot-shader dxil.dll audit"]
fn phase3_dual_host_retail_hot_validation() {
    let _host_guard = crate::emit::EmitHostTestGuard::lock();
    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let containers = load_hot_containers(Path::new(&bin_path));
    assert!(
        !containers.is_empty(),
        "no hot shaders loaded from {bin_path}"
    );
    let val_path = Validator::default_path().expect("dxil.dll must be available");
    let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");

    for (tag, is_nv, wave, null_slot, heap_size, dg_mask) in [
        (
            "NV_W32_1M",
            true,
            32u32,
            999_999u32,
            1_000_000u32,
            crate::emit::DG_ALL,
        ),
        (
            "AMD_W64_2M",
            false,
            64u32,
            2_097_151u32,
            2_097_152u32,
            crate::emit::DG_CROSS_VENDOR,
        ),
    ] {
        set_host_nvidia(is_nv);
        set_host_max_wave(wave);
        crate::emit::set_view_heap_limit(null_slot);
        crate::emit::set_view_title_limit(heap_size - (131_072 + 262_144 + 2));

        let mut base_ops = 0usize;
        let mut p3_ops = 0usize;
        let mut ok_n = 0usize;
        let mut fails = Vec::new();

        for &(hash, _, name) in HOT_SHADERS {
            let Some(raw) = containers.get(hash) else {
                continue;
            };
            let (base_res, (b_cnt, _), _) = shader::capturing_op_stats(|| {
                crate::emit::with_c61_opt(0, || {
                    crate::emit::with_driver_guards(0, || {
                        crate::emit::with_tuning_opt(0, || {
                            crate::emit::with_corrections_opt(0, || translate(raw))
                        })
                    })
                })
            });
            let (p3_res, (p_cnt, _), _) = shader::capturing_op_stats(|| {
                crate::emit::with_c61_opt(crate::emit::C61_ALL, || {
                    crate::emit::with_driver_guards(dg_mask, || {
                        crate::emit::with_tuning_opt(crate::emit::TUNING_ALL, || {
                            crate::emit::with_corrections_opt(crate::emit::FIX_ALL, || {
                                translate(raw)
                            })
                        })
                    })
                })
            });
            if base_res.is_ok() {
                base_ops += b_cnt;
            }
            match p3_res {
                Ok(mut host) => {
                    p3_ops += p_cnt;
                    match val.validate(&mut host.dxil) {
                        Ok(()) => ok_n += 1,
                        Err(e) => fails.push(format!("{tag} {hash} ({name}): {e:?}")),
                    }
                }
                Err(e) => fails.push(format!("{tag} {hash} ({name}) translate err: {e:?}")),
            }
        }
        let delta = p3_ops as isize - base_ops as isize;
        let pct = delta as f64 * 100.0 / base_ops.max(1) as f64;
        println!(
            "[{tag}] validated={ok_n}/{} fails={} ops: base={base_ops} -> p3={p3_ops} ({delta:+} / {pct:+.2}%)",
            containers.len(),
            fails.len()
        );
        for f in &fails {
            println!("  FAIL: {f}");
        }
        assert!(
            fails.is_empty(),
            "{tag} had {} dxil.dll validation failures!",
            fails.len()
        );
    }
}

#[test]
#[ignore = "Phase 3.5 per-pass & per-guard op-count X-ray on 42 retail hot shaders (no dxil.dll)"]
fn phase3_per_pass_op_xray() {
    use crate::emit::*;
    let _host_guard = EmitHostTestGuard::lock();
    let bin_path = std::env::var("PEGASUS_CORPUS_BIN")
        .unwrap_or_else(|_| r"cache\pipelines\created-shaders.bin".to_owned());
    let containers = load_hot_containers(Path::new(&bin_path));
    assert!(
        !containers.is_empty(),
        "no hot shaders loaded from {bin_path}"
    );

    let hot_items: Vec<(String, f64, &[u8])> = HOT_SHADERS
        .iter()
        .filter_map(|&(hash, ms, name)| {
            containers
                .get(hash)
                .map(|raw| (format!("{hash} {name}"), ms, raw.as_slice()))
        })
        .collect();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);

    let run_cfg =
        |c61: u32, dg: u32, tun: u32, fix: u32| -> (usize, usize, Vec<(String, f64, usize)>) {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let next = AtomicUsize::new(0);
            let results: Vec<std::sync::Mutex<Option<(String, f64, usize)>>> = (0..hot_items.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            std::thread::scope(|sc| {
                for _ in 0..n_threads {
                    let items = &hot_items;
                    let next_ref = &next;
                    let res_ref = &results;
                    sc.spawn(move || {
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= items.len() {
                                break;
                            }
                            let (ref label, ms, raw) = items[i];
                            let (res, (ops, _), _) = shader::capturing_op_stats(|| {
                                with_c61_opt(c61, || {
                                    with_driver_guards(dg, || {
                                        with_tuning_opt(tun, || {
                                            with_corrections_opt(fix, || translate(raw))
                                        })
                                    })
                                })
                            });
                            if res.is_ok() {
                                *res_ref[i].lock().unwrap() = Some((label.clone(), ms, ops));
                            }
                        }
                    });
                }
            });
            let mut total_ops = 0usize;
            let mut per_shader = Vec::with_capacity(hot_items.len());
            for slot in results {
                if let Some(item) = slot.into_inner().unwrap() {
                    total_ops += item.2;
                    per_shader.push(item);
                }
            }
            (total_ops, per_shader.len(), per_shader)
        };

    for (tag, is_nv, wave, null_slot, heap_size, full_dg) in [
        ("NV_W32_1M", true, 32u32, 999_999u32, 1_000_000u32, DG_ALL),
        (
            "AMD_W64_2M",
            false,
            64u32,
            2_097_151u32,
            2_097_152u32,
            DG_CROSS_VENDOR,
        ),
    ] {
        set_host_nvidia(is_nv);
        set_host_max_wave(wave);
        set_view_heap_limit(null_slot);
        set_view_title_limit(heap_size - (131_072 + 262_144 + 2));

        let (base_ops, n, base_vec) = run_cfg(0, 0, 0, 0);
        println!("\n================ {tag} (n={n}, base_ops={base_ops}) ================");

        let configs: Vec<(&str, u32, u32, u32, u32)> = vec![
            ("C61_ANSWERS", C61_ANSWERS, 0, 0, 0),
            ("C61_SHARED_RAYS", C61_SHARED_RAYS, 0, 0, 0),
            ("C61_LATE_LINES", C61_LATE_LINES, 0, 0, 0),
            ("C61_AGAIN", C61_AGAIN, 0, 0, 0),
            ("C61_FOLDS", C61_FOLDS, 0, 0, 0),
            ("C61_EDGES", C61_EDGES, 0, 0, 0),
            ("C61_LEAST_TEXEL", C61_LEAST_TEXEL, 0, 0, 0),
            ("C61_ALL", C61_ALL, 0, 0, 0),
            ("DG_NUMBERS", 0, DG_NUMBERS, 0, 0),
            ("DG_ADDS", 0, DG_ADDS, 0, 0),
            ("DG_HELPERS", 0, DG_HELPERS, 0, 0),
            ("DG_MEETS", 0, DG_MEETS, 0, 0),
            ("DG_POINTS", 0, DG_POINTS, 0, 0),
            ("DG_RECIPROCALS", 0, DG_RECIPROCALS, 0, 0),
            ("DG_HOST_DEF", 0, full_dg, 0, 0),
            ("TUN_SUN_MARCH", 0, 0, TUNING_SUN_MARCH, 0),
            ("TUN_STEP_READS", 0, 0, TUNING_STEP_READS, 0),
            ("TUN_RAY_JOBS", 0, 0, TUNING_RAY_JOBS, 0),
            ("TUN_HAIR_SEARCH", 0, 0, TUNING_HAIR_SEARCH, 0),
            ("TUN_HAIR_SHAPES", 0, 0, TUNING_HAIR_SHAPES, 0),
            ("TUN_EARLY_READS", 0, 0, TUNING_EARLY_READS, 0),
            ("TUN_ONE_FILL", 0, 0, TUNING_ONE_FILL, 0),
            ("TUN_ONE_LEVEL", 0, 0, TUNING_ONE_LEVEL, 0),
            ("TUN_ONE_TEXEL", 0, 0, TUNING_ONE_TEXEL, 0),
            ("TUNING_ALL", 0, 0, TUNING_ALL, 0),
            ("FIX_ALL", 0, 0, 0, FIX_ALL),
            ("PHASE3_COMBINED", C61_ALL, full_dg, TUNING_ALL, FIX_ALL),
        ];

        for (label, c61, dg, tun, fix) in configs {
            let (ops, _, vec) = run_cfg(c61, dg, tun, fix);
            let delta = ops as isize - base_ops as isize;
            let pct = delta as f64 * 100.0 / base_ops.max(1) as f64;
            let changed_n = vec
                .iter()
                .zip(base_vec.iter())
                .filter(|(a, b)| a.2 != b.2)
                .count();
            let ms_w: f64 = vec
                .iter()
                .zip(base_vec.iter())
                .map(|(a, b)| (a.2 as f64 - b.2 as f64) * a.1)
                .sum();
            println!(
                "  {label:<18} ops={ops:7}  delta={delta:+7} ({pct:+6.2}%)  hit_shaders={changed_n:2}/{n}  ms_weighted={ms_w:+9.1}"
            );
            if delta > 0
                || label == "PHASE3_COMBINED"
                || label == "C61_ALL"
                || label == "DG_HOST_DEF"
                || label == "TUNING_ALL"
            {
                let mut diffs: Vec<(isize, f64, &str, usize, usize)> = vec
                    .iter()
                    .zip(base_vec.iter())
                    .map(|(a, b)| (a.2 as isize - b.2 as isize, a.1, a.0.as_str(), b.2, a.2))
                    .filter(|(d, ..)| *d != 0)
                    .collect();
                diffs.sort_by_key(|(d, ..)| -*d);
                for (d, ms, sname, bo, ao) in diffs.iter().take(6) {
                    println!("      TOP {label}: {d:+6} ({bo} -> {ao}, {ms:.2}ms) {sname}");
                }
                if diffs.last().is_some_and(|(d, ..)| *d < 0) {
                    for (d, ms, sname, bo, ao) in diffs.iter().rev().take(4) {
                        if *d < 0 {
                            println!("      WIN {label}: {d:+6} ({bo} -> {ao}, {ms:.2}ms) {sname}");
                        }
                    }
                }
            }
        }
    }
}

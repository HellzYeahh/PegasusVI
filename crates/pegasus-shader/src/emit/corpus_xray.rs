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
        "{:<16} {:<4} {:>5} {:>6} {:>7} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5}  {}",
        "hash",
        "stg",
        "ms/f",
        "gfx10",
        "dxil",
        "ratio",
        "f16",
        "pk16",
        "lF16",
        "rawL",
        "sel",
        "name"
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

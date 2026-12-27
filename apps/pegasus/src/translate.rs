//! Offline batch shader translation harness for PegasusVI.
//!
//! Walks title binaries and SGD5 archives, deduplicates DXIL payloads by digest,
//! runs the full RDNA2 -> IR -> structured CFG -> resource/IO -> DXIL emitter
//! pipeline (including replacement overrides), and optionally validates via
//! `dxil.dll` and compiles host D3D12 PSOs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::{collections, path, sync};

use collections::{BTreeMap, HashSet};
use path::{Path, PathBuf};
use sync::Mutex;

use anyhow::Result;
use pegasus_hle::modules::d3d12x::shader_replace as sr;
use pegasus_shader::emit::host::{self, Host};
use pegasus_shader::emit::{self, validator::Validator};
use pegasus_shader::structure::{self, Atom, LaneExit};
use pegasus_shader::{
    Container, FourCC, HwStage, NativeProgram, RootType, ShaderError, io, ir, native_programs,
    resource,
};

use crate::shader::{MAX_FILE, Source, sources};

#[derive(Default)]
struct StageOutcome {
    attempted: usize,
    emitted: usize,
    validated: usize,
    pipelines: usize,
}

impl StageOutcome {
    fn accumulate(&mut self, rhs: &Self) {
        self.attempted += rhs.attempted;
        self.emitted += rhs.emitted;
        self.validated += rhs.validated;
        self.pipelines += rhs.pipelines;
    }
}

#[derive(Default)]
struct BatchMetrics {
    containers_seen: usize,
    duplicate_dxil: usize,
    programs_seen: usize,
    ir_built: usize,
    ir_inst_total: usize,
    cfg_structured: usize,
    exec_vector_insts: usize,
    guarded_insts: usize,
    opaque_guards: usize,
    per_lane_branches: usize,
    uniform_branches: usize,
    resources_tracked: usize,
    desc_loaded: usize,
    desc_synthesized: usize,
    desc_constant: usize,
    dynamic_addresses: usize,
    scalar_loads: usize,
    used_resource_entries: usize,
    untraced_used: BTreeMap<String, usize>,
    unlisted_traced: usize,
    gfx_io_attempted: usize,
    gfx_io_raised: usize,
    interpolated_inputs: usize,
    vertex_inputs: usize,
    export_kinds: BTreeMap<&'static str, usize>,
    packed_f16_exports: usize,
    gfx_stage: StageOutcome,
    cs_stage: StageOutcome,
    ms_stage: StageOutcome,
    replaced_shaders: usize,
    live_quad_programs: usize,
    live_quad_quad_exits: usize,
    live_quad_continuing: usize,
    live_quad_fallbacks: usize,
    lds_split_programs: usize,
    lds_barriers_inserted: usize,
    lds_barriers_elided: usize,
    failure_buckets: BTreeMap<String, (usize, String)>,
    emit_listing: bool,
    listing_lines: Vec<String>,
}

impl BatchMetrics {
    fn new(emit_listing: bool) -> Self {
        Self {
            emit_listing,
            ..Self::default()
        }
    }

    fn stage_mut(&mut self, hw_stage: HwStage) -> &mut StageOutcome {
        match hw_stage {
            HwStage::Cs => &mut self.cs_stage,
            HwStage::Ms => &mut self.ms_stage,
            _ => &mut self.gfx_stage,
        }
    }

    fn record_failure(&mut self, reason: String, make_label: impl FnOnce() -> String) {
        if self.emit_listing {
            let sample = make_label();
            self.listing_lines.push(format!("{sample}  {reason}"));
            self.failure_buckets.entry(reason).or_insert((0, sample)).0 += 1;
            return;
        }
        self.failure_buckets
            .entry(reason)
            .or_insert_with(|| (0, make_label()))
            .0 += 1;
    }

    fn absorb(&mut self, rhs: BatchMetrics) {
        self.containers_seen += rhs.containers_seen;
        self.duplicate_dxil += rhs.duplicate_dxil;
        self.programs_seen += rhs.programs_seen;
        self.ir_built += rhs.ir_built;
        self.ir_inst_total += rhs.ir_inst_total;
        self.cfg_structured += rhs.cfg_structured;
        self.exec_vector_insts += rhs.exec_vector_insts;
        self.guarded_insts += rhs.guarded_insts;
        self.opaque_guards += rhs.opaque_guards;
        self.per_lane_branches += rhs.per_lane_branches;
        self.uniform_branches += rhs.uniform_branches;
        self.resources_tracked += rhs.resources_tracked;
        self.desc_loaded += rhs.desc_loaded;
        self.desc_synthesized += rhs.desc_synthesized;
        self.desc_constant += rhs.desc_constant;
        self.dynamic_addresses += rhs.dynamic_addresses;
        self.scalar_loads += rhs.scalar_loads;
        self.used_resource_entries += rhs.used_resource_entries;
        for (key, cnt) in rhs.untraced_used {
            *self.untraced_used.entry(key).or_default() += cnt;
        }
        self.unlisted_traced += rhs.unlisted_traced;
        self.gfx_io_attempted += rhs.gfx_io_attempted;
        self.gfx_io_raised += rhs.gfx_io_raised;
        self.interpolated_inputs += rhs.interpolated_inputs;
        self.vertex_inputs += rhs.vertex_inputs;
        self.packed_f16_exports += rhs.packed_f16_exports;
        for (kind, cnt) in rhs.export_kinds {
            *self.export_kinds.entry(kind).or_default() += cnt;
        }
        self.gfx_stage.accumulate(&rhs.gfx_stage);
        self.cs_stage.accumulate(&rhs.cs_stage);
        self.ms_stage.accumulate(&rhs.ms_stage);
        self.replaced_shaders += rhs.replaced_shaders;
        self.live_quad_programs += rhs.live_quad_programs;
        self.live_quad_quad_exits += rhs.live_quad_quad_exits;
        self.live_quad_continuing += rhs.live_quad_continuing;
        self.live_quad_fallbacks += rhs.live_quad_fallbacks;
        self.lds_split_programs += rhs.lds_split_programs;
        self.lds_barriers_inserted += rhs.lds_barriers_inserted;
        self.lds_barriers_elided += rhs.lds_barriers_elided;
        self.listing_lines.extend(rhs.listing_lines);
        for (reason, (cnt, sample)) in rhs.failure_buckets {
            self.failure_buckets.entry(reason).or_insert((0, sample)).0 += cnt;
        }
    }

    fn print_summary(self) {
        println!(
            "containers   {} ({} duplicates skipped)",
            self.containers_seen, self.duplicate_dxil
        );
        println!(
            "programs     {} translated of {} ({} IR instructions)",
            self.ir_built, self.programs_seen, self.ir_inst_total
        );
        println!(
            "structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; branches {} per lane, {} uniform)",
            self.cfg_structured,
            self.ir_built,
            self.exec_vector_insts,
            self.guarded_insts,
            self.opaque_guards,
            self.per_lane_branches,
            self.uniform_branches
        );
        println!(
            "resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; {} scalar accesses; {} with a computed term)",
            self.resources_tracked,
            self.ir_built,
            self.desc_loaded,
            self.desc_synthesized,
            self.desc_constant,
            self.scalar_loads,
            self.dynamic_addresses
        );
        let untraced_sum: usize = self.untraced_used.values().sum();
        println!(
            "  used-resource entries {}: {} not traced {:?}; {} traced parameters not listed",
            self.used_resource_entries, untraced_sum, self.untraced_used, self.unlisted_traced
        );
        println!(
            "I/O          {} of {} vertex and pixel programs raised ({} interpolations, {} vertex values; exports {:?}, {} still f16 pairs)",
            self.gfx_io_raised,
            self.gfx_io_attempted,
            self.interpolated_inputs,
            self.vertex_inputs,
            self.export_kinds,
            self.packed_f16_exports
        );
        println!(
            "DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines",
            self.gfx_stage.emitted,
            self.gfx_stage.attempted,
            self.gfx_stage.validated,
            self.gfx_stage.pipelines
        );
        println!(
            "             {} emitted of {} compute programs; {} validated, {} pipelines",
            self.cs_stage.emitted,
            self.cs_stage.attempted,
            self.cs_stage.validated,
            self.cs_stage.pipelines
        );
        println!(
            "             {} emitted of {} mesh programs; {} validated, {} pipelines",
            self.ms_stage.emitted,
            self.ms_stage.attempted,
            self.ms_stage.validated,
            self.ms_stage.pipelines
        );
        println!(
            "live quads   {} pixel programs with quad-preserving kills ({} quad-exit kills, {} continue-past kills); {} fell back to immediate kill",
            self.live_quad_programs,
            self.live_quad_quad_exits,
            self.live_quad_continuing,
            self.live_quad_fallbacks
        );
        println!(
            "LDS meetings {} split-wave compute programs ({} barriers inserted, {} barriers elided)",
            self.lds_split_programs, self.lds_barriers_inserted, self.lds_barriers_elided
        );
        let [_, refused_cnt, untranslated_cnt] = sr::override_counts();
        println!(
            "replaced     {} programs by PegasusVI overrides; {refused_cnt} refused, {untranslated_cnt} targeting untranslated programs",
            self.replaced_shaders
        );
        let mut sorted_lines = self.listing_lines;
        sorted_lines.sort();
        for entry in sorted_lines {
            println!("{entry}");
        }
        let mut ranked_failures: Vec<_> = self.failure_buckets.into_iter().collect();
        ranked_failures.sort_by_key(|(_, (cnt, _))| std::cmp::Reverse(*cnt));
        for (reason, (cnt, sample)) in ranked_failures {
            println!("  {cnt:>7}  {reason}  (e.g. {sample})");
        }
    }
}

struct WorkerVerifiers {
    dxil_validator: Option<Validator>,
    d3d_host: Option<(Host, emit::HostShader)>,
}

impl WorkerVerifiers {
    fn create(enable_validator: bool, dxil_dll: Option<&Path>, enable_pipelines: bool) -> Self {
        Self {
            dxil_validator: enable_validator
                .then(|| Validator::load(dxil_dll).ok())
                .flatten(),
            d3d_host: enable_pipelines
                .then(|| Host::new().ok().map(|dev| (dev, host::stub_ps())))
                .flatten(),
        }
    }
}

struct BatchOptions {
    roots: Vec<PathBuf>,
    run_validator: bool,
    compile_psos: bool,
    emit_listing: bool,
    worker_count: usize,
}

fn configure_translation_target_from_env() {
    if let Some(wave_min) = pegasus_core::env::var("PEGASUS_HOST_MIN_WAVE")
        .ok()
        .and_then(|raw| raw.parse::<u32>().ok())
        .filter(|&w| w > 0)
    {
        pegasus_shader::emit::set_host_min_wave(wave_min);
    }
    if let Some(wave_cap) = pegasus_core::env::var("PEGASUS_HOST_MAX_WAVE")
        .ok()
        .and_then(|raw| raw.parse::<u32>().ok())
    {
        pegasus_shader::emit::set_host_max_wave(wave_cap);
    }
    let nvidia_mode = std::env::var("PEGASUS_HOST_NVIDIA")
        .ok()
        .is_some_and(|raw| {
            let trimmed = raw.trim();
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("on")
                || trimmed.eq_ignore_ascii_case("true")
        });
    pegasus_shader::emit::set_host_nvidia(nvidia_mode);
    if let Some(view_heap_size) = pegasus_core::env::var("PEGASUS_HOST_VIEW_HEAP")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|&n| n > 393_218)
    {
        // Matches `pegasus_gpu::descriptor::host::layout::title_end`:
        // host_own = SINGLES (131_072) + STAGED (262_144) + 2 = 393_218.
        let title_end = view_heap_size.saturating_sub(393_218);
        pegasus_shader::emit::set_view_heap_limit(view_heap_size - 1);
        pegasus_shader::emit::set_view_title_limit(title_end);
    }
}

/// Walks the supplied paths (or `PEGASUS_GAME_DIR`), translating and optionally validating all shaders.
pub fn run(
    input_roots: Vec<PathBuf>,
    run_validator: bool,
    compile_psos: bool,
    emit_listing: bool,
    worker_jobs: Option<usize>,
) -> Result<()> {
    let roots = crate::default_paths(input_roots)?;
    let worker_count = worker_jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, usize::from))
        .max(1);
    execute_batch(BatchOptions {
        roots,
        run_validator,
        compile_psos,
        emit_listing,
        worker_count,
    })
}

fn execute_batch(opts: BatchOptions) -> Result<()> {
    sr::load_overrides().map_err(anyhow::Error::msg)?;
    configure_translation_target_from_env();

    let dxil_dll_path = opts.run_validator.then(Validator::default_path).flatten();
    if opts.run_validator {
        Validator::load(dxil_dll_path.as_deref()).map_err(anyhow::Error::msg)?;
        let display_dll = dxil_dll_path
            .as_ref()
            .map_or_else(|| "dxil.dll".to_owned(), |p| p.display().to_string());
        println!("validator    {display_dll}");
    }
    if opts.compile_psos
        && let Err(err) = Host::new()
    {
        return Err(anyhow::Error::msg(err));
    }

    let seen_digests: Mutex<HashSet<blake3::Hash>> = Mutex::new(HashSet::new());
    let aggregated: Mutex<BatchMetrics> = Mutex::new(BatchMetrics::new(opts.emit_listing));

    for root_path in &opts.roots {
        for entry in walkdir::WalkDir::new(root_path)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.metadata().map_or(0, |meta| meta.len()) > MAX_FILE {
                continue;
            }
            let Ok(blob) = std::fs::read(entry.path()) else {
                continue;
            };
            let discovered = sources(&blob);
            if discovered.is_empty() {
                continue;
            }
            let work_cursor = AtomicUsize::new(0);
            let thread_seq = AtomicUsize::new(0);
            let active_workers = opts.worker_count.min(discovered.len());
            std::thread::scope(|pool| {
                for _ in 0..active_workers {
                    pool.spawn(|| {
                        if pegasus_tracy::ON {
                            named_worker_init(&thread_seq);
                        }
                        let mut local_metrics = BatchMetrics::new(opts.emit_listing);
                        let mut verifiers = WorkerVerifiers::create(
                            opts.run_validator,
                            dxil_dll_path.as_deref(),
                            opts.compile_psos,
                        );
                        loop {
                            let idx = work_cursor.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = discovered.get(idx) else {
                                break;
                            };
                            process_shader_source(
                                item,
                                entry.path(),
                                &seen_digests,
                                &mut local_metrics,
                                &mut verifiers,
                            );
                        }
                        pegasus_app::title_mem::unpoison_mutex(&aggregated).absorb(local_metrics);
                    });
                }
            });
        }
    }

    let final_metrics = aggregated.into_inner().unwrap_or_else(|p| p.into_inner());
    final_metrics.print_summary();
    Ok(())
}

fn process_shader_source(
    source: &Source,
    file_path: &Path,
    seen_digests: &Mutex<HashSet<blake3::Hash>>,
    metrics: &mut BatchMetrics,
    verifiers: &mut WorkerVerifiers,
) {
    let base_tag = || format!("{}{}", file_path.display(), source.label());
    let Some(raw_bytes) = source.bytes() else {
        metrics.record_failure("corrupt record".to_owned(), base_tag);
        return;
    };
    let container_hash = blake3::hash(&raw_bytes).to_hex()[..16].to_owned();
    let _zone = pegasus_tracy::zone!("translate (offline)", "{container_hash}");
    let hash_tag = || {
        format!(
            "{}{} #{container_hash}",
            file_path.display(),
            source.label()
        )
    };
    metrics.containers_seen += 1;

    let Ok(parsed_container) = Container::parse(&raw_bytes) else {
        metrics.record_failure("no DXIL part (SM5 or older)".to_owned(), hash_tag);
        return;
    };
    let Some(dxil_payload) = parsed_container.part(FourCC::DXIL).map(|part| part.data) else {
        metrics.record_failure("no DXIL part (SM5 or older)".to_owned(), hash_tag);
        return;
    };

    let code_digest = blake3::hash(dxil_payload);
    let short_code = code_digest.to_hex()[..8].to_owned();
    let full_tag = || format!("{} ~{short_code}", hash_tag());

    if !pegasus_app::title_mem::unpoison_mutex(seen_digests).insert(code_digest) {
        metrics.duplicate_dxil += 1;
        if metrics.emit_listing {
            metrics
                .listing_lines
                .push(format!("{}  duplicate", full_tag()));
        }
        return;
    }

    let native_list = match native_programs(dxil_payload) {
        Ok(list) => list,
        Err(err) => {
            metrics.record_failure(err.to_string(), full_tag);
            return;
        }
    };
    translate_container_programs(
        &parsed_container,
        &container_hash,
        native_list,
        &full_tag,
        metrics,
        verifiers,
    );
}

fn translate_container_programs(
    dxbc: &Container,
    container_hash: &str,
    native_list: Vec<NativeProgram>,
    tag_fn: &dyn Fn() -> String,
    metrics: &mut BatchMetrics,
    verifiers: &mut WorkerVerifiers,
) {
    for prog in native_list {
        let mut primary = BatchMetrics::new(metrics.emit_listing);
        let did_emit =
            translate_single_program(dxbc, container_hash, &prog, tag_fn, &mut primary, verifiers);
        let has_live_quads = || {
            pegasus_shader::spill::build(&prog)
                .is_ok_and(|ir_prog| !structure::live_quad_sources(&ir_prog).is_empty())
        };
        if did_emit || !has_live_quads() {
            metrics.absorb(primary);
            continue;
        }
        let mut retry = BatchMetrics::new(metrics.emit_listing);
        let fallback_ok = structure::without_live_quads(|| {
            translate_single_program(dxbc, container_hash, &prog, tag_fn, &mut retry, verifiers)
        });
        if fallback_ok {
            retry.live_quad_fallbacks += 1;
            if retry.emit_listing {
                let reason_text = primary.failure_buckets.iter().next().map_or_else(
                    String::new,
                    |(why, (_, sample))| {
                        let suffix = sample.rfind(" at 0x").map_or("", |idx| &sample[idx..]);
                        format!("{why}{suffix}")
                    },
                );
                retry.listing_lines.push(format!(
                    "{} {:?}  live-quad fallback succeeded (primary error: {reason_text})",
                    tag_fn(),
                    prog.stage
                ));
            }
        }
        metrics.absorb(retry);
    }
}

fn translate_single_program(
    dxbc: &Container,
    container_hash: &str,
    prog: &NativeProgram,
    tag_fn: &dyn Fn() -> String,
    metrics: &mut BatchMetrics,
    verifiers: &mut WorkerVerifiers,
) -> bool {
    let _zone = pegasus_tracy::zone!("translate program", "{:?}", prog.stage);
    metrics.programs_seen += 1;
    let mut did_emit = false;

    match pegasus_shader::spill::build(prog) {
        Ok(raw_ir) => {
            let ir_prog = emit::sites::substituted(dxbc, prog, &raw_ir).unwrap_or(raw_ir);
            metrics.ir_built += 1;
            metrics.ir_inst_total += ir_prog
                .blocks
                .iter()
                .map(|blk| blk.insts.len())
                .sum::<usize>();

            let cfg_res = structure::structure(&ir_prog);
            let cfg_ref = cfg_res.as_ref().ok();

            let tracked_res = match resource::track(&ir_prog, &prog.layout, prog.stage, cfg_ref) {
                Ok(res) => {
                    record_resource_stats(prog, &res, metrics);
                    Some(res)
                }
                Err(ShaderError::Unsupported { offset, what }) => {
                    metrics.record_failure(format!("resources: {what}"), || {
                        format!("{} {:?} at {offset:#x}", tag_fn(), prog.stage)
                    });
                    None
                }
                Err(err) => {
                    metrics.record_failure(err.to_string(), || {
                        format!("{} {:?}", tag_fn(), prog.stage)
                    });
                    None
                }
            };

            let is_gfx = matches!(prog.stage, HwStage::Vs | HwStage::Ps);
            let is_cs_or_ms = matches!(prog.stage, HwStage::Cs | HwStage::Ms);
            let mut raised_io = None;
            if is_gfx || is_cs_or_ms {
                metrics.gfx_io_attempted += usize::from(is_gfx);
                match io::raise(&ir_prog, prog) {
                    Ok(io_info) => {
                        if is_gfx {
                            record_io_stats(&io_info, metrics);
                        }
                        raised_io = Some(io_info);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => {
                        metrics.record_failure(format!("I/O: {what}"), || {
                            format!("{} {:?} at {offset:#x}", tag_fn(), prog.stage)
                        });
                    }
                    Err(err) => {
                        metrics.record_failure(err.to_string(), || {
                            format!("{} {:?}", tag_fn(), prog.stage)
                        });
                    }
                }
            }

            let structured_cfg = match cfg_res {
                Ok(cfg) => {
                    record_cfg_stats(&ir_prog, &cfg, metrics);
                    Some(cfg)
                }
                Err(err) => {
                    let msg = match err {
                        ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                        ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                        other => other.to_string(),
                    };
                    metrics.record_failure(msg, || format!("{} {:?}", tag_fn(), prog.stage));
                    None
                }
            };

            if let (Some(res_info), Some(io_info), Some(cfg_info)) =
                (tracked_res, raised_io, structured_cfg)
            {
                let prog_label = || format!("{} {:?}", tag_fn(), prog.stage);
                metrics.stage_mut(prog.stage).attempted += 1;
                match emit::emit(dxbc, prog, &ir_prog, &cfg_info, &io_info, &res_info) {
                    Ok(mut host_shader) => {
                        metrics.stage_mut(prog.stage).emitted += 1;
                        did_emit = true;

                        let [quad_exit, cont_past] = emit::live_quads_lowered();
                        if quad_exit + cont_past > 0 {
                            metrics.live_quad_programs += 1;
                            metrics.live_quad_quad_exits += quad_exit as usize;
                            metrics.live_quad_continuing += cont_past as usize;
                            if metrics.emit_listing {
                                metrics.listing_lines.push(format!(
                                    "{}  live quads: {quad_exit} quad-exit kills, {cont_past} continue-past kills",
                                    prog_label()
                                ));
                            }
                        }

                        let [inserted, elided] = host_shader.lds_meetings;
                        if inserted + elided > 0 {
                            metrics.lds_split_programs += 1;
                            metrics.lds_barriers_inserted += inserted as usize;
                            metrics.lds_barriers_elided += elided as usize;
                            if metrics.emit_listing {
                                metrics.listing_lines.push(format!(
                                    "{}  LDS split-wave barriers: {inserted} inserted, {elided} elided",
                                    prog_label()
                                ));
                            }
                        }

                        let override_applied = sr::stage_name(host_shader.stage)
                            .and_then(|st| sr::apply(container_hash, st, &mut host_shader));
                        if let Some(override_file) = override_applied {
                            metrics.replaced_shaders += 1;
                            if metrics.emit_listing {
                                metrics.listing_lines.push(format!(
                                    "{}  replaced by {}",
                                    prog_label(),
                                    override_file.display()
                                ));
                            }
                        }

                        verify_emitted_shader(host_shader, metrics, verifiers, prog_label);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => {
                        metrics.record_failure(format!("emit: {what}"), || {
                            format!("{} at {offset:#x}", prog_label())
                        });
                    }
                    Err(err) => {
                        metrics.record_failure(format!("emit: {err}"), prog_label);
                    }
                }
            }
        }
        Err(err) => {
            let msg = match err {
                ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                other => other.to_string(),
            };
            metrics.record_failure(msg, || format!("{} {:?}", tag_fn(), prog.stage));
        }
    }

    if !did_emit && let Some(stage_str) = sr::stage_name(prog.stage) {
        let direct_override =
            sr::without_translation(container_hash, stage_str, prog).and_then(|mut synth| {
                sr::apply(container_hash, stage_str, &mut synth).map(|file| (synth, file))
            });
        match direct_override {
            Some((host_shader, override_file)) => {
                metrics.replaced_shaders += 1;
                let prog_label = || format!("{} {:?}", tag_fn(), prog.stage);
                if metrics.emit_listing {
                    metrics.listing_lines.push(format!(
                        "{}  replaced without translation by {}",
                        prog_label(),
                        override_file.display()
                    ));
                }
                verify_emitted_shader(host_shader, metrics, verifiers, prog_label);
            }
            None => sr::untranslated(container_hash, stage_str),
        }
    }

    did_emit
}

fn named_worker_init(seq: &AtomicUsize) -> bool {
    let wid = seq.fetch_add(1, Ordering::Relaxed);
    pegasus_tracy::thread_name(&format!("pegasus-translate-{wid}"));
    true
}

fn verify_emitted_shader(
    mut host_out: emit::HostShader,
    metrics: &mut BatchMetrics,
    verifiers: &mut WorkerVerifiers,
    label_fn: impl Fn() -> String,
) {
    if metrics.emit_listing && !host_out.half_views.is_empty() {
        let views = &host_out.half_views;
        let count = host_out.half_accesses;
        metrics.listing_lines.push(format!(
            "{}  half-precision views via u32 tables {views:?} ({count} accesses)",
            label_fn()
        ));
    }
    if metrics.emit_listing && !host_out.slot_views.is_empty() {
        let slots = &host_out.slot_views;
        metrics.listing_lines.push(format!(
            "{}  slot-indexed table views {slots:?}",
            label_fn()
        ));
    }
    if metrics.emit_listing && host_out.root_srvs.contains(&emit::SLOT_SHIFTS) {
        metrics
            .listing_lines
            .push(format!("{}  uses raw slot-shift SRV (t253)", label_fn()));
    }

    if metrics.emit_listing
        && let Ok(dump_dir) = pegasus_core::env::var("PEGASUS_EMIT_DUMP")
    {
        let sanitized: String = label_fn()
            .chars()
            .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
            .collect();
        let tail = &sanitized[sanitized.len().saturating_sub(100)..];
        let _ = std::fs::write(format!("{dump_dir}/{tail}.dxil"), &host_out.dxil);
    }

    if let Some((host_dev, stub_ps)) = &verifiers.d3d_host {
        let pso_res = match host_out.stage {
            HwStage::Vs => host_dev.pipeline(&host_out, stub_ps).map(drop),
            HwStage::Cs => host_dev.compute_pipeline(&host_out).map(drop),
            HwStage::Ms => host_dev.mesh_pipeline(&host_out, stub_ps).map(drop),
            _ => {
                host::stub_vs(&host_out).and_then(|vs| host_dev.pipeline(&vs, &host_out).map(drop))
            }
        };
        match pso_res {
            Ok(()) => {
                metrics.stage_mut(host_out.stage).pipelines += 1;
                if metrics.emit_listing {
                    metrics
                        .listing_lines
                        .push(format!("{}  pipeline created", label_fn()));
                }
            }
            Err(err) => metrics.record_failure(format!("pipeline: {err}"), &label_fn),
        }
    }

    let Some(validator) = verifiers.dxil_validator.as_mut() else {
        return;
    };
    match validator.validate(&mut host_out.dxil) {
        Ok(()) => {
            metrics.stage_mut(host_out.stage).validated += 1;
            if metrics.emit_listing {
                metrics
                    .listing_lines
                    .push(format!("{}  validated", label_fn()));
            }
        }
        Err(diag_text) => {
            let headline = diag_text
                .lines()
                .find(|ln| ln.contains("error"))
                .unwrap_or_else(|| diag_text.lines().next().unwrap_or(""))
                .to_owned();
            if let Ok(dump_dir) = pegasus_core::env::var("PEGASUS_EMIT_DUMP") {
                let bucket_key = format!("validator: {headline}");
                let seen_count = metrics
                    .failure_buckets
                    .get(&bucket_key)
                    .map_or(0, |entry| entry.0);
                if seen_count < 3 {
                    let slug: String = headline
                        .chars()
                        .filter(char::is_ascii_alphanumeric)
                        .take(40)
                        .collect();
                    let stem = format!("{dump_dir}/{slug}_{seen_count}");
                    let _ = std::fs::write(format!("{stem}.dxil"), &host_out.dxil);
                    let _ = std::fs::write(
                        format!("{stem}.txt"),
                        format!("{}\n{diag_text}", label_fn()),
                    );
                }
            }
            metrics.record_failure(format!("validator: {headline}"), label_fn);
        }
    }
}

fn export_target_label(target: &io::Target) -> &'static str {
    use io::Target;
    match target {
        Target::Position(_) => "position",
        Target::Color(_) => "color",
        Target::Depth => "depth",
        Target::Param { .. } => "param",
        Target::Unread => "unread param",
        Target::Primitive => "primitive",
        Target::PrimitiveParam { .. } => "primitive param",
        Target::Null => "null",
    }
}

fn record_io_stats(io_info: &io::Io, metrics: &mut BatchMetrics) {
    metrics.gfx_io_raised += 1;
    for (_, interp) in &io_info.interps {
        match interp {
            io::Interp::Interpolated { .. } | io::Interp::Weighted { .. } => {
                metrics.interpolated_inputs += 1;
            }
            io::Interp::Vertex { .. } => {
                metrics.vertex_inputs += 1;
            }
        }
    }
    for exp in &io_info.exports {
        let bucket = export_target_label(&exp.target);
        *metrics.export_kinds.entry(bucket).or_default() += 1;
        metrics.packed_f16_exports += usize::from(exp.compressed);
    }
}

fn classify_descriptor_leaf(
    leaf: &resource::Source,
    res: &resource::Resources,
    metrics: &mut BatchMetrics,
) -> Option<resource::Address> {
    use resource::Source as ResSrc;
    match *leaf {
        ResSrc::Loaded { load, .. } | ResSrc::Fetched { load, .. } => {
            metrics.desc_loaded += 1;
            res.scalar
                .iter()
                .find(|entry| entry.0 == load)
                .map(|&(_, addr)| addr)
        }
        ResSrc::Built { address, .. } => {
            metrics.desc_synthesized += 1;
            metrics.dynamic_addresses += usize::from(address.dynamic.is_some());
            Some(address)
        }
        ResSrc::Constant(_) => {
            metrics.desc_constant += 1;
            None
        }
        _ => unreachable!("descriptor leaves never yield phi, select, or lane-merge nodes"),
    }
}

fn record_resource_stats(
    prog: &NativeProgram,
    res: &resource::Resources,
    metrics: &mut BatchMetrics,
) {
    metrics.resources_tracked += 1;
    metrics.scalar_loads += res.scalar.len();
    metrics.dynamic_addresses += res
        .scalar
        .iter()
        .filter(|entry| entry.1.dynamic.is_some())
        .count();

    let mut traced_user_data: HashSet<u8> = HashSet::new();

    for leaf in res.descriptors.iter().flat_map(|desc| desc.source.leaves()) {
        if let Some(addr) = classify_descriptor_leaf(leaf, res, metrics)
            && addr.param != resource::CODE
            && !matches!(
                prog.layout[addr.param].root,
                RootType::ResourceHeap | RootType::SamplerHeap
            )
        {
            traced_user_data.insert(prog.layout[addr.param].user_data);
        }
    }

    for &(_, param_idx, _) in &res.params {
        let slot = &prog.layout[param_idx];
        if slot.root == RootType::Constants {
            traced_user_data.insert(slot.user_data);
        }
    }

    let declared_slots: HashSet<u8> = prog.used.iter().map(|used| used.user_data).collect();
    metrics.used_resource_entries += prog.used.len();

    let mut distinct_samplers: Vec<emit::StaticSampler> = Vec::new();
    for desc in res
        .descriptors
        .iter()
        .filter(|d| d.role == resource::Role::Sampler)
    {
        for leaf in desc.source.leaves() {
            if let resource::Source::Constant(words) = leaf
                && let Ok(arr) = <[u32; 4]>::try_from(&words[..words.len().min(4)])
            {
                let sampler = emit::StaticSampler::from_words(arr);
                if !distinct_samplers.contains(&sampler) {
                    distinct_samplers.push(sampler);
                }
            }
        }
    }

    let immediate_sampler_count = prog
        .used
        .iter()
        .filter(|u| u.root == RootType::ImmediateSampler)
        .count();
    let samplers_accounted =
        !distinct_samplers.is_empty() && distinct_samplers.len() <= immediate_sampler_count;

    for used in &prog.used {
        let covered = if used.root == RootType::ImmediateSampler {
            samplers_accounted
        } else {
            traced_user_data.contains(&used.user_data)
        };
        if !covered {
            let bucket = format!("{:?} via {:?}", used.kind, used.root);
            *metrics.untraced_used.entry(bucket).or_default() += 1;
        }
    }
    metrics.unlisted_traced += traced_user_data.difference(&declared_slots).count();
}

fn record_cfg_stats(
    ir_prog: &ir::Program,
    cfg: &structure::Structured,
    metrics: &mut BatchMetrics,
) {
    metrics.cfg_structured += 1;
    for (block, guard_list) in ir_prog.blocks.iter().zip(&cfg.guards) {
        metrics.exec_vector_insts += block
            .insts
            .iter()
            .filter(|inst| inst.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for &guard in guard_list.iter().flatten() {
            metrics.guarded_insts += 1;
            let support = cfg.bools.support(guard);
            let has_opaque = support.iter().any(|atom| matches!(atom, Atom::Opaque(..)));
            metrics.opaque_guards += usize::from(has_opaque);
        }
    }
    for exit in &cfg.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            let all_uniform = cfg
                .bools
                .support(when)
                .iter()
                .all(|atom| matches!(atom, Atom::Uniform(_)));
            if all_uniform {
                metrics.uniform_branches += 1;
            } else {
                metrics.per_lane_branches += 1;
            }
        }
    }
}

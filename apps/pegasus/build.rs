//! Cargo build script for `pegasus`:
//! 1. Embeds the PegasusVI icon and Windows `VERSIONINFO` resource on MSVC targets.
//! 2. Exports `D3D12SDKVersion` and `D3D12SDKPath` data symbols for the D3D12 Agility SDK.
//! 3. Compiles HLSL replacement shaders from `shaders/replace/` into `target/shader-replace/`
//!    in parallel using Windows Kits `dxc.exe` (or `$DXC`), producing both standard `1M` view
//!    heap artifacts and `heap-2097152` (`2M`) variants plus `full-rt`, `counts`, `var-lds`,
//!    and `no-local-exposure` specialized builds while tracking `*.hlsli` / `*.h` include
//!    timestamps and pruning stale artifacts whose sources were removed.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, fs, path, process, sync, time};

use path::{Path, PathBuf};

const HEAP_2M_SUBDIR: &str = "heap-2097152";
const HEAP_2M_MACRO: &str = "PEGASUS_VIEW_HEAP_SIZE=2097152u";

/// Shaders built both normally and with `FULL_RT=1` for Full Ray Tracing shadow tile sorting.
const FULL_RT_STEMS: [&str; 2] = ["67353810417f6c19.compute", "4e9b58cc637d9272.compute"];

/// Shaders that also emit an instrumented `RT_COUNTS=1` diagnostic variant.
const RT_COUNT_STEMS: &[&str] = &[];

/// GI compute shaders that also emit an Agility `1.621` `VariableGroupSharedLimits`
/// (`var-lds/`, `PEGASUS_VAR_LDS_91K=1`, `-enable-16bit-types`) dual-heap variant.
const VAR_LDS_STEMS: &[&str] = &["34fb51b8a0312e82.compute"];

/// Shaders that require `-enable-16bit-types` (SM 6.6 `float16_t` / `uint16_t`).
const FP16_STEMS: &[&str] = &[];

const VARIANT_SUBDIRS: [&str; 10] = [
    "",
    HEAP_2M_SUBDIR,
    "full-rt",
    "full-rt/heap-2097152",
    "counts",
    "counts/heap-2097152",
    "var-lds",
    "var-lds/heap-2097152",
    "no-local-exposure",
    "no-local-exposure/heap-2097152",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PEGASUS_ICON_PATH");
    watch_git_head();

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo provides OUT_DIR"));
    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");

    if is_msvc && is_windows {
        compile_windows_resources(&out_dir);
    }
    if is_msvc {
        for sym in ["D3D12SDKVersion", "D3D12SDKPath"] {
            println!("cargo:rustc-link-arg-bins=/EXPORT:{sym},DATA");
        }
    }

    build_shader_replacements();
}

fn watch_git_head() {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("cargo provides CARGO_MANIFEST_DIR"),
    );
    let Some(ws_root) = manifest_dir.ancestors().nth(2) else {
        return;
    };
    let dot_git = ws_root.join(".git");
    let git_dir = if dot_git.is_dir() {
        std::path::absolute(&dot_git).unwrap_or(dot_git)
    } else if dot_git.is_file() {
        let Ok(text) = fs::read_to_string(&dot_git) else {
            return;
        };
        let Some(rel) = text.trim().strip_prefix("gitdir:").map(str::trim) else {
            return;
        };
        let target = Path::new(rel);
        let resolved = if target.is_absolute() {
            target.to_path_buf()
        } else {
            ws_root.join(target)
        };
        std::path::absolute(&resolved).unwrap_or(resolved)
    } else {
        return;
    };
    let head = git_dir.join("HEAD");
    if head.is_file() {
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(head_text) = fs::read_to_string(&head)
            && let Some(rel) = head_text.trim().strip_prefix("ref:")
        {
            let mut ref_path = git_dir.clone();
            for part in rel.trim().split('/') {
                if !part.is_empty() {
                    ref_path.push(part);
                }
            }
            if ref_path.is_file() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            } else if let Some(parent) = ref_path.parent()
                && parent.is_dir()
            {
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
    let packed = git_dir.join("packed-refs");
    if packed.is_file() {
        println!("cargo:rerun-if-changed={}", packed.display());
    }
}

fn locate_icon_asset() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("cargo provides CARGO_MANIFEST_DIR"),
    );
    let custom_env = env::var_os("PEGASUS_ICON_PATH").filter(|val| !val.is_empty());
    let chosen = match custom_env {
        Some(raw_path) => {
            let p = PathBuf::from(raw_path);
            if p.is_absolute() || p.exists() {
                p
            } else if let Some(ws_root) = manifest_dir.ancestors().nth(2) {
                ws_root.join(p)
            } else {
                p
            }
        }
        None => manifest_dir
            .ancestors()
            .nth(2)?
            .join("assets")
            .join("pegasus.ico"),
    };
    let resolved = std::path::absolute(&chosen).unwrap_or(chosen);
    resolved.is_file().then_some(resolved)
}

fn locate_resource_compiler() -> Option<PathBuf> {
    let arch_dir = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };
    let program_files_x86 = env::var_os("ProgramFiles(x86)")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
    let kits_root = program_files_x86.join(r"Windows Kits\10\bin");

    let preferred_sdk = kits_root.join("10.0.26100.0").join(arch_dir).join("rc.exe");
    if preferred_sdk.is_file() {
        return Some(preferred_sdk);
    }

    if let Ok(entries) = fs::read_dir(&kits_root) {
        let mut candidates: Vec<(Vec<u32>, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter(|ent| ent.file_type().is_ok_and(|ft| ft.is_dir()))
            .filter_map(|ent| {
                let ver_text = ent.file_name();
                let nums: Vec<u32> = ver_text
                    .to_str()?
                    .split('.')
                    .map(|seg| seg.parse::<u32>().ok())
                    .collect::<Option<Vec<u32>>>()?;
                let rc_exe = ent.path().join(arch_dir).join("rc.exe");
                rc_exe.is_file().then_some((nums, rc_exe))
            })
            .collect();
        candidates.sort_by(|lhs, rhs| rhs.0.cmp(&lhs.0));
        if let Some((_, best)) = candidates.into_iter().next() {
            return Some(best);
        }
    }

    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            let llvm_rc = dir.join("llvm-rc.exe");
            if llvm_rc.is_file() {
                return Some(llvm_rc);
            }
        }
    }
    let fallback_llvm = PathBuf::from(r"C:\Program Files\LLVM\bin\llvm-rc.exe");
    fallback_llvm.is_file().then_some(fallback_llvm)
}

fn render_rc_script(icon_path: Option<&Path>) -> String {
    let mut script = String::new();
    if let Some(ico) = icon_path {
        let escaped = ico
            .to_string_lossy()
            .replace('\\', "/")
            .replace('"', "\"\"");
        script.push_str(&format!("1 ICON \"{escaped}\"\n\n"));
    }
    script.push_str(
        r#"1 VERSIONINFO
FILEVERSION 3,0,0,0
PRODUCTVERSION 3,0,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "PegasusVI"
            VALUE "FileDescription", "PegasusVI v3.0.0"
            VALUE "FileVersion", "3.0.0.0"
            VALUE "InternalName", "PegasusVI"
            VALUE "OriginalFilename", "pegasus.exe"
            VALUE "ProductName", "PegasusVI"
            VALUE "ProductVersion", "3.0.0.0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
    );
    script
}

fn compile_windows_resources(out_dir: &Path) {
    let icon = locate_icon_asset();
    if let Some(ico) = &icon {
        println!("cargo:rerun-if-changed={}", ico.display());
    }
    let Some(rc_bin) = locate_resource_compiler() else {
        println!(
            "cargo:warning=rc.exe / llvm-rc.exe not found; skipping PegasusVI icon and VERSIONINFO"
        );
        return;
    };
    let rc_file = out_dir.join("pegasus.rc");
    let res_file = out_dir.join("pegasus.res");
    let rc_content = render_rc_script(icon.as_deref());
    let needs_write = fs::read_to_string(&rc_file).ok().as_deref() != Some(rc_content.as_str());
    if needs_write {
        fs::write(&rc_file, rc_content).expect("write generated pegasus.rc");
    }
    if needs_write || !res_file.is_file() {
        let output = process::Command::new(&rc_bin)
            .args(["/nologo", "/fo"])
            .arg(&res_file)
            .arg(&rc_file)
            .output()
            .expect("spawn resource compiler");
        assert!(
            output.status.success(),
            "{} exited with {}:\n{}\n{}",
            rc_bin.display(),
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    println!("cargo:rustc-link-arg-bins={}", res_file.display());
}

fn stage_profile_from_stem(stem: &str) -> Option<&'static str> {
    let (digest_hex, stage_label) = stem.split_once('.')?;
    let valid_hex = digest_hex.len() == 16
        && digest_hex
            .bytes()
            .all(|ch| ch.is_ascii_digit() || matches!(ch, b'a'..=b'f'));
    if !valid_hex {
        return None;
    }
    match stage_label {
        "compute" => Some("cs_6_6"),
        "pixel" => Some("ps_6_6"),
        "vertex" => Some("vs_6_6"),
        "mesh" => Some("ms_6_6"),
        _ => None,
    }
}

fn file_mtime(path: &Path) -> Option<time::SystemTime> {
    fs::metadata(path)
        .ok()
        .and_then(|meta| meta.modified().ok())
}

fn scan_latest_header_mtime(root: &Path) -> Option<time::SystemTime> {
    let mut stack = vec![root.to_path_buf()];
    let mut latest: Option<time::SystemTime> = None;
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(
                p.extension().and_then(|ext| ext.to_str()),
                Some("hlsli" | "h")
            ) && let Some(ts) = file_mtime(&p)
            {
                latest = Some(latest.map_or(ts, |prev| prev.max(ts)));
            }
        }
    }
    latest
}

fn locate_dxc_compiler() -> PathBuf {
    if let Some(env_dxc) = env::var_os("DXC").filter(|val| !val.is_empty()) {
        return PathBuf::from(env_dxc);
    }
    #[cfg(windows)]
    {
        let pf86 = env::var_os("ProgramFiles(x86)")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
        let kits_bin = pf86.join(r"Windows Kits\10\bin");
        let mut sdk_dxcs: Vec<PathBuf> = fs::read_dir(&kits_bin)
            .into_iter()
            .flatten()
            .flatten()
            .map(|ver_dir| ver_dir.path().join("x64").join("dxc.exe"))
            .filter(|candidate| candidate.is_file())
            .collect();
        sdk_dxcs.sort();
        if let Some(latest_dxc) = sdk_dxcs.pop() {
            return latest_dxc;
        }
    }
    PathBuf::from("dxc")
}

struct ShaderCompileTask {
    src_path: PathBuf,
    dst_path: PathBuf,
    target_profile: &'static str,
    opt_level: &'static str,
    enable_16bit: bool,
    macros: Vec<&'static str>,
}

impl ShaderCompileTask {
    fn execute(&self, dxc_bin: &Path) -> Result<(), String> {
        let staged_path = self.dst_path.with_extension("dxil.part");
        let mut cmd = process::Command::new(dxc_bin);
        cmd.args([
            "-nologo",
            "-T",
            self.target_profile,
            "-E",
            "main",
            "-HV",
            "2021",
            self.opt_level,
            "-Qstrip_reflect",
        ]);
        if self.enable_16bit {
            cmd.arg("-enable-16bit-types");
        }
        for define in &self.macros {
            cmd.arg("-D").arg(define);
        }
        cmd.arg(&self.src_path).arg("-Fo").arg(&staged_path);

        let output = cmd.output().map_err(|err| {
            format!(
                "failed to launch DXC at {}: {err} (override via DXC env var)",
                dxc_bin.display()
            )
        })?;
        if !output.status.success() {
            let diagnostics = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "DXC error compiling {}:\n{diagnostics}",
                self.src_path.display()
            ));
        }
        fs::rename(&staged_path, &self.dst_path)
            .map_err(|err| format!("failed to commit {}: {err}", self.dst_path.display()))
    }
}

fn ensure_variant_dirs(output_root: &Path) {
    for rel in VARIANT_SUBDIRS {
        let target_dir = if rel.is_empty() {
            output_root.to_path_buf()
        } else {
            output_root.join(rel)
        };
        fs::create_dir_all(&target_dir)
            .unwrap_or_else(|err| panic!("failed creating {}: {err}", target_dir.display()));
        if !rel.is_empty() {
            println!("cargo:rerun-if-changed={}", target_dir.display());
        }
    }
}

/// Shared timestamp and output state used while queueing replacement HLSL builds.
struct VariantBuildCtx<'a> {
    output_root: &'a Path,
    header_mtime: Option<time::SystemTime>,
    expected_outputs: HashSet<PathBuf>,
    tasks: Vec<ShaderCompileTask>,
}

impl VariantBuildCtx<'_> {
    fn enqueue_hlsl_variants(
        &mut self,
        src_path: &Path,
        stem: &str,
        target_profile: &'static str,
        src_mtime: Option<time::SystemTime>,
    ) {
        let output_root = self.output_root;
        let header_mtime = self.header_mtime;
        let mut base_builds: Vec<(PathBuf, &'static str, bool, Option<&'static str>)> = vec![(
            output_root.to_path_buf(),
            "-O3",
            FP16_STEMS.contains(&stem),
            None,
        )];

        if stem == "7c649c422f6208e4.pixel" {
            base_builds.push((
                output_root.join("no-local-exposure"),
                "-O3",
                false,
                Some("PEGASUS_DISABLE_LOCAL_EXPOSURE=1"),
            ));
        }
        if FULL_RT_STEMS.contains(&stem) {
            base_builds.push((
                output_root.join("full-rt"),
                "-O3",
                FP16_STEMS.contains(&stem),
                Some("FULL_RT=1"),
            ));
        }
        if RT_COUNT_STEMS.contains(&stem) {
            base_builds.push((
                output_root.join("counts"),
                "-O3",
                false,
                Some("RT_COUNTS=1"),
            ));
        }
        if VAR_LDS_STEMS.contains(&stem) {
            base_builds.push((
                output_root.join("var-lds"),
                "-O3",
                true,
                Some("PEGASUS_VAR_LDS_91K=1"),
            ));
        }

        for (base_dir, opt_level, enable_16bit, feature_macro) in base_builds {
            let heap_targets: [(PathBuf, Option<&'static str>); 2] = [
                (base_dir.clone(), None),
                (base_dir.join(HEAP_2M_SUBDIR), Some(HEAP_2M_MACRO)),
            ];
            for (variant_dir, heap_macro) in heap_targets {
                let dst_path = variant_dir.join(format!("{stem}.dxil"));
                self.expected_outputs.insert(dst_path.clone());
                let up_to_date = file_mtime(&dst_path).is_some_and(|dst_ts| {
                    src_mtime.is_none_or(|src_ts| dst_ts >= src_ts)
                        && header_mtime.is_none_or(|hdr_ts| dst_ts >= hdr_ts)
                });
                if up_to_date {
                    continue;
                }
                let mut macros = Vec::with_capacity(2);
                if let Some(m) = feature_macro {
                    macros.push(m);
                }
                if let Some(m) = heap_macro {
                    macros.push(m);
                }
                self.tasks.push(ShaderCompileTask {
                    src_path: src_path.to_path_buf(),
                    dst_path,
                    target_profile,
                    opt_level,
                    enable_16bit,
                    macros,
                });
            }
        }
    }
}

fn prune_stale_outputs(output_root: &Path, expected_outputs: &HashSet<PathBuf>) {
    let legacy_dirs = ["nvidia-od/heap-2097152", "nvidia-od"];
    for rel in VARIANT_SUBDIRS.iter().chain(legacy_dirs.iter()) {
        let dir = if rel.is_empty() {
            output_root.to_path_buf()
        } else {
            output_root.join(rel)
        };
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in entries.flatten() {
            let path = ent.path();
            if !path.is_file() {
                continue;
            }
            if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("dxil" | "views" | "interface" | "part")
            ) && !expected_outputs.contains(&path)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
    for rel in legacy_dirs {
        let _ = fs::remove_dir(output_root.join(rel));
    }
}

fn build_shader_replacements() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders_root = workspace_root.join("shaders");
    let replace_src_dir = shaders_root.join("replace");
    let output_root = workspace_root.join("target").join("shader-replace");

    println!("cargo:rerun-if-changed={}", shaders_root.display());
    println!("cargo:rerun-if-changed={}", output_root.display());
    println!("cargo:rerun-if-env-changed=DXC");

    let Ok(dir_iter) = fs::read_dir(&replace_src_dir) else {
        return;
    };
    let mut source_files: Vec<PathBuf> = dir_iter.flatten().map(|ent| ent.path()).collect();
    source_files.sort();

    ensure_variant_dirs(&output_root);

    let mut failures: Vec<String> = Vec::new();
    let mut ctx = VariantBuildCtx {
        output_root: &output_root,
        header_mtime: scan_latest_header_mtime(&shaders_root),
        expected_outputs: HashSet::new(),
        tasks: Vec::new(),
    };

    for src_path in &source_files {
        let Some(stem) = src_path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(ext) = src_path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        if !matches!(ext, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(target_profile) = stage_profile_from_stem(stem) else {
            failures.push(format!(
                "{}: invalid shader replacement name; expected <16-hex>.<compute|pixel|vertex|mesh>.{ext}",
                src_path.display()
            ));
            continue;
        };
        let src_ts = file_mtime(src_path);
        if ext != "hlsl" {
            let sidecar_dst = output_root.join(format!("{stem}.{ext}"));
            ctx.expected_outputs.insert(sidecar_dst.clone());
            let stale = match (file_mtime(&sidecar_dst), src_ts) {
                (Some(dst_ts), Some(s_ts)) => dst_ts < s_ts,
                (None, _) => true,
                _ => false,
            };
            if stale && let Err(err) = fs::copy(src_path, &sidecar_dst) {
                failures.push(format!("copying sidecar {}: {err}", sidecar_dst.display()));
            }
            continue;
        }
        ctx.enqueue_hlsl_variants(src_path, stem, target_profile, src_ts);
    }

    prune_stale_outputs(&output_root, &ctx.expected_outputs);
    if !ctx.tasks.is_empty() {
        run_dxc_batch(&ctx.tasks, &mut failures);
    }

    if !failures.is_empty() {
        panic!("replacement shader build failed:\n{}", failures.join("\n"));
    }
}

fn run_dxc_batch(queue: &[ShaderCompileTask], failures: &mut Vec<String>) {
    let dxc_bin = locate_dxc_compiler();
    let cursor = AtomicUsize::new(0);
    let worker_errors: sync::Mutex<Vec<String>> = sync::Mutex::new(Vec::new());
    let worker_count = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .clamp(1, 16)
        .min(queue.len());

    std::thread::scope(|pool| {
        for _ in 0..worker_count {
            pool.spawn(|| {
                drain_compile_queue(&dxc_bin, queue, &cursor, &worker_errors);
            });
        }
    });
    failures.extend(
        worker_errors
            .into_inner()
            .unwrap_or_else(|p| p.into_inner()),
    );
}

fn drain_compile_queue(
    dxc_bin: &Path,
    queue: &[ShaderCompileTask],
    cursor: &AtomicUsize,
    errors: &sync::Mutex<Vec<String>>,
) {
    while let Some(task) = queue.get(cursor.fetch_add(1, Ordering::Relaxed)) {
        if let Err(msg) = task.execute(dxc_bin) {
            errors.lock().unwrap_or_else(|p| p.into_inner()).push(msg);
        }
    }
}

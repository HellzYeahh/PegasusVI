//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PEGASUS_ICON_PATH");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if msvc && windows {
        embed_resources(&out);
    }
    if msvc {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
    replacements();
}

fn resolve_icon_path() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let override_path = std::env::var_os("PEGASUS_ICON_PATH").filter(|v| !v.is_empty());
    let candidate = match override_path {
        Some(raw) => {
            let p = PathBuf::from(raw);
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
    let abs = std::path::absolute(&candidate).unwrap_or(candidate);
    abs.is_file().then_some(abs)
}

fn find_rc_tool() -> Option<PathBuf> {
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };
    let pf86 = std::env::var_os("ProgramFiles(x86)")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
    let kits_bin = pf86.join(r"Windows Kits\10\bin");
    let preferred = kits_bin.join("10.0.26100.0").join(arch).join("rc.exe");
    if preferred.is_file() {
        return Some(preferred);
    }
    if let Ok(entries) = std::fs::read_dir(&kits_bin) {
        let mut versions: Vec<(Vec<u32>, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .filter_map(|e| {
                let name = e.file_name();
                let parts: Vec<u32> = name
                    .to_str()?
                    .split('.')
                    .map(|p| p.parse::<u32>().ok())
                    .collect::<Option<Vec<_>>>()?;
                let exe = e.path().join(arch).join("rc.exe");
                exe.is_file().then_some((parts, exe))
            })
            .collect();
        versions.sort_by(|a, b| b.0.cmp(&a.0));
        if let Some((_, exe)) = versions.into_iter().next() {
            return Some(exe);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let exe = dir.join("llvm-rc.exe");
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    let llvm_default = PathBuf::from(r"C:\Program Files\LLVM\bin\llvm-rc.exe");
    llvm_default.is_file().then_some(llvm_default)
}

fn format_rc(icon: Option<&Path>) -> String {
    let mut rc = String::new();
    if let Some(ico) = icon {
        let escaped = ico.to_string_lossy().replace('\\', "/").replace('"', "\"\"");
        rc.push_str(&format!("1 ICON \"{escaped}\"\n\n"));
    }
    rc.push_str(
        r#"1 VERSIONINFO
FILEVERSION 2,0,2,0
PRODUCTVERSION 2,0,2,0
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
            VALUE "FileDescription", "PegasusVI v2.0.2"
            VALUE "FileVersion", "2.0.2.0"
            VALUE "InternalName", "PegasusVI"
            VALUE "OriginalFilename", "pegasus.exe"
            VALUE "ProductName", "PegasusVI"
            VALUE "ProductVersion", "2.0.2.0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
    );
    rc
}

fn embed_resources(out: &Path) {
    let icon = resolve_icon_path();
    if let Some(ico) = &icon {
        println!("cargo:rerun-if-changed={}", ico.display());
    }
    let Some(rc_tool) = find_rc_tool() else {
        println!(
            "cargo:warning=rc.exe / llvm-rc.exe not found; skipping PegasusVI icon and VERSIONINFO"
        );
        return;
    };
    let rc_path = out.join("pegasus.rc");
    let res_path = out.join("pegasus.res");
    let rc_text = format_rc(icon.as_deref());
    let rc_changed = std::fs::read_to_string(&rc_path).ok().as_deref() != Some(rc_text.as_str());
    if rc_changed {
        std::fs::write(&rc_path, rc_text).expect("write pegasus.rc");
    }
    if rc_changed || !res_path.is_file() {
        let out_status = Command::new(&rc_tool)
            .arg("/nologo")
            .arg("/fo")
            .arg(&res_path)
            .arg(&rc_path)
            .output()
            .expect("invoke resource compiler");
        if !out_status.status.success() {
            let stdout = String::from_utf8_lossy(&out_status.stdout);
            let stderr = String::from_utf8_lossy(&out_status.stderr);
            panic!(
                "{} failed ({}):\n{}\n{}",
                rc_tool.display(),
                out_status.status,
                stdout,
                stderr
            );
        }
    }
    println!("cargo:rustc-link-arg-bins={}", res_path.display());
}

/// The replacements with a second build for Full RT (`FULL_RT` defined): the two programs
/// that sort the sun's ray-traced shadow tiles into the lists of its trace rates
/// (`shaders/replace/rt_tile_classes.hlsli`).
const FULL_RT: [&str; 2] = ["67353810417f6c19.compute", "4e9b58cc637d9272.compute"];

/// The replacements with a second build that counts lanes at its position reads (`RT_COUNTS`
/// defined, into `counts/`): the six builds of the reflections' and the probes' V-buffer
/// trace. The counters are a buffer in system memory the CPU maps, where every atomic
/// crosses the bus, so the plain build has none: a run asks for the counting build
/// (`PEGASUS_RT_COUNTS=1`, `pegasus_gpu::shader_replace`) to read them in its report.
const RT_COUNTS: [&str; 6] = [
    "08e50a381bf0a55d.compute",
    "0fa0a1fcb90a8d21.compute",
    "381ef16494cc782d.compute",
    "41d9434155880e8a.compute",
    "6d7fe7745ab9c6d8.compute",
    "8e5d070d8d4793ea.compute",
];

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// The AMD/uncapped descriptor heap build (`2,097,152` views = `1 << 21`).
const HEAP_2M_DIR: &str = "heap-2097152";
const HEAP_2M_DEFINE: &str = "PEGASUS_VIEW_HEAP_SIZE=2097152u";

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    opt_flag: &str,
    defines: &[&str],
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt_flag, "-Qstrip_reflect"])
        .args(defines.iter().flat_map(|&d| ["-D", d]))
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

struct CompileJob {
    from: PathBuf,
    to: PathBuf,
    profile: &'static str,
    opt_flag: &'static str,
    defines: Vec<&'static str>,
}

fn replacements() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    for sub in [
        "",
        HEAP_2M_DIR,
        "nvidia-od",
        "nvidia-od/heap-2097152",
        "full-rt",
        "full-rt/heap-2097152",
        "counts",
        "counts/heap-2097152",
    ] {
        let dir = if sub.is_empty() { out.clone() } else { out.join(sub) };
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        if !sub.is_empty() {
            println!("cargo:rerun-if-changed={}", dir.display());
        }
    }
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<CompileJob> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let needs_nvidia_od = name == "191ecaed66eea3b1.compute";
        // The files with a build for Full RT (`pegasus_gpu::fullrt`): compiled a second time
        // with `FULL_RT` defined, into `full-rt/`, which the layer reads only for them.
        let has_full_rt = FULL_RT.contains(&name);
        // The files with a counting build: compiled a second time with `RT_COUNTS` defined,
        // into `counts/`, which the layer reads only for a run that asks for the counters.
        let has_counts = RT_COUNTS.contains(&name);
        let base_variants: Vec<(PathBuf, &'static str, Option<&'static str>)> = [(out.clone(), "-O3", None)]
            .into_iter()
            .chain(needs_nvidia_od.then(|| (out.join("nvidia-od"), "-Od", None)))
            .chain(has_full_rt.then(|| (out.join("full-rt"), "-O3", Some("FULL_RT=1"))))
            .chain(has_counts.then(|| (out.join("counts"), "-O3", Some("RT_COUNTS=1"))))
            .collect();
        for (dir, opt_flag, extra_define) in base_variants {
            let heap_variants: [(PathBuf, Option<&'static str>); 2] = [
                (dir.clone(), None),
                (dir.join(HEAP_2M_DIR), Some(HEAP_2M_DEFINE)),
            ];
            for (variant_dir, heap_define) in heap_variants {
                let to = variant_dir.join(format!("{name}.dxil"));
                if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                    continue;
                }
                let mut defines = Vec::with_capacity(2);
                if let Some(d) = extra_define {
                    defines.push(d);
                }
                if let Some(d) = heap_define {
                    defines.push(d);
                }
                jobs.push(CompileJob {
                    from: path.clone(),
                    to,
                    profile,
                    opt_flag,
                    defines,
                });
            }
        }
    }
    if !jobs.is_empty() {
        let compiler = dxc();
        let next = AtomicUsize::new(0);
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(jobs.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let compiler = &compiler;
                let jobs = &jobs;
                let next = &next;
                let errors = &errors;
                scope.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else { break };
                        if let Err(e) =
                            compile(compiler, &job.from, &job.to, job.profile, job.opt_flag, &job.defines)
                        {
                            errors.lock().unwrap_or_else(|e| e.into_inner()).push(e);
                        }
                    }
                });
            }
        });
        failed.extend(errors.into_inner().unwrap_or_else(|e| e.into_inner()));
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}

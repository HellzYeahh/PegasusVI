//! Build script for `pegasus-gpu`.
//!
//! On a Windows target it builds the vendored D3D12 Memory Allocator and the small C shim over it
//! that `src/texheap.rs` calls. Every target also gets the checkout's short git hash in
//! `PEGASUS_GIT_SHA` (or `dev` when git cannot tell).

/// Folder with the allocator sources and the shim, relative to this crate.
const ALLOCATOR_DIR: &str = "d3d12ma";
/// The C++ files that go into the static library.
const ALLOCATOR_SOURCES: [&str; 2] = ["d3d12ma/D3D12MemAlloc.cpp", "d3d12ma/shim.cpp"];
/// The static library's name; `texheap.rs` links to the functions in it.
const ALLOCATOR_LIB: &str = "pegasus_d3d12ma";

/// Static library holding the MSVC SEH PSO-creation isolation trampoline (`seh/pso_seh.c`).
const SEH_DIR: &str = "seh";
const SEH_SOURCE: &str = "seh/pso_seh.c";
const SEH_LIB: &str = "pegasus_pso_seh";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={ALLOCATOR_DIR}");
    println!("cargo:rerun-if-changed={SEH_DIR}");
    println!("cargo:rerun-if-env-changed=DXC");
    emit_git_sha();
    // D3D12 exists only on Windows, so other targets build without the allocator.
    let target_has_d3d12 = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    if target_has_d3d12 {
        build_allocator();
        build_pso_seh();
        compile_solarius_shaders();
        compile_detile_shaders();
    }
}

fn parse_sdk_version(name: &str) -> Option<(u32, u32, u32, u32)> {
    let mut parts = name.split('.');
    let a = parts.next()?.parse().ok()?;
    let b = parts.next()?.parse().ok()?;
    let c = parts.next()?.parse().ok()?;
    let d = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((a, b, c, d))
}

/// Locates `dxc.exe` with strict sibling `dxil.dll` preference.
///
/// On Windows hosts where a newer SDK (e.g. `10.0.26100.0`) omits `dxil.dll`,
/// loading a mismatched validator DLL from `PATH` fails with runtime-info skew.
fn find_dxc() -> std::path::PathBuf {
    if let Some(raw) = std::env::var_os("DXC")
        && !raw.is_empty()
    {
        return std::path::PathBuf::from(raw);
    }

    let kits_bin = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(kits_bin) {
        let mut with_dxil: Vec<((u32, u32, u32, u32), std::path::PathBuf)> = Vec::new();
        let mut dxc_only: Vec<((u32, u32, u32, u32), std::path::PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(ver) = name.to_str().and_then(parse_sdk_version) else {
                continue;
            };
            let x64 = entry.path().join("x64");
            let dxc = x64.join("dxc.exe");
            if !dxc.is_file() {
                continue;
            }
            if x64.join("dxil.dll").is_file() {
                with_dxil.push((ver, dxc));
            } else {
                dxc_only.push((ver, dxc));
            }
        }
        with_dxil.sort_by_key(|(ver, _)| *ver);
        if let Some((_, best)) = with_dxil.pop() {
            return best;
        }
        dxc_only.sort_by_key(|(ver, _)| *ver);
        if let Some((_, best)) = dxc_only.pop() {
            return best;
        }
    }

    std::path::PathBuf::from("dxc")
}

fn file_mtime(path: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn compile_solarius_shaders() {
    let manifest_dir = std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo provides CARGO_MANIFEST_DIR"),
    );
    let repo_root = manifest_dir.join("..").join("..");
    let solarius_dir = repo_root.join("shaders").join("solarius");
    let replace_dir = repo_root.join("shaders").join("replace");
    let layout_header = replace_dir.join("view_heap_layout.hlsli");
    let out_dir =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo provides OUT_DIR"))
            .join("solarius");

    println!("cargo:rerun-if-changed={}", solarius_dir.display());
    println!("cargo:rerun-if-changed={}", layout_header.display());

    std::fs::create_dir_all(&out_dir)
        .unwrap_or_else(|e| panic!("failed to create {}: {e}", out_dir.display()));

    let mut newest_dep = file_mtime(&manifest_dir.join("build.rs"));
    if let Some(t) = file_mtime(&layout_header) {
        newest_dep = Some(newest_dep.map_or(t, |cur| cur.max(t)));
    }

    let mut sources: Vec<std::path::PathBuf> = Vec::new();
    let entries = std::fs::read_dir(&solarius_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", solarius_dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        match path.extension().and_then(|e| e.to_str()) {
            Some("hlsl") => sources.push(path),
            Some("hlsli") => {
                if let Some(t) = file_mtime(&path) {
                    newest_dep = Some(newest_dep.map_or(t, |cur| cur.max(t)));
                }
            }
            _ => {}
        }
    }
    sources.sort();
    assert!(
        !sources.is_empty(),
        "no shaders found in {}",
        solarius_dir.display()
    );

    let dxc = find_dxc();
    if dxc.is_file()
        && let Some(t) = file_mtime(&dxc)
    {
        newest_dep = Some(newest_dep.map_or(t, |cur| cur.max(t)));
    }

    let variants: [(&str, Option<&str>); 2] = [
        ("1m", None),
        ("2m", Some("PEGASUS_VIEW_HEAP_SIZE=2097152u")),
    ];

    for src in &sources {
        let stem = src
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_else(|| panic!("invalid shader file name: {}", src.display()));
        let src_mtime = file_mtime(src);
        let newest_input = match (src_mtime, newest_dep) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };

        for (suffix, define) in variants {
            let out_path = out_dir.join(format!("{stem}_{suffix}.dxil"));
            if let (Some(in_t), Some(out_t)) = (newest_input, file_mtime(&out_path))
                && out_t >= in_t
                && std::fs::metadata(&out_path).is_ok_and(|m| m.len() >= 20)
            {
                continue;
            }

            let mut cmd = std::process::Command::new(&dxc);
            cmd.args([
                "-nologo",
                "-T",
                "cs_6_6",
                "-E",
                "main",
                "-HV",
                "2021",
                "-O3",
                "-Qstrip_reflect",
            ]);
            cmd.arg("-I").arg(&solarius_dir);
            cmd.arg("-I").arg(&replace_dir);
            if let Some(def) = define {
                cmd.arg("-D").arg(def);
            }
            cmd.arg("-Fo").arg(&out_path).arg(src);

            let output = cmd.output().unwrap_or_else(|e| {
                panic!(
                    "failed to invoke DXC ({}) for {}: {e}",
                    dxc.display(),
                    src.display()
                )
            });
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !output.status.success() || !stderr.trim().is_empty() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                panic!(
                    "DXC ({}) failed for {} ({suffix}): status={}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                    dxc.display(),
                    src.display(),
                    output.status
                );
            }

            let bytes = std::fs::read(&out_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", out_path.display()));
            assert!(
                bytes.len() >= 20 && &bytes[0..4] == b"DXBC",
                "DXC output {} is not a valid DXBC container (len={})",
                out_path.display(),
                bytes.len()
            );
            assert!(
                bytes[4..20].iter().any(|&b| b != 0),
                "DXC output {} has an all-zero DXIL validator hash (dxc={})",
                out_path.display(),
                dxc.display()
            );
        }
    }
}

fn compile_detile_shaders() {
    let manifest_dir = std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo provides CARGO_MANIFEST_DIR"),
    );
    let repo_root = manifest_dir.join("..").join("..");
    let detile_dir = repo_root.join("shaders").join("detile");
    let src = detile_dir.join("gpu_detile.hlsl");
    let out_dir =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo provides OUT_DIR"))
            .join("detile");
    let out_path = out_dir.join("gpu_detile.dxil");

    println!("cargo:rerun-if-changed={}", detile_dir.display());
    println!("cargo:rerun-if-changed={}", src.display());

    std::fs::create_dir_all(&out_dir)
        .unwrap_or_else(|e| panic!("failed to create {}: {e}", out_dir.display()));

    let dxc = find_dxc();
    let mut newest_input = file_mtime(&manifest_dir.join("build.rs"));
    for dep in [src.as_path(), dxc.as_path()] {
        if let Some(t) = file_mtime(dep) {
            newest_input = Some(newest_input.map_or(t, |cur| cur.max(t)));
        }
    }

    if let (Some(in_t), Some(out_t)) = (newest_input, file_mtime(&out_path))
        && out_t >= in_t
        && std::fs::metadata(&out_path).is_ok_and(|m| m.len() >= 20)
    {
        return;
    }

    let mut cmd = std::process::Command::new(&dxc);
    cmd.args([
        "-nologo",
        "-T",
        "cs_6_6",
        "-E",
        "main",
        "-HV",
        "2021",
        "-O3",
        "-Qstrip_reflect",
    ]);
    cmd.arg("-I").arg(&detile_dir);
    cmd.arg("-Fo").arg(&out_path).arg(&src);

    let output = cmd.output().unwrap_or_else(|e| {
        panic!(
            "failed to invoke DXC ({}) for {}: {e}",
            dxc.display(),
            src.display()
        )
    });
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() || !stderr.trim().is_empty() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "DXC ({}) failed for {}: status={}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            dxc.display(),
            src.display(),
            output.status
        );
    }

    let bytes = std::fs::read(&out_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", out_path.display()));
    assert!(
        bytes.len() >= 20 && &bytes[0..4] == b"DXBC",
        "DXC output {} is not a valid DXBC container (len={})",
        out_path.display(),
        bytes.len()
    );
    assert!(
        bytes[4..20].iter().any(|&b| b != 0),
        "DXC output {} has an all-zero DXIL validator hash (dxc={})",
        out_path.display(),
        dxc.display()
    );
}

fn build_pso_seh() {
    let mut seh = cc::Build::new();
    seh.file(SEH_SOURCE);
    seh.warnings(true);
    seh.compile(SEH_LIB);
}

fn build_allocator() {
    let mut allocator = cc::Build::new();
    allocator.cpp(true);
    allocator.std("c++17");
    allocator.include(ALLOCATOR_DIR);
    allocator.files(ALLOCATOR_SOURCES);
    // The vendored allocator's own warnings are not ours to fix; keep them out of the build log.
    allocator.warnings(false);
    allocator.compile(ALLOCATOR_LIB);
}

fn resolve_git_dir(repo: &std::path::Path) -> Option<std::path::PathBuf> {
    let dot_git = repo.join(".git");
    if dot_git.is_dir() {
        return Some(std::path::absolute(&dot_git).unwrap_or(dot_git));
    }
    if dot_git.is_file() {
        let text = std::fs::read_to_string(&dot_git).ok()?;
        let rel = text.trim().strip_prefix("gitdir:")?.trim();
        let target = std::path::Path::new(rel);
        let resolved = if target.is_absolute() {
            target.to_path_buf()
        } else {
            repo.join(target)
        };
        return Some(std::path::absolute(&resolved).unwrap_or(resolved));
    }
    None
}

fn emit_git_sha() {
    let manifest_dir = std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo provides CARGO_MANIFEST_DIR"),
    );
    let manifest_repo = manifest_dir.join("..").join("..");
    let repo = std::path::absolute(&manifest_repo).unwrap_or(manifest_repo);
    if let Some(git_dir) = resolve_git_dir(&repo) {
        let head = git_dir.join("HEAD");
        if head.is_file() {
            println!("cargo:rerun-if-changed={}", head.display());
            if let Ok(head_text) = std::fs::read_to_string(&head)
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
    let sha = std::process::Command::new("git")
        .args([
            "-C",
            &repo.to_string_lossy(),
            "rev-parse",
            "--short",
            "HEAD",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "dev".to_owned());
    println!("cargo:rustc-env=PEGASUS_GIT_SHA={sha}");
}

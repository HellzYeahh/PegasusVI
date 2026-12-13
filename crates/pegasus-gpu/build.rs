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
    println!("cargo:rerun-if-changed={ALLOCATOR_DIR}");
    println!("cargo:rerun-if-changed={SEH_DIR}");
    emit_git_sha();
    // D3D12 exists only on Windows, so other targets build without the allocator.
    let target_has_d3d12 = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    if target_has_d3d12 {
        build_allocator();
        build_pso_seh();
    }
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

fn emit_git_sha() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let head = repo.join(".git").join("HEAD");
    if head.exists() {
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(head_text) = std::fs::read_to_string(&head)
            && let Some(rel) = head_text.trim().strip_prefix("ref: ")
        {
            let ref_path = repo.join(".git").join(rel.trim());
            if ref_path.exists() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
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

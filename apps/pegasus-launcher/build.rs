//! Build script for `pegasus-launcher`:
//! Embeds `assets/pegasus.ico` (when present), Windows `VERSIONINFO` (`2.5.0.0`),
//! and a PerMonitorV2 DPI + Windows 10/11 compatibility manifest on MSVC targets.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PEGASUS_ICON_PATH");
    emit_git_sha();

    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if !(is_msvc && is_windows) {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo provides OUT_DIR"));
    compile_windows_resources(&out_dir);
}

fn emit_git_sha() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let head = repo.join(".git").join("HEAD");
    if head.exists() {
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(head_text) = fs::read_to_string(&head)
            && let Some(rel) = head_text.trim().strip_prefix("ref: ")
        {
            let ref_path = repo.join(".git").join(rel.trim());
            if ref_path.exists() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
        }
    }
    let sha = Command::new("git")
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
                let nums: Vec<u32> = ent
                    .file_name()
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

fn manifest_xml() -> &'static str {
    r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="2.5.0.0" processorArchitecture="*" name="PegasusVI.Launcher" type="win32"/>
  <description>PegasusVI Native Launcher</description>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
    </windowsSettings>
  </application>
</assembly>
"#
}

fn render_rc_script(icon_path: Option<&Path>, manifest_path: &Path) -> String {
    let mut script = String::new();
    if let Some(ico) = icon_path {
        let escaped = ico
            .to_string_lossy()
            .replace('\\', "/")
            .replace('"', "\"\"");
        script.push_str(&format!("1 ICON \"{escaped}\"\n"));
    }
    let manifest_escaped = manifest_path
        .to_string_lossy()
        .replace('\\', "/")
        .replace('"', "\"\"");
    script.push_str(&format!("1 24 \"{manifest_escaped}\"\n\n"));
    script.push_str(
        r#"1 VERSIONINFO
FILEVERSION 2,5,0,0
PRODUCTVERSION 2,5,0,0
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
            VALUE "FileDescription", "PegasusVI Launcher v2.5.0"
            VALUE "FileVersion", "2.5.0.0"
            VALUE "InternalName", "PegasusVI Launcher"
            VALUE "OriginalFilename", "pegasus-launcher.exe"
            VALUE "ProductName", "PegasusVI"
            VALUE "ProductVersion", "2.5.0.0"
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
        return;
    };

    let manifest_file = out_dir.join("pegasus-launcher.manifest");
    if fs::read_to_string(&manifest_file).ok().as_deref() != Some(manifest_xml()) {
        fs::write(&manifest_file, manifest_xml()).expect("write launcher manifest");
    }

    let rc_file = out_dir.join("pegasus-launcher.rc");
    let res_file = out_dir.join("pegasus-launcher.res");
    let rc_content = render_rc_script(icon.as_deref(), &manifest_file);
    let needs_write = fs::read_to_string(&rc_file).ok().as_deref() != Some(rc_content.as_str());
    if needs_write {
        fs::write(&rc_file, rc_content).expect("write launcher rc");
    }
    if needs_write || !res_file.is_file() {
        let output = Command::new(&rc_bin)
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

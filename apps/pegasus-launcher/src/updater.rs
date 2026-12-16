//! Tab 6: Strictly On-Demand GTAHub Forgejo API Auto-Updater, DLSS Pack Downloader,
//! SHA-256 Verifier, and Atomic Snapshot + 1-Click Rollback.
//!
//! Zero silent background network calls: WinHTTP is ONLY invoked when the user explicitly
//! clicks "Check for Updates", "Install Update", or "Install DLSS".

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use walkdir::WalkDir;
use windows::Win32::Networking::WinHttp::{
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_QUERY_CONTENT_LENGTH,
    WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect,
    WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
    WinHttpSendRequest,
};
use windows_core::{PCWSTR, w};

use crate::crypto::sha256_file;
use crate::json::{self, JsonValue};
use crate::runtime::{format_timestamp_compact, format_timestamp_display, str_to_wide_null};
use crate::zip_extract;

pub const GTAHUB_API_RELEASES_URL: &str =
    "https://git.gtahub.st/api/v1/repos/HellzYeahh/PegasusVI/releases";
fn user_agent() -> String {
    format!(
        "PegasusVI-Launcher/{} (Windows; Native WinHTTP)",
        pegasus_core::VERSION
    )
}

#[derive(Debug, Clone)]
pub struct ReleaseAsset {
    pub name: String,
    pub size: u64,
    pub download_url: String,
    pub expected_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub title: String,
    pub published_at: String,
    pub prerelease: bool,
    pub body: String,
    pub assets: Vec<ReleaseAsset>,
}

impl ReleaseInfo {
    pub fn core_zip_asset(&self) -> Option<&ReleaseAsset> {
        self.assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            n.ends_with(".zip")
                && !n.contains("dlss")
                && !n.contains("fsr")
                && !n.contains("source")
        })
    }

    pub fn dlss_srfg_asset(&self) -> Option<&ReleaseAsset> {
        self.assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            n.ends_with(".zip")
                && n.contains("dlss")
                && !n.contains("rr")
                && !n.contains("ray")
                && !n.contains("dlssd")
        })
    }

    pub fn dlss_rr_asset(&self) -> Option<&ReleaseAsset> {
        self.assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            n.ends_with(".zip")
                && (n.contains("dlss-rr")
                    || n.contains("dlss_rr")
                    || n.contains("ray-reconstruction")
                    || n.contains("ray_reconstruction")
                    || n.contains("dlssd"))
        })
    }
}

#[derive(Debug, Clone)]
pub struct RollbackSnapshot {
    pub id: String,
    pub created_display: String,
    pub file_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

pub fn parse_semver(tag: &str) -> Option<SemVer> {
    let stripped = tag.trim().trim_start_matches(['v', 'V']);
    let core = stripped.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some(SemVer {
        major,
        minor,
        patch,
    })
}

pub fn is_newer_version(remote_tag: &str, local_ver: &str) -> bool {
    match (parse_semver(remote_tag), parse_semver(local_ver)) {
        (Some(r), Some(l)) => r > l,
        _ => false,
    }
}

/// Parses embedded SHA-256 checksums from a Forgejo/GitHub release markdown body
/// (e.g. under `## Checksums (SHA-256)` — supports `hash  filename`, `` `hash` filename ``,
/// and markdown tables `| filename | hash |`).
pub fn parse_checksums_from_body(body: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in body.lines() {
        let cleaned = line.replace(['`', '*', '|'], " ");
        let tokens: Vec<&str> = cleaned.split_whitespace().collect();
        let mut found_hash: Option<String> = None;
        let mut found_file: Option<String> = None;

        for tok in tokens {
            let trimmed = tok.trim_matches(['(', ')', '[', ']', ',', ';', ':']);
            if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                found_hash = Some(trimmed.to_ascii_lowercase());
            } else if trimmed.to_ascii_lowercase().ends_with(".zip")
                || trimmed.to_ascii_lowercase().ends_with(".dll")
                || trimmed.to_ascii_lowercase().ends_with(".exe")
            {
                let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
                found_file = Some(base.to_ascii_lowercase());
            }
        }
        if let (Some(fname), Some(hash)) = (found_file, found_hash) {
            map.insert(fname, hash);
        }
    }
    map
}

/// Parses a Forgejo `/api/v1/repos/.../releases` JSON payload into structured `ReleaseInfo` items.
pub fn parse_forgejo_releases(json_text: &str) -> Result<Vec<ReleaseInfo>> {
    let root = json::parse(json_text).context("parsing GTAHub releases JSON")?;
    let arr = root
        .as_array()
        .context("expected JSON array from Forgejo releases API")?;

    let mut releases = Vec::with_capacity(arr.len());
    for item in arr {
        let tag_name = item
            .get("tag_name")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        if tag_name.is_empty() {
            continue;
        }
        let title = item
            .get("name")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&tag_name)
            .to_owned();
        let published_at = item
            .get("published_at")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        let prerelease = item
            .get("prerelease")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let body = item
            .get("body")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        let checksums = parse_checksums_from_body(&body);

        let mut assets = Vec::new();
        if let Some(raw_assets) = item.get("assets").and_then(JsonValue::as_array) {
            for a in raw_assets {
                let name = a
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let download_url = a
                    .get("browser_download_url")
                    .and_then(JsonValue::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let size = a.get("size").and_then(JsonValue::as_u64).unwrap_or(0);
                if !name.is_empty() && !download_url.is_empty() {
                    let expected_sha256 = checksums.get(&name.to_ascii_lowercase()).cloned();
                    assets.push(ReleaseAsset {
                        name,
                        size,
                        download_url,
                        expected_sha256,
                    });
                }
            }
        }

        releases.push(ReleaseInfo {
            tag_name,
            title,
            published_at,
            prerelease,
            body,
            assets,
        });
    }

    Ok(releases)
}

struct ParsedHttpsUrl {
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_https_url(url: &str) -> Result<ParsedHttpsUrl> {
    let rest = url
        .strip_prefix("https://")
        .context("only HTTPS URLs are permitted by PegasusVI updater")?;
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().context("invalid URL port")?),
        None => (authority, 443),
    };
    if host.is_empty() {
        bail!("empty host in URL: {url}");
    }
    Ok(ParsedHttpsUrl {
        host: host.to_owned(),
        port,
        path_and_query: path_and_query.to_owned(),
    })
}

struct WinHttpHandle(*mut core::ffi::c_void);
impl Drop for WinHttpHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Valid WinHTTP handle opened earlier.
            let _ = unsafe { WinHttpCloseHandle(self.0) };
        }
    }
}

/// Streams an HTTPS GET response via native Windows WinHTTP into `sink`, reporting live bytes.
fn winhttp_get_stream<W, F>(
    url: &str,
    sink: &mut W,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<u64>
where
    W: Write,
    F: FnMut(u64, u64),
{
    let parsed = parse_https_url(url)?;
    let ua = user_agent();
    let ua_w = str_to_wide_null(&ua);
    let host_w = str_to_wide_null(&parsed.host);
    let path_w = str_to_wide_null(&parsed.path_and_query);

    // SAFETY: Standard WinHTTP session -> connect -> request -> read lifecycle with RAII cleanup.
    unsafe {
        let h_session = WinHttpOpen(
            PCWSTR(ua_w.as_ptr()),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if h_session.is_null() {
            bail!("WinHttpOpen failed");
        }
        let session = WinHttpHandle(h_session);

        let h_connect = WinHttpConnect(session.0, PCWSTR(host_w.as_ptr()), parsed.port, 0);
        if h_connect.is_null() {
            bail!("WinHttpConnect failed for {}", parsed.host);
        }
        let connect = WinHttpHandle(h_connect);

        let h_request = WinHttpOpenRequest(
            connect.0,
            w!("GET"),
            PCWSTR(path_w.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            std::ptr::null(),
            WINHTTP_FLAG_SECURE,
        );
        if h_request.is_null() {
            bail!("WinHttpOpenRequest failed for {}", parsed.path_and_query);
        }
        let request = WinHttpHandle(h_request);

        WinHttpSendRequest(request.0, None, None, 0, 0, 0)
            .context("WinHttpSendRequest failed (check internet connectivity)")?;
        WinHttpReceiveResponse(request.0, std::ptr::null_mut())
            .context("WinHttpReceiveResponse failed")?;

        let mut status_code: u32 = 0;
        let mut status_len: u32 = size_of::<u32>() as u32;
        WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&raw mut status_code).cast()),
            &mut status_len,
            std::ptr::null_mut(),
        )
        .context("reading HTTP status code")?;
        if status_code < 200 || status_code >= 300 {
            bail!("GTAHub returned HTTP {status_code} for {url}");
        }

        let mut content_len: u32 = 0;
        let mut cl_len: u32 = size_of::<u32>() as u32;
        let total_bytes = if WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&raw mut content_len).cast()),
            &mut cl_len,
            std::ptr::null_mut(),
        )
        .is_ok()
        {
            u64::from(content_len)
        } else {
            0
        };

        let mut buf = [0u8; 64 * 1024];
        let mut downloaded = 0u64;
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("Download cancelled by user");
            }
            let mut bytes_read: u32 = 0;
            WinHttpReadData(
                request.0,
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut bytes_read,
            )
            .context("WinHttpReadData failed")?;
            if bytes_read == 0 {
                break;
            }
            sink.write_all(&buf[..bytes_read as usize])?;
            downloaded += u64::from(bytes_read);
            on_progress(downloaded, total_bytes);
        }
        Ok(downloaded)
    }
}

/// Explicitly queries the GTAHub Forgejo Releases API on demand.
pub fn fetch_gtahub_releases(cancel: &AtomicBool) -> Result<Vec<ReleaseInfo>> {
    let mut body = Vec::new();
    winhttp_get_stream(GTAHUB_API_RELEASES_URL, &mut body, cancel, |_, _| {})?;
    let text = String::from_utf8(body).context("GTAHub API response is not valid UTF-8")?;
    parse_forgejo_releases(&text)
}

pub fn rollback_root(runtime_root: &Path) -> PathBuf {
    runtime_root.join("rollback")
}

/// Lists existing local rollback snapshots sorted newest-first.
pub fn list_rollback_snapshots(runtime_root: &Path) -> Vec<RollbackSnapshot> {
    let root = rollback_root(runtime_root);
    let Ok(rd) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut snaps = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let id = ent.file_name().to_string_lossy().into_owned();
        if id.starts_with('_') {
            continue;
        }
        let created = ent
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let mut file_count = 0usize;
        let mut total_bytes = 0u64;
        for w in WalkDir::new(&p).into_iter().flatten() {
            if w.file_type().is_file() {
                file_count += 1;
                total_bytes += w.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
        snaps.push((
            created,
            RollbackSnapshot {
                id,
                created_display: format_timestamp_display(created),
                file_count,
                total_bytes,
            },
        ));
    }
    snaps.sort_by(|a, b| b.0.cmp(&a.0));
    snaps.into_iter().map(|(_, s)| s).collect()
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize> {
    if !src.is_dir() {
        return Ok(0);
    }
    let mut copied = 0usize;
    for ent in WalkDir::new(src).into_iter().flatten() {
        let p = ent.path();
        let rel = p.strip_prefix(src)?;
        let target = dst.join(rel);
        if ent.file_type().is_dir() {
            fs::create_dir_all(&target)?;
        } else if ent.file_type().is_file() {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(p, &target)?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Snapshots current `bin\`, `shaders\`, `locales\`, and `pegasus-launcher.exe` into
/// `rollback\v<version>_<YYYYMMDD_HHMMSS>\` before an update is applied.
pub fn create_rollback_snapshot(runtime_root: &Path, label_ver: &str) -> Result<RollbackSnapshot> {
    let stamp = format_timestamp_compact(SystemTime::now());
    let clean_ver = label_ver.trim().trim_start_matches(['v', 'V']);
    let id = format!("v{clean_ver}_{stamp}");
    let dst = rollback_root(runtime_root).join(&id);
    fs::create_dir_all(&dst)?;

    let mut file_count = 0usize;
    for sub in ["bin", "shaders", "locales"] {
        let src = runtime_root.join(sub);
        if src.is_dir() {
            file_count += copy_dir_recursive(&src, &dst.join(sub))?;
        }
    }
    let launcher_exe = runtime_root.join("pegasus-launcher.exe");
    if launcher_exe.is_file() {
        fs::copy(&launcher_exe, dst.join("pegasus-launcher.exe"))?;
        file_count += 1;
    }

    let mut total_bytes = 0u64;
    for w in WalkDir::new(&dst).into_iter().flatten() {
        if w.file_type().is_file() {
            total_bytes += w.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }

    Ok(RollbackSnapshot {
        id,
        created_display: format_timestamp_display(SystemTime::now()),
        file_count,
        total_bytes,
    })
}

/// Restores a local rollback snapshot back into `runtime_root` (safe self-update aware).
pub fn restore_rollback_snapshot(runtime_root: &Path, snapshot_id: &str) -> Result<usize> {
    if snapshot_id.is_empty()
        || snapshot_id.contains(['/', '\\', ':', '\0'])
        || snapshot_id.contains("..")
    {
        bail!("invalid rollback snapshot ID: {snapshot_id}");
    }
    let snap_dir = rollback_root(runtime_root).join(snapshot_id);
    if !snap_dir.is_dir() {
        bail!("rollback snapshot not found: {}", snap_dir.display());
    }

    let mut restored = 0usize;
    for ent in WalkDir::new(&snap_dir).into_iter().flatten() {
        if !ent.file_type().is_file() {
            continue;
        }
        let rel = ent.path().strip_prefix(&snap_dir)?;
        let dst = runtime_root.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::copy(ent.path(), &dst).is_err() && dst.is_file() {
            // Handle locked running `pegasus-launcher.exe`.
            let old = dst.with_file_name(format!(
                "{}.old",
                dst.file_name().and_then(|n| n.to_str()).unwrap_or("bin")
            ));
            let _ = fs::remove_file(&old);
            fs::rename(&dst, &old)?;
            fs::copy(ent.path(), &dst)?;
        }
        restored += 1;
    }
    Ok(restored)
}

#[derive(Debug, Clone)]
pub struct DownloadApplyResult {
    pub asset_name: String,
    pub sha256: String,
    pub files_extracted: usize,
    pub snapshot_id: Option<String>,
    pub self_updated: bool,
}

/// Downloads a GTAHub release ZIP asset, verifies SHA-256 (refusing on mismatch!), optionally
/// snapshots current binaries for atomic rollback, and extracts safely via `zip_extract`.
pub fn download_and_apply_asset<F>(
    runtime_root: &Path,
    asset: &ReleaseAsset,
    dest_root: &Path,
    create_snapshot: bool,
    strip_common_root: bool,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadApplyResult>
where
    F: FnMut(&str, f32),
{
    let staging_dir = rollback_root(runtime_root).join("_staging");
    fs::create_dir_all(&staging_dir)?;
    let part_path = staging_dir.join(format!("{}.part", asset.name));

    on_progress(&format!("Downloading {}...", asset.name), 0.02);
    {
        let mut out = File::create(&part_path)
            .with_context(|| format!("creating staging file {}", part_path.display()))?;
        let expected_size = asset.size;
        winhttp_get_stream(&asset.download_url, &mut out, cancel, |got, hdr_total| {
            let denom = if hdr_total > 0 {
                hdr_total
            } else {
                expected_size
            };
            let frac = if denom > 0 {
                (got as f32 / denom as f32).clamp(0.0, 1.0) * 0.65
            } else {
                0.35
            };
            on_progress(
                &format!(
                    "Downloading {} ({:.1} MiB)...",
                    asset.name,
                    got as f64 / (1024.0 * 1024.0)
                ),
                frac,
            );
        })?;
    }

    on_progress("Verifying SHA-256 checksum (Windows CNG)...", 0.70);
    let actual_sha = sha256_file(&part_path)?;
    if let Some(expected) = &asset.expected_sha256 {
        if !actual_sha.eq_ignore_ascii_case(expected) {
            let _ = fs::remove_file(&part_path);
            bail!(
                "SHA-256 verification FAILED for {}!\nExpected: {expected}\nActual  : {actual_sha}\nUpdate refused for your safety.",
                asset.name
            );
        }
    } else if create_snapshot {
        // Core runtime updates require an embedded SHA-256 checksum in the release notes.
        let _ = fs::remove_file(&part_path);
        bail!(
            "Refusing to apply core update '{}': no SHA-256 checksum found in release body.",
            asset.name
        );
    }

    let snapshot_id = if create_snapshot {
        on_progress("Creating atomic rollback snapshot...", 0.76);
        Some(create_rollback_snapshot(runtime_root, pegasus_core::VERSION)?.id)
    } else {
        None
    };

    on_progress("Extracting verified archive...", 0.80);
    let extract_report = zip_extract::extract_zip_safe(
        &part_path,
        dest_root,
        strip_common_root,
        cancel,
        |done, total, _name| {
            let frac = 0.80 + 0.20 * (done as f32 / total.max(1) as f32);
            on_progress(&format!("Extracting {done}/{total} files..."), frac);
        },
    )?;

    let _ = fs::remove_file(&part_path);
    on_progress("Verified & installed cleanly!", 1.0);

    Ok(DownloadApplyResult {
        asset_name: asset.name.clone(),
        sha256: actual_sha,
        files_extracted: extract_report.files_extracted,
        snapshot_id,
        self_updated: extract_report.self_updated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_semver_and_compares_tags() {
        assert!(is_newer_version("v2.5.0", "2.4.0"));
        assert!(is_newer_version("v2.5.1", "2.5.0"));
        assert!(!is_newer_version("v2.5.0", "2.5.0"));
        assert!(!is_newer_version("v2.4.9", "2.5.0"));
    }

    #[test]
    fn parses_gtahub_forgejo_release_and_checksums() {
        let payload = r####"[
          {
            "tag_name": "v2.5.0",
            "name": "PegasusVI v2.5.0",
            "published_at": "2026-12-14T12:00:00Z",
            "prerelease": false,
            "body": "### Highlights\n- Native Direct2D Launcher\n\n## Checksums (SHA-256)\n`aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`  PegasusVI-v2.5.0.zip\nbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  PegasusVI-DLSS-SRFG.zip\n| PegasusVI-DLSS-RR.zip | `cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc` |",
            "assets": [
              { "name": "PegasusVI-v2.5.0.zip", "size": 18000000, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v2.5.0/PegasusVI-v2.5.0.zip" },
              { "name": "PegasusVI-DLSS-SRFG.zip", "size": 32000000, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v2.5.0/PegasusVI-DLSS-SRFG.zip" },
              { "name": "PegasusVI-DLSS-RR.zip", "size": 24000000, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v2.5.0/PegasusVI-DLSS-RR.zip" }
            ]
          }
        ]"####;
        let list = parse_forgejo_releases(payload).unwrap();
        assert_eq!(list.len(), 1);
        let r = &list[0];
        assert_eq!(r.tag_name, "v2.5.0");
        assert_eq!(
            r.core_zip_asset().unwrap().expected_sha256.as_deref(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            r.dlss_srfg_asset().unwrap().expected_sha256.as_deref(),
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        );
        assert_eq!(
            r.dlss_rr_asset().unwrap().expected_sha256.as_deref(),
            Some("cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc")
        );
    }

    #[test]
    fn atomic_snapshot_and_rollback_roundtrip() {
        let root = std::env::temp_dir().join("pegasus_launcher_rollback_test");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("bin")).unwrap();
        fs::write(root.join("bin/pegasus.exe"), b"OLD_BINARY_V24").unwrap();

        let snap = create_rollback_snapshot(&root, "2.4.0").unwrap();
        assert_eq!(snap.file_count, 1);

        // Simulate upgrade overwriting binary.
        fs::write(root.join("bin/pegasus.exe"), b"NEW_BINARY_V25").unwrap();
        assert_eq!(
            fs::read(root.join("bin/pegasus.exe")).unwrap(),
            b"NEW_BINARY_V25"
        );

        // Rollback restores exact old binary.
        let restored = restore_rollback_snapshot(&root, &snap.id).unwrap();
        assert_eq!(restored, 1);
        assert_eq!(
            fs::read(root.join("bin/pegasus.exe")).unwrap(),
            b"OLD_BINARY_V24"
        );

        // Traversal attempt rejected.
        assert!(restore_rollback_snapshot(&root, "../escape").is_err());

        let _ = fs::remove_dir_all(&root);
    }
}

//! Tab 6: Strictly On-Demand GTAHub Forgejo API Auto-Updater, DLSS Pack Downloader,
//! SHA-256 Verifier, and Atomic Snapshot + 1-Click Rollback.
//!
//! Zero silent background network calls: WinHTTP is ONLY invoked when the user explicitly
//! clicks "Check for Updates", "Install Update", or "Install DLSS".

pub mod dlss_packs;

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};
use walkdir::WalkDir;
use windows::Win32::Networking::WinHttp::{
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_OPTION_REDIRECT_POLICY,
    WINHTTP_OPTION_REDIRECT_POLICY_NEVER, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_QUERY_FLAG_NUMBER,
    WINHTTP_QUERY_LOCATION, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect,
    WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
    WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
};
use windows_core::{PCWSTR, w};

use crate::crypto::{sha256_bytes, sha256_file};
use crate::json::{self, JsonValue};
use crate::runtime::{
    format_timestamp_compact, format_timestamp_display, path_is_unsafe_reparse, str_to_wide_null,
};
use crate::zip_extract;

pub const GTAHUB_API_RELEASES_URL: &str =
    "https://git.gtahub.st/api/v1/repos/HellzYeahh/PegasusVI/releases";
pub const GITHUB_API_RELEASES_URL: &str =
    "https://api.github.com/repos/HellzYeahh/PegasusVI/releases";
pub const ALLOWED_DOWNLOAD_HOSTS: &[&str] = &[
    "git.gtahub.st",
    "lucia.st",
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "api.nuget.org",
];
pub const DIRECTSTORAGE_VERSION: &str = "1.4.0";
pub const DIRECTSTORAGE_NUPKG_NAME: &str = "microsoft.direct3d.directstorage.1.4.0.nupkg";
pub const DIRECTSTORAGE_NUPKG_URL: &str = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.directstorage/1.4.0/microsoft.direct3d.directstorage.1.4.0.nupkg";
pub const DIRECTSTORAGE_NUPKG_SIZE: u64 = 4_521_454;
pub const DIRECTSTORAGE_NUPKG_SHA256: &str =
    "0838e7f71b14acfbd1ac7ecc5e943f6c95e4f4e679e8a67f8ff6e7c102414321";
pub const DIRECTSTORAGE_DLL_ENTRY: &str = "native/bin/x64/dstorage.dll";
pub const DIRECTSTORAGE_DLL_SHA256: &str =
    "7f8d110fff4aaba15ba50135daf0584faa098942dc24f5853abfc66bd617e19d";
pub const DIRECTSTORAGE_CORE_DLL_ENTRY: &str = "native/bin/x64/dstoragecore.dll";
pub const DIRECTSTORAGE_CORE_DLL_SHA256: &str =
    "7a5d3c9b5dee9ac9ac10af6761f5bb46b498f57c45b87bfa50aaf95210490cd8";
const MAX_DIRECTSTORAGE_NUPKG: u64 = 16 * 1024 * 1024;
const MAX_REDIRECT_HOPS: usize = 5;
const SNAPSHOT_ADDED_MANIFEST: &str = ".pegasus-added-files.txt";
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
                && !n.contains("xess")
                && !n.contains("optional")
                && !n.contains("source")
        })
    }

    pub fn checksums_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
    }

    pub fn pack_asset(&self, pack: dlss_packs::Pack) -> Option<&ReleaseAsset> {
        match pack {
            dlss_packs::Pack::SrFg => self.dlss_srfg_asset(),
            dlss_packs::Pack::Rr => self.dlss_rr_asset(),
            dlss_packs::Pack::Nr => self.dlss_nr_asset(),
            dlss_packs::Pack::AmdFsr => self.fsr_pack_asset(),
            dlss_packs::Pack::IntelXess => self.xess_pack_asset(),
        }
    }

    pub fn dlss_srfg_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| dlss_packs::Pack::SrFg.matches(&self.tag_name, &a.name))
    }

    pub fn dlss_rr_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| dlss_packs::Pack::Rr.matches(&self.tag_name, &a.name))
    }

    pub fn dlss_nr_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| dlss_packs::Pack::Nr.matches(&self.tag_name, &a.name))
    }

    pub fn fsr_pack_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| dlss_packs::Pack::AmdFsr.matches(&self.tag_name, &a.name))
    }

    pub fn xess_pack_asset(&self) -> Option<&ReleaseAsset> {
        self.assets
            .iter()
            .find(|a| dlss_packs::Pack::IntelXess.matches(&self.tag_name, &a.name))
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

/// Selects the latest release by parsed [`SemVer`], preferring stable releases matching
/// this launcher's major series, then any stable release, then highest SemVer overall.
pub fn select_latest_release(releases: &[ReleaseInfo]) -> Option<&ReleaseInfo> {
    let local_major = parse_semver(pegasus_core::VERSION).map(|v| v.major);
    if let Some(major) = local_major
        && let Some(found) = releases
            .iter()
            .filter(|r| !r.prerelease)
            .filter_map(|r| {
                parse_semver(&r.tag_name)
                    .filter(|v| v.major == major)
                    .map(|v| (v, r))
            })
            .max_by_key(|(v, _)| *v)
            .map(|(_, r)| r)
    {
        return Some(found);
    }
    releases
        .iter()
        .filter(|r| !r.prerelease)
        .filter_map(|r| parse_semver(&r.tag_name).map(|v| (v, r)))
        .max_by_key(|(v, _)| *v)
        .map(|(_, r)| r)
        .or_else(|| {
            releases
                .iter()
                .filter_map(|r| parse_semver(&r.tag_name).map(|v| (v, r)))
                .max_by_key(|(v, _)| *v)
                .map(|(_, r)| r)
        })
        .or_else(|| releases.first())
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
        if !matches!(item.get("draft"), None | Some(JsonValue::Bool(false))) {
            continue;
        }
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
            .unwrap_or(true);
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
                if !name.is_empty() && download_url.is_empty() {
                    bail!("Missing download URL on a named release asset.");
                }
                if !name.is_empty() {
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
    let split_idx = rest.find(['/', '?']);
    let (authority, path_and_query) = match split_idx {
        Some(idx) if rest.as_bytes()[idx] == b'/' => (&rest[..idx], &rest[idx..]),
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.contains(['@', '\\', ' ', '\t', '\r', '\n', '#']) {
        bail!("invalid authority in URL: {url}");
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().context("invalid URL port")?),
        None => (authority, 443),
    };
    if host.is_empty() {
        bail!("empty host in URL: {url}");
    }
    let path_and_query = if path_and_query.starts_with('/') {
        path_and_query.to_owned()
    } else {
        format!("/{path_and_query}")
    };
    Ok(ParsedHttpsUrl {
        host: host.to_owned(),
        port,
        path_and_query,
    })
}

fn is_allowed_download_host(host: &str) -> bool {
    ALLOWED_DOWNLOAD_HOSTS
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
}

fn validate_allowed_https_url(url: &str) -> Result<ParsedHttpsUrl> {
    let parsed = parse_https_url(url)?;
    ensure!(
        parsed.port == 443 && is_allowed_download_host(&parsed.host),
        "Refused untrusted host or non-443 port: {}",
        parsed.host
    );
    Ok(parsed)
}

fn resolve_redirect_url(current: &ParsedHttpsUrl, location: &str) -> Result<String> {
    let loc = location.trim();
    ensure!(!loc.is_empty(), "Empty HTTP redirect Location header");
    if loc.starts_with("https://") {
        let _ = validate_allowed_https_url(loc)?;
        return Ok(loc.to_owned());
    }
    if loc.starts_with('/') && !loc.starts_with("//") {
        let target = format!("https://{}{loc}", current.host);
        let _ = validate_allowed_https_url(&target)?;
        return Ok(target);
    }
    bail!("Refused non-HTTPS or cross-scheme redirect target");
}

unsafe fn query_location_header(request: *mut core::ffi::c_void) -> Result<String> {
    let mut byte_len: u32 = 0;
    // SAFETY: Queries required byte size of the UTF-16 `Location` response header.
    let _ = unsafe {
        WinHttpQueryHeaders(
            request,
            WINHTTP_QUERY_LOCATION,
            PCWSTR::null(),
            None,
            &mut byte_len,
            std::ptr::null_mut(),
        )
    };
    ensure!(
        byte_len > 0 && byte_len <= 16 * 1024,
        "Missing or oversized HTTP Location header"
    );
    let mut wide = vec![0u16; (byte_len as usize / 2) + 1];
    // SAFETY: `wide` owns `byte_len`+ writable bytes for WinHTTP to fill.
    unsafe {
        WinHttpQueryHeaders(
            request,
            WINHTTP_QUERY_LOCATION,
            PCWSTR::null(),
            Some(wide.as_mut_ptr().cast()),
            &mut byte_len,
            std::ptr::null_mut(),
        )
        .context("reading HTTP Location header")?;
    }
    let count = (byte_len as usize / 2).min(wide.len());
    let text = String::from_utf16_lossy(&wide[..count]);
    Ok(text.trim_end_matches('\0').to_owned())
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

/// Pin the origin before entering WinHTTP for release metadata and all pack
/// requests. Keep the separate core archive transfer policy unchanged.
#[derive(Clone, Copy)]
enum RequestPolicy {
    Update,
    Pinned { max_bytes: u64 },
}

/// Streams an HTTPS GET response via native Windows WinHTTP into `sink`, reporting live bytes
/// and following up to 5 HTTPS redirects strictly within [`ALLOWED_DOWNLOAD_HOSTS`].
fn winhttp_get_stream<W, F>(
    url: &str,
    sink: &mut W,
    policy: RequestPolicy,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<u64>
where
    W: Write + ?Sized,
    F: FnMut(u64, u64),
{
    let ua = user_agent();
    let ua_w = str_to_wide_null(&ua);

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

        let mut current_url = url.to_owned();
        for hop in 0..=MAX_REDIRECT_HOPS {
            if cancel.load(Ordering::Relaxed) {
                bail!("Download cancelled by user");
            }
            let parsed = validate_allowed_https_url(&current_url)?;
            let host_w = str_to_wide_null(&parsed.host);
            let path_w = str_to_wide_null(&parsed.path_and_query);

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

            // Disable automatic OS redirect following so every redirect hop is explicitly
            // validated against HTTPS and `ALLOWED_DOWNLOAD_HOSTS`.
            WinHttpSetOption(
                Some(request.0),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&WINHTTP_OPTION_REDIRECT_POLICY_NEVER.to_ne_bytes()),
            )
            .context("Could not enforce manual HTTPS redirect policy")?;
            WinHttpSetTimeouts(request.0, 10_000, 10_000, 15_000, 30_000)?;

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

            if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
                if hop == MAX_REDIRECT_HOPS {
                    bail!("Too many HTTP redirects (max {MAX_REDIRECT_HOPS})");
                }
                let location = query_location_header(request.0)?;
                current_url = resolve_redirect_url(&parsed, &location)?;
                continue;
            }

            if matches!(policy, RequestPolicy::Pinned { .. }) && status_code != 200 {
                bail!(
                    "Release host returned HTTP {status_code} for {}",
                    parsed.host
                );
            }
            if !(200..300).contains(&status_code) {
                bail!("Release host returned HTTP {status_code} for {current_url}");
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

            if matches!(policy, RequestPolicy::Pinned { max_bytes } if total_bytes > max_bytes) {
                bail!("Download exceeds size limit");
            }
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
                downloaded += u64::from(bytes_read);
                if matches!(policy, RequestPolicy::Pinned { max_bytes } if downloaded > max_bytes) {
                    bail!("Download exceeds size limit");
                }
                sink.write_all(&buf[..bytes_read as usize])?;
                on_progress(downloaded, total_bytes);
            }
            if matches!(policy, RequestPolicy::Pinned { .. })
                && total_bytes != 0
                && downloaded != total_bytes
            {
                bail!("Incomplete download");
            }
            return Ok(downloaded);
        }
        bail!("Too many HTTP redirects (max {MAX_REDIRECT_HOPS})");
    }
}

/// Explicitly queries the GTAHub Forgejo Releases API on demand, seamlessly falling back
/// to the official GitHub Releases API if GTAHub is unreachable.
pub fn fetch_gtahub_releases(cancel: &AtomicBool) -> Result<Vec<ReleaseInfo>> {
    let fetch_one = |url: &str| -> Result<Vec<ReleaseInfo>> {
        let mut body = Vec::new();
        winhttp_get_stream(
            url,
            &mut body,
            RequestPolicy::Pinned {
                max_bytes: dlss_packs::MAX_RELEASES,
            },
            cancel,
            |_, _| {},
        )?;
        let text = String::from_utf8(body).context("Release API response is not valid UTF-8")?;
        parse_forgejo_releases(&text)
    };
    match fetch_one(GTAHUB_API_RELEASES_URL) {
        Ok(releases) => Ok(releases),
        Err(gtahub_err) => {
            if cancel.load(Ordering::Relaxed) {
                return Err(gtahub_err);
            }
            fetch_one(GITHUB_API_RELEASES_URL).map_err(|gh_err| {
                anyhow::anyhow!(
                    "GTAHub failed ({gtahub_err}); GitHub fallback also failed ({gh_err})"
                )
            })
        }
    }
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
            if w.file_type().is_file() && w.file_name() != SNAPSHOT_ADDED_MANIFEST {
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
    snaps.sort_by_key(|s| std::cmp::Reverse(s.0));
    snaps.into_iter().map(|(_, s)| s).collect()
}

fn copy_dir_recursive(src: &Path, dst: &Path, skip_top_subdirs: &[&str]) -> Result<usize> {
    if !src.is_dir() {
        return Ok(0);
    }
    let mut copied = 0usize;
    let iter = WalkDir::new(src).into_iter().filter_entry(|ent| {
        if ent.depth() == 1
            && skip_top_subdirs
                .iter()
                .any(|skip| ent.file_name().to_string_lossy().eq_ignore_ascii_case(skip))
        {
            return false;
        }
        true
    });
    for ent in iter.flatten() {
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

/// Snapshots current `bin\` (excluding untouched `bin\dlss\`, `bin\fsr\`, `bin\xess\`),
/// `shaders\`, `locales\`, and `pegasus-launcher.exe` into `rollback\v<version>_<YYYYMMDD_HHMMSS>\`
/// before an update.
pub fn create_rollback_snapshot(runtime_root: &Path, label_ver: &str) -> Result<RollbackSnapshot> {
    let stamp = format_timestamp_compact(SystemTime::now());
    let clean_ver = label_ver.trim().trim_start_matches(['v', 'V']);
    let id = format!("v{clean_ver}_{stamp}");
    let dst = rollback_root(runtime_root).join(&id);
    fs::create_dir_all(&dst)?;

    let mut file_count = 0usize;
    for (sub, skip) in [
        ("bin", &["dlss", "fsr", "xess"][..]),
        ("shaders", &[][..]),
        ("locales", &[][..]),
    ] {
        let src = runtime_root.join(sub);
        if src.is_dir() {
            file_count += copy_dir_recursive(&src, &dst.join(sub), skip)?;
        }
    }
    let launcher_exe = runtime_root.join("pegasus-launcher.exe");
    if launcher_exe.is_file() {
        fs::copy(&launcher_exe, dst.join("pegasus-launcher.exe"))?;
        file_count += 1;
    }

    let mut total_bytes = 0u64;
    for w in WalkDir::new(&dst).into_iter().flatten() {
        if w.file_type().is_file() && w.file_name() != SNAPSHOT_ADDED_MANIFEST {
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

/// Records newly created relative file paths inside a snapshot directory so rollback
/// cleanly prunes files introduced by the update.
pub fn record_snapshot_added_files(
    runtime_root: &Path,
    snapshot_id: &str,
    added_rel_paths: &[PathBuf],
) -> Result<()> {
    if added_rel_paths.is_empty() {
        return Ok(());
    }
    let manifest_path = rollback_root(runtime_root)
        .join(snapshot_id)
        .join(SNAPSHOT_ADDED_MANIFEST);
    let mut body = String::new();
    for rel in added_rel_paths {
        let norm = rel.to_string_lossy().replace('\\', "/");
        if !norm.is_empty() {
            body.push_str(&norm);
            body.push('\n');
        }
    }
    fs::write(&manifest_path, body)?;
    Ok(())
}

/// Restores a local rollback snapshot back into `runtime_root` (safe self-update aware),
/// and prunes any newly added files recorded in the snapshot manifest.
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
        if rel == Path::new(SNAPSHOT_ADDED_MANIFEST) {
            continue;
        }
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

    // Prune files newly introduced by the rolled-back update (never touching bin/dlss or links).
    let manifest_path = snap_dir.join(SNAPSHOT_ADDED_MANIFEST);
    if let Ok(manifest_text) = fs::read_to_string(&manifest_path) {
        for line in manifest_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
        {
            let Ok(rel) = zip_extract::validate_zip_rel_path(line) else {
                continue;
            };
            let mut comps = rel.components();
            let under_upscaler_pack = comps
                .next()
                .is_some_and(|c| c.as_os_str().eq_ignore_ascii_case("bin"))
                && comps.next().is_some_and(|c| {
                    let s = c.as_os_str();
                    s.eq_ignore_ascii_case("dlss")
                        || s.eq_ignore_ascii_case("fsr")
                        || s.eq_ignore_ascii_case("xess")
                });
            if under_upscaler_pack || snap_dir.join(&rel).exists() {
                continue;
            }
            let candidate = runtime_root.join(&rel);
            if let Ok(meta) = fs::symlink_metadata(&candidate)
                && meta.is_file()
                && !path_is_unsafe_reparse(&candidate, &meta)
                && fs::remove_file(&candidate).is_ok()
            {
                let mut parent = candidate.parent();
                while let Some(dir) = parent {
                    if dir == runtime_root {
                        break;
                    }
                    if fs::remove_dir(dir).is_err() {
                        break;
                    }
                    parent = dir.parent();
                }
            }
        }
    }
    Ok(restored)
}

fn is_safe_regular_dir(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => meta.is_dir() && !path_is_unsafe_reparse(path, &meta),
        Err(_) => false,
    }
}

fn resolve_safe_subdir(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut cur = root.to_path_buf();
    for part in rel.split('/').filter(|p| !p.is_empty()) {
        cur.push(part);
        if !is_safe_regular_dir(&cur) {
            return None;
        }
    }
    Some(cur)
}

/// Removes only the exact shipped `v2.8.0` shader replacement files retired in `v3.0.0`
/// from `<runtime_root>/bin/shader-replace/`.
///
/// Link-safe and narrow by design:
/// - Never follows symlinks, junctions, or reparse points on any directory or file.
/// - Never deletes unknown custom user mods or active `v3.0.0` replacements.
/// - Never touches `data/`, `cache/`, `saves/`, or `bin/dlss/`.
pub fn prune_retired_shader_replace(runtime_root: &Path) -> Result<usize> {
    if !is_safe_regular_dir(runtime_root) {
        return Ok(0);
    }
    let bin_dir = runtime_root.join("bin");
    if !is_safe_regular_dir(&bin_dir) {
        return Ok(0);
    }
    let replace_dir = bin_dir.join("shader-replace");
    if !is_safe_regular_dir(&replace_dir) {
        return Ok(0);
    }

    let mut pruned = 0usize;
    let remove_safe_file = |path: &Path, count: &mut usize| {
        if let Ok(meta) = fs::symlink_metadata(path)
            && meta.is_file()
            && !path_is_unsafe_reparse(path, &meta)
            && fs::remove_file(path).is_ok()
        {
            *count += 1;
        }
    };

    for subdir in pegasus_core::retired_shaders::RETIRED_SHADER_REPLACE_SUBDIRS {
        let Some(dir) = resolve_safe_subdir(&replace_dir, subdir) else {
            continue;
        };
        for &(hash, stage) in pegasus_core::retired_shaders::RETIRED_SHADER_REPLACE_STEMS {
            for suffix in pegasus_core::retired_shaders::RETIRED_STEM_SUFFIXES {
                let candidate = dir.join(format!("{hash}.{stage}{suffix}"));
                remove_safe_file(&candidate, &mut pruned);
            }
        }
        if subdir.is_empty() {
            for header in pegasus_core::retired_shaders::RETIRED_SHADER_REPLACE_HEADERS {
                remove_safe_file(&dir.join(header), &mut pruned);
            }
        }
    }

    for obsolete_dir in ["nvidia-od/heap-2097152", "nvidia-od"] {
        if let Some(dir) = resolve_safe_subdir(&replace_dir, obsolete_dir) {
            let _ = fs::remove_dir(&dir);
        }
    }

    Ok(pruned)
}

#[derive(Debug, Clone)]
pub struct DownloadApplyResult {
    pub asset_name: String,
    pub sha256: String,
    pub files_extracted: usize,
    pub snapshot_id: Option<String>,
    pub self_updated: bool,
}

/// Resolves the expected SHA-256 for a core update asset from either inline release notes
/// or a `SHA256SUMS.txt` manifest (and verifies both agree when both are present).
fn resolve_core_expected_sha256(
    asset_name: &str,
    body_sha: Option<&str>,
    sums_manifest: Option<&str>,
) -> Result<String> {
    let manifest_sha = sums_manifest.and_then(|m| dlss_packs::checksum(m, asset_name).ok());
    match (body_sha, manifest_sha) {
        (Some(b), Some(m)) => {
            ensure!(
                b.eq_ignore_ascii_case(m),
                "Checksum mismatch between release notes and SHA256SUMS.txt for '{asset_name}'"
            );
            Ok(m.to_ascii_lowercase())
        }
        (Some(b), None) => Ok(b.to_ascii_lowercase()),
        (None, Some(m)) => Ok(m.to_ascii_lowercase()),
        (None, None) => bail!(
            "Refusing to apply core update '{asset_name}': no SHA-256 checksum found in release body or SHA256SUMS.txt."
        ),
    }
}

/// The existing Updates tab uses snapshots for core updates. Its optional
/// DLSS actions go through the same restricted installer as Easy Setup.
#[allow(clippy::too_many_arguments)]
pub fn download_and_apply_asset_with_context<F>(
    runtime_root: &Path,
    asset: &ReleaseAsset,
    prefetched_releases: Option<&[ReleaseInfo]>,
    sums_asset: Option<&ReleaseAsset>,
    dest_root: &Path,
    create_snapshot: bool,
    strip_common_root: bool,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadApplyResult>
where
    F: FnMut(&str, f32),
{
    // All optional upscaler pack actions must use the same restricted installer.
    // They never get the general ZIP writer or the core snapshot path.
    if !create_snapshot {
        let allowed_dest = dest_root == runtime_root.join("bin").join("dlss")
            || dest_root == runtime_root.join("bin").join("fsr")
            || dest_root == runtime_root.join("bin").join("xess");
        if !allowed_dest {
            bail!("Invalid upscaler pack destination");
        }
        return dlss_packs::install_one_with_releases(
            runtime_root,
            prefetched_releases,
            asset,
            dest_root,
            cancel,
            on_progress,
        );
    }

    let lower_name = asset.name.to_ascii_lowercase();
    if dest_root != runtime_root
        || lower_name.contains("dlss")
        || lower_name.contains("fsr")
        || lower_name.contains("xess")
        || lower_name.contains("optional")
    {
        bail!("Invalid core update selection");
    }

    let staging_dir = rollback_root(runtime_root).join("_staging");
    fs::create_dir_all(&staging_dir)?;
    let part_path = staging_dir.join(format!("{}.part", asset.name));

    on_progress(&format!("Downloading {}...", asset.name), 0.02);
    {
        let mut out = File::create(&part_path)
            .with_context(|| format!("creating staging file {}", part_path.display()))?;
        let expected_size = asset.size;
        winhttp_get_stream(
            &asset.download_url,
            &mut out,
            RequestPolicy::Update,
            cancel,
            |got, hdr_total| {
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
            },
        )?;
    }

    on_progress("Verifying SHA-256 checksum (Windows CNG)...", 0.70);
    let actual_sha = sha256_file(&part_path)?;
    let fetched_sums = if asset.expected_sha256.is_none()
        && let Some(sums) = sums_asset
    {
        let mut buf = Vec::new();
        winhttp_get_stream(
            &sums.download_url,
            &mut buf,
            RequestPolicy::Pinned {
                max_bytes: dlss_packs::MAX_SUMS,
            },
            cancel,
            |_, _| {},
        )
        .ok()
        .and_then(|_| String::from_utf8(buf).ok())
    } else {
        None
    };
    let expected = match resolve_core_expected_sha256(
        &asset.name,
        asset.expected_sha256.as_deref(),
        fetched_sums.as_deref(),
    ) {
        Ok(h) => h,
        Err(err) => {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
    };
    if !actual_sha.eq_ignore_ascii_case(&expected) {
        let _ = fs::remove_file(&part_path);
        bail!(
            "SHA-256 verification FAILED for {}!\nExpected: {expected}\nActual  : {actual_sha}\nUpdate refused for your safety.",
            asset.name
        );
    }

    on_progress("Creating atomic rollback snapshot...", 0.76);
    let snap = create_rollback_snapshot(runtime_root, pegasus_core::VERSION)?;
    let snapshot_id = Some(snap.id.clone());

    on_progress("Extracting verified archive...", 0.80);
    let extract_report = zip_extract::extract_zip_safe(
        &part_path,
        dest_root,
        strip_common_root,
        cancel,
        |done, total, _name| {
            let frac = 0.80 + 0.18 * (done as f32 / total.max(1) as f32);
            on_progress(&format!("Extracting {done}/{total} files..."), frac);
        },
    )?;

    let _ =
        record_snapshot_added_files(runtime_root, &snap.id, &extract_report.newly_created_files);

    on_progress("Cleaning retired shader replacements...", 0.99);
    let _ = prune_retired_shader_replace(dest_root);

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

/// Compatibility entry point without pre-fetched releases or `SHA256SUMS.txt` context.
#[allow(dead_code)]
pub fn download_and_apply_asset<F>(
    runtime_root: &Path,
    asset: &ReleaseAsset,
    dest_root: &Path,
    create_snapshot: bool,
    strip_common_root: bool,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<DownloadApplyResult>
where
    F: FnMut(&str, f32),
{
    download_and_apply_asset_with_context(
        runtime_root,
        asset,
        None,
        None,
        dest_root,
        create_snapshot,
        strip_common_root,
        cancel,
        on_progress,
    )
}

#[derive(Debug, Clone, Copy)]
struct DirectStoragePin<'a> {
    nupkg_sha256: &'a str,
    dstorage_sha256: &'a str,
    dstoragecore_sha256: &'a str,
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn ensure_safe_replace_target(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(
                meta.is_file() && !path_is_unsafe_reparse(path, &meta),
                "Refusing to replace non-regular or reparse file: {}",
                path.display()
            );
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn write_staged_dll(path: &Path, bytes: &[u8], expected_sha256: &str) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("staging {}", path.display()))?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    let actual = sha256_file(path)?;
    ensure!(
        actual.eq_ignore_ascii_case(expected_sha256),
        "Staged DLL integrity mismatch for {}",
        path.display()
    );
    Ok(())
}

/// Atomically swaps `tmp_a -> dest_a` and `tmp_b -> dest_b` on the same volume with
/// rollback safety if either rename fails (e.g., if one DLL is locked).
fn atomic_replace_dll_pair(
    tmp_a: &Path,
    dest_a: &Path,
    bak_a: &Path,
    tmp_b: &Path,
    dest_b: &Path,
    bak_b: &Path,
) -> Result<()> {
    let _ = fs::remove_file(bak_a);
    let _ = fs::remove_file(bak_b);

    let had_a = dest_a.exists();
    if had_a {
        fs::rename(dest_a, bak_a)
            .with_context(|| format!("backing up existing {}", dest_a.display()))?;
    }
    if let Err(err) = fs::rename(tmp_a, dest_a) {
        if had_a {
            let _ = fs::rename(bak_a, dest_a);
        }
        return Err(err).with_context(|| format!("installing {}", dest_a.display()));
    }

    let had_b = dest_b.exists();
    if had_b && let Err(err) = fs::rename(dest_b, bak_b) {
        let _ = fs::remove_file(dest_a);
        if had_a {
            let _ = fs::rename(bak_a, dest_a);
        }
        return Err(err).with_context(|| format!("backing up existing {}", dest_b.display()));
    }
    if let Err(err) = fs::rename(tmp_b, dest_b) {
        if had_b {
            let _ = fs::rename(bak_b, dest_b);
        }
        let _ = fs::remove_file(dest_a);
        if had_a {
            let _ = fs::rename(bak_a, dest_a);
        }
        return Err(err).with_context(|| format!("installing {}", dest_b.display()));
    }

    if had_a {
        let _ = fs::remove_file(bak_a);
    }
    if had_b {
        let _ = fs::remove_file(bak_b);
    }
    Ok(())
}

fn verify_and_install_directstorage_nupkg(
    runtime_root: &Path,
    nupkg_path: &Path,
    pin: DirectStoragePin<'_>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(&str, f32),
) -> Result<DownloadApplyResult> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "DirectStorage installation cancelled by user"
    );

    on_progress(
        &format!("Verifying DirectStorage {DIRECTSTORAGE_VERSION} .nupkg SHA-256..."),
        0.76,
    );
    let actual_nupkg_sha = sha256_file(nupkg_path)?;
    if !actual_nupkg_sha.eq_ignore_ascii_case(pin.nupkg_sha256) {
        bail!(
            "DirectStorage .nupkg SHA-256 verification FAILED!\nExpected: {}\nActual  : {actual_nupkg_sha}",
            pin.nupkg_sha256
        );
    }

    on_progress("Extracting signed x64 DirectStorage DLLs...", 0.82);
    let mut nupkg_file =
        File::open(nupkg_path).with_context(|| format!("opening {}", nupkg_path.display()))?;
    let members = zip_extract::extract_selected_zip_members(
        &mut nupkg_file,
        &[DIRECTSTORAGE_DLL_ENTRY, DIRECTSTORAGE_CORE_DLL_ENTRY],
        cancel,
    )
    .context("extracting DirectStorage x64 binaries from .nupkg")?;
    drop(nupkg_file);

    let dstorage_bytes = &members[0].1;
    let dstoragecore_bytes = &members[1].1;

    on_progress(
        "Verifying SHA-256 of dstorage.dll & dstoragecore.dll...",
        0.89,
    );
    let ds_sha = sha256_bytes(dstorage_bytes)?;
    if !ds_sha.eq_ignore_ascii_case(pin.dstorage_sha256) {
        bail!(
            "dstorage.dll SHA-256 mismatch!\nExpected: {}\nActual  : {ds_sha}",
            pin.dstorage_sha256
        );
    }
    let core_sha = sha256_bytes(dstoragecore_bytes)?;
    if !core_sha.eq_ignore_ascii_case(pin.dstoragecore_sha256) {
        bail!(
            "dstoragecore.dll SHA-256 mismatch!\nExpected: {}\nActual  : {core_sha}",
            pin.dstoragecore_sha256
        );
    }

    ensure!(
        !cancel.load(Ordering::Relaxed),
        "DirectStorage installation cancelled by user"
    );

    let bin_dir = runtime_root.join("bin");
    fs::create_dir_all(&bin_dir)
        .with_context(|| format!("creating bin directory {}", bin_dir.display()))?;
    ensure!(
        is_safe_regular_dir(&bin_dir),
        "Refusing to install DirectStorage into unsafe or reparse bin\\ directory"
    );

    let dest_ds = bin_dir.join("dstorage.dll");
    let dest_core = bin_dir.join("dstoragecore.dll");
    ensure_safe_replace_target(&dest_ds)?;
    ensure_safe_replace_target(&dest_core)?;

    let pid = std::process::id();
    let tmp_ds = bin_dir.join(format!(".dstorage.dll.tmp.{pid}"));
    let tmp_core = bin_dir.join(format!(".dstoragecore.dll.tmp.{pid}"));
    let bak_ds = bin_dir.join(format!(".dstorage.dll.bak.{pid}"));
    let bak_core = bin_dir.join(format!(".dstoragecore.dll.bak.{pid}"));
    let _guard_tmp_ds = TempFileGuard(tmp_ds.clone());
    let _guard_tmp_core = TempFileGuard(tmp_core.clone());

    on_progress(
        &format!("Atomically installing DirectStorage {DIRECTSTORAGE_VERSION} into bin\\..."),
        0.94,
    );
    write_staged_dll(&tmp_ds, dstorage_bytes, pin.dstorage_sha256)?;
    write_staged_dll(&tmp_core, dstoragecore_bytes, pin.dstoragecore_sha256)?;
    atomic_replace_dll_pair(&tmp_ds, &dest_ds, &bak_ds, &tmp_core, &dest_core, &bak_core)?;

    on_progress(
        &format!("DirectStorage {DIRECTSTORAGE_VERSION} verified & installed!"),
        1.0,
    );
    Ok(DownloadApplyResult {
        asset_name: DIRECTSTORAGE_NUPKG_NAME.to_owned(),
        sha256: actual_nupkg_sha,
        files_extracted: 2,
        snapshot_id: None,
        self_updated: false,
    })
}

/// Strictly on-demand 1-click installer for official Microsoft DirectStorage `1.4.0`
/// from `api.nuget.org` with pinned SHA-256 verification of the `.nupkg` archive AND
/// both extracted signed x64 binaries (`dstorage.dll`, `dstoragecore.dll`).
pub fn install_directstorage_1_4<F>(
    runtime_root: &Path,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<DownloadApplyResult>
where
    F: FnMut(&str, f32),
{
    let staging_dir = rollback_root(runtime_root).join("_staging");
    fs::create_dir_all(&staging_dir)
        .with_context(|| format!("creating staging dir {}", staging_dir.display()))?;
    let part_path = staging_dir.join(format!("{DIRECTSTORAGE_NUPKG_NAME}.part"));
    let _part_cleanup = TempFileGuard(part_path.clone());

    on_progress(
        &format!("Downloading Microsoft DirectStorage {DIRECTSTORAGE_VERSION} (NuGet)..."),
        0.02,
    );
    {
        let mut out = File::create(&part_path)
            .with_context(|| format!("creating staging file {}", part_path.display()))?;
        winhttp_get_stream(
            DIRECTSTORAGE_NUPKG_URL,
            &mut out,
            RequestPolicy::Pinned {
                max_bytes: MAX_DIRECTSTORAGE_NUPKG,
            },
            cancel,
            |got, hdr_total| {
                let denom = if hdr_total > 0 {
                    hdr_total
                } else {
                    DIRECTSTORAGE_NUPKG_SIZE
                };
                let frac = 0.02 + (got as f32 / denom.max(1) as f32).clamp(0.0, 1.0) * 0.70;
                on_progress(
                    &format!(
                        "Downloading DirectStorage {DIRECTSTORAGE_VERSION} ({:.2} / {:.2} MiB)...",
                        got as f64 / (1024.0 * 1024.0),
                        denom as f64 / (1024.0 * 1024.0)
                    ),
                    frac,
                );
            },
        )?;
        out.sync_all()?;
    }

    let pin = DirectStoragePin {
        nupkg_sha256: DIRECTSTORAGE_NUPKG_SHA256,
        dstorage_sha256: DIRECTSTORAGE_DLL_SHA256,
        dstoragecore_sha256: DIRECTSTORAGE_CORE_DLL_SHA256,
    };
    verify_and_install_directstorage_nupkg(runtime_root, &part_path, pin, cancel, &mut on_progress)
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
            "body": "### Highlights\n- Native Direct2D Launcher\n\n## Checksums (SHA-256)\n`aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`  PegasusVI-v2.5.0.zip\nbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  PegasusVI-v2.5.0-nvidia-dlss-sr-fg.zip\n| PegasusVI-v2.5.0-nvidia-dlss-rr.zip | `cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc` |",
            "assets": [
              { "name": "PegasusVI-v2.5.0.zip", "size": 18000000, "browser_download_url": "https://example.invalid/sample/PegasusVI/releases/download/v2.5.0/PegasusVI-v2.5.0.zip" },
              { "name": "PegasusVI-v2.5.0-nvidia-dlss-sr-fg.zip", "size": 32000000, "browser_download_url": "https://example.invalid/sample/PegasusVI/releases/download/v2.5.0/PegasusVI-v2.5.0-nvidia-dlss-sr-fg.zip" },
              { "name": "PegasusVI-v2.5.0-nvidia-dlss-rr.zip", "size": 24000000, "browser_download_url": "https://example.invalid/sample/PegasusVI/releases/download/v2.5.0/PegasusVI-v2.5.0-nvidia-dlss-rr.zip" }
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

    #[test]
    fn in_place_v280_to_v300_upgrade_prunes_retired_shaders_and_preserves_custom_mods() {
        let root = std::env::temp_dir().join(format!(
            "pegasus_launcher_v280_to_v300_prune_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);

        let sr = root.join("bin/shader-replace");
        let sr_2m = sr.join("heap-2097152");
        let sr_od = sr.join("nvidia-od");
        let sr_od_2m = sr_od.join("heap-2097152");
        let sr_counts = sr.join("counts");
        let data_dir = root.join("data");
        let cache_dir = root.join("cache");
        for d in [
            &sr, &sr_2m, &sr_od, &sr_od_2m, &sr_counts, &data_dir, &cache_dir,
        ] {
            fs::create_dir_all(d).unwrap();
        }

        // Retired v2.8.0 shipped files across root and variant subdirs.
        let retired_files = [
            sr.join("02737aba304c298a.compute.dxil"),
            sr.join("02737aba304c298a.compute_2m.dxil"),
            sr.join("02737aba304c298a.compute.views"),
            sr.join("02737aba304c298a.compute.interface"),
            sr.join("02737aba304c298a.compute.hlsl"),
            sr_2m.join("02737aba304c298a.compute.dxil"),
            sr.join("191ecaed66eea3b1.compute.dxil"),
            sr_2m.join("191ecaed66eea3b1.compute.dxil"),
            sr_od.join("191ecaed66eea3b1.compute.dxil"),
            sr_od_2m.join("191ecaed66eea3b1.compute.dxil"),
            sr.join("c3f65a5eb6b8cbb3.pixel.dxil"),
            sr_2m.join("c3f65a5eb6b8cbb3.pixel.dxil"),
            sr_counts.join("ffd9788ba9fec033.compute.dxil"),
            sr.join("trace_shadow_rays.hlsli"),
            sr.join("rt_tile_classes.hlsli"),
            sr.join("classification_list_counts.hlsli"),
        ];
        for p in &retired_files {
            fs::write(p, b"v280-retired").unwrap();
        }

        // Active v3.0.0 shipped files + unknown user mod + data/cache.
        let preserved_files = [
            sr.join("002e93a6cc2aa355.compute.dxil"),
            sr.join("002e93a6cc2aa355.compute.views"),
            sr.join("002e93a6cc2aa355.compute.interface"),
            sr_2m.join("002e93a6cc2aa355.compute.dxil"),
            sr.join("7c649c422f6208e4.pixel.dxil"),
            sr.join("deadbeefcafebabe.compute.dxil"),
            sr_2m.join("deadbeefcafebabe.compute.dxil"),
            sr.join("custom_user_mod.txt"),
            data_dir.join("user_save.dat"),
            cache_dir.join("pipeline.bin"),
        ];
        for p in &preserved_files {
            fs::write(p, b"keep-me").unwrap();
        }

        let pruned = prune_retired_shader_replace(&root).unwrap();
        assert_eq!(pruned, retired_files.len());
        for p in &retired_files {
            assert!(
                !p.exists(),
                "retired file should be pruned: {}",
                p.display()
            );
        }
        assert!(
            !sr_od_2m.exists(),
            "empty obsolete nvidia-od/heap-2097152 removed"
        );
        assert!(!sr_od.exists(), "empty obsolete nvidia-od removed");
        for p in &preserved_files {
            assert_eq!(
                fs::read(p).unwrap(),
                b"keep-me",
                "preserved file damaged or missing: {}",
                p.display()
            );
        }

        // Second pass is an idempotent no-op.
        assert_eq!(prune_retired_shader_replace(&root).unwrap(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn core_zip_asset_rejects_optional_and_xess_archives() {
        let payload = r#"[
          {
            "tag_name": "v3.1.0",
            "name": "PegasusVI v3.1.0",
            "published_at": "2026-12-21T00:00:00Z",
            "prerelease": false,
            "body": "",
            "assets": [
              { "name": "PegasusVI-v3.1.0-optional-amd-fsr.zip", "size": 54514033, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-amd-fsr.zip" },
              { "name": "PegasusVI-v3.1.0-optional-intel-xess.zip", "size": 73123527, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-intel-xess.zip" },
              { "name": "PegasusVI-v3.1.0-optional-dlss-sr-fg.zip", "size": 34866268, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-dlss-sr-fg.zip" },
              { "name": "PegasusVI-v3.1.0-optional-dlss-rr.zip", "size": 21663276, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-dlss-rr.zip" },
              { "name": "PegasusVI-v3.1.0-optional-dlss-nr.zip", "size": 112791464, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-dlss-nr.zip" },
              { "name": "PegasusVI-v3.1.0-optional-extras.zip", "size": 5000, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-optional-extras.zip" },
              { "name": "PegasusVI-v3.1.0-xess-pack.zip", "size": 5000, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-xess-pack.zip" },
              { "name": "PegasusVI-v3.1.0-core-win64-portable.zip", "size": 71858280, "browser_download_url": "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.1.0/PegasusVI-v3.1.0-core-win64-portable.zip" }
            ]
          }
        ]"#;
        let list = parse_forgejo_releases(payload).unwrap();
        let rel = &list[0];
        assert_eq!(
            rel.core_zip_asset().unwrap().name,
            "PegasusVI-v3.1.0-core-win64-portable.zip"
        );
        assert_eq!(
            rel.fsr_pack_asset().unwrap().name,
            "PegasusVI-v3.1.0-optional-amd-fsr.zip"
        );
        assert_eq!(
            rel.xess_pack_asset().unwrap().name,
            "PegasusVI-v3.1.0-optional-intel-xess.zip"
        );
        assert_eq!(
            rel.dlss_srfg_asset().unwrap().name,
            "PegasusVI-v3.1.0-optional-dlss-sr-fg.zip"
        );
        assert_eq!(
            rel.dlss_rr_asset().unwrap().name,
            "PegasusVI-v3.1.0-optional-dlss-rr.zip"
        );
        assert_eq!(
            rel.dlss_nr_asset().unwrap().name,
            "PegasusVI-v3.1.0-optional-dlss-nr.zip"
        );
    }

    #[test]
    fn redirect_allowlist_and_semver_selection_and_unified_checksums() {
        let cur = validate_allowed_https_url(
            "https://github.com/HellzYeahh/PegasusVI/releases/download/v3.0.0/core.zip",
        )
        .unwrap();
        assert!(
            resolve_redirect_url(
                &cur,
                "https://objects.githubusercontent.com/github-production-release-asset/123?sig=abc"
            )
            .is_ok()
        );
        assert!(
            resolve_redirect_url(
                &cur,
                "https://release-assets.githubusercontent.com/github-production-release-asset/456"
            )
            .is_ok()
        );
        let gtahub_cur = validate_allowed_https_url(
            "https://git.gtahub.st/HellzYeahh/PegasusVI/releases/download/v3.2.0/PegasusVI-v3.2.0-optional-amd-fsr.zip",
        )
        .unwrap();
        assert!(
            resolve_redirect_url(
                &gtahub_cur,
                "https://lucia.st/git/HellzYeahh/PegasusVI/v3.2.0/20048/PegasusVI-v3.2.0-optional-amd-fsr.zip"
            )
            .is_ok()
        );
        assert!(
            resolve_redirect_url(&gtahub_cur, "https://lucia.st.evil.invalid/file.zip").is_err()
        );
        assert!(resolve_redirect_url(&cur, "/HellzYeahh/PegasusVI/releases").is_ok());
        for bad in [
            "http://github.com/downgrade",
            "//evil.invalid/path",
            "https://evil.invalid/file.zip",
            "https://github.com.evil.invalid/file.zip",
            "https://github.com@evil.invalid/file.zip",
            "https://github.com:8443/file.zip",
        ] {
            assert!(resolve_redirect_url(&cur, bad).is_err(), "{bad}");
        }

        // SemVer selection picks highest stable matching major even if API response is unsorted.
        let unsorted = r#"[
          {"tag_name":"v2.9.9","prerelease":false,"draft":false,"assets":[]},
          {"tag_name":"v3.0.0","prerelease":false,"draft":false,"assets":[]},
          {"tag_name":"v3.2.0-beta.1","prerelease":true,"draft":false,"assets":[]},
          {"tag_name":"v3.1.2","prerelease":false,"draft":false,"assets":[]},
          {"tag_name":"v3.0.5","prerelease":false,"draft":false,"assets":[]}
        ]"#;
        let list = parse_forgejo_releases(unsorted).unwrap();
        assert_eq!(select_latest_release(&list).unwrap().tag_name, "v3.1.2");

        // Unified checksum verification accepts body hash, SHA256SUMS.txt, or both matching.
        let h1 = "a".repeat(64);
        let h2 = "b".repeat(64);
        let manifest = format!("{h1}  core.zip\n");
        assert_eq!(
            resolve_core_expected_sha256("core.zip", None, Some(&manifest)).unwrap(),
            h1
        );
        assert_eq!(
            resolve_core_expected_sha256("core.zip", Some(&h1), None).unwrap(),
            h1
        );
        assert_eq!(
            resolve_core_expected_sha256("core.zip", Some(&h1), Some(&manifest)).unwrap(),
            h1
        );
        assert!(resolve_core_expected_sha256("core.zip", Some(&h2), Some(&manifest)).is_err());
        assert!(resolve_core_expected_sha256("core.zip", None, None).is_err());
    }

    #[test]
    fn rollback_excludes_bin_dlss_and_prunes_newly_added_manifest_files() {
        let root = std::env::temp_dir().join(format!(
            "pegasus_launcher_rollback_dlss_prune_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("bin/dlss")).unwrap();
        fs::create_dir_all(root.join("bin/fsr")).unwrap();
        fs::create_dir_all(root.join("bin/xess")).unwrap();
        fs::write(root.join("bin/pegasus.exe"), b"OLD_EXE").unwrap();
        fs::write(root.join("bin/dlss/nvngx_dlss.dll"), b"BIG_DLSS_UNTOUCHED").unwrap();
        fs::write(
            root.join("bin/fsr/amd_fidelityfx_upscaler_dx12.dll"),
            b"BIG_FSR_UNTOUCHED",
        )
        .unwrap();
        fs::write(root.join("bin/xess/libxess.dll"), b"BIG_XESS_UNTOUCHED").unwrap();

        let snap = create_rollback_snapshot(&root, "3.1.0").unwrap();
        assert_eq!(snap.file_count, 1);
        for sub in ["bin/dlss", "bin/fsr", "bin/xess"] {
            assert!(!rollback_root(&root).join(&snap.id).join(sub).exists());
        }

        // Simulate upgrade overwriting pegasus.exe and adding a brand-new helper file.
        fs::write(root.join("bin/pegasus.exe"), b"NEW_EXE").unwrap();
        fs::create_dir_all(root.join("bin/extra")).unwrap();
        fs::write(root.join("bin/extra/new_helper.dll"), b"NEW_HELPER").unwrap();
        record_snapshot_added_files(
            &root,
            &snap.id,
            &[PathBuf::from("bin/extra/new_helper.dll")],
        )
        .unwrap();

        let restored = restore_rollback_snapshot(&root, &snap.id).unwrap();
        assert_eq!(restored, 1);
        assert_eq!(fs::read(root.join("bin/pegasus.exe")).unwrap(), b"OLD_EXE");
        assert_eq!(
            fs::read(root.join("bin/dlss/nvngx_dlss.dll")).unwrap(),
            b"BIG_DLSS_UNTOUCHED"
        );
        assert_eq!(
            fs::read(root.join("bin/fsr/amd_fidelityfx_upscaler_dx12.dll")).unwrap(),
            b"BIG_FSR_UNTOUCHED"
        );
        assert_eq!(
            fs::read(root.join("bin/xess/libxess.dll")).unwrap(),
            b"BIG_XESS_UNTOUCHED"
        );
        assert!(!root.join("bin/extra/new_helper.dll").exists());
        assert!(!root.join("bin/extra").exists());
        assert!(!root.join(SNAPSHOT_ADDED_MANIFEST).exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn nuget_directstorage_url_allowlist_and_synthetic_nupkg_verification() {
        use std::sync::atomic::{AtomicU64, Ordering};

        // 1. Official pinned NuGet URL passes strict HTTPS:443 host validation; lookalikes fail.
        assert!(validate_allowed_https_url(DIRECTSTORAGE_NUPKG_URL).is_ok());
        assert!(validate_allowed_https_url("http://api.nuget.org/v3-flatcontainer/x").is_err());
        assert!(
            validate_allowed_https_url("https://api.nuget.org:8443/v3-flatcontainer/x").is_err()
        );
        assert!(validate_allowed_https_url("https://api.nuget.org.evil.invalid/x.nupkg").is_err());

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus_launcher_ds14_test_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        let rt = root.join("runtime");
        fs::create_dir_all(rt.join("bin")).unwrap();

        // Pre-seed old binaries to prove atomic replacement preserves old files on failure.
        fs::write(rt.join("bin/dstorage.dll"), b"OLD_DSTORAGE").unwrap();
        fs::write(rt.join("bin/dstoragecore.dll"), b"OLD_DSTORAGECORE").unwrap();

        let new_ds = b"MZ_SYNTHETIC_DSTORAGE_1_4_0_PAYLOAD_BYTES_A".repeat(64);
        let new_core = b"MZ_SYNTHETIC_DSTORAGECORE_1_4_0_PAYLOAD_BYTES_B".repeat(96);
        let ds_sha = sha256_bytes(&new_ds).unwrap();
        let core_sha = sha256_bytes(&new_core).unwrap();

        let good_zip = zip_extract::tests::build_test_zip(&[
            ("[Content_Types].xml", b"<Types/>", false),
            (
                "Microsoft.Direct3D.DirectStorage.nuspec",
                b"<package/>",
                true,
            ),
            ("native/bin/arm64/dstorage.dll", b"ARM64_IGNORED", false),
            (DIRECTSTORAGE_DLL_ENTRY, &new_ds, true),
            (DIRECTSTORAGE_CORE_DLL_ENTRY, &new_core, false),
        ]);
        let good_nupkg_path = root.join("good.nupkg");
        fs::write(&good_nupkg_path, &good_zip).unwrap();
        let good_nupkg_sha = sha256_bytes(&good_zip).unwrap();
        let cancel = AtomicBool::new(false);

        // 2. Wrong .nupkg SHA-256 is rejected before extraction; old bin\ untouched.
        let bad_nupkg_pin = DirectStoragePin {
            nupkg_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            dstorage_sha256: &ds_sha,
            dstoragecore_sha256: &core_sha,
        };
        assert!(
            verify_and_install_directstorage_nupkg(
                &rt,
                &good_nupkg_path,
                bad_nupkg_pin,
                &cancel,
                &mut |_, _| {}
            )
            .is_err()
        );
        assert_eq!(
            fs::read(rt.join("bin/dstorage.dll")).unwrap(),
            b"OLD_DSTORAGE"
        );

        // 3. Wrong inner dstorage.dll SHA-256 is rejected before writing to bin\.
        let bad_dll_pin = DirectStoragePin {
            nupkg_sha256: &good_nupkg_sha,
            dstorage_sha256: "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            dstoragecore_sha256: &core_sha,
        };
        assert!(
            verify_and_install_directstorage_nupkg(
                &rt,
                &good_nupkg_path,
                bad_dll_pin,
                &cancel,
                &mut |_, _| {}
            )
            .is_err()
        );
        assert_eq!(
            fs::read(rt.join("bin/dstorage.dll")).unwrap(),
            b"OLD_DSTORAGE"
        );
        assert_eq!(
            fs::read(rt.join("bin/dstoragecore.dll")).unwrap(),
            b"OLD_DSTORAGECORE"
        );

        // 4. Wrong inner dstoragecore.dll SHA-256 is rejected before writing to bin\.
        let bad_core_pin = DirectStoragePin {
            nupkg_sha256: &good_nupkg_sha,
            dstorage_sha256: &ds_sha,
            dstoragecore_sha256: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        };
        assert!(
            verify_and_install_directstorage_nupkg(
                &rt,
                &good_nupkg_path,
                bad_core_pin,
                &cancel,
                &mut |_, _| {}
            )
            .is_err()
        );
        assert_eq!(
            fs::read(rt.join("bin/dstorage.dll")).unwrap(),
            b"OLD_DSTORAGE"
        );

        // 5. Zip-Slip traversal entry anywhere inside the .nupkg is strictly rejected.
        let evil_zip = zip_extract::tests::build_test_zip(&[
            ("../escape.dll", b"BAD", false),
            (DIRECTSTORAGE_DLL_ENTRY, &new_ds, false),
            (DIRECTSTORAGE_CORE_DLL_ENTRY, &new_core, false),
        ]);
        let evil_path = root.join("evil.nupkg");
        fs::write(&evil_path, &evil_zip).unwrap();
        let evil_sha = sha256_bytes(&evil_zip).unwrap();
        let evil_pin = DirectStoragePin {
            nupkg_sha256: &evil_sha,
            dstorage_sha256: &ds_sha,
            dstoragecore_sha256: &core_sha,
        };
        assert!(
            verify_and_install_directstorage_nupkg(
                &rt,
                &evil_path,
                evil_pin,
                &cancel,
                &mut |_, _| {}
            )
            .is_err()
        );
        assert!(!root.join("escape.dll").exists());
        assert_eq!(
            fs::read(rt.join("bin/dstorage.dll")).unwrap(),
            b"OLD_DSTORAGE"
        );

        // 6. Valid pinned .nupkg installs ONLY dstorage.dll + dstoragecore.dll into bin\.
        let good_pin = DirectStoragePin {
            nupkg_sha256: &good_nupkg_sha,
            dstorage_sha256: &ds_sha,
            dstoragecore_sha256: &core_sha,
        };
        let mut saw_100 = false;
        let res = verify_and_install_directstorage_nupkg(
            &rt,
            &good_nupkg_path,
            good_pin,
            &cancel,
            &mut |_, p| {
                if p >= 0.99 {
                    saw_100 = true;
                }
            },
        )
        .unwrap();
        assert!(saw_100);
        assert_eq!(res.files_extracted, 2);
        assert_eq!(res.sha256, good_nupkg_sha);
        assert_eq!(fs::read(rt.join("bin/dstorage.dll")).unwrap(), new_ds);
        assert_eq!(fs::read(rt.join("bin/dstoragecore.dll")).unwrap(), new_core);
        // Must NOT extract nuspec, Content_Types, or arm64 binaries, and must leave no temp files.
        let bin_names: Vec<String> = fs::read_dir(rt.join("bin"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            bin_names.len(),
            2,
            "unexpected files in bin/: {bin_names:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

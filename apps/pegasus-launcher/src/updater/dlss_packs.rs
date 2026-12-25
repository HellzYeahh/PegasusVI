//! Only invoked by an explicit pack install action. No general-purpose destinations,
//! self-update, snapshot restore, or invocation of the downloaded binaries.
mod transaction;

use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};

use super::{
    DownloadApplyResult, GITHUB_API_RELEASES_URL, GTAHUB_API_RELEASES_URL, ReleaseAsset,
    ReleaseInfo, RequestPolicy, SemVer, parse_forgejo_releases, parse_semver, winhttp_get_stream,
};
use crate::crypto::Sha256Hasher;
use crate::zip_extract;
use transaction::Transaction;

const SUMS: &str = "SHA256SUMS.txt";
pub(super) const MAX_RELEASES: u64 = 4 * 1024 * 1024;
pub(super) const MAX_SUMS: u64 = 64 * 1024;
const MAX_PACK: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackDir {
    Dlss,
    Fsr,
    Xess,
}

impl PackDir {
    pub(crate) const fn subdir(self) -> &'static str {
        match self {
            Self::Dlss => "dlss",
            Self::Fsr => "fsr",
            Self::Xess => "xess",
        }
    }

    pub(crate) const fn zip_prefix(self) -> &'static [u8] {
        match self {
            Self::Dlss => b"bin/dlss/",
            Self::Fsr => b"bin/fsr/",
            Self::Xess => b"bin/xess/",
        }
    }

    pub(crate) const fn allow_flat_root(self) -> bool {
        matches!(self, Self::Fsr | Self::Xess)
    }

    pub(crate) fn allowed_dlls(self) -> &'static [&'static str] {
        match self {
            Self::Dlss => &[
                "nvngx_dlss.dll",
                "nvngx_dlssg.dll",
                "nvngx_dlssd.dll",
                "nvngx_dlssnr.dll",
            ],
            Self::Fsr => &[
                "amd_fidelityfx_loader_dx12.dll",
                "amd_fidelityfx_upscaler_dx12.dll",
                "amd_fidelityfx_framegeneration_dx12.dll",
            ],
            Self::Xess => &["libxell.dll", "libxess.dll", "libxess_fg.dll"],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pack {
    SrFg,
    Rr,
    Nr,
    AmdFsr,
    IntelXess,
}

impl Pack {
    pub const ALL: [Self; 5] = [
        Self::SrFg,
        Self::Rr,
        Self::Nr,
        Self::AmdFsr,
        Self::IntelXess,
    ];
    pub const DLSS: [Self; 3] = [Self::SrFg, Self::Rr, Self::Nr];

    pub(crate) const fn dir(self) -> PackDir {
        match self {
            Self::SrFg | Self::Rr | Self::Nr => PackDir::Dlss,
            Self::AmdFsr => PackDir::Fsr,
            Self::IntelXess => PackDir::Xess,
        }
    }

    pub const fn subdir(self) -> &'static str {
        self.dir().subdir()
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SrFg => "NVIDIA DLSS SR+FG",
            Self::Rr => "NVIDIA DLSS Ray Reconstruction",
            Self::Nr => "NVIDIA DLSS 5 Neural Rendering",
            Self::AmdFsr => "AMD FSR 3.1/4 + FG",
            Self::IntelXess => "Intel XeSS 3.0.2",
        }
    }

    pub fn files(self) -> &'static [&'static str] {
        match self {
            Self::SrFg => &["nvngx_dlss.dll", "nvngx_dlssg.dll"],
            Self::Rr => &["nvngx_dlssd.dll"],
            Self::Nr => &["nvngx_dlssnr.dll"],
            Self::AmdFsr => &[
                "amd_fidelityfx_loader_dx12.dll",
                "amd_fidelityfx_upscaler_dx12.dll",
                "amd_fidelityfx_framegeneration_dx12.dll",
            ],
            Self::IntelXess => &["libxell.dll", "libxess.dll", "libxess_fg.dll"],
        }
    }

    pub fn matches(self, tag: &str, name: &str) -> bool {
        match self {
            Self::SrFg => {
                name == format!("PegasusVI-{tag}-optional-dlss-sr-fg.zip")
                    || name == format!("PegasusVI-{tag}-nvidia-dlss-sr-fg.zip")
            }
            Self::Rr => {
                name == format!("PegasusVI-{tag}-optional-dlss-rr.zip")
                    || name == format!("PegasusVI-{tag}-nvidia-dlss-rr.zip")
            }
            Self::Nr => name == format!("PegasusVI-{tag}-optional-dlss-nr.zip"),
            Self::AmdFsr => name == format!("PegasusVI-{tag}-optional-amd-fsr.zip"),
            Self::IntelXess => name == format!("PegasusVI-{tag}-optional-intel-xess.zip"),
        }
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstallReport {
    pub sr_fg: bool,
    pub rr: bool,
    pub nr: bool,
    pub amd_fsr: bool,
    pub intel_xess: bool,
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "Upscaler pack installation cancelled."
    );
    Ok(())
}

// Packs carry optional vendor upscaler DLLs, not the core. Accept only canonical stable tags in
// this launcher's major series, even if the API returns an unsorted list.
fn compatible(release: &ReleaseInfo) -> Option<SemVer> {
    let v = parse_semver(&release.tag_name)?;
    (!release.prerelease
        && v.major == parse_semver(pegasus_core::VERSION)?.major
        && release.tag_name == format!("v{}.{}.{}", v.major, v.minor, v.patch))
    .then_some(v)
}

fn latest(releases: &[ReleaseInfo]) -> Result<&ReleaseInfo> {
    let release = releases
        .iter()
        .filter_map(|release| {
            let version = compatible(release)?;
            release
                .assets
                .iter()
                .any(|asset| {
                    Pack::ALL
                        .iter()
                        .any(|kind| kind.matches(&release.tag_name, &asset.name))
                })
                .then_some((version, release))
        })
        .max_by_key(|(v, _)| *v)
        .map(|(_, r)| r)
        .context("No compatible stable upscaler packs have been published.")?;
    ensure!(
        releases
            .iter()
            .filter(|r| r.tag_name == release.tag_name)
            .count()
            == 1,
        "Duplicate release metadata."
    );
    Ok(release)
}

// Forgejo's and GitHub's browser routes use compiled-in official origins and
// owner/repository. Never derive these prefixes from the API response.
fn download_root() -> String {
    GTAHUB_API_RELEASES_URL.replacen("/api/v1/repos/", "/", 1)
}

fn github_download_root() -> String {
    GITHUB_API_RELEASES_URL.replacen("https://api.github.com/repos/", "https://github.com/", 1)
}

fn validate_asset(tag: &str, asset: &ReleaseAsset, max_bytes: u64) -> Result<()> {
    // tag and name have both passed exact allowlists. No alternate authorities,
    // percent-encoding, cross-tag assets, query strings, ports or fragments.
    let gtahub_url = format!("{}/download/{tag}/{}", download_root(), asset.name);
    let github_url = format!("{}/download/{tag}/{}", github_download_root(), asset.name);
    ensure!(
        asset.download_url == gtahub_url || asset.download_url == github_url,
        "Pack download does not match an official GTAHub or GitHub release URL."
    );
    ensure!(
        (1..=max_bytes).contains(&asset.size),
        "Invalid pack asset size."
    );
    Ok(())
}

pub(super) fn checksum<'a>(manifest: &'a str, asset_name: &str) -> Result<&'a str> {
    let mut found = None;
    for line in manifest
        .trim_start_matches('\u{feff}')
        .lines()
        .filter(|l| !l.is_empty())
    {
        let (hex, name) = line.split_once("  ").context("Malformed SHA256SUMS.txt.")?;
        ensure!(
            hex.len() == 64
                && hex.bytes().all(|b| b.is_ascii_hexdigit())
                && !name.is_empty()
                && name.trim() == name,
            "Malformed SHA256SUMS.txt."
        );
        if name.eq_ignore_ascii_case(asset_name) {
            ensure!(
                name == asset_name && found.is_none(),
                "Ambiguous pack checksum."
            );
            found = Some(hex);
        }
    }
    found.context("Missing exact pack checksum in SHA256SUMS.txt.")
}

struct HashingSink {
    file: File,
    hasher: Sha256Hasher,
    written: u64,
}

impl Write for HashingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write_all(buf)?;
        self.hasher.update(buf).map_err(io::Error::other)?;
        self.written = self.written.saturating_add(buf.len() as u64);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

struct PartFileCleanup(PathBuf);
impl Drop for PartFileCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

type Progress<'a> = dyn FnMut(&str, f32) + 'a;
#[cfg(test)]
type Fetch<'a> = dyn FnMut(&str, u64, &mut dyn FnMut(u64)) -> Result<Vec<u8>> + 'a;
type StreamFetch<'a> =
    dyn FnMut(&str, u64, &mut dyn Write, &mut dyn FnMut(u64)) -> Result<u64> + 'a;

fn network_stream(
    cancel: &AtomicBool,
) -> impl FnMut(&str, u64, &mut dyn Write, &mut dyn FnMut(u64)) -> Result<u64> + '_ {
    move |url, max_bytes, sink, progress| {
        check_cancel(cancel)?;
        let result = winhttp_get_stream(
            url,
            sink,
            RequestPolicy::Pinned { max_bytes },
            cancel,
            |got, _| progress(got),
        );
        check_cancel(cancel)?;
        result.context(
            "Official upscaler pack download failed. Check your connection or release availability.",
        )
    }
}

fn fetch_bytes_via_stream(
    fetch: &mut StreamFetch<'_>,
    url: &str,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let _ = fetch(url, max_bytes, &mut data, &mut |_| {})?;
    Ok(data)
}

#[derive(Clone, Copy)]
enum PackSelection<'a> {
    Kinds(&'a [Pack]),
    Asset {
        asset: &'a ReleaseAsset,
        expected_dest: Option<&'a Path>,
    },
}

/// Easy Setup entry point for installing one or more vendor upscaler packs.
/// Missing packs are never inferred from existing files.
pub fn install_packs(
    root: &Path,
    packs: &[Pack],
    cancel: &AtomicBool,
    mut progress: impl FnMut(&str, f32),
) -> Result<InstallReport> {
    install_streamed(
        root,
        None,
        PackSelection::Kinds(packs),
        cancel,
        &mut progress,
        &mut network_stream(cancel),
    )
    .map(|(report, _)| report)
}

/// Compatibility Easy Setup entry point installing available NVIDIA DLSS packs.
#[allow(dead_code)]
pub fn install_latest(
    root: &Path,
    cancel: &AtomicBool,
    progress: impl FnMut(&str, f32),
) -> Result<InstallReport> {
    install_packs(root, &Pack::DLSS, cancel, progress)
}

pub(super) fn install_one_with_releases(
    root: &Path,
    prefetched: Option<&[ReleaseInfo]>,
    asset: &ReleaseAsset,
    dest_root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(&str, f32),
) -> Result<DownloadApplyResult> {
    install_streamed(
        root,
        prefetched,
        PackSelection::Asset {
            asset,
            expected_dest: Some(dest_root),
        },
        cancel,
        &mut progress,
        &mut network_stream(cancel),
    )
    .map(|(_, single)| single)
}

#[cfg(test)]
fn install(
    root: &Path,
    single: Option<&ReleaseAsset>,
    cancel: &AtomicBool,
    progress: &mut Progress<'_>,
    fetch: &mut Fetch<'_>,
) -> Result<(InstallReport, DownloadApplyResult)> {
    let selection = match single {
        Some(asset) => PackSelection::Asset {
            asset,
            expected_dest: None,
        },
        None => PackSelection::Kinds(&Pack::DLSS),
    };
    install_selected_with_prefetched(root, None, selection, cancel, progress, fetch)
}

#[cfg(test)]
fn install_with_prefetched(
    root: &Path,
    prefetched: Option<&[ReleaseInfo]>,
    single: Option<&ReleaseAsset>,
    cancel: &AtomicBool,
    progress: &mut Progress<'_>,
    fetch: &mut Fetch<'_>,
) -> Result<(InstallReport, DownloadApplyResult)> {
    let selection = match single {
        Some(asset) => PackSelection::Asset {
            asset,
            expected_dest: None,
        },
        None => PackSelection::Kinds(&Pack::DLSS),
    };
    install_selected_with_prefetched(root, prefetched, selection, cancel, progress, fetch)
}

#[cfg(test)]
fn install_selected_with_prefetched(
    root: &Path,
    prefetched: Option<&[ReleaseInfo]>,
    selection: PackSelection<'_>,
    cancel: &AtomicBool,
    progress: &mut Progress<'_>,
    fetch: &mut Fetch<'_>,
) -> Result<(InstallReport, DownloadApplyResult)> {
    let mut adapter =
        |url: &str, max_bytes: u64, sink: &mut dyn Write, cb: &mut dyn FnMut(u64)| -> Result<u64> {
            let bytes = fetch(url, max_bytes, cb)?;
            sink.write_all(&bytes)?;
            Ok(bytes.len() as u64)
        };
    install_streamed(root, prefetched, selection, cancel, progress, &mut adapter)
}

fn fetch_releases_with_fallback(
    cancel: &AtomicBool,
    fetch: &mut StreamFetch<'_>,
) -> Result<Vec<ReleaseInfo>> {
    match fetch_bytes_via_stream(fetch, GTAHUB_API_RELEASES_URL, MAX_RELEASES) {
        Ok(data) => parse_forgejo_releases(std::str::from_utf8(&data)?)
            .context("Invalid release information."),
        Err(gtahub_err) => {
            check_cancel(cancel)?;
            let gh_data = fetch_bytes_via_stream(fetch, GITHUB_API_RELEASES_URL, MAX_RELEASES)
                .map_err(|gh_err| {
                    anyhow::anyhow!(
                        "Official release lookup failed on GTAHub ({gtahub_err}) and GitHub fallback ({gh_err})."
                    )
                })?;
            parse_forgejo_releases(std::str::from_utf8(&gh_data)?)
                .context("Invalid GitHub release information.")
        }
    }
}

fn collect_selected_packs<'a>(
    root: &Path,
    release: &'a ReleaseInfo,
    selection: PackSelection<'_>,
) -> Result<Vec<(Pack, &'a ReleaseAsset)>> {
    let tag = &release.tag_name;
    let mut selected = Vec::new();
    for kind in Pack::ALL {
        let mut matches = release.assets.iter().filter(|a| kind.matches(tag, &a.name));
        let Some(asset) = matches.next() else {
            continue;
        };
        ensure!(
            matches.next().is_none(),
            "Duplicate upscaler packs in release."
        );
        validate_asset(tag, asset, MAX_PACK)?;
        let include = match selection {
            PackSelection::Kinds(kinds) => kinds.contains(&kind),
            PackSelection::Asset {
                asset: single,
                expected_dest,
            } => {
                if single.name == asset.name && single.download_url == asset.download_url {
                    if let Some(dest) = expected_dest {
                        ensure!(
                            dest == root.join("bin").join(kind.subdir()),
                            "Invalid destination for {}",
                            kind.display_name()
                        );
                    }
                    true
                } else {
                    false
                }
            }
        };
        if include {
            selected.push((kind, asset));
        }
    }
    Ok(selected)
}

fn install_streamed(
    root: &Path,
    prefetched: Option<&[ReleaseInfo]>,
    selection: PackSelection<'_>,
    cancel: &AtomicBool,
    progress: &mut Progress<'_>,
    fetch: &mut StreamFetch<'_>,
) -> Result<(InstallReport, DownloadApplyResult)> {
    check_cancel(cancel)?;
    let fetched_storage;
    let gh_fallback_storage;
    let mut releases: &[ReleaseInfo] = match prefetched.filter(|r| !r.is_empty()) {
        Some(existing) => existing,
        None => {
            progress("Looking for official upscaler packs...", 0.01);
            fetched_storage = fetch_releases_with_fallback(cancel, fetch)?;
            &fetched_storage
        }
    };
    let mut release = latest(releases)?;
    let mut selected = collect_selected_packs(root, release, selection)?;

    // If GTAHub's latest release is missing a requested optional pack (for example XeSS),
    // transparently retry against the official GitHub Releases API before failing.
    if prefetched.is_none()
        && matches!(selection, PackSelection::Kinds(_))
        && selected.is_empty()
        && release
            .assets
            .iter()
            .any(|a| a.download_url.starts_with(&download_root()))
    {
        check_cancel(cancel)?;
        if let Ok(gh_data) = fetch_bytes_via_stream(fetch, GITHUB_API_RELEASES_URL, MAX_RELEASES)
            && let Ok(gh_text) = std::str::from_utf8(&gh_data)
            && let Ok(gh_releases) = parse_forgejo_releases(gh_text)
        {
            gh_fallback_storage = gh_releases;
            if let Ok(gh_latest) = latest(&gh_fallback_storage) {
                let gh_selected = collect_selected_packs(root, gh_latest, selection)?;
                if !gh_selected.is_empty() {
                    releases = &gh_fallback_storage;
                    release = latest(releases)?;
                    selected = collect_selected_packs(root, release, selection)?;
                }
            }
        }
    }

    let tag = &release.tag_name;
    let mut manifests = release.assets.iter().filter(|a| a.name == SUMS);
    let sums = manifests
        .next()
        .context("Missing SHA256SUMS.txt in release.")?;
    ensure!(
        manifests.next().is_none(),
        "Duplicate SHA256SUMS.txt in release."
    );
    validate_asset(tag, sums, MAX_SUMS)?;
    ensure!(
        !selected.is_empty(),
        "Selected upscaler pack unavailable in the latest release. Check for updates again."
    );

    check_cancel(cancel)?;
    progress("Reading SHA256SUMS.txt...", 0.05);
    let bytes = fetch_bytes_via_stream(fetch, &sums.download_url, sums.size)?;
    ensure!(
        bytes.len() as u64 == sums.size,
        "Incomplete SHA256SUMS.txt."
    );
    let manifest = std::str::from_utf8(&bytes).context("Invalid SHA256SUMS.txt.")?;
    let mut report = InstallReport::default();
    let mut last = None;

    let mut transactions: Vec<(PackDir, Transaction)> = Vec::new();
    for &(kind, _) in &selected {
        let dir = kind.dir();
        if !transactions.iter().any(|(d, _)| *d == dir) {
            let tx = Transaction::begin(root, dir).with_context(|| {
                format!(
                    "Unsafe, busy or inaccessible bin\\{} directory.",
                    dir.subdir()
                )
            })?;
            transactions.push((dir, tx));
        }
    }

    for (i, &(kind, asset)) in selected.iter().enumerate() {
        check_cancel(cancel)?;
        let expected = checksum(manifest, &asset.name)?;
        let fraction = |part: f32| 0.1 + 0.8 * (i as f32 + part) / selected.len() as f32;
        let dir = kind.dir();
        let Some((_, tx)) = transactions.iter_mut().find(|(d, _)| *d == dir) else {
            bail!("Missing staging transaction for bin\\{}", dir.subdir());
        };

        // Stream directly to a temp file in staging with running SHA-256 (avoids buffering 112+ MiB in RAM).
        let (part_path, part_file) = tx.create_download_part()?;
        let _part_cleanup = PartFileCleanup(part_path);
        let mut sink = HashingSink {
            file: part_file,
            hasher: Sha256Hasher::new()?,
            written: 0,
        };
        let dl_msg = format!("Downloading {}...", kind.display_name());
        fetch(&asset.download_url, asset.size, &mut sink, &mut |got| {
            progress(&dl_msg, fraction(0.8 * got as f32 / asset.size as f32));
        })?;
        check_cancel(cancel)?;
        let verify_msg = format!("Verifying {} archive...", kind.display_name());
        progress(&verify_msg, fraction(0.85));
        let HashingSink {
            mut file,
            hasher,
            written,
        } = sink;
        let sha256 = hasher.finalize_hex()?;
        ensure!(
            written == asset.size && sha256.eq_ignore_ascii_case(expected),
            "{} failed SHA-256 verification.",
            kind.display_name()
        );
        file.flush()?;
        file.seek(SeekFrom::Start(0))?;
        zip_extract::read_upscaler_pack_reader(
            &mut file,
            written,
            dir.zip_prefix(),
            kind.files(),
            dir.allow_flat_root(),
            cancel,
            |name, write_payload| {
                check_cancel(cancel)?;
                tx.stage_streaming(name, write_payload)
            },
        )
        .with_context(|| format!("Could not verify or stage {}.", kind.display_name()))?;
        drop(file);
        drop(_part_cleanup);
        match kind {
            Pack::SrFg => report.sr_fg = true,
            Pack::Rr => report.rr = true,
            Pack::Nr => report.nr = true,
            Pack::AmdFsr => report.amd_fsr = true,
            Pack::IntelXess => report.intel_xess = true,
        }
        last = Some(DownloadApplyResult {
            asset_name: asset.name.clone(),
            sha256,
            files_extracted: kind.files().len(),
            snapshot_id: None,
            self_updated: false,
        });
    }
    let last = last.context("No compatible upscaler packs.")?;
    progress("Installing verified upscaler files...", 0.93);
    check_cancel(cancel)?;
    for (_, tx) in transactions {
        tx.commit(cancel)?;
    }
    progress("Upscaler installation verified.", 1.0);
    Ok((report, last))
}

#[cfg(test)]
mod tests;

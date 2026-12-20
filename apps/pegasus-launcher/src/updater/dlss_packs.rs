//! Only invoked by an explicit pack install action. No general-purpose destinations,
//! self-update, snapshot restore, or invocation of the downloaded binaries.
mod transaction;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};

use super::{
    DownloadApplyResult, GTAHUB_API_RELEASES_URL, ReleaseAsset, ReleaseInfo, RequestPolicy, SemVer,
    parse_forgejo_releases, parse_semver, winhttp_get_stream,
};
use crate::crypto::sha256_bytes;
use crate::zip_extract;
use transaction::Transaction;

const SUMS: &str = "SHA256SUMS.txt";
pub(super) const MAX_RELEASES: u64 = 4 * 1024 * 1024;
const MAX_SUMS: u64 = 64 * 1024;
const MAX_PACK: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pack {
    SrFg,
    Rr,
    Nr,
}

impl Pack {
    const ALL: [Self; 3] = [Self::SrFg, Self::Rr, Self::Nr];

    fn files(self) -> &'static [&'static str] {
        match self {
            Self::SrFg => &["nvngx_dlss.dll", "nvngx_dlssg.dll"],
            Self::Rr => &["nvngx_dlssd.dll"],
            Self::Nr => &["nvngx_dlssnr.dll"],
        }
    }

    pub(super) fn matches(self, tag: &str, name: &str) -> bool {
        let suffix = match self {
            Self::SrFg => "sr-fg",
            Self::Rr => "rr",
            Self::Nr => "nr",
        };
        name == format!("PegasusVI-{tag}-optional-dlss-{suffix}.zip")
            || (self != Self::Nr && name == format!("PegasusVI-{tag}-nvidia-dlss-{suffix}.zip"))
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct InstallReport {
    pub sr_fg: bool,
    pub rr: bool,
    pub nr: bool,
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "DLSS installation cancelled."
    );
    Ok(())
}

// Packs carry NGX DLLs, not the core. Accept only canonical stable tags in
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
        .context("No compatible stable DLSS packs have been published.")?;
    ensure!(
        releases
            .iter()
            .filter(|r| r.tag_name == release.tag_name)
            .count()
            == 1,
        "Duplicate DLSS release metadata."
    );
    Ok(release)
}

// Forgejo's browser route uses the same origin and owner/repository as the
// compiled-in releases endpoint. Never derive this prefix from the response.
fn download_root() -> String {
    GTAHUB_API_RELEASES_URL.replacen("/api/v1/repos/", "/", 1)
}

fn validate_asset(tag: &str, asset: &ReleaseAsset, max_bytes: u64) -> Result<()> {
    // tag and name have both passed exact allowlists. No alternate authorities,
    // percent-encoding, cross-tag assets, query strings, ports or fragments.
    ensure!(
        asset.download_url == format!("{}/download/{tag}/{}", download_root(), asset.name),
        "DLSS download does not match the official release URL."
    );
    ensure!(
        (1..=max_bytes).contains(&asset.size),
        "Invalid DLSS asset size."
    );
    Ok(())
}

fn checksum<'a>(manifest: &'a str, asset_name: &str) -> Result<&'a str> {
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
                "Ambiguous DLSS checksum."
            );
            found = Some(hex);
        }
    }
    found.context("Missing exact DLSS checksum in SHA256SUMS.txt.")
}

type Progress<'a> = dyn FnMut(&str, f32) + 'a;
type Fetch<'a> = dyn FnMut(&str, u64, &mut dyn FnMut(u64)) -> Result<Vec<u8>> + 'a;

fn network(
    cancel: &AtomicBool,
) -> impl FnMut(&str, u64, &mut dyn FnMut(u64)) -> Result<Vec<u8>> + '_ {
    move |url, max_bytes, progress| {
        check_cancel(cancel)?;
        let mut data = Vec::new();
        let result = winhttp_get_stream(
            url,
            &mut data,
            RequestPolicy::Pinned { max_bytes },
            cancel,
            |got, _| progress(got),
        );
        check_cancel(cancel)?;
        result.context(
            "Official DLSS download failed. Check your connection or release availability.",
        )?;
        Ok(data)
    }
}

/// The only Easy Setup entry point. Missing packs are never inferred from existing files.
pub fn install_latest(
    root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(&str, f32),
) -> Result<InstallReport> {
    install(root, None, cancel, &mut progress, &mut network(cancel)).map(|(report, _)| report)
}

pub(super) fn install_one(
    root: &Path,
    asset: &ReleaseAsset,
    cancel: &AtomicBool,
    mut progress: impl FnMut(&str, f32),
) -> Result<DownloadApplyResult> {
    install(
        root,
        Some(asset),
        cancel,
        &mut progress,
        &mut network(cancel),
    )
    .map(|(_, single)| single)
}

fn install(
    root: &Path,
    single: Option<&ReleaseAsset>,
    cancel: &AtomicBool,
    progress: &mut Progress<'_>,
    fetch: &mut Fetch<'_>,
) -> Result<(InstallReport, DownloadApplyResult)> {
    check_cancel(cancel)?;
    progress("Looking for official DLSS packs...", 0.01);
    let data = fetch(GTAHUB_API_RELEASES_URL, MAX_RELEASES, &mut |_| {})?;
    let releases = parse_forgejo_releases(std::str::from_utf8(&data)?)
        .context("Invalid DLSS release information.")?;
    let release = latest(&releases)?;
    let tag = &release.tag_name;
    let mut manifests = release.assets.iter().filter(|a| a.name == SUMS);
    let sums = manifests
        .next()
        .context("Missing SHA256SUMS.txt in DLSS release.")?;
    ensure!(
        manifests.next().is_none(),
        "Duplicate SHA256SUMS.txt in DLSS release."
    );
    validate_asset(tag, sums, MAX_SUMS)?;

    let mut selected = Vec::new();
    for kind in Pack::ALL {
        let mut matches = release.assets.iter().filter(|a| kind.matches(tag, &a.name));
        let Some(asset) = matches.next() else {
            continue;
        };
        ensure!(matches.next().is_none(), "Duplicate DLSS packs in release.");
        validate_asset(tag, asset, MAX_PACK)?;
        if single.is_none_or(|s| s.name == asset.name && s.download_url == asset.download_url) {
            selected.push((kind, asset));
        }
    }
    ensure!(
        !selected.is_empty(),
        "DLSS pack unavailable. Check for updates again."
    );

    check_cancel(cancel)?;
    progress("Reading SHA256SUMS.txt...", 0.05);
    let bytes = fetch(&sums.download_url, sums.size, &mut |_| {})?;
    ensure!(
        bytes.len() as u64 == sums.size,
        "Incomplete SHA256SUMS.txt."
    );
    let manifest = std::str::from_utf8(&bytes).context("Invalid SHA256SUMS.txt.")?;
    let mut report = InstallReport::default();
    let mut last = None;
    let mut tx =
        Transaction::begin(root).context("Unsafe, busy or inaccessible DLSS directory.")?;
    for (i, &(kind, asset)) in selected.iter().enumerate() {
        check_cancel(cancel)?;
        let expected = checksum(manifest, &asset.name)?;
        let fraction = |part: f32| 0.1 + 0.8 * (i as f32 + part) / selected.len() as f32;
        let archive = fetch(&asset.download_url, asset.size, &mut |got| {
            progress(
                "Downloading DLSS...",
                fraction(0.8 * got as f32 / asset.size as f32),
            );
        })?;
        check_cancel(cancel)?;
        progress("Verifying DLSS archive...", fraction(0.85));
        let sha256 = sha256_bytes(&archive)?;
        ensure!(
            archive.len() as u64 == asset.size && sha256.eq_ignore_ascii_case(expected),
            "DLSS pack failed SHA-256 verification."
        );
        zip_extract::read_dlss_pack(&archive, kind.files(), |name, dll| {
            check_cancel(cancel)?;
            tx.stage(name, dll)
        })
        .context("Could not verify or stage the DLSS payload.")?;
        match kind {
            Pack::SrFg => report.sr_fg = true,
            Pack::Rr => report.rr = true,
            Pack::Nr => report.nr = true,
        }
        last = Some(DownloadApplyResult {
            asset_name: asset.name.clone(),
            sha256,
            files_extracted: kind.files().len(),
            snapshot_id: None,
            self_updated: false,
        });
    }
    let last = last.context("No compatible DLSS packs.")?;
    progress("Installing verified DLSS files...", 0.93);
    check_cancel(cancel)?;
    tx.commit(cancel)?;
    progress("DLSS installation verified.", 1.0);
    Ok((report, last))
}

#[cfg(test)]
mod tests;

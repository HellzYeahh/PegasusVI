use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::crypto::{sha256_bytes, sha256_file};
use crate::zip_extract::tests::build_test_zip;

fn current_major() -> u32 {
    parse_semver(pegasus_core::VERSION)
        .expect("pegasus_core::VERSION must be valid SemVer")
        .major
}

fn test_tag() -> String {
    format!("v{}.1.0", current_major())
}

fn pack_asset(suffix: &str) -> String {
    format!("PegasusVI-{}-{suffix}", test_tag())
}

fn sr_zip() -> String {
    pack_asset("optional-dlss-sr-fg.zip")
}

fn rr_zip() -> String {
    pack_asset("optional-dlss-rr.zip")
}

fn nr_zip() -> String {
    pack_asset("optional-dlss-nr.zip")
}

fn fsr_zip() -> String {
    pack_asset("optional-amd-fsr.zip")
}

fn xess_zip() -> String {
    pack_asset("optional-intel-xess.zip")
}

fn core_zip() -> String {
    pack_asset("core-win64-portable.zip")
}

const README: &str = "bin/dlss/README.txt";

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "launcher-packs-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::create_dir(path.join("bin")).unwrap();
        Self(path)
    }

    fn dest(&self) -> PathBuf {
        self.dest_dir(PackDir::Dlss)
    }

    fn dest_dir(&self, dir: PackDir) -> PathBuf {
        self.0.join("bin").join(dir.subdir())
    }

    fn contents(&self) -> Vec<String> {
        let mut paths = walkdir::WalkDir::new(&self.0)
            .min_depth(1)
            .into_iter()
            .map(|item| {
                item.unwrap()
                    .path()
                    .strip_prefix(&self.0)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect::<Vec<_>>();
        paths.sort();
        paths
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        assert_eq!(
            self.0.canonicalize().unwrap().parent().unwrap(),
            std::env::temp_dir().canonicalize().unwrap()
        );
        for item in walkdir::WalkDir::new(&self.0).contents_first(true) {
            let item = item.unwrap();
            let meta = fs::symlink_metadata(item.path()).unwrap();
            assert!(!crate::runtime::path_is_unsafe_reparse(item.path(), &meta));
            if meta.is_file() {
                fs::remove_file(item.path()).unwrap();
            } else {
                fs::remove_dir(item.path()).unwrap();
            }
        }
    }
}

// Minimal header bytes. No executable code, mapping or calls into a DLL.
fn fake_dll(id: u8) -> Vec<u8> {
    let mut data = vec![0; 512];
    data[..2].copy_from_slice(b"MZ");
    data[60] = 64;
    data[64..68].copy_from_slice(b"PE\0\0");
    data[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
    data[70] = 1;
    data[84] = 240;
    data[86..88].copy_from_slice(&0x2002u16.to_le_bytes());
    data[88..90].copy_from_slice(&0x20bu16.to_le_bytes());
    data[511] = id;
    data
}

fn pack(kind: Pack) -> Vec<u8> {
    let prefix = format!("bin/{}/", kind.subdir());
    let readme = format!("{prefix}README.txt");
    let files = kind
        .files()
        .iter()
        .enumerate()
        .map(|(i, name)| (format!("{prefix}{name}"), fake_dll(i as u8)))
        .collect::<Vec<_>>();
    let mut entries = vec![(readme.as_str(), &b"fixture"[..], false)];
    entries.extend(
        files
            .iter()
            .map(|(n, bytes)| (n.as_str(), bytes.as_slice(), true)),
    );
    build_test_zip(&entries)
}

fn flat_pack(kind: Pack, include_readme: bool) -> Vec<u8> {
    let files = kind
        .files()
        .iter()
        .enumerate()
        .map(|(i, &name)| (name, fake_dll((i + 10) as u8)))
        .collect::<Vec<_>>();
    let mut entries: Vec<(&str, &[u8], bool)> = Vec::new();
    if include_readme {
        entries.push(("README.txt", &b"flat-readme"[..], false));
    }
    entries.extend(files.iter().map(|(n, bytes)| (*n, bytes.as_slice(), true)));
    build_test_zip(&entries)
}

fn release(tag: &str, assets: &[(&str, usize)]) -> String {
    let root = download_root();
    let assets = assets.iter().map(|(name, size)| format!(
        r#"{{"name":"{name}","size":{size},"browser_download_url":"{root}/download/{tag}/{name}"}}"#
    )).collect::<Vec<_>>().join(",");
    format!(r#"{{"tag_name":"{tag}","draft":false,"prerelease":false,"assets":[{assets}]}}"#)
}

// The fixture transport has no network fallback. Unknown URLs (including any
// attempt to fetch the portable archive or unrelated release) panic immediately.
struct Fixture {
    tag: String,
    api: String,
    assets: HashMap<String, Vec<u8>>,
}

impl Fixture {
    fn new(assets: HashMap<String, Vec<u8>>) -> Self {
        Self::for_tag(&test_tag(), assets)
    }

    fn for_tag(tag: &str, mut assets: HashMap<String, Vec<u8>>) -> Self {
        if !assets.contains_key(SUMS) {
            let sums = assets
                .iter()
                .map(|(name, bytes)| format!("{}  {name}\r\n", sha256_bytes(bytes).unwrap()))
                .collect::<String>();
            assets.insert(SUMS.to_owned(), sums.into_bytes());
        }
        let core_name = format!("PegasusVI-{tag}-core-win64-portable.zip");
        let mut names = assets
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.len()))
            .collect::<Vec<_>>();
        names.push((core_name.as_str(), 100));
        Self {
            tag: tag.to_owned(),
            api: format!("[{}]", release(tag, &names)),
            assets,
        }
    }

    fn run(
        &mut self,
        root: &Temp,
        single: Option<&ReleaseAsset>,
        progress: &mut Progress<'_>,
    ) -> Result<(InstallReport, DownloadApplyResult)> {
        let selection = match single {
            Some(asset) => PackSelection::Asset {
                asset,
                expected_dest: None,
            },
            None => PackSelection::Kinds(&Pack::DLSS),
        };
        self.run_selection(root, selection, progress)
    }

    fn run_selection(
        &mut self,
        root: &Temp,
        selection: PackSelection<'_>,
        progress: &mut Progress<'_>,
    ) -> Result<(InstallReport, DownloadApplyResult)> {
        let mut last = 0.0;
        let mut api_called = false;
        let prefix = format!("{}/download/{}/", download_root(), self.tag);
        let result = install_selected_with_prefetched(
            &root.0,
            None,
            selection,
            &AtomicBool::new(false),
            &mut |s, f| {
                assert!((last..=1.0).contains(&f));
                last = f;
                progress(s, f);
            },
            &mut |url, limit, cb| {
                if url == GTAHUB_API_RELEASES_URL {
                    assert!(!api_called);
                    api_called = true;
                    return Ok(self.api.as_bytes().to_vec());
                }
                let name = url.strip_prefix(&prefix).unwrap();
                let data = self.assets.remove(name).expect("unexpected request");
                assert_eq!(data.len() as u64, limit);
                cb(limit);
                Ok(data)
            },
        );
        if result.is_ok() {
            assert_eq!(last, 1.0);
        }
        result
    }
}

#[test]
fn installs_exact_set_in_one_click_and_preserves_unrelated_files() {
    let root = Temp::new();
    fs::write(root.0.join("bin/pegasus.exe"), b"unchanged").unwrap();
    fs::create_dir(root.dest()).unwrap();
    fs::write(root.0.join(README), b"keep").unwrap();
    let mut fx = Fixture::new(HashMap::from([
        (sr_zip(), pack(Pack::SrFg)),
        (rr_zip(), pack(Pack::Rr)),
        (nr_zip(), pack(Pack::Nr)),
    ]));
    let (report, _) = fx.run(&root, None, &mut |_, _| {}).unwrap();
    assert_eq!(
        report,
        InstallReport {
            sr_fg: true,
            rr: true,
            nr: true,
            amd_fsr: false,
            intel_xess: false,
        }
    );
    assert!(fx.assets.is_empty());
    assert_eq!(
        root.contents(),
        [
            "bin",
            "bin/dlss",
            README,
            "bin/dlss/nvngx_dlss.dll",
            "bin/dlss/nvngx_dlssd.dll",
            "bin/dlss/nvngx_dlssg.dll",
            "bin/dlss/nvngx_dlssnr.dll",
            "bin/pegasus.exe"
        ]
    );
    assert_eq!(fs::read(root.0.join(README)).unwrap(), b"keep");
    assert_eq!(
        fs::read(root.0.join("bin/pegasus.exe")).unwrap(),
        b"unchanged"
    );
    assert_eq!(
        fs::read(root.dest().join("nvngx_dlssg.dll")).unwrap(),
        fake_dll(1)
    );
}

#[test]
fn stable_same_major_exact_names_only_and_no_cross_release_mix() {
    let m = current_major();
    let legacy_tag = format!("v{m}.0.0");
    let legacy_sr = format!("PegasusVI-{legacy_tag}-nvidia-dlss-sr-fg.zip");
    let legacy_rr = format!("PegasusVI-{legacy_tag}-nvidia-dlss-rr.zip");
    let legacy = release(&legacy_tag, &[(&legacy_sr, 100), (&legacy_rr, 100)]);
    let newer_patch = format!("v{m}.0.1");
    let nr_patch = format!("PegasusVI-{newer_patch}-optional-dlss-nr.zip");
    let mut items = vec![legacy, release(&newer_patch, &[(&nr_patch, 100)])];
    for tag in [
        format!("v{}.8.0", m.saturating_sub(1)),
        format!("v{}.0.0", m + 1),
        format!("v{m}.11.0-beta"),
        format!("v{m}.11.0+build"),
        format!("v{m}.13.0.0"),
        format!("v{m}.012.0"),
    ] {
        let asset = format!("PegasusVI-{tag}-optional-dlss-rr.zip");
        items.push(release(&tag, &[(&asset, 100)]));
    }
    let newer_tag = format!("v{m}.10.0");
    let newer_rr = format!("PegasusVI-{newer_tag}-optional-dlss-rr.zip");
    let newer = release(&newer_tag, &[(&newer_rr, 100)]);
    items.push(newer.replace("draft\":false", "draft\":true"));
    items.push(newer.replace("prerelease\":false", "prerelease\":true"));
    let wrong_tag = format!("v{m}.20.0");
    let core = core_zip();
    let rr = rr_zip();
    items.push(release(
        &wrong_tag,
        &[(&core, 100), (&rr, 100), ("other-dlss.zip", 1)],
    ));
    let list = parse_forgejo_releases(&format!("[{}]", items.join(","))).unwrap();
    assert!(list[0].dlss_srfg_asset().is_some() && list[0].dlss_rr_asset().is_some());
    let chosen = latest(&list).unwrap();
    assert_eq!(chosen.tag_name, newer_patch);
    assert!(chosen.dlss_srfg_asset().is_none() && chosen.dlss_rr_asset().is_none());
    assert!(latest(&list[2..]).is_err());
}

#[test]
fn single_pack_action_never_fetches_core_or_another_pack() {
    let root = Temp::new();
    let sr = sr_zip();
    let mut fx = Fixture::new(HashMap::from([
        (rr_zip(), pack(Pack::Rr)),
        (sr.clone(), pack(Pack::SrFg)),
    ]));
    let release = parse_forgejo_releases(&fx.api).unwrap().remove(0);
    let (report, info) = fx
        .run(&root, release.dlss_rr_asset(), &mut |_, _| {})
        .unwrap();
    assert!(!report.sr_fg && report.rr && !report.nr);
    assert_eq!(info.files_extracted, 1);
    assert!(!info.self_updated && info.snapshot_id.is_none());
    assert!(fx.assets.contains_key(&sr));
    assert!(
        fx.run(&root, release.core_zip_asset(), &mut |_, _| {})
            .is_err()
    );
}

#[test]
fn ambiguous_assets_and_invalid_sizes_fail_before_download() {
    let root = Temp::new();
    let tag = test_tag();
    let rr = rr_zip();
    let core = core_zip();
    let alias = pack_asset("nvidia-dlss-rr.zip");
    for entries in [
        vec![(rr.as_str(), 1), (SUMS, 1), (SUMS, 2)],
        vec![(rr.as_str(), 1), (alias.as_str(), 1), (SUMS, 1)],
        vec![(rr.as_str(), 0), (SUMS, 1)],
        vec![(rr.as_str(), MAX_PACK as usize + 1), (SUMS, 1)],
        vec![(rr.as_str(), 1), (SUMS, MAX_SUMS as usize + 1)],
        vec![(core.as_str(), 1), (SUMS, 1)],
    ] {
        let mut fx = Fixture {
            tag: tag.clone(),
            api: format!("[{}]", release(&tag, &entries)),
            assets: HashMap::new(),
        };
        assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
    }
    assert_eq!(root.contents(), ["bin"]);
}

#[test]
fn rejects_noncanonical_urls_for_both_manifest_and_pack() {
    let root = Temp::new();
    let tag = test_tag();
    let rr = rr_zip();
    for name in [SUMS, rr.as_str()] {
        for url in [
            "http://git.gtahub.st",
            "https://git.gtahub.st.evil.invalid",
            "https://git.gtahub.st@evil.invalid",
            "https://git.gtahub.st:444",
            "https://git.gtahub.st/other/repo",
            "https://git.gtahub.st/%2e%2e",
        ] {
            let mut fx = Fixture::new(HashMap::from([(rr.clone(), pack(Pack::Rr))]));
            let canonical = format!("{}/download/{tag}/{name}", download_root());
            fx.api = fx
                .api
                .replace(&canonical, &format!("{url}/releases/download/{tag}/{name}"));
            assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
            assert_eq!(fx.assets.len(), 2);
        }
    }
    assert_eq!(root.contents(), ["bin"]);
}

#[test]
fn checksum_is_exact_unique_mandatory_and_cannot_come_from_release_notes() {
    let hash = "a".repeat(64);
    let sr = sr_zip();
    let rr = rr_zip();
    for line in [
        format!("{hash}  folder/{sr}"),
        format!("{hash}  {sr}.bak"),
        format!("{hash}  {}", sr.to_ascii_lowercase()),
        format!("{hash}  {sr}\n{hash}  {sr}"),
        format!("{hash}0  {sr}"),
        format!("{hash} {sr}"),
    ] {
        assert!(checksum(&line, &sr).is_err());
    }
    let root = Temp::new();
    let mut fx = Fixture::new(HashMap::from([(rr.clone(), pack(Pack::Rr))]));
    fx.api = fx.api.replace(SUMS, "other.txt").replace(
        "\"tag_name\"",
        &format!(r#""body":"{hash}  {rr}","tag_name""#),
    );
    assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
    assert_eq!(fx.assets.len(), 2);
}

#[test]
fn tampered_download_and_cancel_before_fetch_leave_nothing_installed() {
    let root = Temp::new();
    let rr = rr_zip();
    let mut fx = Fixture::new(HashMap::from([
        (sr_zip(), pack(Pack::SrFg)),
        (rr.clone(), pack(Pack::Rr)),
    ]));
    fx.assets.get_mut(&rr).unwrap()[30] ^= 1;
    let err = fx.run(&root, None, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("SHA-256"));
    assert!(
        install(
            &root.0,
            None,
            &AtomicBool::new(true),
            &mut |_, _| panic!(),
            &mut |_, _, _| panic!()
        )
        .is_err()
    );
    assert_eq!(root.contents(), ["bin"]);
}

#[test]
fn staged_tamper_after_first_publish_rolls_back_overwrites_and_new_files() {
    let root = Temp::new();
    fs::create_dir(root.dest()).unwrap();
    let old = root.dest().join("nvngx_dlss.dll");
    fs::write(&old, b"original").unwrap();
    let mut fx = Fixture::new(HashMap::from([
        (sr_zip(), pack(Pack::SrFg)),
        (rr_zip(), pack(Pack::Rr)),
    ]));
    let error = fx
        .run(&root, None, &mut |_, f| {
            if f == 0.93 {
                fs::write(
                    root.dest().join(".pegasus-install/nvngx_dlssd.dll"),
                    fake_dll(99),
                )
                .unwrap();
            }
        })
        .unwrap_err();
    assert!(error.to_string().contains("Previous files restored"));
    assert_eq!(fs::read(&old).unwrap(), b"original");
    assert_eq!(
        root.contents(),
        ["bin", "bin/dlss", "bin/dlss/nvngx_dlss.dll"]
    );
}

#[test]
fn locked_second_dll_rolls_back_and_retry_succeeds() {
    use std::os::windows::fs::OpenOptionsExt;
    let root = Temp::new();
    fs::create_dir(root.dest()).unwrap();
    let sr = root.dest().join("nvngx_dlss.dll");
    let fg = root.dest().join("nvngx_dlssg.dll");
    fs::write(&sr, b"old sr").unwrap();
    fs::write(&fg, b"old fg").unwrap();
    let lock = fs::File::options()
        .read(true)
        .share_mode(1)
        .open(&fg)
        .unwrap();
    let fixture = || Fixture::new(HashMap::from([(sr_zip(), pack(Pack::SrFg))]));
    assert!(fixture().run(&root, None, &mut |_, _| {}).is_err());
    assert_eq!(fs::read(&sr).unwrap(), b"old sr");
    assert_eq!(fs::read(&fg).unwrap(), b"old fg");
    drop(lock);
    let (report, _) = fixture().run(&root, None, &mut |_, _| {}).unwrap();
    assert!(report.sr_fg && !report.rr && !report.nr);
    assert_eq!(fs::read(&sr).unwrap(), fake_dll(0));
    assert_eq!(fs::read(&fg).unwrap(), fake_dll(1));
    assert_eq!(root.contents().len(), 4);
}

#[test]
fn cancel_after_staging_preserves_old_files() {
    let root = Temp::new();
    fs::create_dir(root.dest()).unwrap();
    let path = root.dest().join("nvngx_dlssd.dll");
    fs::write(&path, b"old").unwrap();
    let mut tx = Transaction::begin(&root.0, PackDir::Dlss).unwrap();
    assert!(Transaction::begin(&root.0, PackDir::Dlss).is_err());
    tx.stage("nvngx_dlssd.dll", &fake_dll(1)).unwrap();
    assert!(tx.commit(&AtomicBool::new(true)).is_err());
    assert_eq!(fs::read(path).unwrap(), b"old");
    assert_eq!(root.contents().len(), 3);
}

#[test]
fn rejects_foreign_destinations_and_unexpected_files() {
    let root = Temp::new();
    assert!(Transaction::begin(Path::new("relative"), PackDir::Dlss).is_err());
    assert!(Transaction::begin(&root.0.join("bin/.."), PackDir::Dlss).is_err());
    fs::create_dir(root.dest()).unwrap();
    let unknown = root.dest().join("proxy.dll");
    fs::write(&unknown, b"unexpected").unwrap();
    assert!(Transaction::begin(&root.0, PackDir::Dlss).is_err());
}

#[test]
fn recovers_orphaned_staging_dir_and_restores_missing_dll_from_old_backup() {
    let root = Temp::new();
    let dest = root.dest();
    let staging = dest.join(".pegasus-install");
    fs::create_dir_all(&staging).unwrap();
    // Simulate crash mid-publish: live nvngx_dlss.dll missing, backup .old present,
    // stale staged nvngx_dlssg.dll and .download.part left behind.
    fs::write(staging.join("nvngx_dlss.dll.old"), b"recovered-sr").unwrap();
    fs::write(staging.join("nvngx_dlssg.dll"), b"partial-fg").unwrap();
    fs::write(staging.join(".download.part"), b"partial-zip").unwrap();
    fs::write(dest.join("nvngx_dlssd.dll"), b"live-rr").unwrap();
    fs::write(staging.join("nvngx_dlssd.dll.old"), b"stale-rr-old").unwrap();

    // Begin cleanly recovers backup, strips orphan dir, and allows a fresh transaction.
    let tx = Transaction::begin(&root.0, PackDir::Dlss).unwrap();
    drop(tx);
    assert_eq!(
        fs::read(dest.join("nvngx_dlss.dll")).unwrap(),
        b"recovered-sr"
    );
    assert_eq!(fs::read(dest.join("nvngx_dlssd.dll")).unwrap(), b"live-rr");
    assert!(!dest.join("nvngx_dlssg.dll").exists());
    assert!(!staging.exists());
}

#[test]
fn destination_validation_is_case_insensitive_and_ignores_explorer_metadata() {
    let root = Temp::new();
    let dest = root.dest();
    fs::create_dir(&dest).unwrap();
    fs::write(dest.join("README.TXT"), b"readme").unwrap();
    fs::write(dest.join("NVNGX_DLSS.DLL"), b"upper-sr").unwrap();
    fs::write(dest.join("desktop.ini"), b"[.ShellClassInfo]").unwrap();
    fs::write(dest.join("Thumbs.db"), b"thumbcache").unwrap();

    let mut fx = Fixture::new(HashMap::from([(rr_zip(), pack(Pack::Rr))]));
    let (report, _) = fx.run(&root, None, &mut |_, _| {}).unwrap();
    assert!(report.rr);
    assert!(dest.join("nvngx_dlssd.dll").is_file());
    assert!(dest.join("desktop.ini").is_file());
    assert!(dest.join("Thumbs.db").is_file());
}

#[test]
fn falls_back_to_github_releases_when_gtahub_is_unavailable_and_reuses_prefetched() {
    let root = Temp::new();
    let tag = test_tag();
    let rr = rr_zip();
    let rr_bytes = pack(Pack::Rr);
    let sums = format!("{}  {rr}\r\n", sha256_bytes(&rr_bytes).unwrap());
    let gh_root = github_download_root();
    let gh_api = format!(
        r#"[{{"tag_name":"{tag}","draft":false,"prerelease":false,"assets":[{{"name":"{rr}","size":{},"browser_download_url":"{gh_root}/download/{tag}/{rr}"}},{{"name":"{SUMS}","size":{},"browser_download_url":"{gh_root}/download/{tag}/{SUMS}"}}]}}]"#,
        rr_bytes.len(),
        sums.len(),
    );
    let mut gtahub_tried = false;
    let mut github_tried = false;
    let (report, _) = install(
        &root.0,
        None,
        &AtomicBool::new(false),
        &mut |_, _| {},
        &mut |url, _, cb| {
            if url == GTAHUB_API_RELEASES_URL {
                gtahub_tried = true;
                anyhow::bail!("GTAHub unreachable");
            }
            if url == GITHUB_API_RELEASES_URL {
                github_tried = true;
                return Ok(gh_api.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{tag}/{SUMS}") {
                return Ok(sums.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{tag}/{rr}") {
                cb(rr_bytes.len() as u64);
                return Ok(rr_bytes.clone());
            }
            panic!("unexpected url {url}");
        },
    )
    .unwrap();
    assert!(gtahub_tried && github_tried && report.rr);

    // Prefetched releases must skip querying both API endpoints.
    let parsed = parse_forgejo_releases(&gh_api).unwrap();
    let asset = parsed[0].dlss_rr_asset().unwrap().clone();
    let (report2, _) = install_with_prefetched(
        &root.0,
        Some(&parsed),
        Some(&asset),
        &AtomicBool::new(false),
        &mut |_, _| {},
        &mut |url, _, cb| {
            assert_ne!(url, GTAHUB_API_RELEASES_URL);
            assert_ne!(url, GITHUB_API_RELEASES_URL);
            if url == format!("{gh_root}/download/{tag}/{SUMS}") {
                return Ok(sums.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{tag}/{rr}") {
                cb(rr_bytes.len() as u64);
                return Ok(rr_bytes.clone());
            }
            panic!("unexpected url {url}");
        },
    )
    .unwrap();
    assert!(report2.rr);
}

#[test]
#[ignore = "requires permission to create Windows hard links in the test directory"]
fn rejects_hard_linked_dll() {
    let root = Temp::new();
    fs::create_dir(root.dest()).unwrap();
    let target = root.0.join("other.dat");
    fs::write(&target, b"other").unwrap();
    fs::hard_link(&target, root.dest().join("nvngx_dlss.dll")).unwrap();
    assert!(Transaction::begin(&root.0, PackDir::Dlss).is_err());
    assert_eq!(fs::read(target).unwrap(), b"other");
}

#[test]
#[ignore = "requires permission to create Windows symlinks in the test directory"]
fn rejects_reparse_points_in_dest_and_ancestors() {
    let root = Temp::new();
    let real = root.0.join("actual");
    fs::create_dir(&real).unwrap();
    std::os::windows::fs::symlink_dir(&real, root.dest()).unwrap();
    let refused = Transaction::begin(&root.0, PackDir::Dlss).is_err();
    fs::remove_dir(root.dest()).unwrap();
    assert!(refused);
    assert_eq!(fs::read_dir(&real).unwrap().count(), 0);

    let alias = root.0.join("alias");
    fs::create_dir(real.join("bin")).unwrap();
    std::os::windows::fs::symlink_dir(&real, &alias).unwrap();
    let refused = Transaction::begin(&alias, PackDir::Dlss).is_err();
    fs::remove_dir(alias).unwrap();
    assert!(refused);
    assert!(!real.join("bin/dlss").exists());
}

#[test]
fn rejects_unexpected_archive_members_and_non_dll_payloads() {
    let valid = fake_dll(0);
    let rr = "bin/dlss/nvngx_dlssd.dll";
    for bad in [
        "../nvngx_dlssd.dll",
        "bin/dlss/../pegasus.exe",
        "nvngx_dlssd.dll",
        "bin/dlss/nvngx_dlss.dll",
        "bin/dlss/NVNGX_DLSSD.DLL",
        "bin/dlss/nvngx_dlssd.dll:stream",
        "bin/dlss/nvngx_dlssd.dll.",
        "bin/dlss/extra.dll",
        "bin/dlss//nvngx_dlssd.dll",
        README,
    ] {
        let zip = build_test_zip(&[(README, b"x", false), (bad, &valid, false)]);
        assert!(zip_extract::read_dlss_pack(&zip, Pack::Rr.files(), |_, _| Ok(())).is_err());
    }
    for zip in [
        build_test_zip(&[(README, b"x", false), (rr, b"not a DLL", false)]),
        build_test_zip(&[(rr, &valid, false), (rr, &valid, false)]),
        build_test_zip(&[(rr, &valid, false)]),
        build_test_zip(&[
            (README, b"x", false),
            (rr, &valid, false),
            ("bin/pegasus.exe", &valid, false),
        ]),
    ] {
        assert!(zip_extract::read_dlss_pack(&zip, Pack::Rr.files(), |_, _| Ok(())).is_err());
    }
}

#[test]
fn rejects_crc_mismatch_oversized_encrypted_linked_or_inconsistent_entries() {
    let zip = pack(Pack::Rr);
    let start = zip.windows(4).position(|b| b == b"PK\x01\x02").unwrap();
    for offsets in [
        vec![30],
        vec![30 + README.len()],
        vec![6, start + 8],
        vec![start + 39],
        vec![start + 41],
        vec![25, start + 27],
        vec![start + 42],
    ] {
        let mut bad = zip.clone();
        for i in offsets {
            bad[i] ^= 0xff;
        }
        assert!(zip_extract::read_dlss_pack(&bad, Pack::Rr.files(), |_, _| Ok(())).is_err());
    }
}

#[test]
fn installs_amd_fsr_and_intel_xess_prefixed_and_flat_with_fail_closed_security() {
    let valid = fake_dll(7);

    // 1. Prefixed bin/fsr/ and bin/xess/ install atomically into their exact directories.
    let root = Temp::new();
    let fsr = fsr_zip();
    let xess = xess_zip();
    let mut fx = Fixture::new(HashMap::from([
        (fsr.clone(), pack(Pack::AmdFsr)),
        (xess.clone(), pack(Pack::IntelXess)),
    ]));
    let (rep_fsr, info_fsr) = fx
        .run_selection(&root, PackSelection::Kinds(&[Pack::AmdFsr]), &mut |_, _| {})
        .unwrap();
    assert!(rep_fsr.amd_fsr && !rep_fsr.intel_xess && !rep_fsr.sr_fg);
    assert_eq!(info_fsr.files_extracted, 3);
    assert!(fx.assets.contains_key(&xess));

    let mut fx_xess = Fixture::new(HashMap::from([
        (fsr.clone(), pack(Pack::AmdFsr)),
        (xess.clone(), pack(Pack::IntelXess)),
    ]));
    let (rep_xess, info_xess) = fx_xess
        .run_selection(
            &root,
            PackSelection::Kinds(&[Pack::IntelXess]),
            &mut |_, _| {},
        )
        .unwrap();
    assert!(rep_xess.intel_xess && !rep_xess.amd_fsr);
    assert!(fx_xess.assets.contains_key(&fsr));
    assert_eq!(info_xess.files_extracted, 3);
    assert_eq!(
        root.contents(),
        [
            "bin",
            "bin/fsr",
            "bin/fsr/amd_fidelityfx_framegeneration_dx12.dll",
            "bin/fsr/amd_fidelityfx_loader_dx12.dll",
            "bin/fsr/amd_fidelityfx_upscaler_dx12.dll",
            "bin/xess",
            "bin/xess/libxell.dll",
            "bin/xess/libxess.dll",
            "bin/xess/libxess_fg.dll",
        ]
    );

    // 2. Flat root DLL archives (with and without README.txt) work for FSR and XeSS.
    for include_readme in [false, true] {
        let flat_root = Temp::new();
        let mut flat_fx = Fixture::new(HashMap::from([
            (fsr.clone(), flat_pack(Pack::AmdFsr, include_readme)),
            (xess.clone(), flat_pack(Pack::IntelXess, include_readme)),
        ]));
        let (rep, _) = flat_fx
            .run_selection(
                &flat_root,
                PackSelection::Kinds(&[Pack::AmdFsr, Pack::IntelXess]),
                &mut |_, _| {},
            )
            .unwrap();
        assert!(rep.amd_fsr && rep.intel_xess);
        assert_eq!(
            fs::read(
                flat_root
                    .dest_dir(PackDir::Fsr)
                    .join("amd_fidelityfx_loader_dx12.dll")
            )
            .unwrap(),
            fake_dll(10)
        );
        assert_eq!(
            fs::read(flat_root.dest_dir(PackDir::Xess).join("libxell.dll")).unwrap(),
            fake_dll(10)
        );
    }

    // 3. Tampered SHA-256 on FSR or XeSS leaves destination untouched.
    let bad_root = Temp::new();
    let mut bad_fx = Fixture::new(HashMap::from([(fsr.clone(), pack(Pack::AmdFsr))]));
    bad_fx.assets.get_mut(&fsr).unwrap()[25] ^= 1;
    let err = bad_fx
        .run_selection(
            &bad_root,
            PackSelection::Kinds(&[Pack::AmdFsr]),
            &mut |_, _| {},
        )
        .unwrap_err();
    assert!(err.to_string().contains("SHA-256"));
    assert_eq!(bad_root.contents(), ["bin"]);

    // 4. Fail-closed path traversal, mixed prefix/flat, wrong directory, and unexpected files.
    let fsr_files = Pack::AmdFsr.files();
    for bad_zip in [
        // Mixed prefixed + flat
        build_test_zip(&[
            ("bin/fsr/amd_fidelityfx_loader_dx12.dll", &valid, false),
            ("amd_fidelityfx_upscaler_dx12.dll", &valid, false),
            (
                "bin/fsr/amd_fidelityfx_framegeneration_dx12.dll",
                &valid,
                false,
            ),
        ]),
        // Path traversal
        build_test_zip(&[
            ("../amd_fidelityfx_loader_dx12.dll", &valid, false),
            ("bin/fsr/amd_fidelityfx_upscaler_dx12.dll", &valid, false),
            (
                "bin/fsr/amd_fidelityfx_framegeneration_dx12.dll",
                &valid,
                false,
            ),
        ]),
        // Wrong subdir prefix (bin/xess inside FSR pack)
        build_test_zip(&[
            ("bin/xess/amd_fidelityfx_loader_dx12.dll", &valid, false),
            ("bin/xess/amd_fidelityfx_upscaler_dx12.dll", &valid, false),
            (
                "bin/xess/amd_fidelityfx_framegeneration_dx12.dll",
                &valid,
                false,
            ),
        ]),
        // Unexpected filename inside bin/fsr
        build_test_zip(&[
            ("bin/fsr/amd_fidelityfx_loader_dx12.dll", &valid, false),
            ("bin/fsr/amd_fidelityfx_upscaler_dx12.dll", &valid, false),
            ("bin/fsr/evil.dll", &valid, false),
        ]),
        // Missing one required DLL
        build_test_zip(&[
            ("bin/fsr/amd_fidelityfx_loader_dx12.dll", &valid, false),
            ("bin/fsr/amd_fidelityfx_upscaler_dx12.dll", &valid, false),
        ]),
    ] {
        assert!(
            zip_extract::read_upscaler_pack(&bad_zip, b"bin/fsr/", fsr_files, true, |_, _| Ok(()))
                .is_err()
        );
    }

    let xess_files = Pack::IntelXess.files();
    for bad_zip in [
        build_test_zip(&[
            ("bin/xess/../pegasus.exe", &valid, false),
            ("bin/xess/libxess.dll", &valid, false),
            ("bin/xess/libxess_fg.dll", &valid, false),
        ]),
        build_test_zip(&[
            ("bin/xess/libxell.dll", &valid, false),
            ("libxess.dll", &valid, false),
            ("bin/xess/libxess_fg.dll", &valid, false),
        ]),
        build_test_zip(&[
            ("bin/xess/libxell.dll", &valid, false),
            ("bin/xess/libxess.dll", &valid, false),
            ("bin/xess/libxess_fg.dll", b"not-a-pe-dll", false),
        ]),
    ] {
        assert!(
            zip_extract::read_upscaler_pack(
                &bad_zip,
                b"bin/xess/",
                xess_files,
                true,
                |_, _| Ok(())
            )
            .is_err()
        );
    }

    // 5. Rejects mismatched destination subdir (e.g. FSR asset targeted at bin/dlss).
    let mismatch_root = Temp::new();
    let mut mismatch_fx = Fixture::new(HashMap::from([(fsr, pack(Pack::AmdFsr))]));
    let parsed = parse_forgejo_releases(&mismatch_fx.api).unwrap();
    let fsr_asset = parsed[0].fsr_pack_asset().unwrap();
    let wrong_dest = mismatch_root.dest_dir(PackDir::Dlss);
    assert!(
        mismatch_fx
            .run_selection(
                &mismatch_root,
                PackSelection::Asset {
                    asset: fsr_asset,
                    expected_dest: Some(&wrong_dest),
                },
                &mut |_, _| {},
            )
            .is_err()
    );
}

#[test]
fn recovers_interrupted_fsr_and_xess_transactions_atomically() {
    for (dir, dll_a, dll_b, dll_c) in [
        (
            PackDir::Fsr,
            "amd_fidelityfx_loader_dx12.dll",
            "amd_fidelityfx_upscaler_dx12.dll",
            "amd_fidelityfx_framegeneration_dx12.dll",
        ),
        (
            PackDir::Xess,
            "libxell.dll",
            "libxess.dll",
            "libxess_fg.dll",
        ),
    ] {
        let root = Temp::new();
        let dest = root.dest_dir(dir);
        let staging = dest.join(".pegasus-install");
        fs::create_dir_all(&staging).unwrap();
        // Simulate crash mid-publish: dll_a missing live with .old backup; dll_b staged; .download.part left over.
        fs::write(staging.join(format!("{dll_a}.old")), b"recovered-a").unwrap();
        fs::write(staging.join(dll_b), b"partial-b").unwrap();
        fs::write(staging.join(".download.part"), b"partial-zip").unwrap();
        fs::write(dest.join(dll_c), b"live-c").unwrap();
        fs::write(staging.join(format!("{dll_c}.old")), b"stale-c-old").unwrap();

        let mut tx = Transaction::begin(&root.0, dir).unwrap();
        // Confirm orphan backup was restored and staging was recreated cleanly.
        assert_eq!(fs::read(dest.join(dll_a)).unwrap(), b"recovered-a");
        assert_eq!(fs::read(dest.join(dll_c)).unwrap(), b"live-c");
        assert!(!dest.join(dll_b).exists());

        // Cancel during commit preserves existing live files and rolls back staged entries.
        tx.stage(dll_a, &fake_dll(5)).unwrap();
        assert!(tx.commit(&AtomicBool::new(true)).is_err());
        assert_eq!(fs::read(dest.join(dll_a)).unwrap(), b"recovered-a");
        assert!(!staging.exists());

        // Rejects foreign DLL placed inside bin/fsr or bin/xess.
        fs::write(dest.join("nvngx_dlss.dll"), b"wrong-vendor").unwrap();
        assert!(Transaction::begin(&root.0, dir).is_err());
    }
}

#[test]
fn falls_back_to_github_when_gtahub_latest_release_omits_requested_pack() {
    let root = Temp::new();
    let tag = test_tag();
    let fsr = fsr_zip();
    let xess = xess_zip();
    let fsr_bytes = pack(Pack::AmdFsr);
    let xess_bytes = pack(Pack::IntelXess);
    let gtahub_sums = format!("{}  {fsr}\r\n", sha256_bytes(&fsr_bytes).unwrap()).into_bytes();
    let github_sums = format!(
        "{}  {fsr}\r\n{}  {xess}\r\n",
        sha256_bytes(&fsr_bytes).unwrap(),
        sha256_bytes(&xess_bytes).unwrap()
    )
    .into_bytes();

    // GTAHub release has AMD FSR only (missing Intel XeSS); GitHub release has both.
    let gtahub_api = format!(
        "[{}]",
        release(&tag, &[(SUMS, gtahub_sums.len()), (&fsr, fsr_bytes.len())])
    );
    let gh_root = github_download_root();
    let github_api = format!(
        r#"[{{"tag_name":"{tag}","draft":false,"prerelease":false,"assets":[
          {{"name":"{SUMS}","size":{},"browser_download_url":"{gh_root}/download/{tag}/{SUMS}"}},
          {{"name":"{fsr}","size":{},"browser_download_url":"{gh_root}/download/{tag}/{fsr}"}},
          {{"name":"{xess}","size":{},"browser_download_url":"{gh_root}/download/{tag}/{xess}"}}
        ]}}]"#,
        github_sums.len(),
        fsr_bytes.len(),
        xess_bytes.len(),
    );

    let mut github_api_hit = false;
    let (report, applied) = install_selected_with_prefetched(
        &root.0,
        None,
        PackSelection::Kinds(&[Pack::IntelXess]),
        &AtomicBool::new(false),
        &mut |_, _| {},
        &mut |url, limit, cb| {
            if url == GTAHUB_API_RELEASES_URL {
                return Ok(gtahub_api.as_bytes().to_vec());
            }
            if url == GITHUB_API_RELEASES_URL {
                github_api_hit = true;
                return Ok(github_api.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{tag}/{SUMS}") {
                assert_eq!(github_sums.len() as u64, limit);
                cb(limit);
                return Ok(github_sums.clone());
            }
            if url == format!("{gh_root}/download/{tag}/{xess}") {
                assert_eq!(xess_bytes.len() as u64, limit);
                cb(limit);
                return Ok(xess_bytes.clone());
            }
            panic!("unexpected URL requested: {url}");
        },
    )
    .expect("GitHub fallback should install missing XeSS pack cleanly");

    assert!(github_api_hit);
    assert!(report.intel_xess);
    assert_eq!(applied.asset_name, xess);
    for dll in Pack::IntelXess.files() {
        assert!(root.dest_dir(PackDir::Xess).join(dll).is_file());
    }
}

#[test]
#[ignore = "requires an explicit read-only offline release fixture directory (v3.0.1 or v3.1.0+)"]
fn offline_v300_acceptance() {
    let source = PathBuf::from(std::env::var_os("PEGASUS_DLSS_FIXTURE_DIR").unwrap());
    let sums_bytes = fs::read(source.join(SUMS)).unwrap();
    let sums_text = std::str::from_utf8(&sums_bytes).unwrap();
    // Detect release tag dynamically from SHA256SUMS.txt (supports v3.0.1 and v3.1.0+).
    let tag = sums_text
        .lines()
        .filter_map(|line| line.split_once("  ").map(|(_, name)| name.trim()))
        .find_map(|name| {
            let rest = name.strip_prefix("PegasusVI-")?;
            let end = rest.find('-')?;
            Some(rest[..end].to_owned())
        })
        .expect("could not detect PegasusVI release tag from SHA256SUMS.txt");

    let mut asset_map: HashMap<String, Vec<u8>> = HashMap::from([(SUMS.to_owned(), sums_bytes)]);
    let mut expected_packs = Vec::new();
    for kind in Pack::ALL {
        let candidate = match kind {
            Pack::SrFg => format!("PegasusVI-{tag}-optional-dlss-sr-fg.zip"),
            Pack::Rr => format!("PegasusVI-{tag}-optional-dlss-rr.zip"),
            Pack::Nr => format!("PegasusVI-{tag}-optional-dlss-nr.zip"),
            Pack::AmdFsr => format!("PegasusVI-{tag}-optional-amd-fsr.zip"),
            Pack::IntelXess => format!("PegasusVI-{tag}-optional-intel-xess.zip"),
        };
        let path = source.join(&candidate);
        if path.is_file() {
            asset_map.insert(candidate, fs::read(&path).unwrap());
            expected_packs.push(kind);
        }
    }
    assert!(
        expected_packs.len() >= 3,
        "expected at least 3 optional packs in {}",
        source.display()
    );

    let root = Temp::new();
    let mut fx = Fixture::for_tag(&tag, asset_map);
    let (report, _) = fx
        .run_selection(&root, PackSelection::Kinds(&Pack::ALL), &mut |_, _| {})
        .unwrap();
    assert_eq!(report.sr_fg, expected_packs.contains(&Pack::SrFg));
    assert_eq!(report.rr, expected_packs.contains(&Pack::Rr));
    assert_eq!(report.nr, expected_packs.contains(&Pack::Nr));
    assert_eq!(report.amd_fsr, expected_packs.contains(&Pack::AmdFsr));
    assert_eq!(report.intel_xess, expected_packs.contains(&Pack::IntelXess));
    assert!(fx.assets.is_empty());

    for kind in &expected_packs {
        for dll in kind.files() {
            let path = root.dest_dir(kind.dir()).join(dll);
            assert!(path.is_file(), "missing extracted {}", path.display());
            println!(
                "bin/{}/{dll} {} {}",
                kind.subdir(),
                fs::metadata(&path).unwrap().len(),
                sha256_file(&path).unwrap()
            );
        }
    }
    println!("{tag}: {report:?}");
}

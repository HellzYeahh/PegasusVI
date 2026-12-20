use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::crypto::{sha256_bytes, sha256_file};
use crate::zip_extract::tests::build_test_zip;

const TAG: &str = "v3.0.1";
const SR: &str = "PegasusVI-v3.0.1-optional-dlss-sr-fg.zip";
const RR: &str = "PegasusVI-v3.0.1-optional-dlss-rr.zip";
const NR: &str = "PegasusVI-v3.0.1-optional-dlss-nr.zip";
const CORE: &str = "PegasusVI-v3.0.1-core-win64-portable.zip";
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
        self.0.join("bin/dlss")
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
    let files = kind
        .files()
        .iter()
        .enumerate()
        .map(|(i, name)| (format!("bin/dlss/{name}"), fake_dll(i as u8)))
        .collect::<Vec<_>>();
    let mut entries = vec![(README, &b"fixture"[..], false)];
    entries.extend(
        files
            .iter()
            .map(|(n, bytes)| (n.as_str(), bytes.as_slice(), true)),
    );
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
    api: String,
    assets: HashMap<&'static str, Vec<u8>>,
}

impl Fixture {
    fn new(mut assets: HashMap<&'static str, Vec<u8>>) -> Self {
        if !assets.contains_key(SUMS) {
            let sums = assets
                .iter()
                .map(|(name, bytes)| format!("{}  {name}\r\n", sha256_bytes(bytes).unwrap()))
                .collect::<String>();
            assets.insert(SUMS, sums.into_bytes());
        }
        let mut names = assets
            .iter()
            .map(|(&name, bytes)| (name, bytes.len()))
            .collect::<Vec<_>>();
        names.push((CORE, 100));
        Self {
            api: format!("[{}]", release(TAG, &names)),
            assets,
        }
    }

    fn run(
        &mut self,
        root: &Temp,
        single: Option<&ReleaseAsset>,
        progress: &mut Progress<'_>,
    ) -> Result<(InstallReport, DownloadApplyResult)> {
        let mut last = 0.0;
        let mut api_called = false;
        let result = install(
            &root.0,
            single,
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
                let name = url
                    .strip_prefix(&format!("{}/download/{TAG}/", download_root()))
                    .unwrap();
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
        (SR, pack(Pack::SrFg)),
        (RR, pack(Pack::Rr)),
        (NR, pack(Pack::Nr)),
    ]));
    let (report, _) = fx.run(&root, None, &mut |_, _| {}).unwrap();
    assert_eq!(
        report,
        InstallReport {
            sr_fg: true,
            rr: true,
            nr: true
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
    let legacy = release(
        "v3.0.0",
        &[
            ("PegasusVI-v3.0.0-nvidia-dlss-sr-fg.zip", 100),
            ("PegasusVI-v3.0.0-nvidia-dlss-rr.zip", 100),
        ],
    );
    let newer_patch = "v3.0.1";
    let nr_patch = "PegasusVI-v3.0.1-optional-dlss-nr.zip";
    let mut items = vec![legacy, release(newer_patch, &[(nr_patch, 100)])];
    for tag in [
        "v2.8.0",
        "v4.0.0",
        "v3.11.0-beta",
        "v3.11.0+build",
        "v3.13.0.0",
        "v3.012.0",
    ] {
        items.push(release(
            tag,
            &[(&format!("PegasusVI-{tag}-optional-dlss-rr.zip"), 100)],
        ));
    }
    let newer = release(
        "v3.10.0",
        &[("PegasusVI-v3.10.0-optional-dlss-rr.zip", 100)],
    );
    items.push(newer.replace("draft\":false", "draft\":true"));
    items.push(newer.replace("prerelease\":false", "prerelease\":true"));
    items.push(release(
        "v3.20.0",
        &[(CORE, 100), (RR, 100), ("other-dlss.zip", 1)],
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
    let mut fx = Fixture::new(HashMap::from([
        (RR, pack(Pack::Rr)),
        (SR, pack(Pack::SrFg)),
    ]));
    let release = parse_forgejo_releases(&fx.api).unwrap().remove(0);
    let (report, info) = fx
        .run(&root, release.dlss_rr_asset(), &mut |_, _| {})
        .unwrap();
    assert!(!report.sr_fg && report.rr && !report.nr);
    assert_eq!(info.files_extracted, 1);
    assert!(!info.self_updated && info.snapshot_id.is_none());
    assert!(fx.assets.contains_key(SR));
    assert!(
        fx.run(&root, release.core_zip_asset(), &mut |_, _| {})
            .is_err()
    );
}

#[test]
fn ambiguous_assets_and_invalid_sizes_fail_before_download() {
    let root = Temp::new();
    let alias = "PegasusVI-v3.0.1-nvidia-dlss-rr.zip";
    for entries in [
        vec![(RR, 1), (SUMS, 1), (SUMS, 2)],
        vec![(RR, 1), (alias, 1), (SUMS, 1)],
        vec![(RR, 0), (SUMS, 1)],
        vec![(RR, MAX_PACK as usize + 1), (SUMS, 1)],
        vec![(RR, 1), (SUMS, MAX_SUMS as usize + 1)],
        vec![(CORE, 1), (SUMS, 1)],
    ] {
        let mut fx = Fixture {
            api: format!("[{}]", release(TAG, &entries)),
            assets: HashMap::new(),
        };
        assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
    }
    assert_eq!(root.contents(), ["bin"]);
}

#[test]
fn rejects_noncanonical_urls_for_both_manifest_and_pack() {
    let root = Temp::new();
    for name in [SUMS, RR] {
        for url in [
            "http://git.gtahub.st",
            "https://git.gtahub.st.evil.invalid",
            "https://git.gtahub.st@evil.invalid",
            "https://git.gtahub.st:444",
            "https://git.gtahub.st/other/repo",
            "https://git.gtahub.st/%2e%2e",
        ] {
            let mut fx = Fixture::new(HashMap::from([(RR, pack(Pack::Rr))]));
            let canonical = format!("{}/download/{TAG}/{name}", download_root());
            fx.api = fx
                .api
                .replace(&canonical, &format!("{url}/releases/download/{TAG}/{name}"));
            assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
            assert_eq!(fx.assets.len(), 2);
        }
    }
    assert_eq!(root.contents(), ["bin"]);
}

#[test]
fn checksum_is_exact_unique_mandatory_and_cannot_come_from_release_notes() {
    let hash = "a".repeat(64);
    for line in [
        format!("{hash}  folder/{SR}"),
        format!("{hash}  {SR}.bak"),
        format!("{hash}  {}", SR.to_ascii_lowercase()),
        format!("{hash}  {SR}\n{hash}  {SR}"),
        format!("{hash}0  {SR}"),
        format!("{hash} {SR}"),
    ] {
        assert!(checksum(&line, SR).is_err());
    }
    let root = Temp::new();
    let mut fx = Fixture::new(HashMap::from([(RR, pack(Pack::Rr))]));
    fx.api = fx.api.replace(SUMS, "other.txt").replace(
        "\"tag_name\"",
        &format!(r#""body":"{hash}  {RR}","tag_name""#),
    );
    assert!(fx.run(&root, None, &mut |_, _| {}).is_err());
    assert_eq!(fx.assets.len(), 2);
}

#[test]
fn tampered_download_and_cancel_before_fetch_leave_nothing_installed() {
    let root = Temp::new();
    let mut fx = Fixture::new(HashMap::from([
        (SR, pack(Pack::SrFg)),
        (RR, pack(Pack::Rr)),
    ]));
    fx.assets.get_mut(RR).unwrap()[30] ^= 1;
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
        (SR, pack(Pack::SrFg)),
        (RR, pack(Pack::Rr)),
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
    let fixture = || Fixture::new(HashMap::from([(SR, pack(Pack::SrFg))]));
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
    let mut tx = Transaction::begin(&root.0).unwrap();
    assert!(Transaction::begin(&root.0).is_err());
    tx.stage("nvngx_dlssd.dll", &fake_dll(1)).unwrap();
    assert!(tx.commit(&AtomicBool::new(true)).is_err());
    assert_eq!(fs::read(path).unwrap(), b"old");
    assert_eq!(root.contents().len(), 3);
}

#[test]
fn rejects_foreign_destinations_and_unexpected_files() {
    let root = Temp::new();
    assert!(Transaction::begin(Path::new("relative")).is_err());
    assert!(Transaction::begin(&root.0.join("bin/..")).is_err());
    fs::create_dir(root.dest()).unwrap();
    let unknown = root.dest().join("proxy.dll");
    fs::write(&unknown, b"unexpected").unwrap();
    assert!(Transaction::begin(&root.0).is_err());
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
    let tx = Transaction::begin(&root.0).unwrap();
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

    let mut fx = Fixture::new(HashMap::from([(RR, pack(Pack::Rr))]));
    let (report, _) = fx.run(&root, None, &mut |_, _| {}).unwrap();
    assert!(report.rr);
    assert!(dest.join("nvngx_dlssd.dll").is_file());
    assert!(dest.join("desktop.ini").is_file());
    assert!(dest.join("Thumbs.db").is_file());
}

#[test]
fn falls_back_to_github_releases_when_gtahub_is_unavailable_and_reuses_prefetched() {
    let root = Temp::new();
    let rr_bytes = pack(Pack::Rr);
    let sums = format!("{}  {RR}\r\n", sha256_bytes(&rr_bytes).unwrap());
    let gh_root = github_download_root();
    let gh_api = format!(
        r#"[{{"tag_name":"{TAG}","draft":false,"prerelease":false,"assets":[{{"name":"{RR}","size":{},"browser_download_url":"{gh_root}/download/{TAG}/{RR}"}},{{"name":"{SUMS}","size":{},"browser_download_url":"{gh_root}/download/{TAG}/{SUMS}"}}]}}]"#,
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
            if url == format!("{gh_root}/download/{TAG}/{SUMS}") {
                return Ok(sums.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{TAG}/{RR}") {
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
            if url == format!("{gh_root}/download/{TAG}/{SUMS}") {
                return Ok(sums.as_bytes().to_vec());
            }
            if url == format!("{gh_root}/download/{TAG}/{RR}") {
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
    assert!(Transaction::begin(&root.0).is_err());
    assert_eq!(fs::read(target).unwrap(), b"other");
}

#[test]
#[ignore = "requires permission to create Windows symlinks in the test directory"]
fn rejects_reparse_points_in_dest_and_ancestors() {
    let root = Temp::new();
    let real = root.0.join("actual");
    fs::create_dir(&real).unwrap();
    std::os::windows::fs::symlink_dir(&real, root.dest()).unwrap();
    let refused = Transaction::begin(&root.0).is_err();
    fs::remove_dir(root.dest()).unwrap();
    assert!(refused);
    assert_eq!(fs::read_dir(&real).unwrap().count(), 0);

    let alias = root.0.join("alias");
    fs::create_dir(real.join("bin")).unwrap();
    std::os::windows::fs::symlink_dir(&real, &alias).unwrap();
    let refused = Transaction::begin(&alias).is_err();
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
#[ignore = "requires an explicit read-only offline v3.0.1 release fixture directory"]
fn offline_v300_acceptance() {
    let source = PathBuf::from(std::env::var_os("PEGASUS_DLSS_FIXTURE_DIR").unwrap());
    let root = Temp::new();
    let mut fx = Fixture::new(
        [SR, RR, NR, SUMS]
            .map(|name| (name, fs::read(source.join(name)).unwrap()))
            .into(),
    );
    let (report, _) = fx.run(&root, None, &mut |_, _| {}).unwrap();
    assert_eq!(
        report,
        InstallReport {
            sr_fg: true,
            rr: true,
            nr: true
        }
    );
    assert!(fx.assets.is_empty());
    assert_eq!(
        root.contents(),
        [
            "bin",
            "bin/dlss",
            "bin/dlss/nvngx_dlss.dll",
            "bin/dlss/nvngx_dlssd.dll",
            "bin/dlss/nvngx_dlssg.dll",
            "bin/dlss/nvngx_dlssnr.dll"
        ]
    );
    for dll in Pack::SrFg
        .files()
        .iter()
        .chain(Pack::Rr.files())
        .chain(Pack::Nr.files())
    {
        let path = root.dest().join(dll);
        println!(
            "{dll} {} {}",
            fs::metadata(&path).unwrap().len(),
            sha256_file(&path).unwrap()
        );
    }
    println!("{report:?}");
}

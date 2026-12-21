//! Diagnostic archive exporter for `pegasus zip-logs`.
//!
//! Packages recent log files and INI configuration files into an uncompressed ZIP archive
//! while redacting local Windows user-profile paths and account names.

use anyhow::{Context, Result};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const ZIP_LOCAL_SIG: u32 = 0x0403_4B50;
const ZIP_CENTRAL_SIG: u32 = 0x0201_4B50;
const ZIP_EOCD_SIG: u32 = 0x0605_4B50;
const ZIP_VERSION_STORE: u16 = 20;

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut rem = i as u32;
        let mut bit = 0;
        while bit < 8 {
            rem = if (rem & 1) != 0 {
                (rem >> 1) ^ 0xEDB8_8320
            } else {
                rem >> 1
            };
            bit += 1;
        }
        table[i] = rem;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

fn compute_crc32(bytes: &[u8]) -> u32 {
    let mut state = u32::MAX;
    for &octet in bytes {
        let idx = ((state ^ u32::from(octet)) & 0xFF) as usize;
        state = (state >> 8) ^ CRC32_TABLE[idx];
    }
    !state
}

struct PrivacyScrubber {
    replacements: Vec<(String, &'static str)>,
}

impl PrivacyScrubber {
    fn from_environment() -> Self {
        Self::new(
            std::env::var("USERPROFILE").ok().as_deref(),
            std::env::var("USERNAME").ok().as_deref(),
        )
    }

    fn new(user_profile: Option<&str>, username: Option<&str>) -> Self {
        let mut replacements = Vec::new();
        if let Some(raw_profile) = user_profile {
            let trimmed = raw_profile.trim();
            if trimmed.len() >= 4 {
                replacements.push((trimmed.to_owned(), "<userprofile>"));
                let lower = trimmed.to_ascii_lowercase();
                if lower != trimmed {
                    replacements.push((lower, "<userprofile>"));
                }
                let forward = trimmed.replace('\\', "/");
                if forward != trimmed {
                    replacements.push((forward, "<userprofile>"));
                }
            }
        }
        if let Some(raw_user) = username {
            if raw_user.len() >= 2 {
                replacements.push((format!("\\{raw_user}\\"), "\\<user>\\"));
                replacements.push((format!("/{raw_user}/"), "/<user>/"));
            }
        }
        Self { replacements }
    }

    fn scrub(&self, text: &str) -> String {
        let mut result = text.to_owned();
        for (needle, mask) in &self.replacements {
            if result.contains(needle.as_str()) {
                result = result.replace(needle.as_str(), mask);
            }
        }
        result
    }
}

struct LeEncoder(Vec<u8>);

impl LeEncoder {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    fn put_u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn put_slice(&mut self, data: &[u8]) {
        self.0.extend_from_slice(data);
    }
}

struct StoreZipWriter<W: Write> {
    sink: W,
    directory: LeEncoder,
    cursor: u32,
    entry_count: u16,
}

impl<W: Write> StoreZipWriter<W> {
    fn new(sink: W) -> Self {
        Self {
            sink,
            directory: LeEncoder::with_capacity(1024),
            cursor: 0,
            entry_count: 0,
        }
    }

    fn add_entry(&mut self, archive_name: &str, payload: &[u8]) -> Result<()> {
        let name_bytes = archive_name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).context("archive member name too long")?;
        let byte_len = u32::try_from(payload.len()).context("archive member exceeds 4 GiB")?;
        let checksum = compute_crc32(payload);
        let local_offset = self.cursor;

        let mut local_hdr = LeEncoder::with_capacity(30 + name_bytes.len());
        local_hdr.put_u32(ZIP_LOCAL_SIG);
        local_hdr.put_u16(ZIP_VERSION_STORE);
        local_hdr.put_u16(0); // bit flags
        local_hdr.put_u16(0); // compression method: Store
        local_hdr.put_u16(0); // mod time
        local_hdr.put_u16(0); // mod date
        local_hdr.put_u32(checksum);
        local_hdr.put_u32(byte_len);
        local_hdr.put_u32(byte_len);
        local_hdr.put_u16(name_len);
        local_hdr.put_u16(0); // extra field len
        local_hdr.put_slice(name_bytes);

        self.sink.write_all(&local_hdr.0)?;
        self.sink.write_all(payload)?;

        self.directory.put_u32(ZIP_CENTRAL_SIG);
        self.directory.put_u16(ZIP_VERSION_STORE);
        self.directory.put_u16(ZIP_VERSION_STORE);
        self.directory.put_u16(0); // flags
        self.directory.put_u16(0); // method: Store
        self.directory.put_u16(0); // mod time
        self.directory.put_u16(0); // mod date
        self.directory.put_u32(checksum);
        self.directory.put_u32(byte_len);
        self.directory.put_u32(byte_len);
        self.directory.put_u16(name_len);
        self.directory.put_u16(0); // extra len
        self.directory.put_u16(0); // comment len
        self.directory.put_u16(0); // disk number
        self.directory.put_u16(0); // internal attrs
        self.directory.put_u32(0); // external attrs
        self.directory.put_u32(local_offset);
        self.directory.put_slice(name_bytes);

        self.cursor = self
            .cursor
            .wrapping_add((local_hdr.0.len() + payload.len()) as u32);
        self.entry_count = self.entry_count.wrapping_add(1);
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        let dir_offset = self.cursor;
        let dir_len = self.directory.0.len() as u32;
        self.sink.write_all(&self.directory.0)?;

        let mut eocd = LeEncoder::with_capacity(22);
        eocd.put_u32(ZIP_EOCD_SIG);
        eocd.put_u16(0);
        eocd.put_u16(0);
        eocd.put_u16(self.entry_count);
        eocd.put_u16(self.entry_count);
        eocd.put_u32(dir_len);
        eocd.put_u32(dir_offset);
        eocd.put_u16(0);
        self.sink.write_all(&eocd.0)?;
        self.sink.flush()?;
        Ok(())
    }
}

fn collect_bundle_sources(bin_dir: &Path, root: &Path, data_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut found = Vec::new();

    for log_folder in [root.join("logs"), bin_dir.join("logs")] {
        let Ok(listing) = fs::read_dir(&log_folder) else {
            continue;
        };
        for item in listing.flatten() {
            let candidate = item.path();
            let is_log = candidate.is_file()
                && candidate
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("log"));
            if is_log {
                if let Some(leaf) = candidate.file_name() {
                    found.push((format!("logs/{}", leaf.to_string_lossy()), candidate));
                }
            }
        }
    }

    for config_file in ["options.ini", "controls.ini"] {
        let candidate = root.join(config_file);
        if candidate.is_file() {
            found.push((config_file.to_owned(), candidate));
        }
    }

    if let Ok(listing) = fs::read_dir(data_dir) {
        for item in listing.flatten() {
            let title_dir = item.path();
            if !title_dir.is_dir() {
                continue;
            }
            let title_folder = title_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            for leaf in ["crashes.log", "settings.ini"] {
                let candidate = title_dir.join(leaf);
                if candidate.is_file() {
                    found.push((format!("data/{title_folder}/{leaf}"), candidate));
                }
            }
        }
    }

    found
}

/// Collects scrubbed logs and INI files into `pegasus-logs-<timestamp>.zip`.
pub fn run() -> Result<()> {
    let exe_path = std::env::current_exe().context("unable to resolve pegasus.exe path")?;
    let bin_dir = exe_path.parent().unwrap_or_else(|| Path::new("."));
    let root_dir = bin_dir.parent().unwrap_or(bin_dir);
    let data_dir = pegasus_core::env::var_os("PEGASUS_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root_dir.join("data"));

    let scrubber = PrivacyScrubber::from_environment();
    let sources = collect_bundle_sources(bin_dir, root_dir, &data_dir);

    let mut members: Vec<(String, Vec<u8>)> = Vec::with_capacity(sources.len());
    for (zip_key, disk_path) in sources {
        if let Ok(raw_text) = fs::read_to_string(&disk_path) {
            members.push((zip_key, scrubber.scrub(&raw_text).into_bytes()));
        }
    }

    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let logs_dir = root_dir.join("logs");
    let dest_dir = if logs_dir.is_dir() {
        logs_dir
    } else {
        root_dir.to_path_buf()
    };
    let archive_path = dest_dir.join(format!("pegasus-logs-{unix_secs}.zip"));

    let out_file = File::create(&archive_path)
        .with_context(|| format!("failed to create {}", archive_path.display()))?;
    let mut writer = StoreZipWriter::new(out_file);
    for (name, payload) in &members {
        writer.add_entry(name, payload)?;
    }
    writer.finish()?;

    if members.is_empty() {
        println!("No diagnostic logs or settings files found.");
    } else {
        for (name, _) in &members {
            println!("packed: {name}");
        }
    }
    let size_kb = fs::metadata(&archive_path)
        .map_or(0, |meta| meta.len())
        .div_ceil(1024);
    println!(
        "Created sanitized log bundle ({size_kb} KB, user paths stripped): {}",
        archive_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod ziplogs_tests {
    use super::{PrivacyScrubber, StoreZipWriter, ZIP_EOCD_SIG, ZIP_LOCAL_SIG, compute_crc32};

    #[test]
    fn crc32_matches_standard_ieee_vector() {
        assert_eq!(compute_crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(compute_crc32(b""), 0);
    }

    #[test]
    fn privacy_scrubber_strips_profile_and_username_variants() {
        let scrubber = PrivacyScrubber::new(Some(r"D:\Users\Alice"), Some("Alice"));
        let input = r"Path D:\Users\Alice\AppData and d:\users\alice/logs and /Alice/save";
        let cleaned = scrubber.scrub(input);
        assert!(!cleaned.contains("Alice"));
        assert!(!cleaned.contains("alice"));
        assert!(cleaned.contains("<userprofile>"));
        assert!(cleaned.contains("/<user>/save"));
    }

    #[test]
    fn store_zip_writer_emits_valid_headers_and_eocd() {
        let mut buf = Vec::new();
        {
            let mut z = StoreZipWriter::new(&mut buf);
            z.add_entry("logs/test.log", b"hello pegasus").unwrap();
            z.finish().unwrap();
        }
        assert_eq!(
            u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            ZIP_LOCAL_SIG
        );
        let eocd_start = buf.len() - 22;
        assert_eq!(
            u32::from_le_bytes(buf[eocd_start..eocd_start + 4].try_into().unwrap()),
            ZIP_EOCD_SIG
        );
        let entry_total =
            u16::from_le_bytes(buf[eocd_start + 10..eocd_start + 12].try_into().unwrap());
        assert_eq!(entry_total, 1);
    }
}

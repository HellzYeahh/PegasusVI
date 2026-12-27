//! Pre-launch system diagnostics for PegasusVI (`pegasus run --execute`).
//!
//! Performs fast, read-only checks without elevation:
//! - Detects whether an NVIDIA GPU is still limited to the default 512 MiB shader heap.
//! - Parses SMBIOS Type 17 memory records to flag RAM clocked well below its rated XMP/EXPO speed.
//!
//! Disable by setting `PEGASUS_NO_ADVISOR=1`.

#[cfg(windows)]
pub fn check() {
    if pegasus_core::env::var("PEGASUS_NO_ADVISOR").is_ok_and(|flag| flag.trim() == "1") {
        return;
    }

    report_nvidia_shader_heap();
    report_memory_clock_mismatch();
}

#[cfg(not(windows))]
pub fn check() {}

#[cfg(windows)]
fn report_nvidia_shader_heap() {
    let exe_leaf = std::env::current_exe()
        .ok()
        .and_then(|path| path.file_name().map(|s| s.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "pegasus.exe".to_owned());

    if let Some(configured_mb) = crate::nvprofile::query_heap_mb(&exe_leaf)
        && configured_mb.is_none_or(|mb| mb < 1024)
    {
        eprintln!(
            "{} [process: {exe_leaf}]",
            pegasus_core::i18n::text("advisor.nv_heap_warn")
        );
        eprintln!("{}", pegasus_core::i18n::text("advisor.nv_heap_fix"));
    }
}

// SMBIOS Type 17 memory clock check (Windows only).
#[cfg(windows)]
fn report_memory_clock_mismatch() {
    let Some(raw_table) = read_raw_smbios_table() else {
        return;
    };
    if let Some((actual_mts, rated_mts)) = find_slowest_underclocked_dimm(&raw_table) {
        eprintln!(
            "{}",
            pegasus_core::i18n::format("advisor.ram_below_rated", &[&actual_mts, &rated_mts])
        );
    }
}

#[cfg(windows)]
fn read_raw_smbios_table() -> Option<Vec<u8>> {
    const PROVIDER_RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    const MAX_SMBIOS_BYTES: u32 = 4 * 1024 * 1024;
    const RAW_HEADER_LEN: usize = 8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemFirmwareTable(
            firmware_table_provider_signature: u32,
            firmware_table_id: u32,
            p_firmware_table_buffer: *mut u8,
            buffer_size: u32,
        ) -> u32;
    }

    // SAFETY: null buffer queries the required byte length for the RSMB firmware table.
    let needed = unsafe { GetSystemFirmwareTable(PROVIDER_RSMB, 0, std::ptr::null_mut(), 0) };
    if needed <= RAW_HEADER_LEN as u32 || needed > MAX_SMBIOS_BYTES {
        return None;
    }

    let mut raw = vec![0u8; needed as usize];
    // SAFETY: `raw` is allocated to `needed` bytes as reported by Windows above.
    let written = unsafe { GetSystemFirmwareTable(PROVIDER_RSMB, 0, raw.as_mut_ptr(), needed) };
    if (written as usize) <= RAW_HEADER_LEN {
        return None;
    }
    raw.truncate(written as usize);
    Some(raw)
}

#[cfg(any(windows, test))]
struct SmbiosStructure<'a> {
    kind: u8,
    formatted: &'a [u8],
}

#[cfg(any(windows, test))]
struct SmbiosWalker<'a> {
    payload: &'a [u8],
    pos: usize,
}

#[cfg(any(windows, test))]
impl<'a> SmbiosWalker<'a> {
    fn from_raw_firmware_blob(raw: &'a [u8]) -> Option<Self> {
        let payload = raw.get(8..)?;
        Some(Self { payload, pos: 0 })
    }
}

#[cfg(any(windows, test))]
impl<'a> Iterator for SmbiosWalker<'a> {
    type Item = SmbiosStructure<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let header = self.payload.get(self.pos..self.pos + 4)?;
        let kind = header[0];
        let struct_len = usize::from(header[1]);
        if struct_len < 4 || self.pos + struct_len > self.payload.len() {
            self.pos = self.payload.len();
            return None;
        }
        let formatted = &self.payload[self.pos..self.pos + struct_len];

        // Skip trailing NUL-terminated string table terminated by a double NUL.
        let mut cursor = self.pos + struct_len;
        while cursor + 1 < self.payload.len() {
            if self.payload[cursor] == 0 && self.payload[cursor + 1] == 0 {
                cursor += 2;
                break;
            }
            cursor += 1;
        }
        self.pos = cursor;
        Some(SmbiosStructure { kind, formatted })
    }
}

/// Inspects SMBIOS Type 17 (Memory Device) entries for populated DIMMs clocked
/// significantly below their rated speed (indicating disabled XMP/EXPO).
#[cfg(any(windows, test))]
fn find_slowest_underclocked_dimm(raw_smbios: &[u8]) -> Option<(u16, u16)> {
    const TYPE_MEMORY_DEVICE: u8 = 17;
    const OFF_SIZE: usize = 0x0C;
    const OFF_RATED_SPEED: usize = 0x15;
    const OFF_CONFIGURED_SPEED: usize = 0x20;
    const MIN_LEN: usize = OFF_CONFIGURED_SPEED + 2;

    let read_u16 = |buf: &[u8], off: usize| u16::from_le_bytes([buf[off], buf[off + 1]]);
    let mut lowest: Option<(u16, u16)> = None;

    for record in SmbiosWalker::from_raw_firmware_blob(raw_smbios)? {
        if record.kind != TYPE_MEMORY_DEVICE || record.formatted.len() < MIN_LEN {
            continue;
        }
        let size_field = read_u16(record.formatted, OFF_SIZE);
        let rated_mts = read_u16(record.formatted, OFF_RATED_SPEED);
        let actual_mts = read_u16(record.formatted, OFF_CONFIGURED_SPEED);

        let populated_and_underclocked = size_field != 0
            && (2400..20000).contains(&rated_mts)
            && actual_mts >= 1600
            && actual_mts.saturating_add(200) < rated_mts;

        if populated_and_underclocked {
            lowest = match lowest {
                Some((prev_actual, prev_rated)) if prev_actual <= actual_mts => {
                    Some((prev_actual, prev_rated))
                }
                _ => Some((actual_mts, rated_mts)),
            };
        }
    }
    lowest
}

#[cfg(test)]
mod advisor_tests {
    use super::find_slowest_underclocked_dimm;

    fn make_type17_blob(dimms: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut blob = vec![0u8; 8]; // 8-byte RawSMBIOSData header
        for &(size_field, rated, configured) in dimms {
            let mut rec = vec![0u8; 0x24];
            rec[0] = 17;
            rec[1] = 0x24;
            rec[0x0C..0x0E].copy_from_slice(&size_field.to_le_bytes());
            rec[0x15..0x17].copy_from_slice(&rated.to_le_bytes());
            rec[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
            blob.extend_from_slice(&rec);
            blob.extend_from_slice(&[0, 0]); // empty string table terminator
        }
        blob
    }

    #[test]
    fn detects_underclocked_dimm_and_ignores_rated_or_empty_slots() {
        let ok_blob = make_type17_blob(&[(0, 6000, 2133), (16384, 6000, 6000)]);
        assert_eq!(find_slowest_underclocked_dimm(&ok_blob), None);

        let slow_blob = make_type17_blob(&[(16384, 6000, 4800), (16384, 3600, 2133)]);
        assert_eq!(
            find_slowest_underclocked_dimm(&slow_blob),
            Some((2133, 3600))
        );
    }
}

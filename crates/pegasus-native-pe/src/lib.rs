//! Clean-room non-destructive Win64 PE builder and cache manager for PegasusVI
//! Native PE execution (Pass 29 *Project Phoenix*).
//!
//! Produces a cached Win64 PE32+ executable (`game_scarlett_native_<sha256_16>.exe`)
//! directly from a read-only retail Xbox Series executable so Windows assigns
//! static TLS slot `0` and `.pdata` SEH natively with `0` runtime TLS instruction
//! rewrites.

pub mod builder;
pub mod cache;
pub mod sha256;

pub use builder::{
    AGILITY_SDK_PATH, AGILITY_SDK_VERSION, BOOTSTRAP_SYMBOL, BUILDER_SCHEMA_VERSION, BuiltNativePe,
    DEFERRED_COMPANION_DLLS, GAMEINPUT_NAMED_SYMBOL, NativePeError, PhoenixHeader,
    RUNTIME_DLL_NAME, XBOX_REDIRECT_DLLS, build_native_pe,
};
pub use cache::{CachedNativePe, ensure_cached_native_pe, stage_native_runtime_dir};

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};
    use pegasus_pe::layout::{self, dir, dll_flags};
    use pegasus_pe::{ImageInfo, ImportSymbol};

    use super::*;

    /// Constructs a realistic synthetic PE32+ Xbox executable containing:
    /// - 10-like section layout with `.text`, `.rdata`, `.data`, `.reloc` (with tail slack)
    /// - Header slack >= 240 B (`SizeOfHeaders = 0x400`)
    /// - Existing export `__XMemAllocationHooks__ -> RVA 0x3040`
    /// - Imports from Win32 (`KERNEL32.dll`), Xbox (`xmem.dll`, `d3d12_xs.dll`, `GameInput.dll` `#1`),
    ///   and all 4 deferred companion DLLs (`libHttpClient.GDK.dll`, `Bink2Scarlett.dll`,
    ///   `XboxBvhBuilder.dll`, `amd_fidelityfx_loader_xbox.dll`).
    fn build_synthetic_xbox_exe() -> Vec<u8> {
        const FILE_ALIGN: usize = 0x200;
        const TEXT_RVA: u32 = 0x1000;
        const TEXT_OFF: usize = 0x400;
        const RDATA_RVA: u32 = 0x2000;
        const RDATA_OFF: usize = 0x600;
        const RDATA_RAW: usize = 0x800;
        const DATA_RVA: u32 = 0x3000;
        const DATA_OFF: usize = 0xE00;
        const RELOC_RVA: u32 = 0x4000;
        const RELOC_OFF: usize = 0x1000;
        const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
        const ORIG_ENTRY_RVA: u32 = 0x1080;
        const XMEM_HOOKS_RVA: u32 = 0x3040;

        let mut img = vec![0u8; 0x1200];
        img[0..2].copy_from_slice(b"MZ");
        let pe_off: usize = 0x80;
        img[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());

        img[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        img[coff..coff + 2].copy_from_slice(&pegasus_pe::MACHINE_AMD64.to_le_bytes());
        img[coff + 2..coff + 4].copy_from_slice(&4u16.to_le_bytes()); // 4 sections
        let opt_size: u16 = 240;
        img[coff + 16..coff + 18].copy_from_slice(&opt_size.to_le_bytes());
        img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE | LARGE_ADDRESS

        let opt = coff + 20;
        img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        img[opt + 16..opt + 20].copy_from_slice(&ORIG_ENTRY_RVA.to_le_bytes());
        img[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        img[opt + 36..opt + 40].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&0x5000u32.to_le_bytes()); // SizeOfImage
        img[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders (huge slack)
        img[opt + 64..opt + 68].copy_from_slice(&0x1234_5678u32.to_le_bytes()); // CheckSum
        img[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes()); // WINDOWS_GUI
        let dll_chars = dll_flags::HIGH_ENTROPY_VA
            | dll_flags::DYNAMIC_BASE
            | dll_flags::NX_COMPAT
            | dll_flags::FORCE_INTEGRITY;
        img[opt + 70..opt + 72].copy_from_slice(&dll_chars.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let write_sec = |buf: &mut [u8],
                         idx: usize,
                         name: &[u8; 8],
                         vsize: u32,
                         rva: u32,
                         rsize: u32,
                         roff: u32,
                         ch: u32| {
            let s = opt + usize::from(opt_size) + idx * 40;
            buf[s..s + 8].copy_from_slice(name);
            buf[s + 8..s + 12].copy_from_slice(&vsize.to_le_bytes());
            buf[s + 12..s + 16].copy_from_slice(&rva.to_le_bytes());
            buf[s + 16..s + 20].copy_from_slice(&rsize.to_le_bytes());
            buf[s + 20..s + 24].copy_from_slice(&roff.to_le_bytes());
            buf[s + 36..s + 40].copy_from_slice(&ch.to_le_bytes());
        };
        write_sec(
            &mut img,
            0,
            b".text\0\0\0",
            0x200,
            TEXT_RVA,
            0x200,
            TEXT_OFF as u32,
            0x6000_0020,
        );
        write_sec(
            &mut img,
            1,
            b".rdata\0\0",
            RDATA_RAW as u32,
            RDATA_RVA,
            RDATA_RAW as u32,
            RDATA_OFF as u32,
            0x4000_0040,
        );
        write_sec(
            &mut img,
            2,
            b".data\0\0\0",
            0x200,
            DATA_RVA,
            0x200,
            DATA_OFF as u32,
            0xC000_0040,
        );
        write_sec(
            &mut img,
            3,
            b".reloc\0\0",
            12,
            RELOC_RVA,
            0x200,
            RELOC_OFF as u32,
            0x4200_0040,
        );

        // Populate .rdata with 8 import descriptors + 1 export directory.
        let mut rcur = 0usize;
        let put_rdata_bytes = |buf: &mut [u8], cur: &mut usize, data: &[u8]| -> u32 {
            let rva = RDATA_RVA + *cur as u32;
            buf[RDATA_OFF + *cur..RDATA_OFF + *cur + data.len()].copy_from_slice(data);
            *cur += data.len();
            rva
        };
        let align_rdata = |cur: &mut usize, a: usize| {
            let rem = *cur & (a - 1);
            if rem != 0 {
                *cur += a - rem;
            }
        };

        // Original Export Directory (exports `__XMemAllocationHooks__` -> 0x3040).
        let exp_dir_rva = RDATA_RVA + rcur as u32;
        let exp_hdr_pos = rcur;
        rcur += 40;
        let exp_mod_rva = put_rdata_bytes(&mut img, &mut rcur, b"game_scarlett_master.exe\0");
        align_rdata(&mut rcur, 4);
        let exp_fn_rva = put_rdata_bytes(&mut img, &mut rcur, &XMEM_HOOKS_RVA.to_le_bytes());
        let exp_sym_rva = put_rdata_bytes(&mut img, &mut rcur, b"__XMemAllocationHooks__\0");
        align_rdata(&mut rcur, 4);
        let exp_names_rva = put_rdata_bytes(&mut img, &mut rcur, &exp_sym_rva.to_le_bytes());
        let exp_ords_rva = put_rdata_bytes(&mut img, &mut rcur, &0u16.to_le_bytes());
        let exp_dir_size = (RDATA_RVA + rcur as u32) - exp_dir_rva;
        let eh = RDATA_OFF + exp_hdr_pos;
        img[eh + 12..eh + 16].copy_from_slice(&exp_mod_rva.to_le_bytes());
        img[eh + 16..eh + 20].copy_from_slice(&1u32.to_le_bytes());
        img[eh + 20..eh + 24].copy_from_slice(&1u32.to_le_bytes());
        img[eh + 24..eh + 28].copy_from_slice(&1u32.to_le_bytes());
        img[eh + 28..eh + 32].copy_from_slice(&exp_fn_rva.to_le_bytes());
        img[eh + 32..eh + 36].copy_from_slice(&exp_names_rva.to_le_bytes());
        img[eh + 36..eh + 40].copy_from_slice(&exp_ords_rva.to_le_bytes());

        // Original Import Directory (8 descriptors + null terminator).
        let imports_spec: &[(&str, Option<&str>, Option<u16>)] = &[
            ("KERNEL32.dll", Some("GetCurrentProcessId"), None),
            ("xmem.dll", Some("XMemAlloc"), None),
            ("d3d12_xs.dll", Some("D3D12XboxCreateDevice"), None),
            ("GameInput.dll", None, Some(1)),
            ("libHttpClient.GDK.dll", Some("HCInitialize"), None),
            ("Bink2Scarlett.dll", Some("BinkOpenWithOptions"), None),
            (
                "XboxBvhBuilder.dll",
                Some("??0XboxBvhBuilder@@QEAA@XZ"),
                None,
            ),
            ("amd_fidelityfx_loader_xbox.dll", Some("ffxDispatch"), None),
        ];

        align_rdata(&mut rcur, 4);
        let imp_dir_rva = RDATA_RVA + rcur as u32;
        let imp_dir_pos = rcur;
        rcur += (imports_spec.len() + 1) * 20;
        let imp_dir_size = ((imports_spec.len() + 1) * 20) as u32;

        for (idx, &(dll, sym_name, sym_ord)) in imports_spec.iter().enumerate() {
            let mut dll_bytes = dll.as_bytes().to_vec();
            dll_bytes.push(0);
            let name_rva = put_rdata_bytes(&mut img, &mut rcur, &dll_bytes);

            let thunk_val: u64 = if let Some(ord) = sym_ord {
                (1u64 << 63) | u64::from(ord)
            } else {
                align_rdata(&mut rcur, 2);
                let mut hn = vec![0u8, 0u8];
                hn.extend_from_slice(sym_name.unwrap().as_bytes());
                hn.push(0);
                u64::from(put_rdata_bytes(&mut img, &mut rcur, &hn))
            };

            align_rdata(&mut rcur, 8);
            let ilt_rva = put_rdata_bytes(&mut img, &mut rcur, &thunk_val.to_le_bytes());
            put_rdata_bytes(&mut img, &mut rcur, &0u64.to_le_bytes());
            let iat_rva = put_rdata_bytes(&mut img, &mut rcur, &thunk_val.to_le_bytes());
            put_rdata_bytes(&mut img, &mut rcur, &0u64.to_le_bytes());

            let d = RDATA_OFF + imp_dir_pos + idx * 20;
            img[d..d + 4].copy_from_slice(&ilt_rva.to_le_bytes());
            img[d + 12..d + 16].copy_from_slice(&name_rva.to_le_bytes());
            img[d + 16..d + 20].copy_from_slice(&iat_rva.to_le_bytes());
        }

        // Seed 1 base relocation in .reloc (12 B, leaving 500 B raw tail slack).
        img[RELOC_OFF..RELOC_OFF + 4].copy_from_slice(&DATA_RVA.to_le_bytes());
        img[RELOC_OFF + 4..RELOC_OFF + 8].copy_from_slice(&12u32.to_le_bytes());
        let seed_reloc: u16 = (10u16 << 12) | 0x40;
        img[RELOC_OFF + 8..RELOC_OFF + 10].copy_from_slice(&seed_reloc.to_le_bytes());
        img[DATA_OFF + 0x40..DATA_OFF + 0x48].copy_from_slice(&(IMAGE_BASE + 0x1000).to_le_bytes());

        let put_dir = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
            let at = opt + 112 + idx * 8;
            buf[at..at + 4].copy_from_slice(&rva.to_le_bytes());
            buf[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        };
        put_dir(&mut img, 0, exp_dir_rva, exp_dir_size);
        put_dir(&mut img, dir::IMPORT, imp_dir_rva, imp_dir_size);
        put_dir(&mut img, dir::BASERELOC, RELOC_RVA, 12);

        img
    }

    #[test]
    fn staging_gameplay_image_preserves_pre_entry_tls_callbacks() {
        // Windows dispatches these before .pgtext. A prepare-only branch in
        // the runtime bootstrap could not prevent this title code from running.
        let mut original = build_synthetic_xbox_exe();
        let tls = layout::data_directory_offset(&original, 9).unwrap();
        original[tls..tls + 4].copy_from_slice(&0x3100u32.to_le_bytes());
        original[tls + 4..tls + 8].copy_from_slice(&40u32.to_le_bytes());
        // Synthetic .data starts at file offset 0xe00 and RVA 0x3000.
        let callbacks = 0xf00 + layout::TLS64_ADDRESS_OF_CALLBACKS;
        let base = 0x1_4000_0000u64;
        original[callbacks..callbacks + 8].copy_from_slice(&(base + 0x3140).to_le_bytes());
        original[0xf40..0xf48].copy_from_slice(&(base + 0x1010).to_le_bytes());
        let built = build_native_pe(&original).unwrap();
        let info = ImageInfo::parse(&built.bytes).unwrap();
        assert_eq!(info.entry_rva, built.pgtext_rva);
        assert_eq!(info.tls.unwrap().callback_rvas, [0x1010]);
    }

    #[test]
    fn builds_valid_native_pe_with_sorted_exports_agility_reloc_named_gameinput_and_stub() {
        let orig = build_synthetic_xbox_exe();
        let orig_sha = sha256::digest(&orig);
        let built = build_native_pe(&orig).expect("build native PE");
        assert_eq!(built.source_sha256, orig_sha);
        assert_eq!(built.xbox_redirect_count, 3);
        assert_eq!(built.deferred_companion_count, 4);
        assert_eq!(built.win32_native_count, 1);

        let info = ImageInfo::parse(&built.bytes).expect("reparse emitted native PE");
        assert!(!info.is_dll());
        assert_eq!(info.sections.len(), 6);
        assert_eq!(info.sections[4].name, ".pgdata");
        assert_eq!(info.sections[5].name, ".pgtext");
        assert_eq!(info.entry_rva, built.pgtext_rva);
        assert_eq!(info.dll_characteristics & dll_flags::FORCE_INTEGRITY, 0);
        assert!(info.pgdata_rva_aligned_check(&built));

        // Existing .text bytes are 100% untouched (0 TLS rewrites!).
        assert_eq!(&built.bytes[0x400..0x600], &orig[0x400..0x600]);

        // Zero companion DLLs remain in static OS imports; GameInput ordinal #1 became GameInputCreate.
        for imp in &info.imports {
            assert!(
                !DEFERRED_COMPANION_DLLS
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(&imp.dll)),
                "companion DLL {} leaked into static imports",
                imp.dll
            );
            assert!(
                !imp.dll.eq_ignore_ascii_case("gameinput.dll"),
                "GameInput.dll was not redirected to pegasus_runtime.dll"
            );
        }

        let runtime_syms: Vec<ImportSymbol> = info
            .imports
            .iter()
            .filter(|m| m.dll.eq_ignore_ascii_case(RUNTIME_DLL_NAME))
            .flat_map(|m| m.entries.iter().map(|e| e.symbol.clone()))
            .collect();
        assert!(runtime_syms.contains(&ImportSymbol::Name {
            hint: 0,
            name: "GameInputCreate".into(),
        }));
        assert!(runtime_syms.contains(&ImportSymbol::Name {
            hint: 0,
            name: BOOTSTRAP_SYMBOL.into(),
        }));
        assert!(runtime_syms.contains(&ImportSymbol::Name {
            hint: 0,
            name: "XMemAlloc".into(),
        }));
        assert!(runtime_syms.contains(&ImportSymbol::Name {
            hint: 0,
            name: "D3D12XboxCreateDevice".into(),
        }));
        assert!(
            !runtime_syms
                .iter()
                .any(|s| matches!(s, ImportSymbol::Ordinal(_))),
            "unexpected ordinal import in pegasus_runtime.dll: {runtime_syms:?}"
        );

        // Exports: D3D12SDKPath, D3D12SDKVersion (621), and preserved __XMemAllocationHooks__ (0x3040).
        let export_names: Vec<&str> = info
            .exports
            .iter()
            .filter_map(|e| e.name.as_deref())
            .collect();
        assert!(export_names.contains(&"D3D12SDKPath"));
        assert!(export_names.contains(&"D3D12SDKVersion"));
        assert!(export_names.contains(&"__XMemAllocationHooks__"));

        // Verify Export AddressOfNames array is strictly ASCII-sorted on disk.
        let exp_dir_off = layout::data_directory_offset(&built.bytes, 0).unwrap();
        let exp_rva = layout::read_u32(&built.bytes, exp_dir_off).unwrap();
        let exp_fo = info.rva_to_file_offset(exp_rva).unwrap() as usize;
        let num_names = layout::read_u32(&built.bytes, exp_fo + 24).unwrap() as usize;
        let names_tbl_rva = layout::read_u32(&built.bytes, exp_fo + 32).unwrap();
        let names_tbl_fo = info.rva_to_file_offset(names_tbl_rva).unwrap() as usize;
        let mut disk_names = Vec::new();
        for i in 0..num_names {
            let n_rva = layout::read_u32(&built.bytes, names_tbl_fo + i * 4).unwrap();
            let n_fo = info.rva_to_file_offset(n_rva).unwrap() as usize;
            let s = CStr::from_bytes_until_nul(&built.bytes[n_fo..])
                .unwrap()
                .to_str()
                .unwrap();
            disk_names.push(s);
        }
        assert_eq!(
            disk_names,
            vec!["D3D12SDKPath", "D3D12SDKVersion", "__XMemAllocationHooks__"]
        );

        let ver_exp = info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some("D3D12SDKVersion"))
            .unwrap();
        let ver_fo = info.rva_to_file_offset(ver_exp.rva.unwrap()).unwrap() as usize;
        let ver_val = layout::read_u32(&built.bytes, ver_fo).unwrap();
        assert_eq!(ver_val, AGILITY_SDK_VERSION);

        let hooks_exp = info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some("__XMemAllocationHooks__"))
            .unwrap();
        assert_eq!(hooks_exp.rva, Some(0x3040));

        // Simulate high-entropy ASLR rebase and verify DIR64 relocation resolves D3D12SDKPath -> ".\D3D12\".
        let simulated_base: u64 = 0x0000_7FF7_1234_0000;
        let delta = simulated_base.wrapping_sub(info.image_base);
        let mut vmem = vec![0u8; info.size_of_image as usize];
        for sec in &info.sections {
            let src =
                &built.bytes[sec.file_offset as usize..(sec.file_offset + sec.file_size) as usize];
            let copy_len = src.len().min(sec.virtual_size.max(sec.file_size) as usize);
            vmem[sec.rva as usize..sec.rva as usize + copy_len].copy_from_slice(&src[..copy_len]);
        }

        let reloc_dir_off = layout::data_directory_offset(&built.bytes, dir::BASERELOC).unwrap();
        let reloc_rva = layout::read_u32(&built.bytes, reloc_dir_off).unwrap() as usize;
        let reloc_size = layout::read_u32(&built.bytes, reloc_dir_off + 4).unwrap() as usize;
        let mut pos = reloc_rva;
        let mut relocated_sdk_path = false;
        while pos + 8 <= reloc_rva + reloc_size {
            let page_rva = u32::from_le_bytes(vmem[pos..pos + 4].try_into().unwrap()) as usize;
            let blk_size = u32::from_le_bytes(vmem[pos + 4..pos + 8].try_into().unwrap()) as usize;
            assert!(blk_size >= 8);
            let mut ep = pos + 8;
            while ep + 2 <= pos + blk_size {
                let raw = u16::from_le_bytes([vmem[ep], vmem[ep + 1]]);
                let tag = raw >> 12;
                let off = usize::from(raw & 0x0FFF);
                if tag == 10 {
                    let target = page_rva + off;
                    let old_va = u64::from_le_bytes(vmem[target..target + 8].try_into().unwrap());
                    let new_va = old_va.wrapping_add(delta);
                    vmem[target..target + 8].copy_from_slice(&new_va.to_le_bytes());
                    if target == built.sdk_path_ptr_rva as usize {
                        relocated_sdk_path = true;
                    }
                }
                ep += 2;
            }
            pos += blk_size;
        }
        assert!(relocated_sdk_path, "missing DIR64 reloc for D3D12SDKPath");

        let ptr_rva = built.sdk_path_ptr_rva as usize;
        let relocated_str_va = u64::from_le_bytes(vmem[ptr_rva..ptr_rva + 8].try_into().unwrap());
        let resolved_str_rva = (relocated_str_va - simulated_base) as usize;
        let resolved_cstr = CStr::from_bytes_until_nul(&vmem[resolved_str_rva..]).unwrap();
        assert_eq!(resolved_cstr.to_bytes_with_nul(), AGILITY_SDK_PATH);

        // Decode .pgtext stub with iced-x86 at the ASLR-rebased address and verify every operand!
        let stub_fo = info.rva_to_file_offset(built.pgtext_rva).unwrap() as usize;
        let stub_ip = simulated_base + u64::from(built.pgtext_rva);
        let mut dec = Decoder::with_ip(
            64,
            &built.bytes[stub_fo..stub_fo + 32],
            stub_ip,
            DecoderOptions::NONE,
        );

        let i0 = dec.decode();
        assert_eq!(i0.mnemonic(), Mnemonic::Sub);
        assert_eq!(i0.op0_register(), Register::RSP);
        assert_eq!(i0.immediate32to64(), 0x28);

        let i1 = dec.decode();
        assert_eq!(i1.mnemonic(), Mnemonic::Lea);
        assert_eq!(i1.op0_register(), Register::RCX);
        assert_eq!(i1.ip_rel_memory_address(), simulated_base);

        let i2 = dec.decode();
        assert_eq!(i2.mnemonic(), Mnemonic::Mov);
        assert_eq!(i2.op0_register(), Register::EDX);
        assert_eq!(i2.immediate32(), built.orig_entry_rva);

        let i3 = dec.decode();
        assert_eq!(i3.mnemonic(), Mnemonic::Call);
        assert_eq!(i3.op0_kind(), OpKind::Memory);
        assert_eq!(
            i3.ip_rel_memory_address(),
            simulated_base + u64::from(built.boot_iat_rva)
        );

        let i4 = dec.decode();
        assert_eq!(i4.mnemonic(), Mnemonic::Add);
        assert_eq!(i4.op0_register(), Register::RSP);
        assert_eq!(i4.immediate32to64(), 0x28);

        let i5 = dec.decode();
        assert_eq!(i5.mnemonic(), Mnemonic::Jmp);
        assert_eq!(
            i5.near_branch64(),
            simulated_base + u64::from(built.orig_entry_rva)
        );
    }

    trait SectionCheckExt {
        fn pgdata_rva_aligned_check(&self, built: &BuiltNativePe) -> bool;
    }

    impl SectionCheckExt for ImageInfo {
        fn pgdata_rva_aligned_check(&self, built: &BuiltNativePe) -> bool {
            built.pgdata_rva.is_multiple_of(0x1000) && built.pgtext_rva.is_multiple_of(0x1000)
        }
    }

    #[test]
    fn cache_is_idempotent_non_destructive_and_stages_runtime_companions() {
        static NONCE: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "pegasus_native_pe_test_{}_{}",
            std::process::id(),
            NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        let game_dir = root.join("game");
        let cache_dir = root.join("cache");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&game_dir).unwrap();
        fs::create_dir_all(bin_dir.join("D3D12")).unwrap();

        let orig_bytes = build_synthetic_xbox_exe();
        let orig_exe = game_dir.join("game_scarlett_master.exe");
        fs::write(&orig_exe, &orig_bytes).unwrap();
        fs::write(bin_dir.join(RUNTIME_DLL_NAME), b"fake-runtime-dll").unwrap();
        fs::write(bin_dir.join("D3D12").join("D3D12Core.dll"), b"fake-agility").unwrap();

        let first = ensure_cached_native_pe(&orig_exe, &cache_dir, &bin_dir).expect("cold emit");
        assert!(!first.cache_hit);
        assert!(first.native_exe_path.is_file());
        assert!(first.native_dir.join(RUNTIME_DLL_NAME).is_file());
        assert!(
            first
                .native_dir
                .join("D3D12")
                .join("D3D12Core.dll")
                .is_file()
        );

        // Retail source must be 100% unmodified.
        assert_eq!(fs::read(&orig_exe).unwrap(), orig_bytes);

        let second = ensure_cached_native_pe(&orig_exe, &cache_dir, &bin_dir).expect("warm hit");
        assert!(second.cache_hit);
        assert_eq!(second.native_exe_path, first.native_exe_path);

        // Corrupting schema_version in sidecar `.meta` must force a clean rebuild.
        let meta_path = first.native_dir.join(format!(
            "{}.meta",
            first.native_exe_path.file_name().unwrap().to_string_lossy()
        ));
        let stale_meta = fs::read_to_string(&meta_path)
            .unwrap()
            .replace("schema_version=1", "schema_version=999");
        fs::write(&meta_path, stale_meta).unwrap();
        let rebuilt =
            ensure_cached_native_pe(&orig_exe, &cache_dir, &bin_dir).expect("schema rebuild");
        assert!(!rebuilt.cache_hit);

        // Regression guard: mutating the staged cache copy in-place MUST NEVER
        // alias or overwrite `<bin_dir>\pegasus_runtime.dll` (no NTFS hardlink aliasing).
        let staged_dll = rebuilt.native_dir.join(RUNTIME_DLL_NAME);
        let staged_agility = rebuilt.native_dir.join("D3D12").join("D3D12Core.dll");
        fs::write(&staged_dll, b"corrupted-cache-dll-overwrite").unwrap();
        fs::write(&staged_agility, b"corrupted-cache-agility").unwrap();
        assert_eq!(
            fs::read(bin_dir.join(RUNTIME_DLL_NAME)).unwrap(),
            b"fake-runtime-dll",
            "mutating cache\\native\\pegasus_runtime.dll must NEVER modify bin\\pegasus_runtime.dll"
        );
        assert_eq!(
            fs::read(bin_dir.join("D3D12").join("D3D12Core.dll")).unwrap(),
            b"fake-agility",
            "mutating cache\\native\\D3D12\\D3D12Core.dll must NEVER modify bin\\D3D12\\D3D12Core.dll"
        );
        // Re-running staging cleanly repairs the modified cache copy from bin_dir.
        stage_native_runtime_dir(&rebuilt.native_dir, &bin_dir).expect("restage repair");
        assert_eq!(fs::read(&staged_dll).unwrap(), b"fake-runtime-dll");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_dll_inputs_and_insufficient_header_slack() {
        let mut dll_img = build_synthetic_xbox_exe();
        // Set IMAGE_FILE_DLL (0x2000) in COFF Characteristics.
        let coff = layout::file_header_offset(&dll_img).unwrap();
        let chars_off = coff + layout::FILE_HEADER_CHARACTERISTICS;
        let orig_chars = u16::from_le_bytes([dll_img[chars_off], dll_img[chars_off + 1]]);
        dll_img[chars_off..chars_off + 2].copy_from_slice(&(orig_chars | 0x2000).to_le_bytes());
        assert!(matches!(
            build_native_pe(&dll_img),
            Err(NativePeError::Unsupported(_))
        ));

        // Poison header slack after the 4 section headers with non-zero byte.
        let mut tight = build_synthetic_xbox_exe();
        let opt = layout::optional_header_offset(&tight).unwrap();
        let slack_off = opt + 240 + 4 * 40;
        tight[slack_off] = 0xFF;
        assert!(matches!(
            build_native_pe(&tight),
            Err(NativePeError::Layout(_))
        ));
    }
}

//! PE image header/import/export inspector (`pegasus inspect` and `pegasus lib-exports`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use pegasus_pe::implib::ImportLibrary;
use pegasus_pe::layout::dll_flags;
use pegasus_pe::{ImageInfo, ImportModule};

const DLL_CHARACTERISTIC_BITS: &[(u16, &str)] = &[
    (dll_flags::HIGH_ENTROPY_VA, "high-entropy-va"),
    (dll_flags::DYNAMIC_BASE, "dynamic-base"),
    (dll_flags::FORCE_INTEGRITY, "force-integrity"),
    (dll_flags::NX_COMPAT, "nx"),
    (dll_flags::APPCONTAINER, "appcontainer"),
    (dll_flags::GUARD_CF, "cfg"),
];

/// Reads and prints a structured summary of one PE32+ executable or DLL.
pub fn run(file: &Path, list_imports: bool, list_exports: bool) -> Result<()> {
    let raw = std::fs::read(file)
        .with_context(|| format!("failed to read PE image {}", file.display()))?;
    let image = ImageInfo::parse(&raw)
        .with_context(|| format!("failed to parse PE headers in {}", file.display()))?;

    print_header_summary(file, &raw, &image);
    print_sections(&image);
    print_imports(&image, list_imports);
    print_exports(&image, list_exports);
    Ok(())
}

/// Parses a COFF import archive (`.lib`) and reports exported symbols grouped by DLL.
pub fn lib_exports(lib: &Path, list: bool) -> Result<()> {
    let raw = std::fs::read(lib)
        .with_context(|| format!("failed to read import library {}", lib.display()))?;
    let archive = ImportLibrary::parse(&raw)
        .with_context(|| format!("failed to parse import library {}", lib.display()))?;

    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in &archive.imports {
        grouped
            .entry(entry.dll.to_ascii_lowercase())
            .or_default()
            .push(entry.export.to_string());
    }

    println!(
        "{} exports from {} DLLs ({} other members)",
        archive.imports.len(),
        grouped.len(),
        archive.other_members
    );
    for (dll_name, symbols) in &grouped {
        println!("{dll_name:<60} {:>5}", symbols.len());
        if list {
            for sym in symbols {
                println!("    {sym}");
            }
        }
    }
    Ok(())
}

fn print_header_summary(file: &Path, raw: &[u8], info: &ImageInfo) {
    let digest = blake3::hash(raw).to_hex();
    let image_kind = if info.is_dll() { "dll" } else { "exe" };

    println!("file           {}", file.display());
    println!("blake3         {digest}");
    if let Some(cv) = &info.codeview {
        println!("pdb            {}  (key {})", cv.pdb_path, cv.symbol_key());
    }

    let rows: [(&str, String); 7] = [
        ("kind", image_kind.to_owned()),
        (
            "subsystem",
            format!("{} ({})", info.subsystem, info.subsystem_name()),
        ),
        (
            "image base",
            format!("{:#x}  size {:#x}", info.image_base, info.size_of_image),
        ),
        ("entry rva", format!("{:#x}", info.entry_rva)),
        (
            "stack",
            format!(
                "reserve {:#x} commit {:#x}",
                info.stack_reserve, info.stack_commit
            ),
        ),
        (
            "dll flags",
            format!(
                "{:#06x}{}",
                info.dll_characteristics,
                describe_dll_characteristics(info.dll_characteristics)
            ),
        ),
        (
            "relocations",
            format!(
                "{}   exception table {}   load config {}",
                flag_word(info.has_relocations),
                flag_word(info.has_exception_table),
                flag_word(info.has_load_config)
            ),
        ),
    ];
    for (field, value) in rows {
        println!("{field:<14} {value}");
    }
    if let Some(tls_dir) = &info.tls {
        println!("tls            {} callback(s)", tls_dir.callback_rvas.len());
    }
}

fn print_sections(info: &ImageInfo) {
    println!("\nsections");
    for sec in &info.sections {
        let clean_name = sec.name.trim_end_matches('\0');
        println!(
            "  {clean_name:<8} rva {:#010x} vsize {:#010x} raw {:#010x} flags {:#010x}",
            sec.rva, sec.virtual_size, sec.file_size, sec.characteristics
        );
    }
}

fn print_imports(info: &ImageInfo, list_symbols: bool) {
    println!(
        "\nimports        {} functions from {} DLLs",
        info.import_count(),
        info.imports.len()
    );
    print_import_modules(&info.imports, list_symbols);

    if !info.delay_imports.is_empty() {
        println!("\ndelay-load imports");
        print_import_modules(&info.delay_imports, list_symbols);
    }
}

fn print_import_modules(modules: &[ImportModule], list_symbols: bool) {
    for module in modules {
        println!("  {:<48} {:>5}", module.dll, module.entries.len());
        if list_symbols {
            for item in &module.entries {
                println!("      {}", item.symbol);
            }
        }
    }
}

fn print_exports(info: &ImageInfo, list_symbols: bool) {
    println!("\nexports        {}", info.exports.len());
    if !list_symbols {
        return;
    }
    for exp in &info.exports {
        let display_name = exp.name.as_deref().unwrap_or("(by ordinal)");
        if let Some(target) = &exp.forward {
            println!("  {:>5}  {display_name} -> {target}", exp.ordinal);
        } else if let Some(rva) = exp.rva {
            println!("  {:>5}  {display_name}  {rva:#x}", exp.ordinal);
        } else {
            println!("  {:>5}  {display_name}", exp.ordinal);
        }
    }
}

fn flag_word(present: bool) -> &'static str {
    if present { "yes" } else { "no" }
}

fn describe_dll_characteristics(bits: u16) -> String {
    let active: Vec<&str> = DLL_CHARACTERISTIC_BITS
        .iter()
        .filter_map(|&(mask, label)| ((bits & mask) != 0).then_some(label))
        .collect();
    if active.is_empty() {
        String::new()
    } else {
        format!("  ({})", active.join(", "))
    }
}

#[cfg(test)]
mod inspect_tests {
    use pegasus_pe::layout::dll_flags;

    use super::{describe_dll_characteristics, flag_word};

    #[test]
    fn formats_dll_characteristics_and_booleans() {
        assert_eq!(flag_word(true), "yes");
        assert_eq!(flag_word(false), "no");
        assert_eq!(describe_dll_characteristics(0), "");
        assert_eq!(
            describe_dll_characteristics(
                dll_flags::HIGH_ENTROPY_VA | dll_flags::DYNAMIC_BASE | dll_flags::NX_COMPAT
            ),
            "  (high-entropy-va, dynamic-base, nx)"
        );
        assert_eq!(
            describe_dll_characteristics(dll_flags::GUARD_CF | dll_flags::APPCONTAINER),
            "  (appcontainer, cfg)"
        );
    }
}

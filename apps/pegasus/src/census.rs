//! Import coverage census across title PE images (`pegasus census`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::Result;
use pegasus_hle::{HleResolver, HostPolicy};
use pegasus_loader::Provenance;
use pegasus_pe::{ImageInfo, ImportSymbol};

#[derive(Default)]
struct ModuleCoverage {
    unique_symbols: BTreeSet<ImportSymbol>,
    hle_count: usize,
    host_count: usize,
    missing_count: usize,
    referencing_images: BTreeSet<PathBuf>,
}

impl ModuleCoverage {
    fn record_symbol(&mut self, symbol: &ImportSymbol, origin: Option<Provenance>) {
        if !self.unique_symbols.insert(symbol.clone()) {
            return;
        }
        match origin {
            Some(Provenance::Hle) => self.hle_count += 1,
            Some(Provenance::Host) => self.host_count += 1,
            Some(Provenance::Title) => unreachable!("census does not map title-supplied DLLs"),
            None => self.missing_count += 1,
        }
    }
}

#[derive(Default)]
struct CensusCollector {
    scanned_images: usize,
    unreadable_files: Vec<(PathBuf, String)>,
    per_dll: BTreeMap<String, ModuleCoverage>,
    missing_by_symbol: BTreeMap<(String, String), BTreeSet<PathBuf>>,
}

impl CensusCollector {
    fn scan_root(&mut self, root: &Path, resolver: &HleResolver) {
        let walker = walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok);
        for entry in walker {
            let file_path = entry.path();
            if !entry.file_type().is_file() || !has_pe_signature(file_path) {
                continue;
            }
            self.scan_image(file_path, resolver);
        }
    }

    fn scan_image(&mut self, file_path: &Path, resolver: &HleResolver) {
        let parsed = std::fs::read(file_path)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| ImageInfo::parse(&bytes).map_err(anyhow::Error::from));
        let image = match parsed {
            Ok(info) => info,
            Err(err) => {
                self.unreadable_files
                    .push((file_path.to_path_buf(), err.to_string()));
                return;
            }
        };

        self.scanned_images += 1;
        for import_mod in image.imports.iter().chain(&image.delay_imports) {
            let dll_key = import_mod.dll.to_ascii_lowercase();
            let bucket = self.per_dll.entry(dll_key.clone()).or_default();
            bucket.referencing_images.insert(file_path.to_path_buf());

            for item in &import_mod.entries {
                let resolved = resolver.classify(&import_mod.dll, &item.symbol);
                if resolved.is_none() {
                    self.missing_by_symbol
                        .entry((dll_key.clone(), item.symbol.to_string()))
                        .or_default()
                        .insert(file_path.to_path_buf());
                }
                bucket.record_symbol(&item.symbol, resolved);
            }
        }
    }

    fn ranked_missing(&self) -> Vec<((&str, &str), usize)> {
        let mut rows: Vec<_> = self
            .missing_by_symbol
            .iter()
            .map(|((dll, sym), users)| ((dll.as_str(), sym.as_str()), users.len()))
            .collect();
        rows.sort_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        rows
    }

    fn render_report(&self, list_missing: bool) {
        println!(
            "{} images scanned, {} unreadable",
            self.scanned_images,
            self.unreadable_files.len()
        );
        for (path, err) in &self.unreadable_files {
            println!("  skipped {}: {err}", path.display());
        }

        println!(
            "\n{:<56} {:>6} {:>6} {:>6} {:>8} {:>7}",
            "dll", "funcs", "hle", "host", "missing", "images"
        );
        let mut sum_funcs = 0usize;
        let mut sum_hle = 0usize;
        let mut sum_host = 0usize;
        let mut sum_missing = 0usize;

        for (dll, cov) in &self.per_dll {
            let fn_cnt = cov.unique_symbols.len();
            println!(
                "{dll:<56} {fn_cnt:>6} {:>6} {:>6} {:>8} {:>7}",
                cov.hle_count,
                cov.host_count,
                cov.missing_count,
                cov.referencing_images.len()
            );
            sum_funcs += fn_cnt;
            sum_hle += cov.hle_count;
            sum_host += cov.host_count;
            sum_missing += cov.missing_count;
        }
        println!(
            "{:<56} {sum_funcs:>6} {sum_hle:>6} {sum_host:>6} {sum_missing:>8}",
            "TOTAL"
        );

        if list_missing {
            println!("\nmissing (by number of images using it)");
            for ((dll, sym), users) in self.ranked_missing() {
                println!("  {users:>4}  {dll}!{sym}");
            }
        }
    }
}

/// Checks whether a file begins with the 2-byte DOS `MZ` header magic.
fn has_pe_signature(path: &Path) -> bool {
    let mut header = [0u8; 2];
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    file.read_exact(&mut header).is_ok() && header == *b"MZ"
}

/// Scans PE binaries beneath `paths` (or `PEGASUS_GAME_DIR`) and prints HLE/host coverage.
pub fn run(paths: Vec<PathBuf>, strict: bool, list_missing: bool) -> Result<()> {
    let search_roots = crate::default_paths(paths)?;
    let policy = if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    };
    let resolver = HleResolver::new(policy);

    let mut collector = CensusCollector::default();
    for root in &search_roots {
        collector.scan_root(root, &resolver);
    }
    collector.render_report(list_missing);
    Ok(())
}

#[cfg(test)]
mod census_tests {
    use std::path::PathBuf;

    use pegasus_loader::Provenance;
    use pegasus_pe::ImportSymbol;

    use super::{CensusCollector, ModuleCoverage};

    #[test]
    fn deduplicates_symbols_and_ranks_missing_by_frequency() {
        let mut cov = ModuleCoverage::default();
        let sym_a = ImportSymbol::Name {
            hint: 0,
            name: "Alpha".to_owned(),
        };
        let sym_b = ImportSymbol::Name {
            hint: 0,
            name: "Beta".to_owned(),
        };
        cov.record_symbol(&sym_a, Some(Provenance::Hle));
        cov.record_symbol(&sym_a, Some(Provenance::Hle));
        cov.record_symbol(&sym_b, None);
        assert_eq!(cov.unique_symbols.len(), 2);
        assert_eq!(cov.hle_count, 1);
        assert_eq!(cov.missing_count, 1);

        let mut collector = CensusCollector::default();
        collector
            .missing_by_symbol
            .entry(("foo.dll".to_owned(), "One".to_owned()))
            .or_default()
            .insert(PathBuf::from("a.exe"));
        let two_users = collector
            .missing_by_symbol
            .entry(("bar.dll".to_owned(), "Two".to_owned()))
            .or_default();
        two_users.insert(PathBuf::from("a.exe"));
        two_users.insert(PathBuf::from("b.exe"));

        let ranked = collector.ranked_missing();
        assert_eq!(ranked[0], (("bar.dll", "Two"), 2));
        assert_eq!(ranked[1], (("foo.dll", "One"), 1));
    }
}

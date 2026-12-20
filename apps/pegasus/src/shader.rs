//! Shader container discovery and RDNA2/DXIL survey command (`pegasus shader-info`).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use memchr::memmem;
use pegasus_game::sgd5;
use pegasus_shader::gfx10::{self, Instruction};
use pegasus_shader::{
    Container, DxilProgram, FourCC, HwStage, NativeProgram, ShaderError, native_programs,
};

/// Upper file size cap for in-memory scanning (2 GiB).
pub(crate) const MAX_FILE: u64 = 2 * 1024 * 1024 * 1024;

/// A located DXBC shader container, either uncompressed in-place or inside an `SGD5` frame.
pub(crate) enum Source<'a> {
    Packed(sgd5::Record<'a>),
    Raw { data: &'a [u8], offset: usize },
}

impl Source<'_> {
    /// Formats a compact diagnostic location suffix for stdout/stderr reporting.
    pub(crate) fn label(&self) -> String {
        match self {
            Self::Packed(rec) => {
                let sym = rec.name.unwrap_or("?");
                format!("@{:#x} {sym}", rec.offset)
            }
            Self::Raw { offset, .. } => format!("@{offset:#x}"),
        }
    }

    /// Returns the container payload bytes, inflating compressed `SGD5` records on demand.
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Self::Packed(rec) => rec.unpack().map(Cow::Owned),
            Self::Raw { data, .. } => Some(Cow::Borrowed(data)),
        }
    }
}

/// Discovers every `SGD5`-packed shader record and standalone `DXBC` container inside `data`.
pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut found = Vec::new();
    if sgd5::is_sgd5(data) {
        for rec in sgd5::records(data) {
            found.push(Source::Packed(rec));
        }
    }
    for offset in memmem::find_iter(data, b"DXBC") {
        if let Ok(parsed) = Container::parse(&data[offset..]) {
            let end = offset + parsed.size;
            found.push(Source::Raw {
                offset,
                data: &data[offset..end],
            });
        }
    }
    found
}

#[derive(Default)]
struct NativeSurvey {
    containers_with_native: usize,
    programs_by_stage: BTreeMap<HwStage, usize>,
    read_failures: BTreeMap<String, usize>,
    decoded_programs: usize,
    decoded_instructions: usize,
    missing_mnemonics: BTreeMap<String, usize>,
    decode_failures: BTreeMap<&'static str, usize>,
}

#[derive(Default)]
struct SurveyReport {
    files_with_hits: usize,
    total_containers: usize,
    has_dxil_chunk: usize,
    has_bitcode: usize,
    pc_standard_layout: usize,
    xdat_prefixes: usize,
    xbop_trailers: usize,
    program_kinds: BTreeMap<String, usize>,
    native: NativeSurvey,
}

impl SurveyReport {
    fn scan_root(&mut self, root: &Path, verbose: bool, disasm: bool) {
        let entries = walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok);
        for entry in entries {
            if !entry.file_type().is_file() {
                continue;
            }
            let file_path = entry.path();
            let file_len = entry.metadata().map_or(0, |meta| meta.len());
            if file_len > MAX_FILE {
                eprintln!("skipping large file {}", file_path.display());
                continue;
            }
            let Ok(blob) = std::fs::read(file_path) else {
                continue;
            };
            self.inspect_blob(file_path, &blob, verbose, disasm);
        }
    }

    fn inspect_blob(&mut self, file_path: &Path, blob: &[u8], verbose: bool, disasm: bool) {
        let mut hits_in_file = 0usize;
        for src in sources(blob) {
            let Some(payload) = src.bytes() else {
                eprintln!("corrupt record {}{}", file_path.display(), src.label());
                continue;
            };
            let Ok(dxbc) = Container::parse(&payload) else {
                continue;
            };
            hits_in_file += 1;
            self.inspect_container(file_path, &src, &dxbc, verbose, disasm);
        }
        if hits_in_file > 0 {
            self.files_with_hits += 1;
        }
    }

    fn inspect_container(
        &mut self,
        file_path: &Path,
        src: &Source<'_>,
        dxbc: &Container<'_>,
        verbose: bool,
        disasm: bool,
    ) {
        self.total_containers += 1;
        let dxil_part = dxbc.part(FourCC::DXIL);
        if dxil_part.is_some() {
            self.has_dxil_chunk += 1;
        }

        let bitcode_desc = match dxil_part.and_then(|part| DxilProgram::parse(part.data).ok()) {
            Some(prog) => {
                self.has_bitcode += 1;
                let extras = prog.xbox_extras();
                if prog.is_standard_layout() {
                    self.pc_standard_layout += 1;
                }
                if extras.xdat {
                    self.xdat_prefixes += 1;
                }
                if extras.xbop {
                    self.xbop_trailers += 1;
                }
                *self
                    .program_kinds
                    .entry(format!("{:?}", prog.kind))
                    .or_default() += 1;
                format!(
                    "{:?} sm{}.{} bitcode {} B, xdat {}, xbop {}",
                    prog.kind,
                    prog.shader_model.0,
                    prog.shader_model.1,
                    prog.bitcode.len(),
                    extras.xdat,
                    extras.xbop
                )
            }
            None => "no parsable DXIL program".to_owned(),
        };

        let mut disasm_lines = Vec::new();
        let native_desc = match dxil_part.map(|part| native_programs(part.data)) {
            Some(Ok(programs)) if !programs.is_empty() => {
                self.inspect_native_group(&programs, disasm, &mut disasm_lines)
            }
            Some(Err(err)) => {
                *self
                    .native
                    .read_failures
                    .entry(err.to_string())
                    .or_default() += 1;
                format!(", native: {err}")
            }
            _ => String::new(),
        };

        if verbose {
            println!(
                "{}{}: {bitcode_desc}{native_desc}",
                file_path.display(),
                src.label()
            );
            for line in disasm_lines {
                println!("{line}");
            }
        }
    }

    fn inspect_native_group(
        &mut self,
        programs: &[NativeProgram],
        disasm: bool,
        disasm_lines: &mut Vec<String>,
    ) -> String {
        self.native.containers_with_native += 1;
        let mut stage_notes = Vec::with_capacity(programs.len());

        for prog in programs {
            *self.native.programs_by_stage.entry(prog.stage).or_default() += 1;
            stage_notes.push(format!("{:?} {} B", prog.stage, prog.code.len()));

            match gfx10::decode(&prog.code) {
                Ok(insts) => {
                    self.native.decoded_programs += 1;
                    self.native.decoded_instructions += insts.len();
                    for inst in &insts {
                        if inst.name().is_none() {
                            let tag = format!("{:?} {:#x}", inst.encoding, inst.opcode);
                            *self.native.missing_mnemonics.entry(tag).or_default() += 1;
                        }
                    }
                    if disasm {
                        append_disassembly(prog, &insts, disasm_lines);
                    }
                }
                Err(err) => {
                    let cause = match err {
                        ShaderError::Isa { reason, .. } => reason,
                        _ => "other",
                    };
                    *self.native.decode_failures.entry(cause).or_default() += 1;
                    stage_notes.push(format!("({err})"));
                }
            }
        }
        format!(", native {}", stage_notes.join(" "))
    }

    fn print_summary(&self) {
        println!(
            "containers found       {} (in {} files)",
            self.total_containers, self.files_with_hits
        );
        println!("  with DXIL part       {}", self.has_dxil_chunk);
        println!("  with LLVM bitcode    {}", self.has_bitcode);
        println!("  PC-standard layout   {}", self.pc_standard_layout);
        println!("  XDAT prefix          {}", self.xdat_prefixes);
        println!("  xbop trailer         {}", self.xbop_trailers);
        for (kind, count) in &self.program_kinds {
            println!("  {kind:<20} {count}");
        }
        println!(
            "  with native code     {}",
            self.native.containers_with_native
        );
        for (stage, count) in &self.native.programs_by_stage {
            let label = format!("{stage:?}");
            println!("    {label:<18} {count}");
        }
        for (reason, count) in &self.native.read_failures {
            println!("  native unreadable    {count}: {reason}");
        }
        if self.native.containers_with_native > 0 {
            println!(
                "  decoded programs     {} ({} instructions)",
                self.native.decoded_programs, self.native.decoded_instructions
            );
            for (cause, count) in &self.native.decode_failures {
                println!("  decode failed        {count}: {cause}");
            }
            let mut ranked: Vec<_> = self.native.missing_mnemonics.iter().collect();
            ranked.sort_by(|lhs, rhs| rhs.1.cmp(lhs.1).then_with(|| lhs.0.cmp(rhs.0)));
            for (opcode, count) in ranked.into_iter().take(10) {
                println!("  opcode not in table  {opcode} x{count}");
            }
        }
        if self.total_containers == 0 {
            println!("(none found: shaders may sit in compressed or encrypted archives)");
        }
    }
}

fn append_disassembly(prog: &NativeProgram, insts: &[Instruction], out: &mut Vec<String>) {
    let fnv_key = pegasus_shader::emit::code_key(&prog.code);
    out.push(format!(
        "    code {} B, FNV-1a {fnv_key:#018x}",
        prog.code.len()
    ));
    for param in &prog.layout {
        out.push(format!("    {param:?}"));
    }
    for used in &prog.used {
        out.push(format!("    {used:?}"));
    }
    for inst in insts {
        out.push(format_isa_row(inst, prog.wave64));
    }
}

fn format_isa_row(inst: &Instruction, wave64: bool) -> String {
    let hex_words: Vec<String> = inst.words.iter().map(|w| format!("{w:08X}")).collect();
    let mnemonic = if inst.name().is_some() {
        inst.text(wave64)
    } else {
        format!("<{:?} {:#x}>", inst.encoding, inst.opcode)
    };
    format!(
        "    {:06x}: {:<44} {mnemonic}",
        inst.offset,
        hex_words.join(" ")
    )
}

/// Walks the supplied paths (or `PEGASUS_GAME_DIR`), surveying all discovered shader containers.
pub fn run(paths: Vec<PathBuf>, verbose: bool, disasm: bool) -> Result<()> {
    let roots = crate::default_paths(paths)?;
    let mut report = SurveyReport::default();
    for root in &roots {
        report.scan_root(root, verbose, disasm);
    }
    report.print_summary();
    Ok(())
}

#[cfg(test)]
mod shader_survey_tests {
    use super::{Source, sources};

    fn synthetic_empty_dxbc() -> Vec<u8> {
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]); // checksum placeholder
        buf.extend_from_slice(&1u32.to_le_bytes()); // version
        buf.extend_from_slice(&32u32.to_le_bytes()); // total container size
        buf.extend_from_slice(&0u32.to_le_bytes()); // part count
        buf
    }

    #[test]
    fn locates_embedded_dxbc_and_trims_trailing_bytes() {
        let mut blob = vec![0xAA; 12];
        let dxbc = synthetic_empty_dxbc();
        blob.extend_from_slice(&dxbc);
        blob.extend_from_slice(&[0x55; 19]);

        let items = sources(&blob);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].label(), "@0xc");
        assert_eq!(items[0].bytes().as_deref(), Some(dxbc.as_slice()));
        assert!(matches!(items[0], Source::Raw { offset: 12, .. }));
    }

    #[test]
    fn empty_or_unrecognized_buffer_returns_no_sources() {
        assert!(sources(&[]).is_empty());
        assert!(sources(b"not a dxbc or sgd5 stream").is_empty());
    }
}

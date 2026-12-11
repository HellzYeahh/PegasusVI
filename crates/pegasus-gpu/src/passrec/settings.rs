//! What the recorder is asked to do: `PEGASUS_RECORD` and the
//! `PEGASUS_RECORD_*` variables beside it, read once at the first use.

use crate::pipeline::host::HostPipeline;

/// Placed footprints, and so every copy in a buffer of ours, start on a
/// multiple of this many bytes.
pub(super) const ALIGN: u64 = 512;
/// Bytes of the read-back buffer a save of the ring passes its copies
/// through.
pub(super) const STAGING: u64 = 64 << 20;
/// Frames after which executions on lists never submitted, and pool chunks
/// whose lists never ran, are given up.
pub(super) const GIVE_UP: u64 = 120;
/// Frames whose records the ring keeps. A flash in frame b is found when
/// frame b+1's rows are read, which can be three presents later with the
/// flash detector's four slots ([`SLOTS`]); the ring must then still hold
/// frames b-1 to b+4.
pub(super) const RING_FRAMES: usize = 8;
/// The most bytes kept of one constant view.
pub(super) const CONST_MAX: u32 = 4096;
/// Saves of the ring at most in a run, and the frames between two of them.
pub(super) const MOST_SAVES: u32 = 6;
pub(super) const REARM: u64 = 120;
/// The flash detector samples this many rows of the shown picture (a
/// multiple of 4: four rows make a band) in this many columns of blocks.
pub(super) const FLASH_ROWS: u32 = 36;
pub(super) const FLASH_COLUMNS: u32 = 32;
/// A block flashes when it differs by more than `JUMP` from the frames on
/// both sides while those two agree within `AGREE`; `FLASH_BLOCKS` such
/// blocks make a flash.
pub(super) const JUMP: f32 = 0.06;
pub(super) const AGREE: f32 = 0.02;
pub(super) const FLASH_BLOCKS: u32 = 1;
/// The crop is applied only to textures at least this many texels wide and
/// high.
pub(super) const CROP_MIN: u32 = 64;
/// Read-back slots of the flash detector: a present's rows are read once
/// their copy has run, at most this many presents later.
pub(super) const SLOTS: usize = 4;

/// One watched program.
pub(super) struct Watch {
    /// The first 8 or 16 digits of the program's hash, lowercase.
    pub(super) digits: String,
    /// Its textures are copied as well (no `:c` after the digits).
    pub(super) textures: bool,
}

impl Watch {
    /// One entry of `PEGASUS_RECORD`: 8 or 16 hex digits, an `0x` in front
    /// and the case ignored, then `:c` when only the constants are wanted.
    fn parse(entry: &str) -> Option<Watch> {
        let (number, suffix) = match entry.split_once(':') {
            Some(halves) => halves,
            None => (entry, ""),
        };
        let digits = number.trim().trim_start_matches("0x").to_ascii_lowercase();
        let textures = match suffix.trim() {
            "" => true,
            "c" => false,
            _ => return None,
        };
        let is_hex = digits.bytes().all(|b| b.is_ascii_hexdigit());
        (is_hex && (digits.len() == 8 || digits.len() == 16)).then_some(Watch { digits, textures })
    }

    /// The entry as the start-up line and an index name it.
    pub(super) fn label(&self) -> String {
        let suffix = if self.textures { "" } else { ":c" };
        format!("{}{suffix}", self.digits)
    }

    pub(super) fn hits(&self, hash: &str) -> bool {
        let wanted = self.digits.as_bytes();
        hash.as_bytes()
            .get(..wanted.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(wanted))
    }
}

/// Everything the variables set.
pub(super) struct Settings {
    pub(super) programs: Vec<Watch>,
    /// Executions of one watched entry recorded in full per frame.
    pub(super) full_per_frame: u32,
    /// Texture copies, and constant views, a frame.
    pub(super) copies: u32,
    pub(super) consts: u32,
    /// Bytes of the ring on the card.
    pub(super) ring: u64,
    /// The flash detector runs.
    pub(super) flash: bool,
    /// x, y, w, h of the box copied, in fractions of each texture.
    pub(super) crop: Option<[f32; 4]>,
    /// Whether depth textures are copied as well.
    pub(super) depth: bool,
    /// Continuous recording: the pool, one chunk of it, the bytes allowed to
    /// wait for the writer, and the bytes a session may write.
    pub(super) pool: u64,
    pub(super) chunk: u64,
    pub(super) backlog: u64,
    pub(super) session_cap: u64,
}

impl Settings {
    /// The settings `look` gives (a variable's value, `None` when it is not
    /// set or blank), or none when no program is watched. Warns about
    /// entries it leaves out and states the result in one debug line.
    pub(super) fn read(look: impl Fn(&str) -> Option<String>) -> Option<Settings> {
        let listed = look("PEGASUS_RECORD")?;
        let mut chosen = Vec::new();
        for entry in listed.split(',').map(str::trim) {
            if entry.is_empty() {
                continue;
            }
            match Watch::parse(entry) {
                Some(w) => chosen.push(w),
                None => tracing::warn!(
                    "PEGASUS_RECORD: {entry:?} is not 8 or 16 hex digits with an optional :c; left out"
                ),
            }
        }
        if chosen.is_empty() {
            tracing::warn!("PEGASUS_RECORD: names no program, the pass recorder is off");
            return None;
        }
        let cropped = look("PEGASUS_RECORD_CROP").and_then(|text| {
            let parsed = crop_of(&text);
            if parsed.is_none() {
                tracing::warn!(
                    "PEGASUS_RECORD_CROP: {text:?} is not x,y,w,h in fractions of a texture, textures are copied whole"
                );
            }
            parsed
        });
        let number = |name: &str, fallback: u64| -> u64 {
            look(name)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(fallback)
        };
        let count = |name: &str, fallback: u32| -> u32 {
            look(name)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(fallback)
        };
        let mebibytes = |name: &str, fallback: u64| number(name, fallback).max(1) << 20;
        let read = Settings {
            full_per_frame: count("PEGASUS_RECORD_FIRST", 4).max(1),
            copies: count("PEGASUS_RECORD_COPIES", 64),
            consts: count("PEGASUS_RECORD_CONSTANTS", 512),
            ring: mebibytes("PEGASUS_RECORD_RING_MB", 2048),
            flash: look("PEGASUS_RECORD_FLASH").as_deref() == Some("1"),
            depth: count("PEGASUS_RECORD_DEPTH", 1) != 0,
            pool: mebibytes("PEGASUS_RECORD_POOL_MB", 1024),
            chunk: mebibytes("PEGASUS_RECORD_CHUNK_MB", 128),
            backlog: mebibytes("PEGASUS_RECORD_BACKLOG_MB", 1536),
            session_cap: number("PEGASUS_RECORD_TOGGLE_GB", 40).max(1) << 30,
            crop: cropped,
            programs: chosen,
        };
        tracing::debug!("{}", read.summary());
        Some(read)
    }

    /// The watched entry a stage of `program` matches first, and whether any
    /// entry it matches wants textures.
    pub(super) fn watching(&self, program: &HostPipeline) -> Option<(usize, bool)> {
        let mut first_hit: Option<usize> = None;
        let mut want_textures = false;
        for stage in &program.stages {
            for (at, w) in self.programs.iter().enumerate() {
                if w.hits(&stage.shader.hash) {
                    first_hit = Some(first_hit.unwrap_or(at));
                    want_textures |= w.textures;
                }
            }
        }
        first_hit.map(|at| (at, want_textures))
    }

    /// The start-up line: every setting and limit.
    pub(super) fn summary(&self) -> String {
        let names: Vec<String> = self.programs.iter().map(Watch::label).collect();
        let detector = if self.flash {
            format!(
                "on ({FLASH_ROWS} rows, {FLASH_COLUMNS} columns, a block jumps by more than {JUMP} from both \
                 neighbours that agree within {AGREE}, {FLASH_BLOCKS} block(s))"
            )
        } else {
            String::from("off")
        };
        let cropped = match self.crop {
            Some(fractions) => {
                format!("{fractions:?} (textures of {CROP_MIN} texels or more a side)")
            }
            None => String::from("none"),
        };
        let depth = match self.depth {
            true => "copied whole",
            false => "left out",
        };
        format!(
            "pass recorder (PEGASUS_RECORD): watching {}; the first {} executions of each a frame in full; \
             {RING_FRAMES} frames kept, ring {} MiB, at most {} texture copies and {} constant ranges \
             ({CONST_MAX} bytes each) a frame; flash detector {detector}; {MOST_SAVES} saves at most, \
             {REARM} frames apart; toggle pool {} MiB in chunks of {} MiB, backlog {} MiB, {} GiB a session; \
             crop {cropped}, depth textures {depth}; F8 starts and stops continuous recording",
            names.join(", "),
            self.full_per_frame,
            self.ring >> 20,
            self.copies,
            self.consts,
            self.pool >> 20,
            self.chunk >> 20,
            self.backlog >> 20,
            self.session_cap >> 30,
        )
    }
}

/// `PEGASUS_RECORD_CROP`'s x,y,w,h: four fractions of a texture, the box
/// inside it and not empty. Words that are no number are skipped.
fn crop_of(text: &str) -> Option<[f32; 4]> {
    let values: Vec<f32> = text
        .split(',')
        .filter_map(|word| word.trim().parse().ok())
        .collect();
    let [x, y, w, h] = values[..] else {
        return None;
    };
    let fractions = [x, y, w, h];
    let inside = fractions.iter().all(|v| (0.0..=1.0).contains(v));
    let fits = x + w <= 1.0 + 1e-6 && y + h <= 1.0 + 1e-6;
    (inside && w > 0.0 && h > 0.0 && fits).then_some(fractions)
}

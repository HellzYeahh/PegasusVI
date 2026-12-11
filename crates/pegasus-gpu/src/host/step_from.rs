//! Where a submission's copy and fill steps come from (`Step::TitleCopy` and
//! `Step::UploadFill` in `host.rs`), so that diagnostics builds can count the
//! steps by source (`crate::safecopy::steps_line`). The order of the
//! sources is the order of their counters there.

/// What asked for a copy or fill step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepSource {
    /// A copy: the title copied a region of one buffer to another
    /// (`list.rs`, `copy_buffer_region`).
    RegionCopy,
    /// A copy: the title copied one whole buffer to another (`list.rs`,
    /// `copy_resource`).
    WholeCopy,
    /// A fill for a constant buffer view in a descriptor table (`draw.rs`).
    TableFill,
    /// A fill for a root constant buffer view whose address is not a
    /// multiple of 256 bytes (`draw.rs`, `root_view`).
    RootFill,
    /// A fill of a block of upload memory the list lent the title
    /// (`draw.rs`, `upload_view`).
    UploadFill,
    /// A fill of the buffer footprint a texture copy reads (`list.rs`).
    FootprintFill,
}

/// What each source is called on the steps' line, by its place in the enum.
#[cfg(feature = "diagnostics")]
const NAMES: [&str; 6] = [
    "title buffer-region copies",
    "title whole-buffer copies",
    "fills for table constant views",
    "fills for root constant views not on 256 bytes",
    "fills of upload blocks",
    "fills of texture copy footprints",
];

#[cfg(feature = "diagnostics")]
impl StepSource {
    /// Every source, in counter order.
    pub(crate) const ALL: [StepSource; 6] = [
        StepSource::RegionCopy,
        StepSource::WholeCopy,
        StepSource::TableFill,
        StepSource::RootFill,
        StepSource::UploadFill,
        StepSource::FootprintFill,
    ];

    /// How many sources there are: the steps' counters per source.
    pub(crate) const N: usize = Self::ALL.len();

    /// The source's words on the steps' line.
    pub(crate) fn label(self) -> &'static str {
        NAMES[self as usize]
    }
}

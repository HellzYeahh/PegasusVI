//! The text of `frame-<n>-bytes.txt`: per draw of a program
//! `PEGASUS_DUMP_DRAW_BYTES` names, each view's first bytes as title memory
//! held them when the draw was recorded and as the host copy held them
//! before the draw ran, with where the two differ.

use std::fmt::Write;

/// One view of a draw, as read.
pub(super) struct ViewRead {
    /// Its name and kind (`s1+8 srv`).
    pub(super) label: String,
    pub(super) address: u64,
    /// Bytes read (at most one slot).
    pub(super) len: u64,
    pub(super) note: String,
    /// Title memory's bytes; `None` when they could not be read.
    pub(super) title: Option<Vec<u8>>,
    /// The readback slot and the bytes copied there, with what the host
    /// buffer is (`<what>+<offset>`), or why nothing was copied.
    pub(super) host: Result<(u64, u64, String), String>,
}

/// One draw: the frame it was recorded for, its line in the frame's
/// operations, its stage, lines to print with it, its views.
pub(super) struct DrawRead {
    pub(super) frame: u64,
    pub(super) op: u64,
    pub(super) stage: String,
    pub(super) notes: Vec<String>,
    pub(super) views: Vec<ViewRead>,
}

/// The counts the file's second line and the log line give.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Totals {
    pub(super) draws: usize,
    pub(super) views: u64,
    /// Views whose host bytes were not read.
    pub(super) unread: u64,
    /// Views whose title bytes could not be read.
    pub(super) untitled: u64,
    /// Views whose two copies differ.
    pub(super) differ: u64,
}

/// ` xxxxxxxx` per 32-bit little-endian word, then a short tail byte by
/// byte after one space.
pub(super) fn hex_words(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 9 / 4 + 4);
    let mut groups = bytes.chunks_exact(4);
    for group in groups.by_ref() {
        let value = u32::from_le_bytes([group[0], group[1], group[2], group[3]]);
        let _ = write!(text, " {value:08x}");
    }
    let tail = groups.remainder();
    if !tail.is_empty() {
        text.push(' ');
        for byte in tail {
            let _ = write!(text, "{byte:02x}");
        }
    }
    text
}

/// The draws' lines (in the order given) and their counts. `host` is the
/// mapped readback buffer, `slot_bytes` apart.
pub(super) fn draw_lines(draws: &[DrawRead], host: &[u8], slot_bytes: u64) -> (String, Totals) {
    let mut out = String::new();
    let mut totals = Totals {
        draws: draws.len(),
        ..Totals::default()
    };
    for draw in draws {
        let _ = writeln!(out, "op {} stage {}", draw.op, draw.stage);
        for note in &draw.notes {
            let _ = writeln!(out, "  {note}");
        }
        for view in &draw.views {
            totals.views += 1;
            let host_bytes = view.host.as_ref().ok().map(|(slot, count, _)| {
                let from = (slot * slot_bytes) as usize;
                &host[from..from + *count as usize]
            });
            let _ = write!(
                out,
                "  {} {:#x} {} bytes",
                view.label, view.address, view.len
            );
            if !view.note.is_empty() {
                let _ = write!(out, " ({})", view.note);
            }
            if let (Some(title), Some(host_bytes), Ok((_, _, source))) =
                (&view.title, host_bytes, &view.host)
            {
                let compared = title.len().min(host_bytes.len());
                let unequal = title[..compared]
                    .iter()
                    .zip(&host_bytes[..compared])
                    .filter(|(a, b)| a != b)
                    .count();
                if unequal == 0 {
                    let short = if host_bytes.len() < title.len() {
                        " (host cut at the end of what it holds)"
                    } else {
                        ""
                    };
                    let _ = writeln!(
                        out,
                        " host {source}: same{short}\n    both {}",
                        hex_words(title)
                    );
                } else {
                    totals.differ += 1;
                    let _ = writeln!(
                        out,
                        " host {source}: DIFFERS ({unequal} of {compared} bytes)\n    title{}\n    host {}",
                        hex_words(title),
                        hex_words(host_bytes)
                    );
                }
                continue;
            }
            let host_part = match &view.host {
                Ok((_, _, source)) => format!("host {source}"),
                Err(reason) => {
                    totals.unread += 1;
                    format!("host not read: {reason}")
                }
            };
            totals.untitled += u64::from(view.title.is_none());
            let title_state = if view.title.is_some() {
                "read"
            } else {
                "unreadable"
            };
            let _ = writeln!(out, " {host_part}; title {title_state}");
            if let Some(title) = &view.title {
                let _ = writeln!(out, "    title{}", hex_words(title));
            }
            if let Some(host_bytes) = host_bytes {
                let _ = writeln!(out, "    host {}", hex_words(host_bytes));
            }
        }
    }
    (out, totals)
}

/// The file's first two lines: what it holds, and the counts (`full`:
/// views not read for want of readback slots).
pub(super) fn header(frame: u64, totals: &Totals, full: u64) -> String {
    format!(
        "draw bytes (PEGASUS_DUMP_DRAW_BYTES), one block per draw named by its line in frame-{frame}-ops.txt: the \
         leading bytes of every buffer its program reads, as title memory held them when the draw was recorded and as \
         the host copy held them when read back on the draw's own list just before it, in 32-bit little-endian words. \
         The host copy is whichever one the layer's lookup returns at that moment, so a host slot filled earlier from \
         another copy, or left null, does not show here. A `slot@` line gives what the host view heap holds at the \
         index the title's words name when the draw is recorded (NULL: no resource, reads as zeros); slots that wait \
         for a texture's host copy are only filled later, at submission\n{} draws, {} views, {} host not read, {} \
         title unreadable, {} differ, {full} not read for want of room",
        totals.draws, totals.views, totals.unread, totals.untitled, totals.differ
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_little_endian_with_a_byte_tail() {
        assert_eq!(
            hex_words(&[0x78, 0x56, 0x34, 0x12, 0xef, 0xbe, 0xad, 0xde]),
            " 12345678 deadbeef"
        );
        assert_eq!(hex_words(&[1, 0, 0, 0, 0xab, 0x0c]), " 00000001 ab0c");
        assert_eq!(hex_words(&[0x7f]), " 7f");
        assert_eq!(hex_words(&[]), "");
    }

    fn view(
        label: &str,
        title_bytes: Option<Vec<u8>>,
        host_side: Result<(u64, u64, String), String>,
    ) -> ViewRead {
        ViewRead {
            label: label.into(),
            address: 0x1000,
            len: 8,
            note: String::new(),
            title: title_bytes,
            host: host_side,
        }
    }

    #[test]
    fn same_differs_and_unread_views() {
        // Slots of 16 bytes: slot 0 equal to the title, slot 1 differing,
        // slot 2 shorter than the title.
        let mut host = vec![0u8; 48];
        host[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        host[16..24].copy_from_slice(&[1, 2, 3, 4, 9, 9, 7, 8]);
        host[32..36].copy_from_slice(&[1, 2, 3, 4]);
        let title = Some(vec![1u8, 2, 3, 4, 5, 6, 7, 8]);
        let mut with_note = view("root2 cbv", title.clone(), Ok((0, 8, "copy 7+0x40".into())));
        with_note.note = "declared 8".into();
        let draws = [
            DrawRead {
                frame: 3,
                op: 12,
                stage: "ps".into(),
                notes: vec!["slot@u1.0 -> NULL".into()],
                views: vec![
                    with_note,
                    view("s1+8 srv", title.clone(), Ok((1, 8, "copy 8+0x0".into()))),
                    view("u3 uav", title.clone(), Ok((2, 4, "copy 9+0x10".into()))),
                    view(
                        "root4 srv",
                        None,
                        Err("copy 1: no room left in the readback buffer".into()),
                    ),
                    view("root5 srv", title.clone(), Err("no host copy".into())),
                    view("root6 srv", None, Ok((0, 8, "copy 7+0x40".into()))),
                ],
            },
            DrawRead {
                frame: 3,
                op: 15,
                stage: "cs".into(),
                notes: Vec::new(),
                views: vec![],
            },
        ];
        let (text, totals) = draw_lines(&draws, &host, 16);
        assert_eq!(
            text,
            "op 12 stage ps\n\
             \x20 slot@u1.0 -> NULL\n\
             \x20 root2 cbv 0x1000 8 bytes (declared 8) host copy 7+0x40: same\n\
             \x20   both  04030201 08070605\n\
             \x20 s1+8 srv 0x1000 8 bytes host copy 8+0x0: DIFFERS (2 of 8 bytes)\n\
             \x20   title 04030201 08070605\n\
             \x20   host  04030201 08070909\n\
             \x20 u3 uav 0x1000 8 bytes host copy 9+0x10: same (host cut at the end of what it holds)\n\
             \x20   both  04030201 08070605\n\
             \x20 root4 srv 0x1000 8 bytes host not read: copy 1: no room left in the readback buffer; title unreadable\n\
             \x20 root5 srv 0x1000 8 bytes host not read: no host copy; title read\n\
             \x20   title 04030201 08070605\n\
             \x20 root6 srv 0x1000 8 bytes host copy 7+0x40; title unreadable\n\
             \x20   host  04030201 08070605\n\
             op 15 stage cs\n"
        );
        assert_eq!(
            totals,
            Totals {
                draws: 2,
                views: 6,
                unread: 2,
                untitled: 2,
                differ: 1
            }
        );
        let head = header(3, &totals, 5);
        let mut lines = head.lines();
        assert!(lines.next().unwrap().contains("frame-3-ops.txt"));
        let count_line = lines.next().unwrap();
        assert_eq!(
            count_line,
            "2 draws, 6 views, 2 host not read, 2 title unreadable, 1 differ, 5 not read for want of room"
        );
        assert_eq!(lines.next(), None);
    }
}

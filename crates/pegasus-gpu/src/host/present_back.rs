//! The swap chain back buffer's last transitions in a present's list.
//!
//! The layer's panel (`crate::overlay::record`) draws into the back buffer in `COPY_DEST` and
//! leaves it there. Without the panel, the back buffer goes straight back to `PRESENT` from
//! wherever the frame left it, and not at all when it is there already.

use super::*;

/// A back buffer transition: the state before and the state after.
pub(super) type BackStep = (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES);

/// The transitions that close a present's list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ClosingSteps {
    /// Into `COPY_DEST` for the panel, when it shows and the buffer is elsewhere.
    pub(super) for_panel: Option<BackStep>,
    /// Back to `PRESENT`, when the buffer is not there already.
    pub(super) for_present: Option<BackStep>,
}

/// The closing transitions for a back buffer left in `left_in` by the frame, with the panel
/// shown (`panel_shown`) or not.
pub(super) fn closing_steps(left_in: D3D12_RESOURCE_STATES, panel_shown: bool) -> ClosingSteps {
    let move_to =
        |from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| (from != to).then_some((from, to));
    let panel_state = D3D12_RESOURCE_STATE_COPY_DEST;
    if !panel_shown {
        return ClosingSteps {
            for_panel: None,
            for_present: move_to(left_in, D3D12_RESOURCE_STATE_PRESENT),
        };
    }
    ClosingSteps {
        for_panel: move_to(left_in, panel_state),
        // The panel leaves the buffer in its own state.
        for_present: Some((panel_state, D3D12_RESOURCE_STATE_PRESENT)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a present leaves the back buffer before the closing transitions: in `PRESENT`
    /// untouched, `COPY_DEST` after a whole copy, `RENDER_TARGET` after drawing planes, and
    /// `COPY_SOURCE` when a frame with planes drawn is also captured.
    fn left_by_frame(
        copied_whole: bool,
        drew_planes: bool,
        captured: bool,
    ) -> D3D12_RESOURCE_STATES {
        match (copied_whole, drew_planes, captured) {
            (_, true, true) => D3D12_RESOURCE_STATE_COPY_SOURCE,
            (_, true, false) => D3D12_RESOURCE_STATE_RENDER_TARGET,
            (true, false, _) => D3D12_RESOURCE_STATE_COPY_DEST,
            (false, false, _) => D3D12_RESOURCE_STATE_PRESENT,
        }
    }

    #[test]
    fn hidden_panel_means_no_copy_dest_bounce() {
        let present = D3D12_RESOURCE_STATE_PRESENT;
        let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
        for copied_whole in [false, true] {
            for drew_planes in [false, true] {
                for captured in [false, true] {
                    let case = format!(
                        "whole={copied_whole} drew_planes={drew_planes} capture={captured}"
                    );
                    let left_in = left_by_frame(copied_whole, drew_planes, captured);

                    // Panel hidden: never through COPY_DEST, straight to PRESENT if needed.
                    let hidden = closing_steps(left_in, false);
                    assert_eq!(hidden.for_panel, None, "{case}");
                    let expected = match (copied_whole, drew_planes, captured) {
                        (_, true, true) => Some((D3D12_RESOURCE_STATE_COPY_SOURCE, present)),
                        (_, true, false) => Some((D3D12_RESOURCE_STATE_RENDER_TARGET, present)),
                        (true, false, _) => Some((copy_dest, present)),
                        (false, false, _) => None,
                    };
                    assert_eq!(hidden.for_present, expected, "{case}");

                    // Panel shown: into COPY_DEST unless already there, then to PRESENT.
                    let shown = closing_steps(left_in, true);
                    let into_panel = match (copied_whole, drew_planes) {
                        (true, false) => None,
                        _ => Some((left_in, copy_dest)),
                    };
                    assert_eq!(shown.for_panel, into_panel, "{case}");
                    assert_eq!(shown.for_present, Some((copy_dest, present)), "{case}");
                }
            }
        }
    }

    #[test]
    fn compute_writes_to_shown_textures_are_ordered_before_the_present() {
        let shown_read = TexUse {
            write: false,
            bracket: true,
        };
        let compute_write = TexUse {
            write: true,
            bracket: false,
        };
        let mut present = QueueReach {
            from: 4,
            ..QueueReach::default()
        };
        present.textures.insert(0x1000, shown_read);
        present.textures.insert(0x2000, shown_read);

        // A compute list writing a texture the present reads is ordered against it.
        let mut writes_shown = QueueReach::default();
        writes_shown.textures.insert(0x1000, compute_write);
        let met = meet(&present, &writes_shown);
        assert!(met.order);
        assert!(met.textures);

        // One writing some other texture is not.
        let mut writes_other = QueueReach::default();
        writes_other.textures.insert(0x3000, compute_write);
        let apart = meet(&present, &writes_other);
        assert!(!apart.order);
        assert!(!apart.textures);
    }
}

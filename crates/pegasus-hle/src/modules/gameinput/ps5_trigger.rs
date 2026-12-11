//! DualSense adaptive trigger protocol decoder and packet builder.
//!
//! Translates the title's PS5 pad effect descriptors (16-byte parameter block
//! located at `+0x10` of each effect object, keyed by the virtual type ID)
//! into the 11-byte hardware trigger payload carried in DualSense HID output
//! reports (`0x02` over USB, `0x31` over Bluetooth).
//! Ported from lobomfz/VIctory-xmem#273 (`pad_effects.rs`, `dualsense.rs`).

/// Number of discrete travel zones across a DualSense trigger pull (`0..=9`).
pub(super) const ZONE_COUNT: usize = 10;

/// Maximum per-zone force/amplitude accepted by the DualSense trigger firmware.
const MAX_ZONE_FORCE: u8 = 8;

/// DualSense adaptive trigger hardware opcodes.
const OPCODE_RELEASE: u8 = 0x05;
const OPCODE_ZONE_FEEDBACK: u8 = 0x21;
const OPCODE_SECTION_SNAP: u8 = 0x25;
const OPCODE_ZONE_VIBRATION: u8 = 0x26;

/// Title effect kind identifiers returned by the effect object's type getter.
const KIND_RELEASE: i32 = 2;
const KIND_FEEDBACK: i32 = 3;
const KIND_WEAPON: i32 = 4;
const KIND_VIBRATION: i32 = 5;
const KIND_MULTI_FEEDBACK: i32 = 7;
const KIND_SLOPE_FEEDBACK: i32 = 8;
const KIND_MULTI_VIBRATION: i32 = 9;

/// Hardware payload that cleanly disengages a DualSense trigger actuator.
pub(super) const OFF_PACKET: [u8; 11] = [OPCODE_RELEASE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Ten-zone force/amplitude curve (`0` = zone inactive, `1..=8` = hardware level).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ZoneCurve([u8; ZONE_COUNT]);

impl ZoneCurve {
    /// Constructs a curve directly from 10 per-zone intensity levels.
    pub(super) const fn from_levels(levels: [u8; ZONE_COUNT]) -> Self {
        Self(levels)
    }

    /// Fills zones from `start_zone` (clamped to `0..=9`) through zone `9` with `level`.
    pub(super) fn from_tail(start_zone: u8, level: u8) -> Self {
        let mut levels = [0u8; ZONE_COUNT];
        let first = usize::from(start_zone.min((ZONE_COUNT - 1) as u8));
        for slot in &mut levels[first..] {
            *slot = level;
        }
        Self(levels)
    }

    /// Builds a linear ramp from `begin_zone` (`0..=8`) to `end_zone` (`begin+1..=9`),
    /// holding `end_level` across any zones beyond `end_zone`.
    pub(super) fn linear_ramp(zones: (u8, u8), forces: (u8, u8)) -> Self {
        let lo = zones.0.min((ZONE_COUNT - 2) as u8);
        let hi = zones.1.clamp(lo + 1, (ZONE_COUNT - 1) as u8);
        let span = f32::from(hi - lo);
        let delta = f32::from(forces.1) - f32::from(forces.0);

        let mut levels = [0u8; ZONE_COUNT];
        for (idx, slot) in levels.iter_mut().enumerate() {
            let zone = idx as u8;
            if zone < lo {
                continue;
            }
            *slot = if zone <= hi {
                let t = f32::from(zone - lo) / span;
                (f32::from(forces.0) + delta * t).max(0.0).round() as u8
            } else {
                forces.1
            };
        }
        Self(levels)
    }

    /// Packs this curve into DualSense's 10-bit zone mask + 30-bit 3-bit-per-zone
    /// wire representation. Empty curves collapse to [`OFF_PACKET`] so the
    /// controller never latches an unintended level-1 detent on zero force.
    pub(super) fn pack_wire(&self, opcode: u8, frequency_hz: u8) -> [u8; 11] {
        let mut active_mask = 0u16;
        let mut packed_forces = 0u32;

        for (zone, &raw_level) in self.0.iter().enumerate() {
            if raw_level == 0 {
                continue;
            }
            active_mask |= 1u16 << zone;
            let hw_level = u32::from((raw_level.min(MAX_ZONE_FORCE) - 1) & 0x07);
            packed_forces |= hw_level << (zone * 3);
        }

        if active_mask == 0 {
            return OFF_PACKET;
        }

        let mut packet = [0u8; 11];
        packet[0] = opcode;
        packet[1..3].copy_from_slice(&active_mask.to_le_bytes());
        packet[3..7].copy_from_slice(&packed_forces.to_le_bytes());
        packet[9] = frequency_hz;
        packet
    }
}

/// Decoded PS5 adaptive trigger effect descriptor produced by title logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TriggerEffect {
    /// Disengage all actuator force.
    Disengaged,
    /// Constant resistance from `start_zone` (`0..=9`) onward at `force` (`1..=8`).
    ContinuousResistance { start_zone: u8, force: u8 },
    /// Weapon-style breakaway wall between `begin_zone` (`2..=7`) and `release_zone` (`begin+1..=8`).
    SectionSnap {
        begin_zone: u8,
        release_zone: u8,
        force: u8,
    },
    /// Sinusoidal trigger vibration from `start_zone` (`0..=9`) onward at `frequency_hz`.
    ContinuousVibration {
        start_zone: u8,
        intensity: u8,
        frequency_hz: u8,
    },
    /// Independent resistance level (`0..=8`) for each of the 10 travel zones.
    ZoneResistance([u8; ZONE_COUNT]),
    /// Independent vibration intensity (`0..=8`) per zone oscillating at `frequency_hz`.
    ZoneVibration {
        frequency_hz: u8,
        zone_intensities: [u8; ZONE_COUNT],
    },
    /// Linearly interpolated resistance ramp from `begin_zone` to `end_zone`.
    SlopeResistance {
        begin_zone: u8,
        end_zone: u8,
        begin_force: u8,
        end_force: u8,
    },
}

/// Decodes a title pad-effect object's virtual type ID and `+0x10` parameter block.
/// Returns `None` for non-trigger effect kinds (such as rumble or lightbar commands).
pub(super) fn decode_title_effect(kind: i32, payload: &[u8; 16]) -> Option<TriggerEffect> {
    let decoded = match kind {
        KIND_RELEASE => TriggerEffect::Disengaged,
        KIND_FEEDBACK => TriggerEffect::ContinuousResistance {
            start_zone: payload[0],
            force: payload[1],
        },
        KIND_WEAPON => TriggerEffect::SectionSnap {
            begin_zone: payload[0],
            release_zone: payload[1],
            force: payload[2],
        },
        KIND_VIBRATION => TriggerEffect::ContinuousVibration {
            start_zone: payload[0],
            intensity: payload[1],
            frequency_hz: payload[2],
        },
        KIND_MULTI_FEEDBACK => {
            let mut zones = [0u8; ZONE_COUNT];
            zones.copy_from_slice(&payload[..ZONE_COUNT]);
            TriggerEffect::ZoneResistance(zones)
        }
        KIND_SLOPE_FEEDBACK => TriggerEffect::SlopeResistance {
            begin_zone: payload[0],
            end_zone: payload[1],
            begin_force: payload[2],
            end_force: payload[3],
        },
        KIND_MULTI_VIBRATION => {
            let mut zone_intensities = [0u8; ZONE_COUNT];
            zone_intensities.copy_from_slice(&payload[1..1 + ZONE_COUNT]);
            TriggerEffect::ZoneVibration {
                frequency_hz: payload[0],
                zone_intensities,
            }
        }
        _ => return None,
    };
    Some(decoded)
}

/// Synthesizes the 11-byte DualSense adaptive trigger payload for `descriptor`.
pub(super) fn synthesize_packet(descriptor: TriggerEffect) -> [u8; 11] {
    match descriptor {
        TriggerEffect::Disengaged => OFF_PACKET,
        TriggerEffect::ContinuousResistance { start_zone, force } => {
            ZoneCurve::from_tail(start_zone, force).pack_wire(OPCODE_ZONE_FEEDBACK, 0)
        }
        TriggerEffect::SectionSnap {
            begin_zone,
            release_zone,
            force,
        } => {
            let Some(nonzero_force) = force.checked_sub(1) else {
                return OFF_PACKET;
            };
            let lo = begin_zone.clamp(2, 7);
            let hi = release_zone.clamp(lo + 1, 8);
            let section_bits: u16 = (1u16 << lo) | (1u16 << hi);
            let mut packet = [0u8; 11];
            packet[0] = OPCODE_SECTION_SNAP;
            packet[1..3].copy_from_slice(&section_bits.to_le_bytes());
            packet[3] = nonzero_force.min(MAX_ZONE_FORCE - 1) & 0x07;
            packet
        }
        TriggerEffect::ContinuousVibration {
            start_zone,
            intensity,
            frequency_hz,
        } => {
            if frequency_hz == 0 {
                return OFF_PACKET;
            }
            ZoneCurve::from_tail(start_zone, intensity)
                .pack_wire(OPCODE_ZONE_VIBRATION, frequency_hz)
        }
        TriggerEffect::ZoneResistance(levels) => {
            ZoneCurve::from_levels(levels).pack_wire(OPCODE_ZONE_FEEDBACK, 0)
        }
        TriggerEffect::ZoneVibration {
            frequency_hz,
            zone_intensities,
        } => {
            if frequency_hz == 0 {
                return OFF_PACKET;
            }
            ZoneCurve::from_levels(zone_intensities).pack_wire(OPCODE_ZONE_VIBRATION, frequency_hz)
        }
        TriggerEffect::SlopeResistance {
            begin_zone,
            end_zone,
            begin_force,
            end_force,
        } => ZoneCurve::linear_ramp((begin_zone, end_zone), (begin_force, end_force))
            .pack_wire(OPCODE_ZONE_FEEDBACK, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_mask(pkt: &[u8; 11]) -> u16 {
        u16::from_le_bytes([pkt[1], pkt[2]])
    }

    fn read_packed_forces(pkt: &[u8; 11]) -> u32 {
        u32::from_le_bytes([pkt[3], pkt[4], pkt[5], pkt[6]])
    }

    #[test]
    fn off_and_zero_force_collapse_to_release_opcode() {
        assert_eq!(synthesize_packet(TriggerEffect::Disengaged), OFF_PACKET);
        assert_eq!(
            synthesize_packet(TriggerEffect::ContinuousResistance {
                start_zone: 3,
                force: 0,
            }),
            OFF_PACKET
        );
        assert_eq!(
            synthesize_packet(TriggerEffect::SectionSnap {
                begin_zone: 2,
                release_zone: 6,
                force: 0,
            }),
            OFF_PACKET
        );
        assert_eq!(
            synthesize_packet(TriggerEffect::ZoneResistance([0; ZONE_COUNT])),
            OFF_PACKET
        );
        assert_eq!(
            synthesize_packet(TriggerEffect::ContinuousVibration {
                start_zone: 0,
                intensity: 0,
                frequency_hz: 45,
            }),
            OFF_PACKET
        );
        // No frequency is off whatever the zone strengths; 8 is above the 3-bit range.
        for strength in [6u8, 8] {
            let silent = synthesize_packet(TriggerEffect::ZoneVibration {
                frequency_hz: 0,
                zone_intensities: [strength; ZONE_COUNT],
            });
            assert_eq!(silent, OFF_PACKET, "strength {strength}");
            assert_eq!(silent[0], 0x05);
        }
    }

    #[test]
    fn section_snap_clamps_zone_bounds_and_encodes_bitmask() {
        let weapon = synthesize_packet(TriggerEffect::SectionSnap {
            begin_zone: 2,
            release_zone: 6,
            force: 8,
        });
        assert_eq!(weapon, [0x25, 0x44, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0]);

        // Out-of-range inputs clamp begin to [2..=7], release to [begin+1..=8], force to 8.
        let clamped = synthesize_packet(TriggerEffect::SectionSnap {
            begin_zone: 0,
            release_zone: 1,
            force: 99,
        });
        assert_eq!(clamped[0], OPCODE_SECTION_SNAP);
        assert_eq!(read_mask(&clamped), (1u16 << 2) | (1u16 << 3));
        assert_eq!(clamped[3], 7);
    }

    #[test]
    fn continuous_and_zone_feedback_pack_mask_and_3bit_forces() {
        let tail = synthesize_packet(TriggerEffect::ContinuousResistance {
            start_zone: 5,
            force: 3,
        });
        assert_eq!(tail[0], OPCODE_ZONE_FEEDBACK);
        assert_eq!(read_mask(&tail), 0b11_1110_0000);
        let expected_forces: u32 = (5..10).fold(0u32, |acc, z| acc | (2u32 << (z * 3)));
        assert_eq!(read_packed_forces(&tail), expected_forces);
        assert_eq!(tail[9], 0);

        let sparse = synthesize_packet(TriggerEffect::ZoneResistance([
            0, 0, 0, 0, 0, 0, 2, 3, 2, 2,
        ]));
        assert_eq!(sparse[0], OPCODE_ZONE_FEEDBACK);
        assert_eq!(read_mask(&sparse), 0b11_1100_0000);
        let expected_sparse: u32 = (1 << 18) | (2 << 21) | (1 << 24) | (1 << 27);
        assert_eq!(read_packed_forces(&sparse), expected_sparse);
    }

    #[test]
    fn continuous_and_zone_vibration_encode_frequency_and_intensities() {
        let vib = synthesize_packet(TriggerEffect::ContinuousVibration {
            start_zone: 4,
            intensity: 8,
            frequency_hz: 30,
        });
        assert_eq!(vib[0], OPCODE_ZONE_VIBRATION);
        assert_eq!(read_mask(&vib), 0x03F0);
        let expected_amp: u32 = (4..10).fold(0u32, |acc, z| acc | (7u32 << (z * 3)));
        assert_eq!(read_packed_forces(&vib), expected_amp);
        assert_eq!(vib[9], 30);

        let mut zone_intensities = [0u8; ZONE_COUNT];
        zone_intensities[7] = 2;
        zone_intensities[8] = 8;
        let multi = synthesize_packet(TriggerEffect::ZoneVibration {
            frequency_hz: 40,
            zone_intensities,
        });
        assert_eq!(multi[0], OPCODE_ZONE_VIBRATION);
        assert_eq!(read_mask(&multi), (1 << 7) | (1 << 8));
        assert_eq!(read_packed_forces(&multi), (1 << 21) | (7 << 24));
        assert_eq!(multi[9], 40);
    }

    #[test]
    fn slope_resistance_interpolates_ascending_and_descending_ramps() {
        let rising = synthesize_packet(TriggerEffect::SlopeResistance {
            begin_zone: 0,
            end_zone: 7,
            begin_force: 1,
            end_force: 8,
        });
        assert_eq!(rising[0], OPCODE_ZONE_FEEDBACK);
        assert_eq!(read_mask(&rising), 0x03FF);
        let packed = read_packed_forces(&rising);
        for z in 0..=7u32 {
            assert_eq!((packed >> (z * 3)) & 0x7, z);
        }
        // Zones past `end_zone` hold `end_force` (8 -> encoded 7).
        assert_eq!((packed >> (8 * 3)) & 0x7, 7);
        assert_eq!((packed >> (9 * 3)) & 0x7, 7);

        let falling = synthesize_packet(TriggerEffect::SlopeResistance {
            begin_zone: 2,
            end_zone: 5,
            begin_force: 7,
            end_force: 1,
        });
        assert_eq!(read_mask(&falling), 0b11_1111_1100);
        let fpacked = read_packed_forces(&falling);
        assert_eq!((fpacked >> (2 * 3)) & 0x7, 6); // 7 -> 6
        assert_eq!((fpacked >> (3 * 3)) & 0x7, 4); // 5 -> 4
        assert_eq!((fpacked >> (4 * 3)) & 0x7, 2); // 3 -> 2
        assert_eq!((fpacked >> (5 * 3)) & 0x7, 0); // 1 -> 0
        assert_eq!((fpacked >> (9 * 3)) & 0x7, 0); // tail holds 1 -> 0
    }

    #[test]
    fn decodes_all_title_effect_kinds_and_rejects_unknowns() {
        let mut raw = [0u8; 16];
        assert_eq!(
            decode_title_effect(KIND_RELEASE, &raw),
            Some(TriggerEffect::Disengaged)
        );
        assert_eq!(decode_title_effect(0, &raw), None);
        assert_eq!(decode_title_effect(1, &raw), None);
        assert_eq!(decode_title_effect(6, &raw), None);

        raw[..3].copy_from_slice(&[2, 6, 8]);
        assert_eq!(
            decode_title_effect(KIND_WEAPON, &raw),
            Some(TriggerEffect::SectionSnap {
                begin_zone: 2,
                release_zone: 6,
                force: 8,
            })
        );

        let mut vib_raw = [0u8; 16];
        vib_raw[0] = 30;
        vib_raw[8] = 4;
        vib_raw[9] = 8;
        let mut expected_zones = [0u8; ZONE_COUNT];
        expected_zones[7] = 4;
        expected_zones[8] = 8;
        assert_eq!(
            decode_title_effect(KIND_MULTI_VIBRATION, &vib_raw),
            Some(TriggerEffect::ZoneVibration {
                frequency_hz: 30,
                zone_intensities: expected_zones,
            })
        );

        let mut slope_raw = [0u8; 16];
        slope_raw[..4].copy_from_slice(&[1, 6, 2, 7]);
        assert_eq!(
            decode_title_effect(KIND_SLOPE_FEEDBACK, &slope_raw),
            Some(TriggerEffect::SlopeResistance {
                begin_zone: 1,
                end_zone: 6,
                begin_force: 2,
                end_force: 7,
            })
        );
    }
}

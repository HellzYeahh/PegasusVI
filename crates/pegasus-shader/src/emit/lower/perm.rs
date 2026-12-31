//! Lowering for RDNA2 byte-permute (`v_perm_b32`) and `M0`-indexed VGPR
//! reads (`v_movrels_b32`) into pure 32-bit DXIL operations.
//!
//! `v_perm_b32 dst, src0, src1, sel` builds each output byte `i` from a
//! selector code `sel[i]`:
//! - `0..=3`: byte `sel[i]` of `src1` (low word)
//! - `4..=7`: byte `sel[i] - 4` of `src0` (high word)
//! - `8..=11`: sign-extension fill of bit 15/31 of `src1` (`8, 9`) or `src0` (`10, 11`)
//! - `12`: `0x00`
//! - `13..=255`: `0xFF`
//!
//! `v_movrels_b32` lowers as a balanced binary select tree over `M0`'s bits so
//! dynamic register indexing has `O(log N)` depth instead of a linear chain.

use super::{Attr, Bin, Lower};
use super::{V, pred};

/// Source operand selector for `v_perm_b32` (low = `src1`, high = `src0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermWord {
    LoSrc,
    HiSrc,
}

/// Bit position sampled by sign-fill selector codes 8..=11.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignSourceBit {
    Bit15,
    Bit31,
}

/// Decoded per-byte action for a single `v_perm_b32` selector byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermLane {
    CopyByte { word: PermWord, src_lane: u8 },
    FillSign { word: PermWord, bit: SignSourceBit },
    ConstZero,
    ConstOnes,
}

fn classify_selector_byte(code: u32) -> PermLane {
    match code {
        0..=3 => PermLane::CopyByte {
            word: PermWord::LoSrc,
            src_lane: code as u8,
        },
        4..=7 => PermLane::CopyByte {
            word: PermWord::HiSrc,
            src_lane: (code - 4) as u8,
        },
        8 => PermLane::FillSign {
            word: PermWord::LoSrc,
            bit: SignSourceBit::Bit15,
        },
        9 => PermLane::FillSign {
            word: PermWord::LoSrc,
            bit: SignSourceBit::Bit31,
        },
        10 => PermLane::FillSign {
            word: PermWord::HiSrc,
            bit: SignSourceBit::Bit15,
        },
        11 => PermLane::FillSign {
            word: PermWord::HiSrc,
            bit: SignSourceBit::Bit31,
        },
        12 => PermLane::ConstZero,
        _ => PermLane::ConstOnes,
    }
}

/// Grouped shift/mask plan for a compile-time-constant `v_perm_b32` selector.
#[derive(Default)]
struct ConstPermPlan {
    /// Merged byte extracts sharing `(source_word, signed_left_shift_bits)` -> output mask.
    shifts: Vec<(PermWord, i8, u32)>,
    /// Merged sign fills sharing `(source_word, sign_bit)` -> output mask.
    sign_fills: Vec<(PermWord, SignSourceBit, u32)>,
    /// Bitmask of output lanes forced to `0xFF`.
    ones_mask: u32,
}

impl ConstPermPlan {
    fn from_selector(selector: u32) -> Self {
        let mut plan = Self::default();
        for dst_lane in 0..4u8 {
            let lane_mask = 0xFFu32 << (8 * u32::from(dst_lane));
            let code = (selector >> (8 * u32::from(dst_lane))) & 0xFF;
            match classify_selector_byte(code) {
                PermLane::CopyByte { word, src_lane } => {
                    let shift_bits = 8 * (dst_lane as i8 - src_lane as i8);
                    if let Some(entry) = plan
                        .shifts
                        .iter_mut()
                        .find(|e| e.0 == word && e.1 == shift_bits)
                    {
                        entry.2 |= lane_mask;
                    } else {
                        plan.shifts.push((word, shift_bits, lane_mask));
                    }
                }
                PermLane::FillSign { word, bit } => {
                    if let Some(entry) = plan
                        .sign_fills
                        .iter_mut()
                        .find(|e| e.0 == word && e.1 == bit)
                    {
                        entry.2 |= lane_mask;
                    } else {
                        plan.sign_fills.push((word, bit, lane_mask));
                    }
                }
                PermLane::ConstZero => {}
                PermLane::ConstOnes => plan.ones_mask |= lane_mask,
            }
        }
        plan
    }

    fn emit(&self, lower: &mut Lower<'_>, high_word: V, low_word: V) -> V {
        let cur_blk = lower.cur;
        let mut terms: Vec<V> = Vec::with_capacity(self.shifts.len() + self.sign_fills.len() + 1);

        for &(word, shift_bits, lane_mask) in &self.shifts {
            let raw = match word {
                PermWord::HiSrc => high_word,
                PermWord::LoSrc => low_word,
            };
            let (shifted, nonzero_bits) = if shift_bits == 0 {
                (raw, u32::MAX)
            } else if shift_bits > 0 {
                let amt = lower.s.m.i32(shift_bits as u32);
                (
                    lower.s.m.bin(cur_blk, Bin::Shl, raw, amt),
                    u32::MAX << (shift_bits as u32),
                )
            } else {
                let rshift = (-shift_bits) as u32;
                let amt = lower.s.m.i32(rshift);
                (
                    lower.s.m.bin(cur_blk, Bin::LShr, raw, amt),
                    u32::MAX >> rshift,
                )
            };

            if (nonzero_bits & !lane_mask) == 0 {
                terms.push(shifted);
            } else {
                let mask_val = lower.s.m.i32(lane_mask);
                terms.push(lower.s.m.bin(cur_blk, Bin::And, shifted, mask_val));
            }
        }

        for &(word, bit, lane_mask) in &self.sign_fills {
            let mut val = match word {
                PermWord::HiSrc => high_word,
                PermWord::LoSrc => low_word,
            };
            if bit == SignSourceBit::Bit15 {
                let sh16 = lower.s.m.i32(16);
                val = lower.s.m.bin(cur_blk, Bin::Shl, val, sh16);
            }
            let sh31 = lower.s.m.i32(31);
            let filled = lower.s.m.bin(cur_blk, Bin::AShr, val, sh31);
            if lane_mask == u32::MAX {
                terms.push(filled);
            } else {
                let mask_val = lower.s.m.i32(lane_mask);
                terms.push(lower.s.m.bin(cur_blk, Bin::And, filled, mask_val));
            }
        }

        if self.ones_mask != 0 || terms.is_empty() {
            terms.push(lower.s.m.i32(self.ones_mask));
        }

        let mut acc = terms[0];
        for &term in &terms[1..] {
            acc = lower.s.m.bin(cur_blk, Bin::Or, acc, term);
        }
        acc
    }
}

/// Packs the 4 sign-fill bytes `[sign15(lo), sign31(lo), sign15(hi), sign31(hi)]`
/// into one 32-bit word representing selector codes 8..=11.
fn emit_sign_bank(lower: &mut Lower<'_>, cur_blk: usize, high_word: V, low_word: V) -> V {
    let sign_specs = [
        (low_word, SignSourceBit::Bit15, 0x0000_00FFu32),
        (low_word, SignSourceBit::Bit31, 0x0000_FF00u32),
        (high_word, SignSourceBit::Bit15, 0x00FF_0000u32),
        (high_word, SignSourceBit::Bit31, 0xFF00_0000u32),
    ];
    let sh16 = lower.s.m.i32(16);
    let sh31 = lower.s.m.i32(31);

    let mut packed: Option<V> = None;
    for (src, bit, byte_mask) in sign_specs {
        let aligned = match bit {
            SignSourceBit::Bit15 => lower.s.m.bin(cur_blk, Bin::Shl, src, sh16),
            SignSourceBit::Bit31 => src,
        };
        let sign_all = lower.s.m.bin(cur_blk, Bin::AShr, aligned, sh31);
        let mask_v = lower.s.m.i32(byte_mask);
        let slice = lower.s.m.bin(cur_blk, Bin::And, sign_all, mask_v);
        packed = Some(match packed {
            None => slice,
            Some(prev) => lower.s.m.bin(cur_blk, Bin::Or, prev, slice),
        });
    }
    packed.unwrap()
}

impl Lower<'_> {
    /// Lowers `v_perm_b32` with a compile-time constant selector using merged
    /// shift/mask/sign terms and zero 64-bit integer operations.
    pub(super) fn perm_constant(&mut self, high_word: V, low_word: V, selector: u32) -> V {
        ConstPermPlan::from_selector(selector).emit(self, high_word, low_word)
    }

    /// Lowers `v_perm_b32` with a runtime selector via a 4-word 16-byte lookup
    /// bank `[low_word, high_word, sign_bank, 0xFFFF_FF00]` using 32-bit ops.
    pub(super) fn perm_dynamic(&mut self, high_word: V, low_word: V, selector_val: V) -> V {
        let cur_blk = self.cur;
        let sign_bank = emit_sign_bank(self, cur_blk, high_word, low_word);
        let const_bank = self.s.m.i32(0xFFFF_FF00);

        let c_byte_mask = self.s.m.i32(0xFF);
        let c_max_idx = self.s.m.i32(15);
        let c_half_split = self.s.m.i32(7);
        let c_word_bit = self.s.m.i32(4);
        let c_lane_mask = self.s.m.i32(3);
        let c_zero = self.s.m.i32(0);
        let i32_ty = self.s.t.i32;

        let mut combined: Option<V> = None;
        for out_lane in 0..4u32 {
            let mut raw_code = selector_val;
            if out_lane != 0 {
                let shift_amt = self.s.m.i32(out_lane * 8);
                raw_code = self.s.m.bin(cur_blk, Bin::LShr, raw_code, shift_amt);
            }
            if out_lane != 3 {
                raw_code = self.s.m.bin(cur_blk, Bin::And, raw_code, c_byte_mask);
            }

            // Clamp selector byte to [0..=15] via DXIL UMin (opcode 40).
            let clamped = self.s.op(
                cur_blk,
                "binary.i32",
                Attr::ReadNone,
                i32_ty,
                40,
                &[raw_code, c_max_idx],
            );

            let use_upper_pair = self.s.m.cmp(cur_blk, pred::IUGT, clamped, c_half_split);
            let odd_word_bits = self.s.m.bin(cur_blk, Bin::And, clamped, c_word_bit);
            let pick_odd = self.s.m.cmp(cur_blk, pred::NE, odd_word_bits, c_zero);

            let data_word = self.s.m.select(cur_blk, pick_odd, high_word, low_word);
            let synth_word = self.s.m.select(cur_blk, pick_odd, const_bank, sign_bank);
            let chosen_word = self
                .s
                .m
                .select(cur_blk, use_upper_pair, synth_word, data_word);

            let byte_pos = self.s.m.bin(cur_blk, Bin::And, clamped, c_lane_mask);
            let bit_shift = self.s.m.bin(cur_blk, Bin::Shl, byte_pos, c_lane_mask);
            let extracted = self.s.m.bin(cur_blk, Bin::LShr, chosen_word, bit_shift);
            let mut placed = self.s.m.bin(cur_blk, Bin::And, extracted, c_byte_mask);
            if out_lane != 0 {
                let shift_amt = self.s.m.i32(out_lane * 8);
                placed = self.s.m.bin(cur_blk, Bin::Shl, placed, shift_amt);
            }

            combined = Some(match combined {
                None => placed,
                Some(acc) => self.s.m.bin(cur_blk, Bin::Or, acc, placed),
            });
        }
        combined.unwrap()
    }

    /// Lowers `v_movrels_b32` (`sources[m0_val]`, or `0` if out of bounds) as
    /// a `ceil(log2(sources.len()))`-level binary mux tree on `m0_val`'s bits.
    pub(in crate::emit::lower) fn indexed_read(
        &mut self,
        block_id: usize,
        m0_val: V,
        sources: Vec<V>,
    ) -> V {
        let zero_val = self.s.m.i32(0);
        if sources.is_empty() {
            return zero_val;
        }
        let depth = sources.len().next_power_of_two().trailing_zeros();
        let one = self.s.m.i32(1);
        let mut layer = sources;

        for bit_idx in 0..depth {
            let bit_shift = self.s.m.i32(bit_idx);
            let shifted = self.s.m.bin(block_id, Bin::LShr, m0_val, bit_shift);
            let bit_val = self.s.m.bin(block_id, Bin::And, shifted, one);
            let take_right = self.s.m.cmp(block_id, pred::NE, bit_val, zero_val);

            let mut next_layer = Vec::with_capacity(layer.len().div_ceil(2));
            let mut iter = layer.into_iter();
            while let Some(left) = iter.next() {
                let right = iter.next().unwrap_or(zero_val);
                next_layer.push(self.s.m.select(block_id, take_right, right, left));
            }
            layer = next_layer;
        }

        let tree_span = self.s.m.i32(1u32 << depth);
        let in_range = self.s.m.cmp(block_id, pred::IULT, m0_val, tree_span);

        self.s.m.select(block_id, in_range, layer[0], zero_val)
    }
}

#[cfg(test)]
mod perm_unit_tests {
    use super::{PermLane, PermWord, SignSourceBit, classify_selector_byte};

    #[test]
    fn every_selector_byte_has_a_class() {
        for lane in 0..4u32 {
            assert_eq!(
                classify_selector_byte(lane),
                PermLane::CopyByte {
                    word: PermWord::LoSrc,
                    src_lane: lane as u8,
                }
            );
            assert_eq!(
                classify_selector_byte(lane + 4),
                PermLane::CopyByte {
                    word: PermWord::HiSrc,
                    src_lane: lane as u8,
                }
            );
        }
        assert_eq!(
            classify_selector_byte(8),
            PermLane::FillSign {
                word: PermWord::LoSrc,
                bit: SignSourceBit::Bit15,
            }
        );
        assert_eq!(
            classify_selector_byte(9),
            PermLane::FillSign {
                word: PermWord::LoSrc,
                bit: SignSourceBit::Bit31,
            }
        );
        assert_eq!(
            classify_selector_byte(10),
            PermLane::FillSign {
                word: PermWord::HiSrc,
                bit: SignSourceBit::Bit15,
            }
        );
        assert_eq!(
            classify_selector_byte(11),
            PermLane::FillSign {
                word: PermWord::HiSrc,
                bit: SignSourceBit::Bit31,
            }
        );
        assert_eq!(classify_selector_byte(12), PermLane::ConstZero);
        for code in 13..=255u32 {
            assert_eq!(classify_selector_byte(code), PermLane::ConstOnes);
        }
    }

    #[cfg(windows)]
    mod gpu_tests {
        use std::mem::{ManuallyDrop, size_of_val, transmute_copy};
        use std::ptr::null_mut;
        use std::time::Instant;

        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12 as d3d12;
        use windows::Win32::Graphics::Direct3D12::{
            D3D_SHADER_MODEL_6_6, D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_RAW,
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_SHADER_MODEL, D3D12_FENCE_FLAG_NONE,
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
            D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0, D3D12CreateDevice, ID3D12CommandAllocator,
            ID3D12CommandQueue, ID3D12DescriptorHeap, ID3D12Device, ID3D12Fence,
        };
        use windows::Win32::Graphics::Dxgi as dxgi;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        use crate::dxbc::{Container, FourCC};
        use crate::emit::host::Host;
        use crate::emit::{HostShader, validator};
        use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType};
        use crate::native::{StageIo, UsedResource};
        use crate::{io as mod_io, ir as mod_ir, resource as mod_res, structure as mod_st};

        const OP_ENDPGM: u32 = 0xBF81_0000;

        const fn enc_s_mov(dst_s: u8, src0: u8) -> u32 {
            0xBE80_0000 | ((dst_s as u32) << 16) | (0x03 << 8) | (src0 as u32)
        }

        const fn enc_s_load_x4(dst_s: u8, base_s: u8) -> [u32; 2] {
            [
                (0x3D << 26) | (0x02 << 18) | ((dst_s as u32) << 6) | ((base_s as u32) >> 1),
                125 << 25,
            ]
        }

        const fn vop1(opcode: u16, dst_v: u8, src0: u16) -> u32 {
            0x7E00_0000 | ((dst_v as u32) << 17) | ((opcode as u32) << 9) | ((src0 as u32) & 0x1FF)
        }

        const fn vop2(opcode: u8, dst_v: u8, src0: u16, src1_v: u8) -> u32 {
            (((opcode as u32) & 0x3F) << 25)
                | ((dst_v as u32) << 17)
                | ((src1_v as u32) << 9)
                | ((src0 as u32) & 0x1FF)
        }

        const fn vop3(opcode: u16, dst_v: u8, s0: u16, s1: u16, s2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | (((opcode as u32) & 0x3FF) << 16) | (dst_v as u32),
                ((s0 as u32) & 0x1FF)
                    | (((s1 as u32) & 0x1FF) << 9)
                    | (((s2 as u32) & 0x1FF) << 18),
            ]
        }

        const fn enc_buf_store_u32(data_v: u8, desc_s: u8, offset: u16) -> [u32; 2] {
            [
                (0x38 << 26) | (0x1C << 18) | ((offset as u32) & 0xFFF),
                (0x80 << 24) | ((((desc_s as u32) >> 2) & 0x1F) << 16) | ((data_v as u32) << 8),
            ]
        }

        const fn sgpr(idx: u8) -> u16 {
            idx as u16
        }

        const fn vgpr(idx: u8) -> u16 {
            256 + idx as u16
        }

        fn root_entry(root: RootType, sgprs: u32, user_data: u8, slot: u8) -> RootParam {
            RootParam {
                root,
                table_offset_dwords: 0u32,
                sgprs,
                base_register: 0u32,
                user_data,
                slot,
            }
        }

        fn make_cs_native(
            isa_words: &[u32],
            vgpr_count: u16,
            group_dims: [u32; 3],
            table_slot: u8,
        ) -> NativeProgram {
            let cs_kind = HwStage::Cs;
            let uav_kind = ResourceType::Uav;
            let table_root = RootType::Table;
            let cs_io = StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: group_dims,
            });
            let uav_use = UsedResource {
                kind: uav_kind,
                root: table_root,
                table_offset_dwords: 0u32,
                lower_bound: 0u32,
                stride: 0u32,
                dwords: 4u8,
                user_data: 4u8,
                slot: table_slot,
            };
            NativeProgram {
                stage: cs_kind,
                wave64: false,
                vgprs: vgpr_count,
                layout: vec![
                    root_entry(RootType::Constants, 4, 0, 0),
                    root_entry(table_root, 1, 4, table_slot),
                ],
                used: vec![uav_use],
                io: cs_io,
                code: isa_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            }
        }

        fn compile_ir_shader(program_bin: NativeProgram, ir_prog: mod_ir::Program) -> HostShader {
            let cfg_struct = mod_st::structure(&ir_prog).expect("structure pass");
            let res_info = mod_res::track(
                &ir_prog,
                &program_bin.layout,
                program_bin.stage,
                Some(&cfg_struct),
            )
            .expect("resource tracking");
            let raised_io = mod_io::raise(&ir_prog, &program_bin).expect("io raise");
            let parts = super::super::super::Parts {
                native: &program_bin,
                p: &ir_prog,
                st: &cfg_struct,
                io: &raised_io,
                res: &res_info,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0u32,
                rts_samplers: vec![],
            };
            let lowered = super::super::super::lower(&parts).expect("DXIL lowering");

            let mut container = lowered.dxil;
            if let Ok(mut val) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                val.validate(&mut container)
                    .expect("DXIL validator rejected shader");
            }
            let cs_stage = HwStage::Cs;
            HostShader {
                stage: cs_stage,
                dxil: container,
                user_data: lowered.user_data,
                static_samplers: vec![],
                samplers: lowered.samplers,
                root_cbvs: lowered.root_cbvs,
                root_srvs: lowered.root_srvs,
                root_uavs: lowered.root_uavs,
                root_indexed_views: res_info.root_indexed_views.clone(),
                half_views: lowered.half_views,
                half_accesses: lowered.half_accesses,
                lds_meetings: lowered.lds_meetings,
                constant_reads: lowered.constant_reads,
                slot_views: lowered.slot_views,
                promoted: lowered.promoted,
                writes_resource_heap: lowered.writes_resource_heap,
                uses_heap_rtas: lowered.uses_heap_rtas,
                #[cfg(test)]
                lds_allocated_bytes: lowered.lds_allocated_bytes,
            }
        }

        fn compile_shader(native: NativeProgram) -> HostShader {
            let prog = mod_ir::build(&native.code, native.wave64, native.vgprs).expect("IR build");
            compile_ir_shader(native, prog)
        }

        fn build_cs(isa_body: &[u32]) -> HostShader {
            let mut isa = vec![enc_s_mov(5, 0x80)];
            isa.extend_from_slice(&enc_s_load_x4(8, 4));
            for idx in 0..4u8 {
                isa.push(vop1(0x001, idx + 1, sgpr(idx)));
            }
            isa.extend_from_slice(isa_body);
            isa.extend_from_slice(&enc_buf_store_u32(0, 8, 0));
            isa.push(OP_ENDPGM);
            compile_shader(make_cs_native(&isa, 8, [1, 1, 1], 1))
        }

        fn sfi0_flags(container_bytes: &[u8]) -> u64 {
            let dxbc = Container::parse(container_bytes).expect("DXBC parse");
            let chunk = dxbc.part(FourCC::SFI0).expect("missing SFI0");
            u64::from_le_bytes(chunk.data.try_into().expect("SFI0 size != 8"))
        }

        fn open_sm66_host(use_warp: bool) -> Result<Host, String> {
            let fmt_err = |err: windows::core::Error| err.message().to_string();
            unsafe {
                let factory: dxgi::IDXGIFactory4 =
                    dxgi::CreateDXGIFactory2(dxgi::DXGI_CREATE_FACTORY_FLAGS(0))
                        .map_err(fmt_err)?;
                let mut dev_out: Option<ID3D12Device> = None;
                if use_warp {
                    let warp_adapter: dxgi::IDXGIAdapter =
                        factory.EnumWarpAdapter().map_err(fmt_err)?;
                    D3D12CreateDevice(&warp_adapter, D3D_FEATURE_LEVEL_12_0, &mut dev_out)
                        .map_err(fmt_err)?;
                } else {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev_out)
                        .map_err(fmt_err)?;
                    if let Some(created) = &dev_out
                        && let Ok(hw_adapter) = factory
                            .EnumAdapterByLuid::<dxgi::IDXGIAdapter1>(created.GetAdapterLuid())
                        && let Ok(desc) = hw_adapter.GetDesc1()
                    {
                        let is_sw = (desc.Flags & 2) != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8C);
                        if is_sw {
                            return Err("default adapter is software".into());
                        }
                    }
                }
                let dev = dev_out.ok_or_else(|| "D3D12CreateDevice returned null".to_owned())?;
                let mut sm_query = D3D12_FEATURE_DATA_SHADER_MODEL {
                    HighestShaderModel: D3D_SHADER_MODEL_6_6,
                };
                dev.CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm_query).cast(),
                    size_of_val(&sm_query) as u32,
                )
                .map_err(fmt_err)?;
                if sm_query.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                    return Err(format!(
                        "highest SM is {:#x}",
                        sm_query.HighestShaderModel.0
                    ));
                }
                Ok(Host { device: dev })
            }
        }

        fn create_buf(
            dev: &ID3D12Device,
            size_bytes: u64,
            heap_kind: D3D12_HEAP_TYPE,
            init_state: D3D12_RESOURCE_STATES,
        ) -> d3d12::ID3D12Resource {
            let heap_props = D3D12_HEAP_PROPERTIES {
                Type: heap_kind,
                ..Default::default()
            };
            let res_flags = match heap_kind {
                D3D12_HEAP_TYPE_DEFAULT => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                _ => D3D12_RESOURCE_FLAG_NONE,
            };
            let res_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size_bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: res_flags,
                ..Default::default()
            };
            let mut out_res: Option<d3d12::ID3D12Resource> = None;
            unsafe {
                dev.CreateCommittedResource(
                    &heap_props,
                    D3D12_HEAP_FLAG_NONE,
                    &res_desc,
                    init_state,
                    None,
                    &mut out_res,
                )
            }
            .expect("committed buffer creation");
            out_res.expect("buffer object")
        }

        fn make_barrier(
            res: &d3d12::ID3D12Resource,
            before: D3D12_RESOURCE_STATES,
            after: D3D12_RESOURCE_STATES,
        ) -> D3D12_RESOURCE_BARRIER {
            let inner = D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            };
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(inner),
                },
            }
        }

        fn dispatch_batch(
            target: &Host,
            program: &HostShader,
            inputs: &[[u32; 4]],
            words_per_run: usize,
        ) -> Result<Vec<Vec<u32>>, String> {
            let (root_sig, pipeline) = target.compute_pipeline(program)?;
            let dev = &target.device;
            let stride_bytes = (words_per_run * 4) as u64;
            let readback_bytes = (stride_bytes * inputs.len() as u64).max(256);
            let scratch_bytes = stride_bytes.max(256);
            let direct_kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let default_heap = D3D12_HEAP_TYPE_DEFAULT;
            let readback_heap = D3D12_HEAP_TYPE_READBACK;
            let upload_heap = D3D12_HEAP_TYPE_UPLOAD;
            let state_uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let state_copy_src = D3D12_RESOURCE_STATE_COPY_SOURCE;

            unsafe {
                let queue_desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: direct_kind,
                    ..Default::default()
                };
                let queue: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&queue_desc)
                    .map_err(|err| err.to_string())?;
                let cmd_alloc: ID3D12CommandAllocator = dev
                    .CreateCommandAllocator(direct_kind)
                    .map_err(|err| err.to_string())?;
                let cmd_list: d3d12::ID3D12GraphicsCommandList = dev
                    .CreateCommandList(0, direct_kind, &cmd_alloc, None)
                    .map_err(|err| err.to_string())?;

                let dst_uav_buf = create_buf(dev, scratch_bytes, default_heap, state_uav);
                let readback_buf = create_buf(
                    dev,
                    readback_bytes,
                    readback_heap,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let null_buf = create_buf(dev, 256, default_heap, D3D12_RESOURCE_STATE_COMMON);
                let desc_heap: ID3D12DescriptorHeap = dev
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 16u32,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|err| err.to_string())?;

                let buf_uav = D3D12_BUFFER_UAV {
                    FirstElement: 0u64,
                    NumElements: (scratch_bytes / 4) as u32,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                };
                let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: buf_uav },
                };
                dev.CreateUnorderedAccessView(
                    &dst_uav_buf,
                    None,
                    Some(&uav_desc),
                    desc_heap.GetCPUDescriptorHandleForHeapStart(),
                );

                let table_buf =
                    create_buf(dev, 256, upload_heap, D3D12_RESOURCE_STATE_GENERIC_READ);
                let mut map_ptr = null_mut();
                table_buf
                    .Map(0, None, Some(&mut map_ptr))
                    .map_err(|err| err.to_string())?;
                std::ptr::write_bytes(map_ptr.cast::<u8>(), 0, 256);
                table_buf.Unmap(0, None);

                cmd_list.SetDescriptorHeaps(&[Some(desc_heap.clone())]);
                cmd_list.SetComputeRootSignature(&root_sig);
                cmd_list.SetPipelineState(&pipeline);

                let mut root_views: Vec<(u8, u8)> = Vec::new();
                for &slot in &program.root_cbvs {
                    root_views.push((slot, 0));
                }
                for &slot in &program.root_srvs {
                    root_views.push((slot, 1));
                }
                for &slot in &program.root_uavs {
                    root_views.push((slot, 2));
                }
                root_views.sort_unstable();
                root_views.dedup();

                let null_va = null_buf.GetGPUVirtualAddress();
                let table_va = table_buf.GetGPUVirtualAddress();
                for (offset, &(slot, binding_kind)) in root_views.iter().enumerate() {
                    let root_param = 1 + offset as u32;
                    if binding_kind == 0 {
                        cmd_list.SetComputeRootConstantBufferView(root_param, null_va);
                    } else if binding_kind == 1 {
                        let srv_va = if slot == crate::emit::SLOT_STRIDES {
                            table_va
                        } else {
                            null_va
                        };
                        cmd_list.SetComputeRootShaderResourceView(root_param, srv_va);
                    } else {
                        cmd_list.SetComputeRootUnorderedAccessView(root_param, null_va);
                    }
                }

                let ud_len = program.user_data_dwords().max(1) as usize;
                for (run_idx, args) in inputs.iter().enumerate() {
                    let mut root_consts = vec![0u32; ud_len];
                    for ud_entry in &program.user_data {
                        let value = match (ud_entry.root, ud_entry.slot) {
                            (RootType::Constants, 0) => args[ud_entry.dword as usize],
                            (RootType::Table, _) => 0u32,
                            other => return Err(format!("unhandled root param {other:?}")),
                        };
                        root_consts[ud_entry.index as usize] = value;
                    }
                    cmd_list.SetComputeRoot32BitConstants(
                        0,
                        root_consts.len() as u32,
                        root_consts.as_ptr().cast(),
                        0,
                    );
                    cmd_list.Dispatch(1, 1, 1);
                    let to_copy = make_barrier(&dst_uav_buf, state_uav, state_copy_src);
                    cmd_list.ResourceBarrier(&[to_copy]);
                    cmd_list.CopyBufferRegion(
                        &readback_buf,
                        stride_bytes * run_idx as u64,
                        &dst_uav_buf,
                        0,
                        stride_bytes,
                    );
                    let to_uav = make_barrier(&dst_uav_buf, state_copy_src, state_uav);
                    cmd_list.ResourceBarrier(&[to_uav]);
                }

                cmd_list.Close().map_err(|err| err.to_string())?;
                let exec_list = cmd_list.cast().map_err(|err| err.to_string())?;
                queue.ExecuteCommandLists(&[Some(exec_list)]);

                let sync_fence: ID3D12Fence = dev
                    .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|err| err.to_string())?;
                queue
                    .Signal(&sync_fence, 1)
                    .map_err(|err| err.to_string())?;
                let deadline = Instant::now();
                while sync_fence.GetCompletedValue() < 1 {
                    if let Err(err) = dev.GetDeviceRemovedReason() {
                        return Err(format!("GPU device removed: {err}"));
                    }
                    if deadline.elapsed().as_secs() > 60 {
                        return Err("GPU dispatch timed out".into());
                    }
                    std::hint::spin_loop();
                }

                let mut read_ptr = null_mut();
                readback_buf
                    .Map(0, None, Some(&mut read_ptr))
                    .map_err(|err| err.to_string())?;
                let raw_words = std::slice::from_raw_parts(
                    read_ptr.cast::<u32>(),
                    inputs.len() * words_per_run,
                );
                let results: Vec<Vec<u32>> = raw_words
                    .chunks(words_per_run)
                    .map(|slice| slice.to_vec())
                    .collect();
                readback_buf.Unmap(0, None);
                Ok(results)
            }
        }

        fn run_cases(
            program: &HostShader,
            test_vectors: &[[u32; 4]],
            words_per_case: usize,
            mut verify: impl FnMut(&str, usize, &[u32]),
        ) {
            let _serial = crate::emit::host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let mut executed = 0usize;
            for (tag, use_warp) in [("hardware", false), ("warp", true)] {
                let host_dev = match open_sm66_host(use_warp) {
                    Ok(found) => found,
                    Err(msg) => {
                        eprintln!("skipping {tag} SM 6.6 backend: {msg}");
                        continue;
                    }
                };
                let outputs = dispatch_batch(&host_dev, program, test_vectors, words_per_case)
                    .unwrap_or_else(|err| panic!("{tag} dispatch failed: {err}"));
                for (case_idx, row) in outputs.iter().enumerate() {
                    verify(tag, case_idx, row);
                }
                executed += 1;
            }
            assert!(executed > 0, "no SM 6.6 adapter available for GPU test");
        }

        fn ref_rdna2_perm(hi: u32, lo: u32, sel: u32) -> u32 {
            let mut result = 0u32;
            for lane in 0..4u32 {
                let code = (sel >> (lane * 8)) & 0xFF;
                let byte_val = match code {
                    0..=3 => (lo >> (code * 8)) & 0xFF,
                    4..=7 => (hi >> ((code - 4) * 8)) & 0xFF,
                    8..=11 => {
                        let word = if code < 10 { lo } else { hi };
                        let bit_pos = if code.is_multiple_of(2) { 15 } else { 31 };
                        if ((word >> bit_pos) & 1) != 0 {
                            0xFF
                        } else {
                            0
                        }
                    }
                    12 => 0x00u32,
                    _ => 0xFFu32,
                };
                result |= byte_val << (lane * 8);
            }
            result
        }

        #[test]
        fn v_perm_selectors_give_the_console_bytes() {
            const SFI0_INT64_BIT: u64 = 0x8000;
            let dyn_prog = build_cs(&vop3(0x344, 0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                sfi0_flags(&dyn_prog.dxil) & SFI0_INT64_BIT,
                0,
                "dynamic v_perm_b32 unexpectedly set INT64 flag"
            );

            let word_a = 0x8142_F304u32;
            let word_b = 0x1199_22FFu32;
            let selector_suite: [u32; 9] = [
                0x0405_0607,
                0x0504_0100,
                0x0302_0100,
                0x0A0A_0504,
                0x0A0A_0A0A,
                0x0B09_080C,
                0x0C0C_0C0C,
                0x0C0D_0E0F,
                0x80FF_0C03,
            ];
            let dyn_inputs: Vec<[u32; 4]> = selector_suite
                .iter()
                .map(|&sel| [word_a, word_b, sel, 0])
                .collect();
            run_cases(&dyn_prog, &dyn_inputs, 1, |backend, idx, got| {
                let expected = ref_rdna2_perm(word_a, word_b, selector_suite[idx]);
                assert_eq!(
                    got[0], expected,
                    "{backend} dynamic sel={:#010x}",
                    selector_suite[idx]
                );
            });

            for &sel in &selector_suite {
                let mut lit_isa = vop3(0x344, 0, vgpr(1), vgpr(2), 0xFF).to_vec();
                lit_isa.push(sel);
                let lit_prog = build_cs(&lit_isa);
                assert_eq!(
                    sfi0_flags(&lit_prog.dxil) & SFI0_INT64_BIT,
                    0,
                    "constant literal v_perm_b32 unexpectedly set INT64 flag"
                );
                let expected = ref_rdna2_perm(word_a, word_b, sel);
                run_cases(
                    &lit_prog,
                    &[[word_a, word_b, 0, 0]],
                    1,
                    |backend, _, got| {
                        assert_eq!(got[0], expected, "{backend} literal sel={sel:#010x}");
                    },
                );

                // Materialize constant selector in SGPR s12 so constant-fold lookup fires.
                let mut s_isa = vec![0xBE8C_03FF, sel];
                s_isa.extend_from_slice(&vop3(0x344, 0, vgpr(1), vgpr(2), sgpr(12)));
                let sgpr_prog = build_cs(&s_isa);
                assert_eq!(sfi0_flags(&sgpr_prog.dxil) & SFI0_INT64_BIT, 0);
                run_cases(
                    &sgpr_prog,
                    &[[word_a, word_b, 0, 0]],
                    1,
                    |backend, _, got| {
                        assert_eq!(got[0], expected, "{backend} sgpr sel={sel:#010x}");
                    },
                );
            }
        }

        const MOVRELS_SENTINEL: u32 = 7777;

        const fn enc_tid_byte_offset() -> u32 {
            // v_lshlrev_b32 v1, 2, v0
            vop2(0x1A, 1, 130, 0)
        }

        #[test]
        fn movrels_reads_odd_sized_ranges_and_past_the_end() {
            for total_vgprs in [10u32, 20, 130] {
                let tail_reg = total_vgprs - 1;
                let mut isa = vec![enc_s_mov(5, 0x80)];
                isa.extend_from_slice(&enc_s_load_x4(8, 4));
                for reg_idx in 1..tail_reg {
                    if reg_idx <= 64 {
                        isa.push(vop2(0x25, reg_idx as u8, 128 + reg_idx as u16, 0));
                    } else {
                        isa.extend([vop2(0x25, reg_idx as u8, 255, 0), reg_idx]);
                    }
                }
                isa.extend([
                    vop1(0x01, tail_reg as u8, 0xFF),
                    MOVRELS_SENTINEL,
                    0xBE80_0300 | (124u32 << 16) | 1,
                    vop1(0x43, tail_reg as u8, vgpr(1)),
                    enc_tid_byte_offset(),
                    0xE070_1000,
                    0x8002_0000 | (tail_reg << 8) | 1,
                    OP_ENDPGM,
                ]);

                let shader =
                    compile_shader(make_cs_native(&isa, total_vgprs as u16, [64, 1, 1], 0));
                let next_pow2 = (total_vgprs - 1).next_power_of_two();
                let probes = [
                    0u32,
                    1,
                    total_vgprs - 3,
                    total_vgprs - 2,
                    total_vgprs - 1,
                    next_pow2,
                    u32::MAX,
                ];
                let inputs: Vec<[u32; 4]> = probes.iter().map(|&m| [0, m, 0, 0]).collect();

                run_cases(&shader, &inputs, 64, |backend, idx, got| {
                    let m0 = probes[idx];
                    let expected: Vec<u32> = (0..64)
                        .map(|lane| {
                            if m0 < total_vgprs - 2 {
                                lane + 1 + m0
                            } else if m0 == total_vgprs - 2 {
                                MOVRELS_SENTINEL
                            } else {
                                0
                            }
                        })
                        .collect();
                    assert_eq!(
                        got,
                        expected.as_slice(),
                        "{backend} vgprs={total_vgprs} m0={m0:#x}"
                    );
                });
            }
        }

        #[test]
        fn movrels_from_a_missing_base_register_reads_zero() {
            let build_movrels_prog = |base_reg: u8, total_vgprs: u16| {
                let mut isa = vec![enc_s_mov(5, 0x80)];
                isa.extend_from_slice(&enc_s_load_x4(8, 4));
                isa.extend([
                    vop1(0x01, 2, 0xFF),
                    MOVRELS_SENTINEL,
                    0xBE80_0300 | (124u32 << 16) | 1,
                    vop1(0x43, 3, vgpr(base_reg)),
                    enc_tid_byte_offset(),
                    0xE070_1000,
                    0x8002_0000 | (3u32 << 8) | 1,
                    OP_ENDPGM,
                ]);
                make_cs_native(&isa, total_vgprs, [64, 1, 1], 0)
            };

            let oob_prog = build_movrels_prog(4, 4);
            let build_err = mod_ir::build(&oob_prog.code, oob_prog.wave64, oob_prog.vgprs)
                .expect_err("out-of-range v_movrels_b32 base VGPR should fail IR construction");
            assert!(
                matches!(build_err, crate::ShaderError::Isa { .. }),
                "expected ShaderError::Isa, got {build_err:?}"
            );

            // Drop all VGPR reads from v_movrels_b32 to exercise empty-source fallback -> 0.
            let native = build_movrels_prog(2, 4);
            let mut prog =
                mod_ir::build(&native.code, native.wave64, native.vgprs).expect("IR build");
            for blk in &mut prog.blocks {
                for inst in &mut blk.insts {
                    if inst.name() != "v_movrels_b32" {
                        continue;
                    }
                    inst.reads
                        .retain(|&(reg, _)| !matches!(reg, mod_ir::Reg::V(_)));
                    assert_eq!(inst.read(mod_ir::Reg::V(2)), None);
                }
            }

            let shader = compile_ir_shader(native, prog);
            let probes = [0u32, 1, 2, 3, 4, u32::MAX];
            let inputs: Vec<[u32; 4]> = probes.iter().map(|&m| [0, m, 0, 0]).collect();
            let zeros = [0u32; 64];
            run_cases(&shader, &inputs, 64, |backend, idx, got| {
                assert_eq!(
                    got, &zeros,
                    "{backend} empty indexed_read m0={:#x}",
                    probes[idx]
                );
            });
        }

        #[test]
        fn hardware_bfe_and_f16_match_rdna2_on_gpu() {
            let bfe_model = |a: u32, off: u32, w: u32, signed: bool| -> u32 {
                let off = off & 31;
                let w = w & 31;
                if w == 0 {
                    return 0;
                }
                let shifted = if signed {
                    ((a as i32) >> off) as u32
                } else {
                    a >> off
                };
                let mask = (1u32 << w) - 1;
                let r = shifted & mask;
                if !signed {
                    return r;
                }
                let left = 32 - w;
                (((r << left) as i32) >> left) as u32
            };
            let cases: Vec<[u32; 4]> = vec![
                [0xFEDC_BA98, 0, 8, 0],
                [0xFEDC_BA98, 4, 12, 0],
                [0xFEDC_BA98, 28, 8, 0],  // off + w > 32!
                [0x7EDC_BA98, 28, 8, 0],  // off + w > 32 positive!
                [0xFEDC_BA98, 13, 0, 0],  // w == 0!
                [0xFEDC_BA98, 37, 39, 0], // off >= 32, w >= 32!
                [0x8000_0001, 0, 1, 0],
                [0x8000_0001, 31, 1, 0],
                [0x1234_5678, 16, 16, 0],
                [0x8765_4321, 16, 16, 0],
            ];
            for bits in [0xF7u32, 0u32] {
                for (opc, signed) in [(0x148u16, false), (0x149u16, true)] {
                    let prev = crate::emit::lower::set_test_host_float_bits(Some(bits));
                    let shader = build_cs(&vop3(opc, 0, vgpr(1), vgpr(2), vgpr(3)));
                    crate::emit::lower::set_test_host_float_bits(prev);
                    run_cases(&shader, &cases, 1, |backend, i, got| {
                        let [a, off, w, _] = cases[i];
                        let want = bfe_model(a, off, w, signed);
                        assert_eq!(
                            got[0], want,
                            "{backend} bfe(bits={bits:#x}, signed={signed}) a={a:#010x} off={off} w={w}: got={:#010x} want={want:#010x}",
                            got[0]
                        );
                    });
                }
            }
            // Test f16 RNE (`fptrunc` bit 6) & RTZ (`legacyF32ToF16` bit 4) vs software `f16_bits`!
            let f_cases: Vec<[u32; 4]> = [
                0.0f32,
                -0.0,
                1.0,
                -1.0,
                0.5,
                65504.0,
                65519.0,
                65520.0,
                1e10,
                -1e10,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1e-6,
                -1e-6,
                1e-40,
                0.33333334,
            ]
            .into_iter()
            .map(|x| [x.to_bits(), (-x).to_bits(), 0, 0])
            .collect();
            for (name, body, bits) in [
                ("rtz_hw_vs_sw", vec![vop2(0x2f, 0, vgpr(1), 2)], 0xF7u32),
                ("rne_hw_vs_sw", vec![vop1(0x00a, 0, vgpr(1))], 0xF7u32),
            ] {
                let prev = crate::emit::lower::set_test_host_float_bits(Some(0));
                let sw_shader = build_cs(&body);
                crate::emit::lower::set_test_host_float_bits(Some(bits));
                let hw_shader = build_cs(&body);
                crate::emit::lower::set_test_host_float_bits(prev);
                let mut sw_out = Vec::new();
                run_cases(&sw_shader, &f_cases, 1, |backend, i, got| {
                    if backend == "hardware" {
                        sw_out.push((i, got[0]));
                    }
                });
                run_cases(&hw_shader, &f_cases, 1, |backend, i, got| {
                    if backend == "hardware" {
                        let want = sw_out.iter().find(|x| x.0 == i).unwrap().1;
                        let f0 = f32::from_bits(f_cases[i][0]);
                        assert_eq!(
                            got[0], want,
                            "{name} case {i} f={f0} ({:#010x}): hw={:#010x} sw={want:#010x}",
                            f_cases[i][0], got[0]
                        );
                    }
                });
            }
        }

        #[test]
        fn compiler_2_0_native_f16_u24_and_int_minmax_match_rdna2_on_gpu() {
            const fn vop3p(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
                // opsel_hi = 7 (bits 27..28 of w1 + bit 14 of w0) so high lanes read high halves.
                [
                    0x33 << 26 | (op as u32 & 0x7F) << 16 | (1 << 14) | vdst as u32,
                    (3 << 27)
                        | (src0 as u32 & 0x1FF)
                        | (src1 as u32 & 0x1FF) << 9
                        | (src2 as u32 & 0x1FF) << 18,
                ]
            }

            // 1. Native SM 6.2 `half` ops (`0x200`) vs software (`0x0`) on live RTX 5090 + WARP:
            //    Pack representative IEEE half values (0, -0, 1.0, -1.0, 0.5, 2.5, -3.25, 100.0, 0.0001).
            let pack = |lo: u16, hi: u16| -> u32 { u32::from(lo) | (u32::from(hi) << 16) };
            let h0 = 0x0000u16; // +0.0
            let h1 = 0x3C00u16; // 1.0
            let hm1 = 0xBC00u16; // -1.0
            let hhalf = 0x3800u16; // 0.5
            let h2p5 = 0x4100u16; // 2.5
            let hm3p25 = 0xC280u16; // -3.25
            let h100 = 0x5640u16; // 100.0
            let htiny = 0x0400u16; // 2^-14 (smallest normal half)
            let h_cases: Vec<[u32; 4]> = vec![
                [pack(h1, h2p5), pack(hhalf, hm1), pack(hm3p25, h100), 0],
                [pack(h0, hm1), pack(h100, htiny), pack(h1, h0), 0],
                [pack(hm3p25, h100), pack(h2p5, hhalf), pack(htiny, hm1), 0],
                [pack(htiny, h0), pack(h1, hm3p25), pack(h2p5, hhalf), 0],
            ];
            let f16_tests: [(&str, Vec<u32>, bool); 10] = [
                ("v_cvt_f32_f16_lo", vec![vop1(0x00B, 0, vgpr(1))], false),
                (
                    "v_cvt_f32_f16_hi",
                    {
                        let mut w = vop3(0x18B, 0, vgpr(1), 0, 0);
                        w[0] |= 1 << 11; // opsel bit 0 = high half
                        w.to_vec()
                    },
                    true,
                ),
                ("v_add_f16", vec![vop2(0x32, 0, vgpr(1), 2)], true),
                ("v_mul_f16", vec![vop2(0x35, 0, vgpr(1), 2)], true),
                ("v_max_f16", vec![vop2(0x39, 0, vgpr(1), 2)], true),
                ("v_min_f16", vec![vop2(0x3A, 0, vgpr(1), 2)], true),
                (
                    "v_fma_f16",
                    vop3(0x34B, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(),
                    true,
                ),
                (
                    "v_pk_add_f16",
                    vop3p(0x0F, 0, vgpr(1), vgpr(2), 0x80).to_vec(),
                    true,
                ),
                (
                    "v_pk_mul_f16",
                    vop3p(0x10, 0, vgpr(1), vgpr(2), 0x80).to_vec(),
                    true,
                ),
                (
                    "v_pk_fma_f16",
                    vop3p(0x0E, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(),
                    true,
                ),
            ];
            for (name, body, expect_native_flag) in f16_tests {
                let prev = crate::emit::lower::set_test_host_float_bits(Some(0));
                let sw_shader = build_cs(&body);
                assert_eq!(
                    sfi0_flags(&sw_shader.dxil) & 0x4_0000,
                    0,
                    "{name} software path must not require NATIVE_16BIT"
                );
                crate::emit::lower::set_test_host_float_bits(Some(0x3F7));
                let hw_shader = build_cs(&body);
                crate::emit::lower::set_test_host_float_bits(prev);
                if expect_native_flag {
                    assert_ne!(
                        sfi0_flags(&hw_shader.dxil) & 0x4_0000,
                        0,
                        "{name} 0x3F7 path should emit native SM 6.2 16-bit DXIL"
                    );
                }
                let mut sw_out = Vec::new();
                run_cases(&sw_shader, &h_cases, 1, |backend, i, got| {
                    sw_out.push((backend.to_owned(), i, got[0]));
                });
                run_cases(&hw_shader, &h_cases, 1, |backend, i, got| {
                    let want = sw_out
                        .iter()
                        .find(|x| x.0 == backend && x.1 == i)
                        .expect("sw_shader reference output for backend")
                        .2;
                    assert_eq!(
                        got[0], want,
                        "{backend} {name} case {i}: hw={:#010x} != sw={want:#010x}",
                        got[0]
                    );
                });
            }

            // 2. 24-bit unsigned multiply/mad (`v_mul_u32_u24`, `v_mad_u32_u24`) &
            //    1-op hardware int min/max/med3 (`v_min/max/med3_i32/u32`).
            let int_cases: Vec<[u32; 4]> = vec![
                [0, 0, 0, 0],
                [1, 2, 3, 0],
                [0xFF00_0007, 0xAB00_000B, 0x1234_5678, 0],
                [0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 0],
                [0x8000_0001, 0x7FFF_FFFE, 0xFFFF_FFFE, 0],
                [0x00FF_FFFF, 0x00FF_FFFF, 0xFFFF_0000, 0],
            ];
            let int_tests: [(&str, Vec<u32>, fn(u32, u32, u32) -> u32); 8] = [
                (
                    "v_mul_u32_u24",
                    vec![vop2(0x0B, 0, vgpr(1), 2)],
                    |a, b, _| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF),
                ),
                (
                    "v_mad_u32_u24",
                    vop3(0x143, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(),
                    |a, b, c| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c),
                ),
                ("v_min_i32", vec![vop2(0x11, 0, vgpr(1), 2)], |a, b, _| {
                    (a as i32).min(b as i32) as u32
                }),
                ("v_max_i32", vec![vop2(0x12, 0, vgpr(1), 2)], |a, b, _| {
                    (a as i32).max(b as i32) as u32
                }),
                ("v_min_u32", vec![vop2(0x13, 0, vgpr(1), 2)], |a, b, _| {
                    a.min(b)
                }),
                ("v_max_u32", vec![vop2(0x14, 0, vgpr(1), 2)], |a, b, _| {
                    a.max(b)
                }),
                (
                    "v_med3_i32",
                    vop3(0x158, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(),
                    |a, b, c| {
                        let mut v = [a as i32, b as i32, c as i32];
                        v.sort();
                        v[1] as u32
                    },
                ),
                (
                    "v_med3_u32",
                    vop3(0x159, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec(),
                    |a, b, c| {
                        let mut v = [a, b, c];
                        v.sort();
                        v[1]
                    },
                ),
            ];
            for (name, body, model) in int_tests {
                let prev = crate::emit::lower::set_test_host_float_bits(Some(0x3F7));
                let shader = build_cs(&body);
                crate::emit::lower::set_test_host_float_bits(prev);
                run_cases(&shader, &int_cases, 1, |backend, i, got| {
                    let [a, b, c, _] = int_cases[i];
                    let want = model(a, b, c);
                    assert_eq!(
                        got[0], want,
                        "{backend} {name} case {i} ({a:#x},{b:#x},{c:#x}): got={:#010x} want={want:#010x}",
                        got[0]
                    );
                });
            }
        }
    }
}

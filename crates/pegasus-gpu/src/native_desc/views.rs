//! Direct native descriptor view classification and contiguous hardware
//! `CopyDescriptorsSimple` subrange planning & execution helpers.
//!
//! # D3D12 Legality Invariant
//! D3D12 forbids using a `D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE` heap as the
//! source of `ID3D12Device::CopyDescriptorsSimple` (Debug Layer Error #656).
//! Each registered `HostHeap` therefore maintains a paired CPU-only
//! (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`) shadow heap (`shadow_cpu_start`).
//! Direct copies read strictly from `src_shadow_cpu` and write to both
//! `dst_shadow_cpu` (keeping chained copies warm) and `dst_shader_visible_cpu`
//! using the exact device increment (`32 B` NV/AMD, `64 B` Intel Arc).

use super::heap_map::{BLOCK_SLOTS, NativeHeapMapping, ViewClass};
use crate::descriptor::{View, structure_address};

/// View classification result driving [`NativeHeapMapping::mark_valid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewClassification {
    pub class: ViewClass,
    /// `true` iff the host descriptor is self-contained and safe to duplicate via
    /// hardware `CopyDescriptorsSimple` without per-slot `texevents`, `rt::slots`,
    /// or `shadow` buffer-mirror hooks.
    pub direct_copy_ok: bool,
    /// `true` iff the view reads or writes buffer memory (invalidated on `stage::changed`).
    pub is_buffer: bool,
}

/// Classifies a materialized title [`View`] into its [`ViewClass`] and direct-copy
/// eligibility flags.
#[must_use]
pub(crate) fn classify_view(
    view: &View,
    is_registry_texture: bool,
    has_host_resource: bool,
) -> ViewClassification {
    const BUFFER_DIM: u32 = 1;
    if structure_address(view).is_some() {
        return ViewClassification {
            class: ViewClass::Rtas,
            // RTAS slots are tracked individually by `rt::slots` for TLAS rebuild remakes.
            direct_copy_ok: false,
            is_buffer: false,
        };
    }
    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => ViewClassification {
            class: ViewClass::Sampler,
            direct_copy_ok: true,
            is_buffer: false,
        },
        View::Constant(..) => ViewClassification {
            class: ViewClass::Cbv,
            direct_copy_ok: false,
            is_buffer: true,
        },
        View::Placed(false, res, _) if res[0] == BUFFER_DIM => ViewClassification {
            class: ViewClass::BufSrv,
            direct_copy_ok: false,
            is_buffer: true,
        },
        View::Placed(true, res, _) if res[0] == BUFFER_DIM => ViewClassification {
            class: ViewClass::Uav,
            direct_copy_ok: false,
            is_buffer: true,
        },
        View::Placed(false, ..) => ViewClassification {
            class: ViewClass::TexSrv,
            // Placed textures (both registry-tracked and non-registry `placed_texture_with`)
            // can re-target across `stage::changed` or require per-slot `texevents::hold`,
            // so never bypass per-slot mirroring via hardware direct copy.
            direct_copy_ok: false,
            is_buffer: false,
        },
        View::Placed(true, ..) => ViewClassification {
            class: ViewClass::Uav,
            direct_copy_ok: false,
            is_buffer: false,
        },
        View::Shader(_, _) => {
            if view.views_buffer() {
                ViewClassification {
                    class: ViewClass::BufSrv,
                    direct_copy_ok: false,
                    is_buffer: true,
                }
            } else {
                ViewClassification {
                    class: ViewClass::TexSrv,
                    direct_copy_ok: !is_registry_texture && has_host_resource,
                    is_buffer: false,
                }
            }
        }
        View::Unordered(_, _, _) => {
            if view.views_buffer() {
                ViewClassification {
                    class: ViewClass::Uav,
                    direct_copy_ok: false,
                    is_buffer: true,
                }
            } else {
                ViewClassification {
                    class: ViewClass::Uav,
                    direct_copy_ok: !is_registry_texture && has_host_resource,
                    is_buffer: false,
                }
            }
        }
    }
}

/// Execution strategy for one contiguous subrange of a `CopyDescriptorsSimple` transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyRunKind {
    /// All source slots in this subrange are valid & self-contained in the source shadow heap;
    /// eligible for hardware `CopyDescriptorsSimple`.
    Direct,
    /// One or more slots require full per-slot mirroring (`HostHeap::mirror_copy_batch`):
    /// deferred buffers, waiting textures, registry textures, RTAS, nulls, overlap, or OOB.
    Fallback,
}

/// Contiguous subrange within `[0 .. count)` of a descriptor copy operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRun {
    pub offset: u32,
    pub len: u32,
    pub kind: CopyRunKind,
}

/// Splits a `count`-slot copy from `src_map[src_first..]` into `dst[dst_first..]`
/// (bounded by `dst_limit`) into maximal alternating [`CopyRunKind::Direct`] and
/// [`CopyRunKind::Fallback`] subranges.
///
/// Guarantees:
/// - Output runs partition `[0 .. count)` in strictly ascending order with zero gaps or overlaps.
/// - Same-heap overlapping copies (`src_first != dst_first`) always emit `Fallback` so
///   `CopyDescriptorsSimple` never receives overlapping source/destination shadow ranges.
/// - Any out-of-bounds suffix past `src_map.tracked_slots()` or `dst_limit` emits `Fallback`.
/// - When the entire range is eligible, completes in `O(count / 64)` without per-slot scanning.
#[must_use]
pub fn plan_copy_runs(
    src_map: &NativeHeapMapping,
    src_first: u32,
    dst_limit: u32,
    dst_first: u32,
    count: u32,
    same_heap: bool,
) -> Vec<CopyRun> {
    if count == 0 {
        return Vec::new();
    }
    // Without a CPU-only shadow heap, `CopyDescriptorsSimple` from shader-visible memory is illegal.
    if src_map.shadow_cpu_start() == 0 {
        return vec![CopyRun {
            offset: 0,
            len: count,
            kind: CopyRunKind::Fallback,
        }];
    }
    // Overlapping ranges within the same shadow heap must fall back cleanly.
    if same_heap {
        let src_end = src_first.saturating_add(count);
        let dst_end = dst_first.saturating_add(count);
        if src_first < dst_end && dst_first < src_end {
            return vec![CopyRun {
                offset: 0,
                len: count,
                kind: CopyRunKind::Fallback,
            }];
        }
    }

    let src_room = src_map.tracked_slots().saturating_sub(src_first);
    let dst_room = dst_limit.saturating_sub(dst_first);
    let in_bounds = count.min(src_room).min(dst_room);
    if in_bounds == 0 {
        return vec![CopyRun {
            offset: 0,
            len: count,
            kind: CopyRunKind::Fallback,
        }];
    }

    // O(count / 64) fast path when the entire in-bounds prefix is direct-copyable.
    if src_map.is_range_direct_copyable(src_first, in_bounds) {
        let mut runs = Vec::with_capacity(2);
        runs.push(CopyRun {
            offset: 0,
            len: in_bounds,
            kind: CopyRunKind::Direct,
        });
        if in_bounds < count {
            runs.push(CopyRun {
                offset: in_bounds,
                len: count - in_bounds,
                kind: CopyRunKind::Fallback,
            });
        }
        return runs;
    }

    // General mixed-range scanner using word-level `TZCNT` transitions across `direct_copy_word`.
    let mut runs: Vec<CopyRun> = Vec::with_capacity(4);
    let mut push_run = |kind: CopyRunKind, offset: u32, len: u32| {
        if len == 0 {
            return;
        }
        if let Some(last) = runs.last_mut()
            && last.kind == kind
            && last.offset + last.len == offset
        {
            last.len += len;
        } else {
            runs.push(CopyRun { offset, len, kind });
        }
    };

    let mut offset = 0u32;
    while offset < in_bounds {
        let slot = src_first + offset;
        let block = (slot >> 6) as usize;
        let bit_lo = slot & 63;
        let take = (BLOCK_SLOTS - bit_lo).min(in_bounds - offset);
        let word = src_map.direct_copy_word(block) >> bit_lo;

        let mut local = 0u32;
        while local < take {
            let rem_bits = take - local;
            let shifted = word >> local;
            let is_direct = (shifted & 1) != 0;
            let run_len = if is_direct {
                (!shifted).trailing_zeros().min(rem_bits)
            } else {
                shifted.trailing_zeros().min(rem_bits)
            };
            push_run(
                if is_direct {
                    CopyRunKind::Direct
                } else {
                    CopyRunKind::Fallback
                },
                offset + local,
                run_len,
            );
            local += run_len;
        }
        offset += take;
    }

    if in_bounds < count {
        push_run(CopyRunKind::Fallback, in_bounds, count - in_bounds);
    }
    runs
}

/// Computes strictly ascending, deduplicated `(heap_ptr, stripe_idx)` lock pairs covering
/// both source and destination slots of a direct copy chunk so concurrent cross-heap or
/// same-heap copies acquire stripe locks in one deadlock-free global total order.
#[must_use]
pub fn canonical_copy_stripes(
    src_heap_ptr: usize,
    src_first: u32,
    dst_heap_ptr: usize,
    dst_first: u32,
    len: u32,
    stripe_count: usize,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity((len as usize) * 2);
    for k in 0..len {
        pairs.push((
            src_heap_ptr,
            crate::pegasus_record::made_stripe_index(src_first + k, stripe_count),
        ));
        pairs.push((
            dst_heap_ptr,
            crate::pegasus_record::made_stripe_index(dst_first + k, stripe_count),
        ));
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_desc::heap_map::{NativeHeapDesc, NativeHeapKind};

    fn test_mapping(slots: u32, host_inc: u32, shadow: usize) -> NativeHeapMapping {
        NativeHeapMapping::new(
            NativeHeapDesc {
                heap_id: 0xAA,
                kind: NativeHeapKind::CbvSrvUav,
                title_base: 0x1000_0000,
                title_stride: 32,
                title_count: slots,
                host_cpu_start: 0x2000_0000,
                host_gpu_start: 0x3000_0000,
                shadow_cpu_start: shadow,
                host_inc,
                host_title_limit: slots,
                host_total_slots: slots + 64,
                null_slot: slots,
            },
            true,
        )
        .unwrap()
    }

    #[test]
    fn mixed_valid_invalid_source_range_splits_cleanly_into_direct_and_fallback_runs() {
        let map = test_mapping(256, 64, 0x4000_0000);
        // Slots 60..66: TexSrv direct-copyable (spans 64-slot word boundary!).
        for s in 60..66 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        // Slot 66: buffer SRV (valid, NOT direct-copyable).
        map.mark_valid(66, ViewClass::BufSrv, false, true);
        // Slot 67: RTAS (valid, NOT direct-copyable).
        map.mark_valid(67, ViewClass::Rtas, false, false);
        // Slot 68: invalid/waiting (unset).
        // Slots 69..75: TexSrv direct-copyable.
        for s in 69..75 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        // Slot 75: registry texture (valid, direct_copy_ok = false).
        map.mark_valid(75, ViewClass::TexSrv, false, false);

        let runs = plan_copy_runs(&map, 60, 256, 120, 16, true);
        assert_eq!(
            runs,
            vec![
                CopyRun {
                    offset: 0,
                    len: 6,
                    kind: CopyRunKind::Direct,
                },
                CopyRun {
                    offset: 6,
                    len: 3,
                    kind: CopyRunKind::Fallback,
                },
                CopyRun {
                    offset: 9,
                    len: 6,
                    kind: CopyRunKind::Direct,
                },
                CopyRun {
                    offset: 15,
                    len: 1,
                    kind: CopyRunKind::Fallback,
                },
            ]
        );
    }

    #[test]
    fn overlapping_same_heap_and_missing_shadow_heap_fall_back_safely() {
        let map = test_mapping(128, 32, 0x4000_0000);
        for s in 0..32 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        // Overlapping same-heap [10..26) -> [20..36): must emit single Fallback.
        let overlap = plan_copy_runs(&map, 10, 128, 20, 16, true);
        assert_eq!(
            overlap,
            vec![CopyRun {
                offset: 0,
                len: 16,
                kind: CopyRunKind::Fallback,
            }]
        );
        // Disjoint same-heap [0..16) -> [64..80): single Direct run.
        let disjoint = plan_copy_runs(&map, 0, 128, 64, 16, true);
        assert_eq!(
            disjoint,
            vec![CopyRun {
                offset: 0,
                len: 16,
                kind: CopyRunKind::Direct,
            }]
        );
        // Cross-heap even with identical slot indices [0..16) -> [0..16): single Direct run!
        let cross_heap = plan_copy_runs(&map, 0, 128, 0, 16, false);
        assert_eq!(
            cross_heap,
            vec![CopyRun {
                offset: 0,
                len: 16,
                kind: CopyRunKind::Direct,
            }]
        );
        // Missing shadow heap: must emit Fallback (D3D12 forbids copying from shader-visible).
        let no_shadow = test_mapping(128, 32, 0);
        for s in 0..16 {
            no_shadow.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        assert_eq!(
            plan_copy_runs(&no_shadow, 0, 128, 32, 16, false),
            vec![CopyRun {
                offset: 0,
                len: 16,
                kind: CopyRunKind::Fallback,
            }]
        );
    }

    #[test]
    fn out_of_bounds_tail_splits_cleanly_into_direct_prefix_and_fallback_tail() {
        let map = test_mapping(100, 64, 0x4000_0000);
        for s in 90..100 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        let runs = plan_copy_runs(&map, 90, 100, 10, 16, false);
        assert_eq!(
            runs,
            vec![
                CopyRun {
                    offset: 0,
                    len: 10,
                    kind: CopyRunKind::Direct,
                },
                CopyRun {
                    offset: 10,
                    len: 6,
                    kind: CopyRunKind::Fallback,
                },
            ]
        );
    }

    #[test]
    fn view_classification_enforces_direct_copy_safety_rules() {
        let sampler = classify_view(&View::Sampler([0; 13]), false, false);
        assert_eq!(sampler.class, ViewClass::Sampler);
        assert!(sampler.direct_copy_ok && !sampler.is_buffer);

        let cbv = classify_view(&View::Constant(0x1000, 256), false, true);
        assert_eq!(cbv.class, ViewClass::Cbv);
        assert!(!cbv.direct_copy_ok && cbv.is_buffer);

        let mut rtas_words = [0u32; 10];
        rtas_words[1] = 11; // D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
        let rtas = classify_view(&View::Shader(0, Some(rtas_words)), false, true);
        assert_eq!(rtas.class, ViewClass::Rtas);
        assert!(!rtas.direct_copy_ok && !rtas.is_buffer);

        let mut tex_words = [0u32; 10];
        tex_words[1] = 4; // TEXTURE2D
        let non_reg_tex = classify_view(&View::Shader(0, Some(tex_words)), false, true);
        assert_eq!(non_reg_tex.class, ViewClass::TexSrv);
        assert!(non_reg_tex.direct_copy_ok && !non_reg_tex.is_buffer);

        let reg_tex = classify_view(&View::Shader(0, Some(tex_words)), true, true);
        assert_eq!(reg_tex.class, ViewClass::TexSrv);
        assert!(
            !reg_tex.direct_copy_ok,
            "registry texture must never bypass texevents::hold"
        );

        let no_res_tex = classify_view(&View::Shader(0, Some(tex_words)), false, false);
        assert!(!no_res_tex.direct_copy_ok);

        // P1 #2 regression pin: ALL `View::Placed(..)` variants (both non-registry
        // `placed_texture_with` and registry textures, SRV and UAV) must NEVER be
        // eligible for hardware direct copy.
        let mut placed_tex_res = [0u32; 14];
        placed_tex_res[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        let placed_srv_non_reg = classify_view(
            &View::Placed(false, placed_tex_res, [0u32; 16]),
            false,
            true,
        );
        assert_eq!(placed_srv_non_reg.class, ViewClass::TexSrv);
        assert!(
            !placed_srv_non_reg.direct_copy_ok,
            "non-registry View::Placed SRV must never be direct-copyable"
        );
        let placed_srv_reg =
            classify_view(&View::Placed(false, placed_tex_res, [0u32; 16]), true, true);
        assert_eq!(placed_srv_reg.class, ViewClass::TexSrv);
        assert!(!placed_srv_reg.direct_copy_ok);

        let placed_uav_non_reg =
            classify_view(&View::Placed(true, placed_tex_res, [0u32; 16]), false, true);
        assert_eq!(placed_uav_non_reg.class, ViewClass::Uav);
        assert!(
            !placed_uav_non_reg.direct_copy_ok,
            "non-registry View::Placed UAV must never be direct-copyable"
        );
        let placed_uav_reg =
            classify_view(&View::Placed(true, placed_tex_res, [0u32; 16]), true, true);
        assert_eq!(placed_uav_reg.class, ViewClass::Uav);
        assert!(!placed_uav_reg.direct_copy_ok);
    }

    #[test]
    fn canonical_copy_stripes_is_strictly_ascending_across_two_heaps() {
        let stripes = canonical_copy_stripes(0x2000, 508, 0x1000, 4, 8, 512);
        assert!(stripes.windows(2).all(|w| w[0] < w[1]));
        assert!(stripes.iter().any(|&(h, _)| h == 0x1000));
        assert!(stripes.iter().any(|&(h, _)| h == 0x2000));
    }
}

//! Late failures happen after the title has already requested an upscaled
//! surface. The router tries NGX first. If needed, try FSR, then fill the
//! whole target without another vendor SDK while the native reset is pending.
use super::super::{FFX_ERR_GENERIC, FFX_OK_RC, This, UpscalerContext};
use super::{Context, Transitions, ffx, shape, surface};
use windows::Win32::Graphics::Direct3D12 as d3d;

// Reconstruct the host create input from owned scalar data. Never keep a
// pointer into the title's temporary descriptor chain after create returns.
#[repr(C)]
struct BackupCreate {
    header: ffx::FfxHeader,
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
    callback: usize,
}
const _: () = assert!(std::mem::size_of::<BackupCreate>() == 48);

impl Context {
    pub(in crate::dlss) fn recover(
        &self,
        ctx: &UpscalerContext,
        desc: *const u8,
        title: This,
        render: [u32; 2],
        output: [u32; 2],
    ) -> u32 {
        if crate::fsr::runtime_ready() {
            let backup = self.backup.get_or_init(|| {
                let create = BackupCreate {
                    header: ffx::FfxHeader::of_kind(ffx::CREATE_UPSCALE),
                    flags: ctx.create_flags,
                    render: ctx.max_in_dims,
                    output: ctx.max_output,
                    callback: 0,
                };
                crate::fsr::create((&raw const create).cast()).0
            });
            if crate::fsr::dispatch(backup, ctx.create_flags, desc, title) == ffx::OK {
                super::recovered_with(crate::dlss::FSR);
                return FFX_OK_RC;
            }
        }
        let mut result = Err("missing list".to_string());
        crate::list::with_state(title, |list, _| {
            let mut states = Transitions::new(list);
            result = copy_picture(&mut states, desc, render, output);
        });
        match result {
            Ok(()) => {
                super::recovered_with(crate::dlss::OWN);
                FFX_OK_RC
            }
            Err(why) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::error!(%why,"XeSS SR could not recover the output"));
                FFX_ERR_GENERIC
            }
        }
    }
}

fn location(tex: &d3d::ID3D12Resource) -> d3d::D3D12_TEXTURE_COPY_LOCATION {
    d3d::D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: non-owning COM pointer for the immediate copy, kept on the host list.
        pResource: unsafe { std::mem::transmute_copy(tex) },
        Type: d3d::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: d3d::D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

fn sample(at: u32, source: u32, dest: u32) -> u32 {
    (2 * at + 1) * source / (2 * dest)
}

fn copy_picture(
    states: &mut Transitions<'_>,
    desc: *const u8,
    [w, h]: [u32; 2],
    [ow, oh]: [u32; 2],
) -> Result<(), String> {
    if [w, h, ow, oh].into_iter().any(|v| v == 0 || v > 16384) {
        return Err("invalid copy bounds".into());
    }
    let list = states.list;
    let color = surface(desc, 0);
    let output = surface(desc, 6);
    if color.resource == output.resource {
        return Err("aliased recovery target".into());
    }
    let src_guest = states.require(color, 1 << 4)?;
    let dst_guest = states.require(output, 1 << 5)?;
    crate::list::uses(list, src_guest, 0x800);
    crate::list::uses(list, dst_guest, 0x400);
    let src = crate::resource::host_resource(src_guest).ok_or("missing recovery color")?;
    let dst = crate::resource::host_resource(dst_guest).ok_or("missing recovery output")?;
    let s = shape(src, [w, h])?;
    let d = shape(dst, [ow, oh])?;
    if s.Format != d.Format || src == dst {
        return Err("incompatible recovery surfaces".into());
    }
    list.keep_pair(src, dst);
    let from = location(src);
    let to = location(dst);
    let cmd = list.d3d_list();
    if [w, h] == [ow, oh] {
        let rect = d3d::D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: w,
            bottom: h,
            back: 1,
        };
        // SAFETY: checked single-sample texture bounds, matching formats.
        unsafe { cmd.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&rect)) };
        return Ok(());
    }

    // On an XeSS-only machine, one reset frame may require a scale without
    // an available SR pipeline. Two separable nearest-neighbour copies avoid
    // touching any shader or rendering a partial rectangle.
    let scratch = crate::dlssfg::fg_texture(
        &d3d::D3D12_RESOURCE_DESC {
            Alignment: 0,
            Width: ow as u64,
            Height: h,
            MipLevels: 1,
            Flags: d3d::D3D12_RESOURCE_FLAG_NONE,
            ..d
        },
        d3d::D3D12_RESOURCE_STATE_COPY_DEST,
    )
    .ok_or("recovery allocation failed")?;
    list.keep(&scratch);
    let middle = location(&scratch);
    // SAFETY: all subresource-zero regions are in bounds. The scratch
    // texture is private and changes from copy destination to source once.
    unsafe {
        for x in 0..ow {
            let left = sample(x, w, ow);
            let col = d3d::D3D12_BOX {
                left,
                top: 0,
                front: 0,
                right: left + 1,
                bottom: h,
                back: 1,
            };
            cmd.CopyTextureRegion(&middle, x, 0, 0, &from, Some(&col));
        }
        cmd.ResourceBarrier(&[crate::host::transition(
            &scratch,
            d3d::D3D12_RESOURCE_STATE_COPY_DEST,
            d3d::D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for y in 0..oh {
            let top = sample(y, h, oh);
            let row = d3d::D3D12_BOX {
                left: 0,
                top,
                front: 0,
                right: ow,
                bottom: top + 1,
                back: 1,
            };
            cmd.CopyTextureRegion(&to, 0, y, 0, &middle, Some(&row));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn emergency_copy_fills_last_column_and_row() {
        for (source, dest) in [(1280, 2560), (1088, 1440), (1072, 1080), (1, 16384)] {
            assert_eq!(sample(0, source, dest), 0);
            assert_eq!(sample(dest - 1, source, dest), source - 1);
            assert!((0..dest).all(|v| sample(v, source, dest) < source));
        }
    }
}

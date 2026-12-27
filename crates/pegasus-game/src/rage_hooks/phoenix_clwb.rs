//! Byte-verified Pass 29C-1 (*Project Phoenix*) hook specifications for
//! retail `game_scarlett_master.exe` (Xbox Series 1.0.2.1):
//!
//! 1. Unified `CLWB` exact-dirty bus:
//!    - `+0x04E4_B670`: `xmem_cache_writeback_range(addr, len)` (33 callers; sole bulk `clwb` loop)
//!    - `+0x04EC_C830`: `grc_cache_wb_or_gpu_flush(addr, flags)` (6 tail-JMP callers; reads flush
//!      size from `.data +0x075E_7000` when `edx == 0`, or calls `ID3D12Device::CopyDescriptorsSimple`
//!      at vtable `+0xC0` on `g_grcDeviceMain` `[+0x0875_9D00]` when `edx != 0`)
//!    - `+0x035A_3B80`: `drawpacket_build(...)` post-return `0x5C`-byte `draw_record` at `[item + 0x60]`
//! 2. Direct `HostTextureHandle` registration hooks:
//!    - `+0x0193_DE10`: `grcTexture::CreateResource(grc_tex, params) -> bool` (stores `ID3D12Resource*`
//!      at `[grc_tex + 0x20]`)
//!    - `+0x01E8_6440`: `grcPlacedResource::Init(a0, a1, a2, a3, a4) -> bool` (stores placed
//!      `ID3D12Resource*` at global `+0x075D_F108` and base VA at `+0x075D_F188`)

use super::{ByteSlice, DetourTarget, ImgRva, StructOff, fn_detour};

/// Complete Pass 29C-1 `CLWB` + direct texture handle hook specification.
#[derive(Debug, Clone, Copy)]
pub struct PhoenixClwbSpec {
    /// `+0x04E4_B670`: 30-byte leaf `xmem_cache_writeback_range(rcx=addr, rdx=len) -> u64`.
    pub clwb_range: DetourTarget,
    /// Full 30-byte machine-code body of `+0x04E4_B670` verified before detouring.
    pub clwb_range_body: ByteSlice,
    /// `+0x04EC_C830`: 86-byte `grc_cache_wb_or_gpu_flush(rcx=addr, edx=copy_flag)`.
    pub clwb_descriptor: DetourTarget,
    /// Leading 45 bytes (`+0x04EC_C830..+0x04EC_C85D`) covering the `edx == 0` `clwb` path
    /// and its RIP-relative load of `.data +0x075E_7000`.
    pub clwb_descriptor_verify: ByteSlice,
    /// Tail bytes (`+0x04EC_C85D..+0x04EC_C886`) covering the `edx != 0` `CopyDescriptorsSimple`
    /// (`vtable +0xC0`) branch on `g_grcDeviceMain` (`+0x0875_9D00`).
    pub clwb_descriptor_gpu_verify: ByteSlice,
    /// `.data` RVA (`+0x075E_7000`) holding the `u32` descriptor flush size for `edx == 0`.
    pub descriptor_size_rva: ImgRva,
    /// `.data` RVA (`+0x0875_9D00`) holding `g_grcDeviceMain` (`ID3D12Device11*`).
    pub device_main_rva: ImgRva,
    /// `+0x035A_3B80`: `drawpacket_build(item, model, a, b, e)` whose `0x5C`-byte `draw_record`
    /// at `[item + 0x60]` is written after the 3rd internal `clwb` call.
    pub drawpacket_build: DetourTarget,
    /// Offset of `draw_record` pointer inside `item` (`+0x60`).
    pub draw_record_at: StructOff,
    /// Byte length of the unflushed `draw_record` struct (`0x5C` = 92 bytes).
    pub draw_record_bytes: usize,
    /// `+0x0193_DE10`: `grcTexture::CreateResource(grc_tex, init_params) -> u8`.
    pub tex_create_resource: DetourTarget,
    /// Byte offset of `ID3D12Resource*` stored inside `grcTexture` (`+0x20`).
    pub tex_resource_at: StructOff,
    /// `+0x01E8_6440`: 5-arg placed resource initializer (`CreatePlacedResourceAtAddressX`).
    pub tex_create_placed: DetourTarget,
    /// Global RVA (`+0x075D_F108`) storing the `ID3D12Resource*` created by `+0x01E8_6440`.
    pub placed_resource_global_rva: ImgRva,
    /// Global RVA (`+0x075D_F188`) storing the base VA mapped by `+0x01E8_6440`.
    pub placed_base_global_rva: ImgRva,
}

/// Retail `game_scarlett_master.exe` (v1.0.2.1) byte-verified Pass 29C-1 specification.
pub(super) const RETAIL_PHOENIX_CLWB: PhoenixClwbSpec = PhoenixClwbSpec {
    clwb_range: fn_detour(0x04E4_B670, &[0x48, 0x8D, 0x44, 0x0A, 0xFF]),
    // `lea rax,[rdx+rcx-1]; and rcx,-0x40; nop7; clwb [rcx]; add rcx,0x40; cmp rcx,rax; jbe -13; ret`
    clwb_range_body: &[
        0x48, 0x8D, 0x44, 0x0A, 0xFF, 0x48, 0x83, 0xE1, 0xC0, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00,
        0x00, 0x66, 0x0F, 0xAE, 0x31, 0x48, 0x83, 0xC1, 0x40, 0x48, 0x39, 0xC1, 0x76, 0xF3, 0xC3,
    ],
    // `sub rsp, 0x28; mov r9, rcx` (7 bytes, zero RIP-relative operands)
    clwb_descriptor: fn_detour(0x04EC_C830, &[0x48, 0x83, 0xEC, 0x28, 0x49, 0x89, 0xC9]),
    // `+0x04EC_C830..+0x04EC_C85D` (45 bytes): `edx == 0` path reading `u32[+0x075E_7000]` + `clwb [r9]`
    clwb_descriptor_verify: &[
        0x48, 0x83, 0xEC, 0x28, 0x49, 0x89, 0xC9, 0x85, 0xD2, 0x75, 0x22, 0x8B, 0x05, 0xBF, 0xA7,
        0x71, 0x02, 0x49, 0x8D, 0x44, 0x01, 0xFF, 0x49, 0x83, 0xE1, 0xC0, 0x66, 0x41, 0x0F, 0xAE,
        0x31, 0x49, 0x83, 0xC1, 0x40, 0x49, 0x39, 0xC1, 0x76, 0xF2, 0x48, 0x83, 0xC4, 0x28, 0xC3,
    ],
    // `+0x04EC_C85D..+0x04EC_C886` (41 bytes): `edx != 0` path calling `device->vtable[+0xC0]`
    clwb_descriptor_gpu_verify: &[
        0x48, 0x8B, 0x0D, 0x9C, 0xD4, 0x88, 0x03, 0x4C, 0x8B, 0x05, 0xA5, 0xA7, 0x71, 0x02, 0xBA,
        0x01, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x01, 0x4D, 0x01, 0xC8, 0xC7, 0x44, 0x24, 0x20, 0x01,
        0x00, 0x00, 0x00, 0xFF, 0x90, 0xC0, 0x00, 0x00, 0x00, 0xEB, 0xD2,
    ],
    descriptor_size_rva: 0x075E_7000,
    device_main_rva: 0x0875_9D00,
    drawpacket_build: fn_detour(0x035A_3B80, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55]),
    draw_record_at: 0x0060,
    draw_record_bytes: 0x005C,
    // `push r15; push r14; push r12; push rsi; push rdi; push rbp; push rbx` (10 bytes, zero RIP)
    tex_create_resource: fn_detour(
        0x0193_DE10,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
    ),
    tex_resource_at: 0x0020,
    // `push rbp; push r15; push r14; push r13; push r12; push rsi; push rdi` (11 bytes, zero RIP)
    tex_create_placed: fn_detour(
        0x01E8_6440,
        &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57,
        ],
    ),
    placed_resource_global_rva: 0x075D_F108,
    placed_base_global_rva: 0x075D_F188,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_phoenix_clwb_prologues_and_rip_targets_are_byte_exact() {
        let s = RETAIL_PHOENIX_CLWB;

        // 1. +0x04E4_B670 (`xmem_cache_writeback_range`) contains `clwb [rcx]` at offset +0x10.
        assert_eq!(s.clwb_range.rva, 0x04E4_B670);
        assert!(s.clwb_range_body.starts_with(s.clwb_range.entry));
        assert_eq!(&s.clwb_range_body[0x10..0x14], &[0x66, 0x0F, 0xAE, 0x31]);

        // 2. +0x04EC_C830 (`grc_cache_wb_or_gpu_flush`):
        //    - `mov eax, [rip + disp32]` at +0x0B..+0x11 resolves to `descriptor_size_rva` (`0x075E_7000`).
        //    - `clwb [r9]` sits at +0x1A..+0x1F.
        //    - `edx != 0` branch at +0x2D loads `g_grcDeviceMain` (`0x0875_9D00`) and calls `[rax + 0xC0]`.
        assert_eq!(s.clwb_descriptor.rva, 0x04EC_C830);
        assert!(
            s.clwb_descriptor_verify
                .starts_with(s.clwb_descriptor.entry)
        );
        let size_disp =
            i32::from_le_bytes(s.clwb_descriptor_verify[13..17].try_into().unwrap()) as i64;
        assert_eq!(
            (s.clwb_descriptor.rva as i64) + 17 + size_disp,
            s.descriptor_size_rva as i64
        );
        assert_eq!(
            &s.clwb_descriptor_verify[26..31],
            &[0x66, 0x41, 0x0F, 0xAE, 0x31]
        );
        let gpu_branch_rva = s.clwb_descriptor.rva + s.clwb_descriptor_verify.len();
        assert_eq!(gpu_branch_rva, 0x04EC_C85D);
        let dev_disp =
            i32::from_le_bytes(s.clwb_descriptor_gpu_verify[3..7].try_into().unwrap()) as i64;
        assert_eq!(
            (gpu_branch_rva as i64) + 7 + dev_disp,
            s.device_main_rva as i64
        );
        // `call qword ptr [rax + 0xC0]`
        assert_eq!(
            &s.clwb_descriptor_gpu_verify[33..39],
            &[0xFF, 0x90, 0xC0, 0x00, 0x00, 0x00]
        );

        // 3. +0x035A_3B80 (`drawpacket_build`) flushes 0x5C-byte record at [item + 0x60].
        assert_eq!(s.drawpacket_build.rva, 0x035A_3B80);
        assert_eq!(s.draw_record_at, 0x0060);
        assert_eq!(s.draw_record_bytes, 0x005C);

        // 4. Direct texture creation hooks (`0x0193_DE10` and `0x01E8_6440`) have clean non-RIP prologues.
        assert_eq!(s.tex_create_resource.rva, 0x0193_DE10);
        assert!(s.tex_create_resource.rip_fixups.is_empty());
        assert_eq!(s.tex_resource_at, 0x0020);
        assert_eq!(s.tex_create_placed.rva, 0x01E8_6440);
        assert!(s.tex_create_placed.rip_fixups.is_empty());
        assert_eq!(s.placed_resource_global_rva, 0x075D_F108);
        assert_eq!(s.placed_base_global_rva, 0x075D_F188);
    }
}

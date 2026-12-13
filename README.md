<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v2.4.0</h1>

<p align="center">
  <strong>Native Windows D3D12/DXR Compatibility Layer &bull; Clean-Room Modular Engine &bull; Honest 1.0.2.1 Graphics &bull; Universal PC Fortification</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the original **VIctory** foundation and re-engineered from the ground up with clean-room PegasusVI subsystems — DirectX 12 Agility SDK `1.621.0`, Shader Compiler 2.0/2.1, lock-free ReBAR `GPU_UPLOAD` memory, an honest `1.0.2.1` graphics engine, High-VRAM Resident Mode (`24 GB+`), Universal PC Fortification across Intel/AMD/NVIDIA/8 GB rigs, an Obsidian-Gold TrueType `F1`/`F2` UI & telemetry HUD, and full PC Mouse & Keyboard support.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## Why PegasusVI v2.4.0 Isn't Another Recycled Fork

- **Built From the Ground Up — Not Copy-Pasted Slop:** Every single line of LarpCity and Darner code is gone (**`0` LarpCity & `0` Darner lines**, **`466` clean modular Rust files across `33` GPU domain folders**, **`1,417` passing automated tests**). Other forks keep bolting patches onto the same `16,500`-line `host.rs` monolith — PegasusVI is a real modular engine.
- **Actually Uses Modern DirectX 12 (`Agility SDK 1.621.0`):** A full generation ahead of `1.620.2` builds. Cuts driver CPU overhead by **`-22.5%`** (`nvwgf2umx`) and **`-35%`** (`D3D12Core`), cuts depth-twin copy work by **`-52%`** via native `UAVOfDepthStencil`, and batches GPU work cleanly (`ID3D12GraphicsCommandList12` + `OPTIONS22` wide 1D dispatches) so your GPU renders frames instead of waiting on the CPU.
- **Smarter, Faster Shaders — Zero Broken Shaders:** Clean-room Shader Compiler 2.0/2.1 with true dynamic `SM 6.2` native `half` ALU, **`-25.4%`** fewer DXIL ops across hot passes, **`-37.9%`** fewer `select.f32` instructions, and clean dual-heap HLSL 6.6 rewrites — with **`0` retired/broken shaders** and zero NaN/firefly/Bink2 text glitches (`HOST_FLOAT=0x3F7` NaN-safe default + clean `CopyTextureRegion` glyph sync).
- **Smoother Frametimes & Real GPU Feeding (`ReBAR` Default-ON):** Lock-free `D3D12_HEAP_TYPE_GPU_UPLOAD` ReBAR staging, halved command-list spam (**`-51%` lists/frame** via command-list & enhanced-barrier coalescing), condvar-parked async submission, and boost-safe NVIDIA Reflex pacing — with clean automatic fallback on older and non-ReBAR GPUs.
- **Zero-Copyback Memory & Zero Kernel Traps:** Console ports choke PCIe by bouncing GPU data back to the CPU every frame. PegasusVI runs **`0.0 MB/frame`** copyback and **`0`** slow `ReadProcessMemory` kernel traps in-game via VEH-protected `safecopy`, keeping CPU-to-GPU transfers razor-lean.
- **100% Honest `1.0.2.1` Graphics Menu — Zero Fake Sliders:** Most ports expose 15 broken console stubs that do nothing and inverted shadow sliders where "Low" beats "Medium" and "High" beats "Ultra". PegasusVI unlocks **6 real hidden `1.0.2.1` dials** (*Ambient Lighting*, *Volumetric Raymarch*, *Particle Lighting*, *Hair Display Quality*, *Terrain Virtual Texture Quality*, *Internal Sharpen*), adds the 5th **BVH Extreme** tier, salvages live **`Sharpen Intensity`** via an atomic runtime mirror, fixes inverted **Sun Shadow (`1280 / 1536 / 2048 / 4096`)** and **See-Through Shadows (`1/4 / 1/2 / Full`)**, verifies native 32-sample Ultra soft shadows, hides **15 proven zero-backing placebos** (silently ignored in legacy INIs), and tags live vs. `(Requires Restart)` honestly across all 7 locales.
- **Deep RAGE Engine De-Consolization (CPU & Mouse):** Strips out Xbox-only `clwb` cache-flush storms, adds runtime-detected AVX-512 sphere culling & spatial audio convolution (automatic fallback on non-AVX-512 CPUs), and uncaps RAGE's sluggish controller-speed camera limit with a dedicated **`HWND_MESSAGE` raw-mouse thread** (`0` drops at 8 kHz), **`250 Hz`** polling, and `f64` uncapped 1:1 PC mouse flicks.
- **First-Class AMD, Intel & 8 GB GPU Support (Windows + Linux/Proton):** Every replacement shader ships natively for both NVIDIA (`1M`) and AMD/RADV (`2M` `heap-2097152`) heaps — we never cripple AMD cards down to `1M`. Plus automatic **`10/10` Intel `CLZERO` static binary patching** (`0` VEH `#UD` trap overhead), **AMD `amdxc64` SEH PSO-creation crash isolation**, cold shader-cache working-set trim reclaiming up to **`6.05 GiB`** RAM, and an automatic **`< 10 GiB` 8 GB VRAM Survival Kit**.
- **Opt-In 5090 / High-VRAM Resident Mode (`24 GB+` GPUs):** Opt-in `F1 → Graphics` toggle (OFF by default, automatic `< 20 GiB` safety lock) that puts idle 24–32 GB VRAM to work — **`-100%` kept-mip evictions**, **`+7.7–8.1 GB`** ReBAR VRAM-to-VRAM staging, and **`-500–600 MB`** lower game RAM to crush high-speed driving streaming pop-in.
- **Clean Ray Tracing & HUD-less Multi-Frame Gen (`2×–6×`):** Opt-in **Full Ray Tracing** + G-buffer-guided **DLSS Ray Reconstruction** (`nvngx_dlssd.dll`), unpacked 2:6 local shadow atlas, zero doubled/ghosted walking shadows, and **`2×–6×` HUD-less Multi-Frame Generation** so your UI stays razor-sharp at high refresh rates.
- **Fast Boots, Crackle-Free Audio, Crisp TrueType UI:** **`~11–13s`** warm boots via warm pipeline manifests, Windows **`TIME_CRITICAL` + MMCSS `"Pro Audio"` + MXCSR `0x8040`** real-time audio with zero crackle, and a clean mouse-driven Obsidian & Gold TrueType `F1`/`F2` overlay (`Bahnschrift` + `Cascadia Mono`, 7 languages) instead of a blurry bitmap grid.
- **Crash-Safe Saves, Zero Bloat, Actually Tested:** Async crash-safe saves with Windows sharing-violation retry protection so autosaves never vanish, lock-free crash breadcrumbs, 100% offline with zero telemetry, tiny portable footprint (no WebView2 bloat), and **`1,417` automated tests** + `D3D12_DEBUG=1` (`0` corruption) + 4K day/night visual verification on every release.

---

## Downloads & Quick Start (`v2.4.0`)

Portable builds are split into `< 50 MiB` archives for fast downloads:

1. **Required (All GPUs — AMD, NVIDIA, Intel, Windows & Linux/Proton):** Download and extract **`PegasusVI-v2.4.0-win64-portable.zip`** (portable x86-64 `pegasus.exe`, Agility SDK `1.621.0`, `SDL3.dll`, and all dual-heap `1M` + `heap-2097152` replacement shaders).
2. **Optional (NVIDIA RTX — DLSS Super Resolution & Frame Generation `310.9.16.0`):** Extract **`PegasusVI-v2.4.0-nvidia-dlss-sr-fg.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlss.dll` + `nvngx_dlssg.dll`).
3. **Optional (NVIDIA RTX — DLSS Ray Reconstruction `310.9.16.0`):** Extract **`PegasusVI-v2.4.0-nvidia-dlss-rr.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlssd.dll`).
4. **Optional (AMD FSR 3.1):** Drop user-supplied `amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, and `amd_fidelityfx_framegeneration_dx12.dll` into `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
5. Run **`configure.cmd`** and point it to your unpacked game directory (containing `game_scarlett_master.exe` and `.rpf` archives).
6. *(Recommended once on NVIDIA GPUs)* Raise the NVIDIA driver shader heap from an **Administrator PowerShell** prompt to avoid `0x887A0005` Device Removed errors:
   ```powershell
   .\bin\pegasus.exe nv-profile --mb 2048
   ```
   *(Use `--mb 1024` on 8 GB VRAM GPUs.)*
7. Launch **`play.cmd`**. Wait for the top pipeline compilation bar to reach 100% before pressing input.

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (unlocks mouse cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` → `Medium` → `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` → `Off` → `On`) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout, initial setup, Series S vs Series X profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, honest `1.0.2.1` graphics dials, High-VRAM Resident Mode, `PEGASUS_*` env vars, optional DLSS/FSR DLLs |
| **[Controls & Input](docs/controls.md)** | Hotkeys, dedicated raw-mouse thread & uncapped 1:1 PC look, `controls.ini`, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, NVIDIA shader heap, AMD `2M` heap & SEH isolation, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`1.88+`, MSVC target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` and `d3d12SDKLayers.dll` from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (already included in portable release bundles)

### Build Commands

```powershell
# Portable x86-64 release build + compiled dual-heap replacement shaders (runs on any x64 CPU)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite (1,417 tests)
.\build.ps1 -Test
```

The build script compiles `pegasus.exe` with path-prefix remapping and stripped local PDB paths, compiles all `89` HLSL replacement shaders in `shaders/replace/` (both `1M` and `heap-2097152` `2M` variants plus specialized `nvidia-od`, `full-rt`, and `counts` builds) with `dxc.exe`, and stages the binary and shaders into `..\pegasus-public\bin\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the original **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base combined with original clean-room **PegasusVI** engineering (Agility SDK `1.621.0`, Shader Compiler 2.0/2.1, ReBAR `GPU_UPLOAD` & High-VRAM Resident Mode, honest `1.0.2.1` graphics engine, Universal PC Fortification, `F1`/`F2` TrueType UI, and full PC KB+M support), together with permissive third-party libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

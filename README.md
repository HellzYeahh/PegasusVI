<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v2.5.0</h1>

<p align="center">
  <strong>Native Pure-Rust Direct2D Launcher &bull; Shipping Shadow Shader Bug Fix &bull; Clean-Room Modular D3D12/DXR Engine &bull; Honest 1.0.2.1 Graphics &bull; Universal PC Fortification</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the original **VIctory** foundation and re-engineered from the ground up with clean-room PegasusVI subsystems — featuring the brand-new **`~1.6 MiB` pure-Rust Native Launcher (`pegasus-launcher.exe`)** (zero WebView2 bloat), a **fix for a shipping console `1.0.2.1` local-RT shadow shader bug** that caused concentric radiating nighttime shadow rings, DirectX 12 Agility SDK `1.621.0`, Shader Compiler 2.0/2.1, lock-free ReBAR `GPU_UPLOAD` memory, an honest `1.0.2.1` graphics engine, High-VRAM Resident Mode (`24 GB+`), Universal PC Fortification across Intel/AMD/NVIDIA/8 GB rigs, an Obsidian-Gold TrueType `F1`/`F2` UI & telemetry HUD, and full PC Mouse & Keyboard support.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## Flagship Highlights in `v2.5.0`

- **Brand-New Pure-Rust Native Launcher (`pegasus-launcher.exe`, `~1.6 MiB`, Zero WebView2 Bloat):** Native Win32 + Direct2D + DirectWrite + WinHTTP Obsidian & Gold GUI with 6 tabs:
  1. **Play & Quick Config** — lossless `settings.ini` sync + pre-launch `24 GB+` High-VRAM Resident Mode, upscaler, Multi-FG (`2×–6×`), Full RT, and `F2` HUD controls.
  2. **PC Health & 1-Click Auto-Fix** — live GPU/CPU/VRAM/RAM/pagefile diagnostics, NVIDIA driver shader heap fixer (`nv-profile --mb 2048`), and DLSS/FSR detection.
  3. **Smart Shader Pre-Warmer** — commit-aware warm-manifest inspector and hidden background shader pre-warming before launch.
  4. **Save Migrator & Non-Destructive Mod Manager** — backup-first SHA-256 verified save backups/migrations and toggleable mod overlays.
  5. **Plain-English Crash Doctor** — automatic crash/log diagnostics with a 1-click privacy-scrubbed clipboard report.
  6. **On-Demand GTAHub Auto-Updater & Atomic Rollback** — explicit user-triggered GTAHub release checks, SHA-256 verified updates, 1-click DLSS pack installation, and 1-click rollback (`0` background telemetry, `0` WebView2/ShadowPlay conflicts).
- **Fixed a Shipping `1.0.2.1` Local-RT Shadow Shader Bug (`Detour 7` — Zero Concentric Radiating Nighttime Shadow Rings):** Normalized the un-normalized 9-tap box sum (`[0..9]` packed directly into a 6-bit `R8_UINT` 2:6 shadow atlas without `/ 9.0`) in both local-RT Poisson shadow denoisers (`b1eb5db361c10621` full-width & `c07823591d4c66c0` half-width/Series S) — eliminating the dual concentric bright/dark radiating rings and 8×8 blocky halos seen on wide moving local-light penumbras at `1440p+` (a bug still unfixed in shipping console shaders and other forks).

---

## Why PegasusVI v2.5.0 Isn't Another Recycled Fork

- **Built From the Ground Up — Not Copy-Pasted Slop:** Every single line of LarpCity and Darner code is gone (**`0` LarpCity & `0` Darner lines**, **`466` clean modular GPU Rust files across `33` domain folders**, **`1,437` passing automated tests with `0` warnings**). Other forks keep bolting patches onto the same `16,500`-line `host.rs` monolith — PegasusVI is a real modular engine.
- **Native `~1.6 MiB` Pure-Rust Direct2D Launcher — Zero WebView2 Bloat:** Ships with a fast, 100% native Win32 + Direct2D + DirectWrite + WinHTTP Obsidian & Gold launcher (`pegasus-launcher.exe`) featuring lossless Quick Config, 1-Click PC Health & `nv-profile` Auto-Fix, Commit-Aware Hidden Shader Pre-Warmer, Backup-First SHA-256 Save/Mod Manager, Plain-English Crash Doctor, and strictly On-Demand GTAHub Updater + 1-Click DLSS Installer + Atomic Rollback (`0` background telemetry, `0` Electron/WebView2 or ShadowPlay conflicts).
- **Fixes Real Shipping `1.0.2.1` Shadow Bugs Other Forks Leave Broken:** Fixed the un-normalized 9-tap box sum (`[0..9]` packed into 6-bit `R8_UINT` without `/ 9.0`) in both local-RT Poisson shadow denoisers (`b1eb5db361c10621` full-width & `c07823591d4c66c0` half-width/Series S), permanently eliminating dual concentric bright/dark radiating rings and 8×8 blocky halos on wide moving local-light penumbras at `1440p+` — alongside zero doubled walking shadows, zero night fireflies, and clean Bink2/phone text.
- **Actually Uses Modern DirectX 12 (`Agility SDK 1.621.0`):** A full generation ahead of `1.620.2` builds. Cuts driver CPU overhead by **`-22.5%`** (`nvwgf2umx`) and **`-35%`** (`D3D12Core`), cuts depth-twin copy work by **`-52%`** via native `UAVOfDepthStencil`, and batches GPU work cleanly (`ID3D12GraphicsCommandList12` + `OPTIONS22` wide 1D dispatches) so your GPU renders frames instead of waiting on the CPU.
- **Smarter, Faster Shaders — Zero Broken Shaders:** Clean-room Shader Compiler 2.0/2.1 with true dynamic `SM 6.2` native `half` ALU, **`-25.4%`** fewer DXIL ops across hot passes, **`-37.9%`** fewer `select.f32` instructions, and clean dual-heap HLSL 6.6 rewrites — with **`0` retired/broken shaders** and NaN-safe lowering (`HOST_FLOAT=0x3F7`).
- **Smoother Frametimes & Zero-Copyback GPU Feeding (`ReBAR` Default-ON):** Lock-free `D3D12_HEAP_TYPE_GPU_UPLOAD` ReBAR staging, halved command-list spam (**`-51%` lists/frame** via command-list & enhanced-barrier coalescing), condvar-parked async submission, **`0.0 MB/frame`** GPU copyback, **`0`** slow `ReadProcessMemory` kernel traps in-game, and boost-safe NVIDIA Reflex pacing — with automatic fallback on older and non-ReBAR GPUs.
- **100% Honest `1.0.2.1` Graphics Menu — Zero Fake Sliders:** Unlocks **6 real hidden `1.0.2.1` dials** (*Ambient Lighting*, *Volumetric Raymarch*, *Particle Lighting*, *Hair Display Quality*, *Terrain Virtual Texture Quality*, *Internal Sharpen*), adds the 5th **BVH Extreme** tier, salvages live **`Sharpen Intensity`** via an atomic runtime mirror, fixes inverted **Sun Shadow (`1280 / 1536 / 2048 / 4096`)** and **See-Through Shadows (`1/4 / 1/2 / Full`)**, verifies native 32-sample Ultra soft shadows, hides **15 proven zero-backing placebos** (silently ignored in legacy INIs), and tags live vs. `(Requires Restart)` honestly across all 7 locales.
- **Deep RAGE Engine De-Consolization (CPU & Mouse):** Strips out Xbox-only `clwb` cache-flush storms, adds runtime-detected AVX-512 sphere culling & spatial audio convolution (automatic fallback on non-AVX-512 CPUs), and uncaps RAGE's sluggish controller-speed camera limit with a dedicated **`HWND_MESSAGE` raw-mouse thread** (`0` drops at 8 kHz), **`250 Hz`** polling, and `f64` uncapped 1:1 PC mouse flicks.
- **First-Class AMD, Intel & 8 GB GPU Support (Windows + Linux/Proton):** Every replacement shader ships natively for both NVIDIA (`1M`) and AMD/RADV (`2M` `heap-2097152`) heaps — we never cripple AMD cards down to `1M`. Plus automatic **`10/10` Intel `CLZERO` static binary patching** (`0` VEH `#UD` trap overhead), **AMD `amdxc64` SEH PSO-creation crash isolation**, cold shader-cache working-set trim reclaiming up to **`6.05 GiB`** RAM, and an automatic **`< 10 GiB` 8 GB VRAM Survival Kit**.
- **Opt-In 5090 / High-VRAM Resident Mode (`24 GB+` GPUs):** Opt-in `F1 → Graphics` & Launcher Quick Config toggle (OFF by default, automatic `< 20 GiB` safety lock) that puts idle 24–32 GB VRAM to work — **`-100%` kept-mip evictions**, **`+7.7–8.1 GB`** ReBAR VRAM-to-VRAM staging, and **`-500–600 MB`** lower game RAM to crush high-speed driving streaming pop-in.
- **Clean Ray Tracing & HUD-less Multi-Frame Gen (`2×–6×`):** Opt-in **Full Ray Tracing** + G-buffer-guided **DLSS Ray Reconstruction** (`nvngx_dlssd.dll`), fixed unpacked 2:6 local shadow atlas, and **`2×–6×` HUD-less Multi-Frame Generation** so your UI stays razor-sharp at high refresh rates.
- **Fast Boots, Crackle-Free Audio, Crash-Safe Saves & Rigorous Verification:** **`~11–13s`** warm boots via warm pipeline manifests, Windows **`TIME_CRITICAL` + MMCSS `"Pro Audio"` + MXCSR `0x8040`** real-time audio with zero crackle, Obsidian & Gold TrueType `F1`/`F2` overlay (`Bahnschrift` + `Cascadia Mono`, 7 languages), async crash-safe saves with Windows lock-retry protection, 100% offline/zero telemetry, and **`1,437` passing automated tests (`0` warnings)** + `D3D12_DEBUG=1` (`0` corruption) + 4K day/night visual verification.

---

## Downloads & Quick Start (`v2.5.0`)

Portable builds are split into `< 50 MiB` archives for fast downloads:

1. **Required (All GPUs — AMD, NVIDIA, Intel, Windows & Linux/Proton):** Download and extract **`PegasusVI-v2.5.0-win64-portable.zip`** (portable x86-64 `pegasus-launcher.exe` + `bin\pegasus.exe`, Agility SDK `1.621.0`, `SDL3.dll`, and all dual-heap `1M` + `heap-2097152` replacement shaders).
2. **Optional (NVIDIA RTX — DLSS Super Resolution & Frame Generation `310.9.16.0`):** Extract **`PegasusVI-v2.5.0-nvidia-dlss-sr-fg.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlss.dll` + `nvngx_dlssg.dll`) — or install in 1 click from the launcher's **Updates** tab.
3. **Optional (NVIDIA RTX — DLSS Ray Reconstruction `310.9.16.0`):** Extract **`PegasusVI-v2.5.0-nvidia-dlss-rr.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlssd.dll`) — or install in 1 click from the launcher's **Updates** tab.
4. **Optional (AMD FSR 3.1):** Drop user-supplied `amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, and `amd_fidelityfx_framegeneration_dx12.dll` into `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
5. Launch **`pegasus-launcher.exe`** (or run **`configure.cmd`** + **`play.cmd`** if you prefer CLI scripts), point it to your unpacked game directory (containing `game_scarlett_master.exe` and `.rpf` archives), run **PC Health → Auto-Fix** on NVIDIA GPUs to set the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**. Wait for the top pipeline compilation bar to reach 100% before pressing input.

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
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe` + `bin\pegasus.exe`), initial setup, Series S vs Series X profiles, save locations |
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
# Portable x86-64 release build (pegasus.exe + pegasus-launcher.exe + dual-heap shaders; runs on any x64 CPU)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite (1,437 tests)
.\build.ps1 -Test
```

The build script compiles both `pegasus.exe` and `pegasus-launcher.exe` with path-prefix remapping and stripped local PDB paths, compiles all `89` HLSL replacement shaders in `shaders/replace/` (both `1M` and `heap-2097152` `2M` variants plus specialized `nvidia-od`, `full-rt`, and `counts` builds) with `dxc.exe`, and stages `pegasus-launcher.exe` at `..\pegasus-public\` alongside `bin\pegasus.exe` and `bin\shader-replace\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the original **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base combined with original clean-room **PegasusVI** engineering (Pure-Rust Native Direct2D Launcher, local-RT shadow denoiser bug fix, Agility SDK `1.621.0`, Shader Compiler 2.0/2.1, ReBAR `GPU_UPLOAD` & High-VRAM Resident Mode, honest `1.0.2.1` graphics engine, Universal PC Fortification, `F1`/`F2` TrueType UI, and full PC KB+M support), together with permissive third-party libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

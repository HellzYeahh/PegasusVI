<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.0.1</h1>

<p align="center">
  <strong>Native RDNA2 BVH4 &rarr; DXR RayQuery Compiler &bull; Clean-Room Shaders &bull; First-Time Easy Setup &bull; Prepare Game &bull; Multi-Vendor Dual-Heap D3D12</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the **VIctory** base with rewritten core subsystems (loader, PE parser, HLE OS/IO/storage/audio/input/prompts, Direct3D 12 GPU backend, texture/BCPack codecs, and shader compiler passes), clean-room replacement shaders, and preserved attributed third-party tables (AMD AddrLib, FFmpeg WMA tables, and Mesa/Valve generated RDNA2 opcode tables) — featuring a **native RDNA2 BVH4 &rarr; DXR 1.1/1.2 RayQuery + Triangle Positions Pool shader compiler**, **First-Time Easy Setup** (verified optional DLSS pack installer + safe reversible save migrator), **Prepare Game** (standalone offline shader translation and GPU pipeline pre-compilation with pause, cancel, and resume), a **frame-graph D3D12 execution scheduler with parallel replay and multi-argument indirect draw batching**, **two-plane native HDR10**, **native wide and tall aspect ratios (`16:10`, `21:9`, `32:9`)**, **live zero-restart PC visual controls**, **Xbox Series X / PlayStation 5 Pro / Xbox Series S graphics profiles**, **Intel XeSS, AMD FSR 3.1, and optional NVIDIA DLSS (SR / FG / RR / NR)**, **VRAM-resident mode**, **native PC keyboard-and-mouse controls with live 6-context button prompts**, **hardware DXR 1.2 Opacity Micromaps**, a **pure-Rust Direct2D launcher (`pegasus-launcher.exe`, zero WebView2)**, and DirectX 12 Agility SDK `1.621.0`.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## What's New in `v3.0.1`

- **Fixed Lower-Than-Monitor Resolution Black Screen (GitHub #2):** Fixed borderless separate-plane UI composition and swap-chain scaling when running below monitor or 4K resolution (such as `2560x1440`).
- **OneDrive & Interrupted DLSS Install Resilience:** Fixed OneDrive cloud-placeholder folders (`IO_REPARSE_TAG_CLOUD_*`) blocking saves, shaders, and updates, and added automatic transaction recovery for interrupted optional DLSS pack installs.
- **Hardened Auto-Updater & Easy Setup (`pegasus-launcher.exe`):** Added GitHub Releases API fallback alongside GTAHub, strict HTTPS redirect host validation, disk-streamed SHA-256 archive verification (eliminating large RAM spikes during DLSS installs), strict SemVer release selection, and skipping optional NVIDIA DLSS packs by default on AMD and Intel GPUs.
- **Multi-Vendor GPU, Wave-Agnostic Shaders & Performance:** Made DXR Opacity Micromap baking and compute shader `34fb51b8` wave-size-agnostic with SEH driver crash guarding and active-heap-only PSO compilation, eliminated hot-path allocations and redundant COM queries in indirect draw batching and copy barriers, added standalone `<exe_dir>/dlss` and `<exe_dir>/fsr` auto-detection, serialized atomic `crashes.log` writes, and tightened offline network stubs — backed by **`2,171` passing automated tests (`0` warnings)**.

### Highlights from `v3.0.0`

- **Native RDNA2 BVH4 &rarr; DXR 1.1/1.2 RayQuery & Positions Pool Compiler:** Automatically recognizes and lowers all `59` console ray-tracing shaders directly into native DXIL `RayQuery` instructions with triangle-position pool fetching and Wave64 dead-LDS elimination — speeding up ray-tracing passes by **`31%` to `40%`**.
- **Rewritten Core Subsystems & Clean-Room Shaders:** Core runtime subsystems — including the PE loader and parser, HLE OS/IO/storage/audio/input/prompts, Direct3D 12 GPU backend, texture/BCPack codecs, and shader compiler passes — were rewritten on top of the GPL-3.0-or-later `VIctory` base alongside `15` clean-room dual-heap (`1M` / `2M`) replacement shaders and preserved attributed third-party tables (AMD AddrLib MIT, FFmpeg WMA tables, and Mesa/Valve generated RDNA2 opcode tables).
- **First-Time Easy Setup & Prepare Game (`pegasus-launcher.exe`):** Guides first-time setups through optional 1-click SHA-256 verified NVIDIA DLSS packs (`SR + FG`, `RR`, and separate `NR` packs), safe reversible save migration, and standalone offline shader/pipeline pre-compilation via `bin/prepare.recipes` with pause, cancel, and resume.

---

## Core Platform Highlights

### 1. Execution Engine, Shader Compiler & Ray Tracing
- **Frame-Graph Scheduler & Parallel Command Replay:** Compiles passes and barriers across each frame with parallel command-list replay, zero-allocation multi-argument indirect draw collapsing, and RT BLAS super-batching to reduce CPU submission overhead in dense city scenes.
- **Async Compute Ray Tracing & Hardware DXR 1.2 Opacity Micromaps:** Overlaps acceleration structure builds with graphics rendering and uses hardware Opacity Micromaps where supported, with automatic DXR 1.1 fallback on RTX 20/30, AMD RDNA 2/3/3.5, Intel Arc, and Linux/Proton RADV.
- **Direct Root Binding & Dual-Heap Shaders:** Reduces GPU register pressure and binds promoted compute constant tables directly across both NVIDIA `1M`-view and AMD/RADV `2M`-view (`heap-2097152`) descriptor heaps.

### 2. Visuals, Displays & Profiles (Pure Series X Defaults)
- **Console Profiles:** Switch between **Xbox Series X** (default), **PlayStation 5 Pro**, and **Xbox Series S** in the launcher or `F1` menu.
- **Two-Plane Native HDR10:** Calibrated BT.2020 PQ HDR10 presentation with an independent paper-white UI plane so HUD and menus remain crisp without over-brightening.
- **Native Wide & Tall Displays (`16:10`, `21:9`, `32:9`):** Hor+ gameplay field of view and proportional HUD safe-frame placement for ultrawide and super-ultrawide monitors.
- **Live Zero-Restart PC Visual Controls (`F1` &rarr; Graphics):** Live adjustments for Film Grain, Chromatic Aberration, Vignette, Extended RT Reflection Roughness, GI Probe Bounce, Water Clarity, Smooth SLOD Fade, and Extended RT BVH Distance — all defaulting to exact console output with zero game-file edits.

### 3. Native PC Controls, Memory Residency & Diagnostics
- **Native PC Keyboard & Mouse Controls:** Dedicated raw-mouse thread, unarmed `RMB` lock-on, centered window-clipped `Tab` radial wheel cursor, vehicle and aircraft PC bindings, and instant zero-restart **Auto KBM / Xbox / PlayStation** button prompt switching across 6 gameplay contexts.
- **VRAM-Resident Mode & 8 GB VRAM Survival:** Reclaims redundant host RAM once assets settle in VRAM, enforces separate GPU VRAM and system RAM pressure domains, locks Resident Mode automatically below `20 GiB` VRAM, and activates 8 GB VRAM survival tuning automatically on `< 10 GiB` cards.
- **1-Key `F10` Diagnostic Snapshot & Warm Pipeline Manifests:** Captures a 4K screenshot, GPU pass breakdown, intermediate targets, and sanitized frametimes on demand, alongside deterministic warm pipeline manifests for fast repeat launches.

---

## Multi-Hardware Portability

- **NVIDIA RTX 20 / 30 / 40 / 50 (`1M` view heap):** Hardware DXR 1.2 OMM on supported GPUs with automatic DXR 1.1 fallback, optional DLSS Super Resolution, Multi-Frame Generation (`2x`–`6x` HUD-less), Ray Reconstruction, opt-in DLSS 5 Neural Rendering, and Reflex.
- **AMD RDNA 2 / 3 / 3.5 / 4 (Windows & Linux/Proton RADV):** Native `heap-2097152` (`2M`) dual-heap support across all `15` clean-room shader replacements, driver exception isolation, optional FSR 3.1 support, and `MWAITX` submit synchronization.
- **Intel Core & Intel Arc:** Automatic Intel `CLZERO` patching, `UMWAIT` submit synchronization, hybrid P+E core affinity, optional Intel XeSS support, and portable baseline `x86-64` binaries with runtime `CPUID` feature dispatch.

---

## Downloads & Quick Start (`v3.0.1`)

Portable releases are split into compact archives — **download `PegasusVI-v3.0.1-core-win64-portable.zip` first** and let the launcher's **Easy Setup** wizard install optional verified NVIDIA DLSS packs in one click:

1. **Required (All GPUs — NVIDIA, AMD, Intel, Windows & Linux/Proton):** Download and extract **`PegasusVI-v3.0.1-core-win64-portable.zip`** (universal portable `x86-64` `pegasus-launcher.exe` + `bin\pegasus.exe`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll`, VC++ runtime, docs, and all `15` clean-room dual-heap `1M` + `heap-2097152` replacement shaders).
2. **Optional (NVIDIA RTX — DLSS Super Resolution & Frame Generation):** **`PegasusVI-v3.0.1-optional-dlss-sr-fg.zip`** (`bin\dlss\nvngx_dlss.dll` + `nvngx_dlssg.dll`) — extract into the same folder or install via Easy Setup / Updates.
3. **Optional (NVIDIA RTX — DLSS Ray Reconstruction):** **`PegasusVI-v3.0.1-optional-dlss-rr.zip`** (`bin\dlss\nvngx_dlssd.dll`) — extract into the same folder or install via Easy Setup / Updates.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering):** **`PegasusVI-v3.0.1-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into the same folder or install via Easy Setup / Updates.
5. **Optional (Intel XeSS / AMD FSR 3.1):** Place user-supplied Intel XeSS libraries in `bin\xess\` or AMD FSR 3.1 libraries (`amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, `amd_fidelityfx_framegeneration_dx12.dll`) in `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`** (or run **`configure.cmd`** + **`play.cmd`** for CLI workflows), follow **Easy Setup** (point to your unpacked game directory, optionally install DLSS packs and import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (unlocks mouse cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` &rarr; `Medium` &rarr; `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` &rarr; `Off` &rarr; `On`) |
| **`F10`** | Capture a 1-key **Diagnostic Snapshot** (`4K PNG` + GPU pass breakdown + intermediate targets + sanitized state/log) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe` + `bin\pegasus.exe`), initial setup, Series S / Series X / PS5 Pro profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, live visual controls, HDR10, High-VRAM Resident Mode, optional DLSS/XeSS/FSR DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, NVIDIA shader heap, AMD `2M` heap & SEH isolation, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`1.88+`, MSVC target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` and `d3d12SDKLayers.dll` from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (included in portable release bundles)

### Build Commands

```powershell
# Portable x86-64 release build (pegasus.exe + pegasus-launcher.exe + dual-heap shaders; runs on any x64 CPU)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite (2,171 tests)
.\build.ps1 -Test
```

The build script compiles both `pegasus.exe` and `pegasus-launcher.exe` with path-prefix remapping and stripped local PDB paths, compiles all `15` clean-room HLSL replacement shaders in `shaders/replace/` (both `1M` and `heap-2097152` `2M` variants plus specialized variants) with `dxc.exe`, and stages `pegasus-launcher.exe` at `..\pegasus-public\` alongside `bin\pegasus.exe` and `bin\shader-replace\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, clean-room replacement shaders, and original **PegasusVI** engineering (native RDNA2 BVH4 &rarr; DXR RayQuery & Positions Pool compiler, frame-graph scheduler and parallel replay, async compute ray tracing, two-plane HDR10, live visual controls, VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup and Prepare Game, Agility SDK `1.621.0`, multi-vendor PC support, and `F1`/`F2` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT, FFmpeg LGPL-2.1/GPL WMA tables, and Mesa/Valve MIT generated RDNA2 opcode tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

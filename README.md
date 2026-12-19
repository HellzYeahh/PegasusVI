<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v2.8.0</h1>

<p align="center">
  <strong>Omnissiah Frame Graph (AegisDAG) &bull; Compiler 3.0 &amp; IronBind &bull; VesperHDR &bull; ChronosDial &bull; PS5 Pro Profile &bull; Async Compute RT 2.0 &bull; XeSS &amp; DLSS-NR</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the original **VIctory** foundation and re-engineered from the ground up with clean-room PegasusVI subsystems — featuring the **Omnissiah Frame Graph (`AegisDAG` + Multi-Argument MegaIndirect + RT BLAS Super-Batcher)**, **Shader Compiler 3.0 & `IronBind`**, **Async Compute RT 2.0**, **`VesperHDR` Two-Plane Native HDR10**, **Native Wide/Tall Display Support (`16:10`, `21:9`, `32:9`)**, **`ChronosDial` Live Visual Controls**, **Authentic PlayStation 5 Pro Graphics Profile**, **Intel XeSS + Native DLSS 5 Neural Rendering**, **Pure DXR 1.2 RT Water & Full-Rate RT Lights/Shadows**, **Resident Mode 2.0**, **Official-Grade Rockstar PC Native KB+M Controls + Live Zero-Restart 6-Context Button Prompts**, **Live Hardware DXR 1.2 Opacity Micromaps**, **`AnvilSim` Mid-Range Hardware Envelope Testing**, a **pure-Rust Native Direct2D Launcher (`pegasus-launcher.exe`)** (zero WebView2 bloat), DirectX 12 Agility SDK `1.621.0`, and Universal PC Fortification across NVIDIA, AMD, Intel, and 8 GB VRAM rigs.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## What's New in `v2.8.0`

- **Omnissiah Frame Graph (`AegisDAG` + MegaIndirect + RT BLAS Super-Batcher):** Full frame-level DAG scheduler with parallel command-list replay, zero-alloc multi-argument `MegaIndirect` draw collapsing, RT BLAS super-batching, live `F2` Extended Frame Graph telemetry, and a root-cause fix eliminating open-world GPU hangs.
- **Shader Compiler 3.0 & `IronBind`:** Next-generation shader optimization passes, dynamic mesh output lowering, direct root binding (`IronBind`), and dual-heap replacement shaders cutting GPU and CPU overhead across heavy city scenes.
- **Authentic PlayStation 5 Pro Graphics Profile:** Selectable alongside Xbox Series X and Xbox Series S in the Launcher and `F1` menu — unlocking Rockstar's shipped high-tier lighting, shadow, reflection, and RT preset cleanly while preserving pure Series X defaults out of the box.
- **`VesperHDR` Two-Plane Native HDR10:** True BT.2020 PQ HDR10 presentation calibrated to your display's peak luminance, with a separate paper-white UI plane so HUD and menus stay crisp without blinding bloom.
- **Native Wide & Tall Displays (`16:10`, `21:9`, `32:9`):** Proper Hor+ gameplay field of view and proportional HUD safe-frame placement for ultrawide and super-ultrawide monitors.
- **`ChronosDial` Live Visual Controls:** Zero-restart, zero-game-file-edit visual dials in `F1 → Graphics` for Film Grain, Chromatic Aberration, Vignette, Extended RT Reflection Roughness, GI Probe Bounce, Crystal Water, Smooth SLOD Fade, and Extended RT BVH Distance — all defaulting to pure console look.
- **Async Compute RT 2.0 & Opt-In DXR 1.2 Frame-Graph RT Plug-Ins:** Default-ON Async Compute RT 2.0 plus opt-in Pure DXR 1.2 RT Water and Full-Rate RT Lights/Shadows.
- **Intel XeSS & Opt-In Native DLSS 5 Neural Rendering:** Full opt-in Intel XeSS upscaling & frame generation alongside clean-room native DLSS 5 Neural Rendering (opt-in OFF by default, SDR + HDR10 PQ + DLSS Frame Gen compatible, zero menu burn).
- **Split VRAM vs. Host-RAM Residency & Verified `8 GB VRAM / 16 GB RAM / 6C` Survival:** Independent GPU VRAM vs. system RAM pressure domains keep RT features active on high-VRAM cards while protecting 16–32 GB DDR5 hosts — plus verified mid-range envelope torture testing (`AnvilSim`) proving clean 4K gameplay, automatic 8 GB Survival Mode activation, Resident Mode refusal below 20 GiB, and zero errors on 8 GB VRAM / 16 GB RAM / 6-core / non-ReBAR hardware envelopes.

---

## Core Platform Highlights

### 1. Official-Grade Rockstar PC Native KB+M Controls & Live Zero-Restart 6-Context Prompts
- **True Rockstar PC Control Scheme (Default ON):** On-foot feel, **`RMB` unarmed lock-on**, centered window-clipped **`Tab` radial wheel cursor**, **GTA V PC vehicle driving & pilot-seat aircraft** bindings, and native **PC menus** (`Enter`/`Esc`/`Q`/`E`) — powered by a dedicated raw-mouse thread (`0` drops @ 8 kHz) and uncapped 1:1 camera look.
- **Live Zero-Restart Context-Aware Button Prompts:** Instant **`Auto` KBM ↔ Xbox ↔ PlayStation** glyph hot-switching and live **`F1 → Controls`** keybind updates across 6 contexts (On-Foot, Menus & Map, Radial Wheel, Lock-On, Vehicles, Aircraft) with zero restart required.

### 2. Memory, Residency & Submission Engineering
- **Resident Mode 2.0 & Memory Reclamation:** Reclaims redundant host DDR5 once assets settle into dedicated VRAM, scales streaming pools automatically across 8–32 GB GPUs, uses lock-free ReBAR uploads with clean automatic fallback on non-ReBAR cards, and compacts RT acceleration structures in VRAM.
- **Live Hardware DXR 1.2 Opacity Micromaps:** Hardware-accelerated foliage ray tracing with automatic DXR 1.1 fallback on RTX 20/30, AMD RDNA 2/3/3.5, Intel Arc, and Linux/Proton RADV.
- **Cross-Vendor Low-Latency Submission:** Coalesced command-list submission, cross-vendor Ring-3 wait synchronization (AMD `MWAITX` / Intel `UMWAIT`), clean Reflex + DXGI waitable swap-chain frame pacing, wide-core scaling, and crackle-free real-time Windows audio.
- **1-Key `F10` Forensic Snapshot & `PEGMAN02` Warm Manifest:** Zero-overhead `F10` diagnostic bundle capture (4K screenshot, GPU pass breakdown, intermediate targets, sanitized state & frametimes) and deterministic warm pipeline manifests for fast boots.

---

## Universal Multi-Hardware & Clean-Room Guarantee

- **100% Clean-Room Modular Engine (`0%` LarpCity, `0%` Darner):** **`491` clean modular GPU Rust files across `50` domain folders**, **`91` dual-heap HLSL replacement shaders**, and **`1,836` passing automated tests (`0` warnings)**.
- **Native `~1.64 MiB` Pure-Rust Direct2D Launcher (`pegasus-launcher.exe`, Zero WebView2):** Full 6-tab Obsidian & Gold GUI with Quick Config (`Series X` / `PS5 Pro` / `Series S`), 1-Click PC Health & NVIDIA shader-heap Auto-Fix, Commit-Aware Shader Pre-Warmer, Backup-First SHA-256 Save/Mod Manager, Plain-English Crash Doctor, and strictly On-Demand GTAHub Updater + 1-Click DLSS Installer + Atomic Rollback (`0` background telemetry).
- **Multi-Hardware Portability Out of the Box:**
  - **NVIDIA RTX 20 / 30 / 40 / 50 (`1M` heap):** Hardware DXR 1.2 OMM on supported RTX GPUs with automatic DXR 1.1 fallback, DLSS SR + Multi-FG (`2×–6×` HUD-less) + DLSS Ray Reconstruction + opt-in DLSS 5 Neural Rendering, and boost-safe Reflex.
  - **AMD RDNA 2 / 3 / 3.5 / 4 (Windows & Linux/Proton RADV):** Native `heap-2097152` (`2M`) dual-heap shaders across all `91` replacements, driver SEH crash isolation, FSR 3.1 support, and AMD `MWAITX` submit sync.
  - **Intel Core & Intel Arc:** Automatic Intel `CLZERO` binary patching, Intel `UMWAIT` submit sync, hybrid P+E core pinning, Intel XeSS support, and portable baseline `x86-64` binaries with runtime `CPUID` dispatch.
  - **8 GB VRAM Survival Kit & Pure Series X Defaults:** Automatic `< 10 GiB` VRAM survival tuning, pure Series X graphics/display defaults (`high_vram_resident = off`, automatic `< 20 GiB` safety lock), and an honest graphics menu with zero placebo sliders.

---

## Downloads & Quick Start (`v2.8.0`)

Portable builds are split into `< 50 MiB` archives for fast downloads — **download ONLY `core-win64-portable.zip` first** (the Launcher installs optional NVIDIA DLSS packs in 1 click with SHA-256 verification):

1. **Required (All GPUs — AMD, NVIDIA, Intel, Windows & Linux/Proton):** Download and extract **`PegasusVI-v2.8.0-core-win64-portable.zip`** (universal portable `x86-64` `pegasus-launcher.exe` + `bin\pegasus.exe`, Agility SDK `1.621.0`, `SDL3.dll`, VC++ runtime, docs, and all dual-heap `1M` + `heap-2097152` replacement shaders).
2. **Optional (NVIDIA RTX — DLSS Super Resolution & Frame Generation):** Extract **`PegasusVI-v2.8.0-optional-dlss-sr-fg.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlss.dll` + `nvngx_dlssg.dll`) — or install in 1 click from the launcher's **Updates** tab.
3. **Optional (NVIDIA RTX — DLSS Ray Reconstruction / Neural Rendering):** Extract **`PegasusVI-v2.8.0-optional-dlss-rr.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlssd.dll`, plus optional signed `nvngx_dlssnr.dll` if present) — or install in 1 click from the launcher's **Updates** tab.
4. **Optional (Intel XeSS / AMD FSR 3.1):** Drop user-supplied Intel XeSS libraries into `bin\xess\` or AMD FSR 3.1 libraries (`amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, `amd_fidelityfx_framegeneration_dx12.dll`) into `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
5. Launch **`pegasus-launcher.exe`** (or run **`configure.cmd`** + **`play.cmd`** for CLI workflows), point it to your unpacked game directory, run **PC Health → Auto-Fix** on NVIDIA GPUs to set the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**. Wait for the top pipeline compilation bar to reach 100% before pressing input.

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (unlocks mouse cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` → `Medium` → `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` → `Off` → `On`) |
| **`F10`** | Capture a 1-key **Black-Box Forensic Snapshot** (`4K PNG` + GPU pass breakdown + intermediate targets + sanitized state/log) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe` + `bin\pegasus.exe`), initial setup, Series S / Series X / PS5 Pro profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, graphics dials, `ChronosDial`, `VesperHDR`, High-VRAM Resident Mode, optional DLSS/XeSS/FSR DLLs |
| **[Controls & Input](docs/controls.md)** | Rockstar PC Native KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, DualSense & XInput controllers |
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

# Build and run the full workspace test suite (1,836 tests)
.\build.ps1 -Test
```

The build script compiles both `pegasus.exe` and `pegasus-launcher.exe` with path-prefix remapping and stripped local PDB paths, compiles all `91` HLSL replacement shaders in `shaders/replace/` (both `1M` and `heap-2097152` `2M` variants plus specialized variants) with `dxc.exe`, and stages `pegasus-launcher.exe` at `..\pegasus-public\` alongside `bin\pegasus.exe` and `bin\shader-replace\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the original **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base combined with original clean-room **PegasusVI** engineering (**Omnissiah Frame Graph / `AegisDAG`**, **Compiler 3.0 & `IronBind`**, **Async Compute RT 2.0**, **`VesperHDR` Two-Plane HDR10**, **`ChronosDial`**, **`AnvilSim`**, **Resident Mode 2.0**, **Rockstar PC Native KB+M & Live Zero-Restart 6-Context Prompts**, **Live Hardware DXR 1.2 OMM**, **Pure-Rust Native Direct2D Launcher**, **Agility SDK `1.621.0`**, **Universal PC Fortification**, and **`F1`/`F2` TrueType UI**), together with permissive third-party libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

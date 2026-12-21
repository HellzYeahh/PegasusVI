<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.1.1</h1>

<p align="center">
  <strong>Native RDNA2 BVH4 &rarr; DXR RayQuery Compiler &bull; Adaptive Chronos Scheduler &bull; Clean-Room Shaders &bull; Built-In F5 Menu &bull; Verifiable SLSA Releases</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the **VIctory** base with rewritten core subsystems (loader, PE parser, HLE OS/IO/storage/audio/input/prompts, Direct3D 12 GPU backend, texture/BCPack codecs, and shader compiler passes), **`17` clean-room dual-heap replacement shaders (`40` `.dxil` variants)**, and preserved attributed third-party tables (AMD AddrLib, FFmpeg WMA tables, and Mesa/Valve generated RDNA2 opcode tables) — featuring a **native RDNA2 BVH4 &rarr; DXR 1.1/1.2 RayQuery + Triangle Positions Pool shader compiler**, an **adaptive `Chronos` frame scheduler**, a **frosted translucent left-panel UI (`F1` / `F2` / `F5` + pure-Rust Direct2D launcher)**, a **built-in toggleable `F5` Cheat & Director Menu (`mods\pegasus_trainer.dll`)**, **`100%` AMD Wave64 shader parity & RDNA 2 crash hardening**, **First-Time Easy Setup** & **Prepare Game**, **two-plane native HDR10**, **native wide and tall aspect ratios (`16:10`, `21:9`, `32:9`)**, **live zero-restart PC visual controls**, **Xbox Series X / PlayStation 5 Pro / Xbox Series S profiles**, **plug-and-play NVIDIA DLSS plus official AMD FSR `v2.4.0` and Intel XeSS `v3.0.2` vendor packs**, **VRAM-resident mode**, **native PC keyboard-and-mouse controls with live 6-context button prompts**, **hardware DXR 1.2 Opacity Micromaps**, DirectX 12 Agility SDK `1.621.0`, and **verifiable GitHub Actions CI + SLSA Build Provenance + Immutable Releases**.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## What's New in `v3.1.1`

- **Display & HDR Two-Plane UI Fix:** Fixed Xbox Series X|S HDR two-plane order reversal (`[UI, World]` vs SDR `[World, UI]`) on non-4K 16:9 resolutions (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`), resolving black startup, main menu, and loading screens as well as missing pause-menu options. Fixed UI-only frame drops with back-buffer clear and HDR10 swap-chain format preservation (no monitor mode-bounce), concrete `_SRGB` SRV double-gamma (`FLAG_SRC_LINEAR`), and stale swap-chain resize state.
- **AMD RDNA 2 (`RX 6000`) Hardware RT Build Errata Protection & Atomic Crash Logging:** Added an exact PCI Device-ID GPU family classifier (`GpuFamily::AmdRdna2`, strictly scoped to RDNA 2 with zero impact on NVIDIA, Intel, RDNA 3, or RDNA 4; override via `PEGASUS_RDNA2_RT_SAFE=0|1`): flushes deferred title barriers before RT host prep, adds explicit UAV barriers between decode/position compute and `BuildRaytracingAccelerationStructure`, caps concurrent/batched RT builds and compactions to `<= 4` serialized inline on RDNA 2, moves RT post-build compacted-size writes off L0 system RAM onto zero-initialized `DEFAULT` UAV staging, and disables mid-RT Tier-0 OMM L0 UAV atomics on RDNA 2. Also added FSR 3.1.x frame-generation version-tag fallback + `delta_ms` guard and serialized multi-thread `logs\crashes.log` writes (`CrashLogLockGuard`).
- **Zero Shader Cache Invalidation:** `SHADER_ABI` is unchanged from `v3.1.0` — existing `v3.1.0` shader caches carry over cleanly with zero recompilation.

### Highlights from `v3.1.0`

- **Fast-Path `ExecuteIndirect` CPU Recording Diet & Redundant Global Barrier Pruning:** Added a lock-free `kept_lately` resource cache, zero-`Arc` indirect argument resolution, inline `CmdSigCache`, full-epoch same-state fast-path, precomputed PSO hook metadata, zero-alloc replay scratch reuse, and D3D12-legal zero-work consecutive global barrier unioning & subsumption — cutting dense 8,400-draw city frametime jitter (`sd`) by **`-27.5%`** and lifting 1% lows with zero D3D12 debug errors.
- **VRAM-First Kept-Mip Residency, Smooth DLSS Frame Generation Pacing & Async RT Superbatching:** Eliminated the `0 MB` texture eviction storm under Windows commit pressure via VRAM-first kept-mip residency, smoothed DLSS Frame Generation pacing (`Reflex` + anchored present rescheduling + submit-ordered draw attribution, removing alternating `19↔46 ms` pacing sawtooth), added opaque `MegaIndirect` flush elision, and added VRAM-tiered async RT superbatching with batched TLAS snapshots.
- **1-Click Multi-Vendor Upscaler Installers & Live `F2` HUD Transparency:** Added 1-click SHA-256 verified **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** installers directly inside `pegasus-launcher.exe` (**Easy Setup**, **PC Health**, and **Updates**) alongside plug-and-play Core **NVIDIA DLSS** detection, plus live **Stats Overlay Transparency** (`[overlay] hud_transparency`, `0%–70%`) in `F1 → Overlay` and Launcher **Play** across Simple, Medium, and Extended `F2` HUDs in both SDR and HDR10.
- **Frosted Translucent Left-Panel UI & Launcher Motion Polish:** Reworked the in-game `F1` Settings Menu, `F2` Performance HUD, `F5` Cheat & Director Menu, and `pegasus-launcher.exe` with frosted translucent left-panel navigation, live background transparency, Pegasus crest branding, and smooth motion polish.
- **Built-In Toggleable `F5` Cheat & Director Menu & `F3` Save & Restart:** Bundled the open-source `F5` Cheat & Director Menu (`mods\pegasus_trainer.dll`) directly into Core with zero external injector and 1-click ON/OFF control in **Launcher &rarr; Mods & Saves** (pauses XeSS FG automatically while open). Moved `F1` Menu **Save & Restart** to **`F3` / `Y`**, and hardened runtime/trainer IPC and ABI checks.
- **AMD RDNA 2 World-Load Stability, `100%` Wave64 Shader Parity & `[SILENT_EXIT]` Crash Doctor:** Fixed `4` Wave64 shader translation failures for `100%` Wave64 parity on AMD GPUs, hardened RDNA 2 world-load SEH and FSR paths, scrubbed local paths from diagnostics, and added `[SILENT_EXIT]` capture to **Crash Doctor**.
- **Adaptive `Chronos` Frame Scheduler & Clean-Room Shader Overhaul:** Added the adaptive `Chronos` frame scheduler (24-frame hysteresis, EMA smoothing, exit deadbands, and stall forensics), added clean-room wave-portable projected decal shaders `1f1fbd86` & `e4a9f58e` (`27x`–`61x` decal speedup), and rewrote `65de113e23fa4fdd` cleanly (`-93.3%` branches) — expanding PegasusVI to **`17` clean-room dual-heap shaders (`40` `.dxil` variants)**.
- **Verifiable GitHub Actions CI, SLSA Build Provenance & Immutable Releases:** Official builds compile transparently on GitHub Actions (`windows-latest`), pass the full workspace test suite before packaging, verify every third-party redistributable DLL by exact SHA-256 and Authenticode signature via `scripts/package-release.ps1`, publish **SLSA Build Provenance attestations** (`gh attestation verify`), and lock assets via **GitHub Immutable Releases**.
- **Plug-and-Play Multi-Vendor Upscaler Packaging:** Core (`< 100 MiB`) now includes official signed **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`) out of the box, paired with dedicated optional packs for **NVIDIA DLSS (SR+FG / RR / NR)**, **AMD FidelityFX SDK `v2.4.0` (FSR 3.1/4 + FG)**, and **Intel XeSS SDK `v3.0.2` (SR + FG + XeLL)**.

### Highlights from `v3.0.x`

- **Native RDNA2 BVH4 &rarr; DXR 1.1/1.2 RayQuery & Positions Pool Compiler:** Automatically lowers all `59` console ray-tracing shaders into native DXIL `RayQuery` instructions with triangle-position pool fetching and Wave64 dead-LDS elimination — speeding up ray-tracing passes by **`31%` to `40%`**.
- **First-Time Easy Setup, Prepare Game & Hardened Updater (`pegasus-launcher.exe`):** Guides first-time setup with safe reversible save migration, standalone offline shader/pipeline pre-compilation via `bin\prepare.recipes` (with pause, cancel, and resume), OneDrive cloud-placeholder resilience, GitHub Releases fallback alongside GTAHub, and disk-streamed SHA-256 verification.

---

## Core Platform Highlights

### 1. Execution Engine, Shader Compiler & Ray Tracing
- **Frame-Graph Scheduler, Adaptive `Chronos` Pacing & Parallel Replay:** Compiles passes and barriers across each frame with parallel command-list replay, adaptive `Chronos` pacing, zero-allocation multi-argument indirect draw collapsing, and RT BLAS super-batching.
- **Async Compute Ray Tracing & Hardware DXR 1.2 Opacity Micromaps:** Overlaps acceleration structure builds with graphics rendering and uses hardware Opacity Micromaps where supported, with automatic wave-agnostic DXR 1.1 fallback on RTX 20/30, AMD RDNA 2/3/3.5/4, Intel Arc, and Linux/Proton RADV.
- **Direct Root Binding & Dual-Heap Shaders:** Reduces GPU register pressure and binds promoted compute constant tables directly across both NVIDIA `1M`-view and AMD/RADV `2M`-view (`heap-2097152`) descriptor heaps (`17` clean-room shaders, `40` `.dxil` variants).

### 2. Visuals, Displays & Profiles (Pure Series X Defaults)
- **Console Profiles:** Switch between **Xbox Series X** (default), **PlayStation 5 Pro**, and **Xbox Series S** in the launcher or `F1` menu.
- **Two-Plane Native HDR10:** Calibrated BT.2020 PQ HDR10 presentation with an independent paper-white UI plane so HUD and menus remain crisp without over-brightening.
- **Native Wide & Tall Displays (`16:10`, `21:9`, `32:9`):** Hor+ gameplay field of view and proportional HUD safe-frame placement for ultrawide and super-ultrawide monitors.
- **Live Zero-Restart PC Visual Controls (`F1` &rarr; Graphics):** Live adjustments for Film Grain, Chromatic Aberration, Vignette, Extended RT Reflection Roughness, GI Probe Bounce, Water Clarity, Smooth SLOD Fade, and Extended RT BVH Distance — all defaulting to exact console output with zero game-file edits.

### 3. Native PC Controls, Memory Residency & Diagnostics
- **Native PC Keyboard & Mouse Controls:** Dedicated raw-mouse thread, unarmed `RMB` lock-on, centered window-clipped `Tab` radial wheel cursor, vehicle and aircraft PC bindings, and instant zero-restart **Auto KBM / Xbox / PlayStation** button prompt switching across 6 gameplay contexts.
- **VRAM-Resident Mode & 8 GB VRAM Survival:** Reclaims redundant host RAM once assets settle in VRAM, enforces separate GPU VRAM and system RAM pressure domains, locks Resident Mode automatically below `20 GiB` VRAM, and activates 8 GB VRAM survival tuning automatically on `< 10 GiB` cards.
- **Built-In `F5` Cheat & Director Menu, `F10` Snapshot & Crash Doctor:** Open-source toggleable `F5` menu (`mods\pegasus_trainer.dll`), 1-key `F10` diagnostic snapshots (`4K PNG` + GPU pass breakdown + intermediate targets + sanitized state), and automatic `[SILENT_EXIT]` Crash Doctor diagnostics.

---

## Multi-Hardware Portability

- **NVIDIA RTX 20 / 30 / 40 / 50 (`1M` view heap):** Plug-and-play signed DLSS `v310.9.16` (Super Resolution, Multi-Frame Generation `2x`–`6x` HUD-less, Ray Reconstruction) included in Core, opt-in DLSS 5 Neural Rendering pack, Reflex, and hardware DXR 1.2 OMM with automatic DXR 1.1 fallback.
- **AMD RDNA 2 / 3 / 3.5 / 4 (Windows & Linux/Proton RADV):** Native `heap-2097152` (`2M`) dual-heap support across all `17` clean-room shaders (`40` `.dxil`s), `100%` Wave64 shader parity, RDNA 2 SEH/FSR crash hardening, official **AMD FidelityFX SDK `v2.4.0`** optional pack, and `MWAITX` submit synchronization.
- **Intel Core & Intel Arc:** Automatic Intel `CLZERO` patching, `UMWAIT` submit synchronization, hybrid P+E core affinity, official **Intel XeSS SDK `v3.0.2`** optional pack (SR + FG + XeLL), and portable baseline `x86-64` binaries with runtime `CPUID` feature dispatch.

---

## Downloads & Quick Start (`v3.1.1`)

Portable releases ship as a plug-and-play Core archive (`~69 MiB`, under `100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `~69 MiB`):** Download and extract **`PegasusVI-v3.1.1-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `17` clean-room dual-heap shaders (`40` `.dxil`s).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.1.1-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v3.1.1-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.1.1-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.1.1-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v3.1.1-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, optionally import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v3.1.1-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.1.1-*.zip | Format-Table Hash, Path -AutoSize
Get-Content SHA256SUMS.txt
```

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (frosted left panel, unlocks cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` &rarr; `Medium` &rarr; `Extended`) |
| **`F3`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F5`** | Open / close the built-in **Cheat & Director Menu** (toggle ON/OFF anytime in Launcher &rarr; **Mods & Saves**) |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` &rarr; `Off` &rarr; `On`) |
| **`F10`** | Capture a 1-key **Diagnostic Snapshot** (`4K PNG` + GPU pass breakdown + intermediate targets + sanitized state/log) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), Easy Setup, Series S / Series X / PS5 Pro profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, live visual controls, HDR10, High-VRAM Resident Mode, DLSS / AMD FSR / Intel XeSS DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, `F5` Menu, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, `[SILENT_EXIT]` Crash Doctor, NVIDIA shader heap, AMD `2M` heap & Wave64/SEH isolation, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`rust-toolchain.toml` pins the tested MSVC toolchain, target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` (and optional `d3d12SDKLayers.dll`) from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (fetched and SHA-256 verified automatically by `scripts\package-release.ps1`)

### Build Commands

```powershell
# Portable x86-64 release build (pegasus.exe + pegasus-launcher.exe + pegasus_trainer.dll + 40 dual-heap .dxil shaders)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite
.\build.ps1 -Test
```

The build script compiles `pegasus.exe`, `pegasus-launcher.exe`, and `pegasus_trainer.dll` with full `--remap-path-prefix` and stripped local PDB paths, compiles all `17` clean-room HLSL replacement shaders in `shaders/replace/` (`40` `.dxil` variants across `1M` and `heap-2097152` `2M` heaps plus specialized variants) with `dxc.exe`, and stages `pegasus-launcher.exe`, `mods\pegasus_trainer.dll`, `bin\pegasus.exe`, `bin\prepare.recipes`, and `bin\shader-replace\` cleanly (configurable with `-OutDir`).

To reproduce the official release archives locally with fail-closed SHA-256 and Authenticode checks:

```powershell
.\scripts\package-release.ps1 -Tag v3.1.1 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, clean-room replacement shaders, and original **PegasusVI** engineering (native RDNA2 BVH4 &rarr; DXR RayQuery & Positions Pool compiler, frame-graph scheduler with adaptive `Chronos` pacing and parallel replay, async compute ray tracing, two-plane HDR10, live visual controls, VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup and Prepare Game, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and frosted left-panel `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT, FFmpeg LGPL-2.1/GPL WMA tables, and Mesa/Valve MIT generated RDNA2 opcode tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

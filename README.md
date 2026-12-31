<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v4.1.0</h1>

<p align="center">
  <strong>Beyond Console. Built From Scratch. Zero Setup Headaches.</strong><br />
  <sub>
    <strong>Native D3D12 Seam Engine</strong> &bull;
    <strong>Compiler 6.1</strong> &bull;
    <strong>Zero-Bake GPU Detiler</strong> &bull;
    <strong>Stutter-Free Predictive PSOs</strong> &bull;
    <strong>Opt-In Multi-Bounce RT Overdrive</strong> &bull;
    <strong>Golden Hour Launcher</strong> &bull;
    <strong>8 GB VRAM + Hybrid CPU Ready</strong> &bull;
    <strong>NVIDIA / AMD / Intel Arc</strong>
  </sub>
</p>

Not another tweaked fork — built clean-room from the ground up with original self-made Rust, native PC shaders, and zero copy-pasted fork code (independently audited at `0.8%` Rust / `1.1%` shader overlap). PegasusVI runs your legal Xbox Series title natively on Windows Direct3D 12 with pure Xbox Series X stock defaults out of the box and optional PC upgrades that push far past console hardware.

- **Next-Generation Native D3D12 Engine & Stutter-Free Open-World Streaming:** Combines clean-room native resource tracking, direct hardware descriptor copies across `1M` (`NVIDIA` / `Intel Arc`) and `2M` (`AMD`) heaps, zero-replay direct command recording on heavy draw lists, pooled GPU upload staging, asynchronous off-thread host memory reclamation, and an adaptive predictive pipeline warmer — eliminating highway & city driving hitches while keeping `0` dropped draws.
- **Zero-Bake GPU Compute Texture Detiler + Optional DirectStorage `1.4.0` Packs:** Plays instantly out of the box with **`0 GB` extra disk space** using cross-vendor GPU compute texture unscrambling across NVIDIA, AMD, Intel Arc, and Linux/Proton RADV — while players with spare SSD space can still click **`Native Render Bake`** on **Play** or **Easy Setup** for GPU-accelerated DirectStorage `1.4.0` (`Zstd` / `GDeflate`) native texture and optional geometry streaming.
- **`Compiler 6.1` & 100% Native RT Shader Translation:** Upgrades our clean-room dual-heap (`1M` Wave32 + `2M` Wave64) shader compiler with tighter code generation, cross-vendor driver safety guards, **`21` self-made dual-heap native PC shaders (`46` `.dxil` variants)**, and native translation of all standalone ray-traced local-shadow shaders for faster GPU execution across every vendor.
- **Opt-In Multi-Bounce RT Overdrive & Visual Breakthroughs (Strict Series X Stock Defaults):** Adds optional clean-room multi-bounce ray-traced diffuse global illumination (`Off` by default, zero overhead when disabled) alongside **`LOD 4x`** persistence, **`PC Ultra`** streaming, live **`16x` Anisotropic Filtering** & **Mip Bias**, **Full-Rate Distant RT Shadows**, **Standalone RT Ambient Occlusion**, 4K/Ultrawide **`GI Ultra`**, High-Res CSM (`2048` / `3072` / `4096`), **DLSS Ray Reconstruction 2.0 Guides**, **`WarpForge v2`** HUD-less Frame Warp (`2x–6x` Multi-FG), **1:1 Console Presets (`Series S` / `Series X` / `Purified PS5 Pro`)**, and `203`-nit HDR10.
- **Portable SIMD CPU Core, 8 GB VRAM Survival v2 & Golden Hour Command Deck:** Runtime-dispatched `AVX-512` / `AVX2` / scalar CPU acceleration, unlocked non-HT Intel hybrid CPU scheduling (`Core Ultra 225F–285K`), `32 MiB` 8 GB VRAM survival tuning with smooth hysteresis, **NVIDIA Reflex On + Boost** + Auto-Monitor Direct-Flip VRR + live **`PC LATENCY (REFLEX)`**, pure-Rust Direct2D **Golden Hour** launcher, 7-language frosted `F1` menu (`Exit Game [F4]`, `Hold Space to peek`, `Simple / Advanced`), `F2` HUD (`Mini` / `Simple` / `Medium` / `Extended`), built-in `F5` Director Menu, opt-in **`PegasusVI Inquisitor`** + `Augur Sentinel`, native KBM + DualSense triggers, and SLSA Immutable Releases.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Golden Hour Launcher & Native PE Runner<br/>(Instant Direct2D UI · Easy Setup · PC Check · Auto Monitor VRR)"]
    B["Native CPU & Hybrid Core<br/>(Runtime AVX-512/AVX2/Scalar · Smart Hybrid/X3D Topology · Lock-Free Queues & Audio)"]
    C["Compiler 6.1 & Adaptive Predictive PSO Engine<br/>(Dual-Heap 1M/2M · 100% Native RT Translation · Zero-Drop Waits · Background Warmer)"]
    D["Native D3D12 Seam Engine & AegisDAG 2.0<br/>(Direct Descriptors 1M/2M · Zero-Replay Commands · Pooled Uploads · Async UMA Reclaim)"]
    H["Cross-Vendor Streaming<br/>(Zero-Bake GPU Compute Detiler · Opt-In DirectStorage 1.4 Texture + Geometry Packs)"]
    E["DXR 1.2, 8–32 GB Survival & Display Delivery<br/>(Opt-In Multi-Bounce RT Overdrive · 8 GB Survival v2 · Reflex Boost · Multi-FG · WarpForge v2)"]

    A --> B --> C --> D --> E
    A -.->|"Zero-Bake Default + Opt-In Packs"| H
    H -.->|"Direct NVMe / GPU Streaming"| D
```

> **Disclaimer:** **This repository contains no game files, code, or copyrighted assets** — you must supply your own legal copy of the game.
> PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## Screenshots

### Native Direct2D Golden Hour Launcher (`pegasus-launcher.exe`)

| Golden Hour Play & Quick Settings | Prepare Game & Native Render Bake |
| :---: | :---: |
| ![PegasusVI Launcher — Golden Hour Play & Quick Settings](assets/screenshots/launcher-play.png) | ![PegasusVI Launcher — Prepare Game & Native Render Bake](assets/screenshots/launcher-prepare.png) |

### In-Game Overlays (`F1`, `F2`, `F5`)

*All overlays default to **50% translucency** in-game (`0%` opaque to `70%` translucent live via `F1 → Overlay` or the Launcher). Shown opaque (`0%`) below for maximum readability.*

| Settings Menu (`F1`) | Performance HUD (`F2` · `FT/50ms`) | Cheat & Director Menu (`F5`) |
| :---: | :---: | :---: |
| ![PegasusVI F1 Settings Menu](assets/screenshots/f1-settings-menu.png) | ![PegasusVI F2 Performance HUD](assets/screenshots/f2-perf-hud.png) | ![PegasusVI F5 Cheat & Director Menu](assets/screenshots/f5-director-menu.png) |

---

## What's New in `v4.1.0`

- **Next-Generation Native D3D12 Engine & Stutter-Free Open-World Driving:** Introduces clean-room native resource tracking, direct hardware descriptor copies (`1M` & `2M`), zero-replay direct command recording on heavy draw lists, pooled GPU upload staging, asynchronous off-thread host memory reclamation, and a rebuilt adaptive predictive pipeline warmer that silently prepares cached pipelines across all framerates (`PS5 Pro`, `High`, `Ultra`, `4K`) — dramatically eliminating open-world driving stutters with zero dropped draws.
- **Zero-Bake GPU Compute Texture Detiler (`0 GB` Extra Disk) + Optional Geometry Packs:** Unscrambles streamed textures directly on the GPU out of the box across NVIDIA, AMD, and Intel Arc with zero extra storage required, while keeping optional DirectStorage `1.4.0` **Native Render Bake** (textures and optional geometry packs) 1 click away in the Golden Hour Launcher.
- **`Compiler 6.1` & 100% Native RT Local-Shadow Translation:** Cuts GPU frame time cleanly across both NVIDIA Wave32 (`1M`) and AMD/Intel Wave64 (`2M`) GPUs with cross-vendor driver safety guards and native translation of all standalone ray-traced local-shadow shaders.
- **Opt-In Multi-Bounce RT Overdrive (`F1 → Lighting / Ray Tracing`):** Adds an optional clean-room multi-bounce ray-traced diffuse global illumination mode (`Off` by default, zero cost when disabled) natively integrated with the game's temporal resolver and Ray Reconstruction.
- **Portable SIMD CPU Acceleration, Hybrid CPU Unlock & 8 GB VRAM Survival v2:** Adds runtime-probed `AVX-512` / `AVX2` / scalar CPU offloads, unlocks non-HT Intel Core Ultra hybrid CPUs (`225F–285K`, credit **`@MAlexC`**), overhauls `< 10 GiB` VRAM memory handling and pressure safety for smooth 8 GB card performance, adds high-FPS title survival fixes & expanded crash shields, and hardens ray-tracing Opacity Micromap lifetimes to **zero D3D12 Debug Layer errors**.

### Previous Releases (`v3.7.0`, `v3.6.2`, `v3.4.x`, `v3.2.0`, `v3.1.x` & `v3.0.x`)

See [CHANGELOG.md](CHANGELOG.md) for the complete version history across `v3.7.0` (Golden Hour Launcher, `Compiler 5.0`, Native Render Bake + DirectStorage `1.4.0`), `v3.6.2` (Native PE Mode, Reflex Boost pacing, Auto-Monitor VRR, 8 GB RAM diet, `LOD 4x` CPU headroom, `F1` UX & `PegasusVI Inquisitor`), `v3.4.x` (`Compiler 4.0`, `AegisDAG 2.0`, `WarpForge v2`, cured `GI Ultra`, High-Res CSM, Clean-Room Raw Reflections), `v3.2.0`, `v3.1.x`, and `v3.0.x`.

---

## Downloads & Quick Start (`v4.1.0`)

Portable releases ship as a plug-and-play Core archive (`< 100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** Download and extract **`PegasusVI-v4.1.0-core-win64-portable.zip`** — universal portable `x86-64` **Golden Hour** `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll` (Native PE runtime), built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v4.1.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC check / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v4.1.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC check / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v4.1.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v4.1.0-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v4.1.0-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, pick your 1:1 console preset, optionally import saves, run **Prepare game** once for the upgraded **`Compiler 6.1`** shader pipeline, and optionally run **Native Render Bake**), run **PC check &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v4.1.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v4.1.0-*.zip | Format-Table Hash, Path -AutoSize
Get-Content SHA256SUMS.txt
```

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (async frosted left panel, `50%` default translucency, unlocks cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** (`50%` default translucency) |
| **`Shift + F2`** | Cycle Performance HUD mode (`Mini` &rarr; `Simple` &rarr; `Medium` with `FT/50ms` graph &rarr; `Extended` with 6-stage pipeline latency & shader-heap telemetry) |
| **`F3`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F4`** *(in `F1` Menu)* | **Exit Game** — cleanly flush settings & saves and exit gracefully |
| **`Hold Space`** *(in `F1` Menu)* | **Peek Live Scene** — temporarily hide the menu to inspect visual adjustments in real time |
| **`F5`** | Open / close the built-in **Cheat & Director Menu** (toggle ON/OFF anytime in Launcher &rarr; **Mods & Saves**) |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` &rarr; `Off` &rarr; `On`) |
| **`F10`** / **`Shift + F10`** | Capture a 1-key **Diagnostic Snapshot** (`4K PNG` + GPU pass breakdown + CSM/intermediate targets + sanitized state/log) / **Mark Visual Anomaly** in `Augur Sentinel` |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), Easy Setup, 1:1 Series S / Series X / PS5 Pro presets, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, RT Overdrive, cured `GI Ultra`, High-Res CSM, Raw Reflections, `WarpForge v2`, HDR10, Resident Mode, DLSS / AMD FSR / Intel XeSS DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, `F5` Menu, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, `[SILENT_EXIT]` Crash Doctor, `Augur Sentinel`, NVIDIA shader heap, AMD `2M` heap & FSR4 diagnostics, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |
| **[Changelog](CHANGELOG.md)** | Complete release notes across `v4.1.0`, `v3.7.0`, `v3.6.2`, `v3.4.x`, `v3.2.0`, `v3.1.x`, and `v3.0.x` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`rust-toolchain.toml` pins the tested MSVC toolchain, target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` (and optional `d3d12SDKLayers.dll`) from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (fetched and SHA-256 verified automatically by `scripts\package-release.ps1`)

### Build Commands

```powershell
# Portable x86-64 release build (pegasus.exe + pegasus_runtime.dll + pegasus-launcher.exe + pegasus_trainer.dll + 46 dual-heap .dxil shaders)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite
.\build.ps1 -Test
```

The build script compiles `pegasus.exe`, `pegasus_runtime.dll`, `pegasus-launcher.exe`, and `pegasus_trainer.dll` with full `--remap-path-prefix` and stripped local PDB paths, compiles all `21` clean-room HLSL replacement shaders in `shaders/replace/` (`46` `.dxil` variants across `1M` and `heap-2097152` `2M` heaps plus `full-rt` specialized builds) together with the built-in GPU compute detiler and RT Overdrive shaders with `dxc.exe`, and stages `pegasus-launcher.exe`, `mods\pegasus_trainer.dll`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `bin\prepare.recipes`, and `bin\shader-replace\` cleanly (configurable with `-OutDir`).

To reproduce the official release archives locally with fail-closed SHA-256 and Authenticode checks:

```powershell
.\scripts\package-release.ps1 -Tag v4.1.0 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## License & Open-Source Attribution

Special thanks to **`@MAlexC`** (RTX 5060 `8 GB` + Intel Core Ultra `225F` diagnostics & verification), **`@parMaster`**, **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback driving verifiable CI releases, Intel Arc / AMD / NVIDIA multi-vendor stability, and visual/correctness breakthroughs.

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for complete upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, `21` clean-room dual-heap replacement shaders (`46` `.dxil` variants), and original **PegasusVI** engineering (Native D3D12 Seam Engine with direct hardware descriptors & zero-replay command recording, Non-Destructive Native PE mode & `pegasus_runtime.dll`, `Compiler 6.1` native RDNA2 BVH4 &rarr; DXR `RayQuery` & Wave32/Wave64 shader optimizer, adaptive predictive PSO warmer, zero-bake GPU compute texture detiler, opt-in Multi-Bounce RT Overdrive GI, optional `Project Hyperion` Native Render Bake & Microsoft DirectStorage `1.4.0` texture/geometry streaming, **Golden Hour** pure-Rust Direct2D launcher, portable runtime-dispatched `AVX-512`/`AVX2`/scalar CPU acceleration, original `O(1)` GFX10 ISA catalog, unified `AegisDAG 2.0` live GPU framegraph & barriers, async off-thread host memory reclamation, 8 GB VRAM Survival v2, Multi-CCD/hybrid topology placement, DLSS Ray Reconstruction 2.0 guides & Frame Generation Latency Lead Pacer, `WarpForge v2` HUD-less Frame Warp, 4K/Ultrawide-hardened `GI Ultra`, runtime stability shields, High-Res CSM, Clean-Room Raw Reflections, `PegasusVI Inquisitor` & `Augur Sentinel` diagnostics, two-plane HDR10, Windows 10 + 11 ReBAR & VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and zero-drop async frosted `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT tiling math and FFmpeg LGPL-2.1/GPL WMA numeric tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

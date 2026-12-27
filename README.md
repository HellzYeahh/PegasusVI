<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.6.2</h1>

<p align="center">
  <strong>Beyond Console. Built From Scratch. Zero Setup Headaches.</strong><br />
  <sub>
    <strong>Native PE Mode</strong> &bull;
    <strong>Compiler 4.1</strong> &bull;
    <strong>Reflex Boost + 1 ms PSO Cap</strong> &bull;
    <strong>LOD 4x &amp; PC Ultra</strong> &bull;
    <strong>8 GB RAM Footprint</strong> &bull;
    <strong>PegasusVI Inquisitor</strong> &bull;
    <strong>1-Click PS5 Pro Mode</strong> &bull;
    <strong>NVIDIA / AMD / Intel Arc B580</strong>
  </sub>
</p>

Not another tweaked fork — built clean-room from the ground up with original self-made Rust, native PC shaders, and zero copy-pasted fork code (independently audited at `0.8%` Rust / `1.1%` shader overlap). PegasusVI runs your legal Xbox Series title natively on Windows Direct3D 12 with pure Xbox Series X stock defaults out of the box and optional PC upgrades that push far past console hardware.

- **Non-Destructive Native PE Mode (`pegasus_runtime.dll`) & Smart Prewarm:** Boots your title natively on Windows with zero modification to game files, fast startup via **Smart Prewarm** and a memory-mapped full-shader pack, a hard **`1 ms` cold pipeline wait budget** that eliminates mid-drive shader compile hitches, and instant `--classic-loader` fallback whenever needed.
- **Ultra-Low Latency, Butter-Smooth VRR & Lean 8 GB Memory Core:** Pairs synchronized **NVIDIA Reflex On + Boost** low-latency pacing, automatic native monitor resolution matching (`1080p` / `1440p` / `4K` / Ultrawide) with Direct-Flip VRR, adaptive swap-chain headroom, live hardware **`PC LATENCY (REFLEX)`** telemetry, and automatic Frame Generation menu pause with expanded high-draw CPU headroom (eliminating sudden downtown & bridge FPS drops under `LOD 4x`), safe lazy memory commitment with smooth pressure backoff, GPU-fenced host RAM reclamation, static Ray Tracing compaction, proactive idle VRAM slack trimming, lock-free resource/shadow/submission paths, striped descriptor heaps, and off-thread saves & audio DSP.
- **`Compiler 4.1` Native Engine + `21` Self-Made Native PC Shaders (`46` Dual-Heap `.dxil` Variants):** Pairs Wave32 mesh shader optimization and cross-vendor NVIDIA / AMD RX 6000–9000 / **Intel Arc Alchemist & Battlemage (B580)** / Linux Proton RADV hardening with `AegisDAG 2.0` live GPU framegraph wave-packing, hardware-accelerated descriptors, DirectStorage coalescing, and Multi-CCD AMD X3D / Intel hybrid P+E core placement.
- **Visual Breakthroughs Beyond Console (Strict Series X Stock Defaults):** True **`LOD 4x`** persistence, opt-in **`PC Ultra`** high-speed texture streaming, live **`16x` Anisotropic Filtering** and **Texture Mip Bias**, native Xbox secondary sampler mip-bias fidelity, **Full-Rate Distant RT Shadows**, opt-in **Standalone RT Ambient Occlusion**, 4K/Ultrawide-hardened **`GI Ultra`**, High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`), **DLSS Ray Reconstruction 2.0 Guides**, exclusive **`WarpForge v2`** HUD-less Frame Warp (`~0.45–1.95 ms` turn latency with `2x–6x` Multi-FG), **1:1 Console Presets (`Series S` / `Series X` / `Purified PS5 Pro`)**, two-plane `203`-nit native HDR10 with selectable tone mapping, and Ultrawide (`16:10`, `21:9`, `32:9`).
- **All-In-One Command Deck, `F1` UX Overhaul & `PegasusVI Inquisitor`:** Zero-WebView2 native Rust Direct2D Launcher with a dedicated **`Diagnostics`** tab, 1-click Easy Setup, 1-click NVIDIA / AMD / Intel upscaler installers, PC Health Auto-Fix, upgraded 7-language frosted `F1` menu (**`Exit Game [F4]`**, **`Hold Space to peek`**, `Simple / Advanced` mode, live status badges, `Export Preset`), compact **`Mini` `F2` HUD** alongside 6-stage Extended telemetry, built-in `F5` Cheat & Director Menu, opt-in **`PegasusVI Inquisitor`** root-cause watchdog + `Augur Sentinel`, native KBM + DualSense adaptive triggers, and GitHub Immutable Releases with SLSA Build Provenance.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Direct2D Launcher & Native PE Runner<br/>(Easy Setup · PC Health · Diagnostics · Auto Monitor VRR)"]
    B["Lock-Free CPU & 8 GB Memory Core<br/>(Seqlock Regions · Striped Descriptors · Lazy Commit · Slack Trim)"]
    C["Compiler 4.1 & Smart PSO Engine<br/>(Dual-Heap 1M/2M · 21 Native Shaders · 1 ms Cold PSO Cap)"]
    D["AegisDAG 2.0, DXR 1.2 & Visual Suite<br/>(Wave Packing · Compacted BLAS · LOD 4x · Distant RT · RTAO)"]
    E["Zero-Sawtooth Display & Inquisitor<br/>(Reflex Boost · Hardware PC Latency · Multi-FG · WarpForge v2 · HDR10)"]

    A --> B --> C --> D --> E
```

> **Disclaimer:** **This repository contains no game files, code, or copyrighted assets** — you must supply your own legal copy of the game.
> PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## Screenshots

### Native Direct2D Launcher (`pegasus-launcher.exe`)

| Play & 1:1 Console Preset Switcher | PC Health & 1-Click Auto-Fix |
| :---: | :---: |
| ![PegasusVI Launcher — Play & 1:1 Console Presets](assets/screenshots/launcher-play.png) | ![PegasusVI Launcher — PC Health & Auto-Fix](assets/screenshots/launcher-health.png) |

### In-Game Overlays (`F1`, `F2`, `F5`)

*All overlays default to **50% translucency** in-game (`0%` opaque to `70%` translucent live via `F1 → Overlay` or the Launcher). Shown opaque (`0%`) below for maximum readability.*

| Settings Menu (`F1`) | Performance HUD (`F2` · `FT/50ms`) | Cheat & Director Menu (`F5`) |
| :---: | :---: | :---: |
| ![PegasusVI F1 Settings Menu](assets/screenshots/f1-settings-menu.png) | ![PegasusVI F2 Performance HUD](assets/screenshots/f2-perf-hud.png) | ![PegasusVI F5 Cheat & Director Menu](assets/screenshots/f5-director-menu.png) |

---

## What's New in `v3.6.2`

- **Non-Destructive Native PE Mode (`pegasus_runtime.dll`) & Smart Prewarm:** Runs your title natively on Windows with zero modification to retail game files, fast startup via **Smart Prewarm** and an instant memory-mapped full-shader pack, resilient **Prepare Game** handling, and instant `--classic-loader` fallback anytime.
- **Ultra-Low-Latency Frame Pacing, Auto-Monitor VRR & Zero-Stutter Pipeline Budget:** Synchronizes **NVIDIA Reflex On + Boost** across Frame Generation and native rendering, automatically matches native desktop resolution (`1080p` / `1440p` / `4K` / Ultrawide) to unlock Direct-Flip VRR, reports live hardware **`PC LATENCY (REFLEX)`** in the `F2` HUD, pauses Frame Generation in menus, caps unfocused power at `30 FPS`, and enforces a hard **`1 ms` per-frame cold pipeline wait cap** so background compilation never hitches gameplay.
- **Dramatic RAM & VRAM Efficiency Diet:** Introduces safe lazy memory commitment, GPU-fenced host RAM reclamation, static Ray Tracing compaction, proactive idle VRAM slack trimming, sparse texture-heap compaction, asynchronous saves & audio DSP, and a unified async timer engine — slashing memory footprint and driving stalls across 8–32 GB GPUs.
- **Lock-Free CPU, High-Draw `LOD 4x` Scaling & Modernized Texture Streaming Core:** Eliminates sudden downtown and bridge CPU FPS drops in dense high-draw scenes (`LOD 4x`) via RAM-scaled transient rendering headroom and pressure-aware worker scheduling, paired with lock-free region lookups, thread-local shadow caches, 4-way striped descriptor heaps, batched descriptor copies, pooled mip streaming buffers, unlock-before-wake scheduling, phase-aware synchronization, smooth memory-pressure backoff, and cooperative multi-CCD/hybrid CPU placement.
- **`LOD 4x` Clarity, `PC Ultra` Streaming & Visual/RT Breakthroughs:** Restores full native upscaled texture sharpness, persists custom `LOD` scales up to **`4x`** across save loads, adds an opt-in **`PC Ultra`** high-speed texture streaming bundle, live **`16x` Anisotropic Filtering**, live **Texture Mip Bias**, **Full-Rate Distant RT Shadows**, opt-in **Standalone RT Ambient Occlusion**, `4096` Cascaded Shadow Map stability & VRAM savings, 4K/Ultrawide `GI Ultra` hardening, `203`-nit HDR10 with selectable tone mapping, and **`5` zero-cost post-processing toggles** — while keeping pure Xbox Series X, Series S (including native Series S upscaling), and PS5 Pro defaults untouched.
- **`Compiler 4.1`, DLSS-RR 2.0 Guides & Intel Arc B580 Hardening:** Adds Wave32 mesh shader optimization, upgraded Ray Reconstruction 2.0 denoiser guides, and dedicated **Intel Arc Alchemist & Battlemage (B580)** wave-size, shared-memory, RT scheduling, and Crash Doctor fixes (thanks to **`@parMaster`**).
- **`F1` Menu UX Overhaul, `PegasusVI Inquisitor` & Launcher `Diagnostics` Tab:** Adds a working **`Exit Game [F4]`** button inside the `F1` menu, **`Hold Space to peek`** live preview, **`Simple / Advanced`** density toggle, per-row live/restart badges, pending-restart banner, **`Export Preset`**, compact **`Mini` `F2` HUD**, and the opt-in **`PegasusVI Inquisitor`** root-cause watchdog & Launcher **`Diagnostics`** Command Deck (default OFF, zero overhead when off).

### Previous Releases (`v3.4.x`, `v3.2.0`, `v3.1.x` & `v3.0.x`)

See [CHANGELOG.md](CHANGELOG.md) for the complete version history across `v3.4.x` (`Compiler 4.0`, `AegisDAG 2.0`, `WarpForge v2`, cured `GI Ultra`, High-Res CSM, Clean-Room Raw Reflections, smooth non-RR reflections), `v3.2.0` (LPT subrender scheduler, Wave32 LDS barrier synthesis, dedicated `present_queue` FG pacer, zero-drop async `F1`/`F5` UI), `v3.1.x` (HDR two-plane UI fix, AMD RDNA 2 RT errata protection, `Chronos` scheduler, 1-click vendor packs, SLSA CI), and `v3.0.x` (native RDNA2 BVH4 &rarr; DXR `RayQuery` compiler, Easy Setup, Prepare Game).

---

## Downloads & Quick Start (`v3.6.2`)

Portable releases ship as a plug-and-play Core archive (`< 100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** Download and extract **`PegasusVI-v3.6.2-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll` (Native PE runtime), built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.6.2-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v3.6.2-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.6.2-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.6.2-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v3.6.2-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, pick your 1:1 console preset, optionally import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v3.6.2-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.6.2-*.zip | Format-Table Hash, Path -AutoSize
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
| **[Configuration](docs/configuration.md)** | `settings.ini`, cured `GI Ultra`, High-Res CSM, Raw Reflections, `WarpForge v2`, HDR10, Resident Mode, DLSS / AMD FSR / Intel XeSS DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, `F5` Menu, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, `[SILENT_EXIT]` Crash Doctor, `Augur Sentinel`, NVIDIA shader heap, AMD `2M` heap & FSR4 diagnostics, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |
| **[Changelog](CHANGELOG.md)** | Complete release notes across `v3.6.2`, `v3.4.x`, `v3.2.0`, `v3.1.x`, and `v3.0.x` |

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

The build script compiles `pegasus.exe`, `pegasus_runtime.dll`, `pegasus-launcher.exe`, and `pegasus_trainer.dll` with full `--remap-path-prefix` and stripped local PDB paths, compiles all `21` clean-room HLSL replacement shaders in `shaders/replace/` (`46` `.dxil` variants across `1M` and `heap-2097152` `2M` heaps plus `full-rt` specialized builds) with `dxc.exe`, and stages `pegasus-launcher.exe`, `mods\pegasus_trainer.dll`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `bin\prepare.recipes`, and `bin\shader-replace\` cleanly (configurable with `-OutDir`).

To reproduce the official release archives locally with fail-closed SHA-256 and Authenticode checks:

```powershell
.\scripts\package-release.ps1 -Tag v3.6.2 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## License & Open-Source Attribution

Special thanks to **`@parMaster`**, **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback driving verifiable CI releases, Intel Arc / AMD / NVIDIA multi-vendor stability, and visual/correctness breakthroughs.

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for complete upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, `21` clean-room dual-heap replacement shaders (`46` `.dxil` variants), and original **PegasusVI** engineering (Non-Destructive Native PE mode & `pegasus_runtime.dll`, `Compiler 4.1` native RDNA2 BVH4 &rarr; DXR `RayQuery` & Wave32 mesh optimizer, original `O(1)` GFX10 ISA catalog, `AegisDAG 2.0` live GPU framegraph, Direct Engine Pipeline & Lock-Free Draw State, instant memory-mapped full-shader pack, hardware-accelerated descriptor allocator, Multi-CCD/hybrid topology placement, DLSS Ray Reconstruction 2.0 guides & Frame Generation Latency Lead Pacer, `WarpForge v2` HUD-less Frame Warp, DirectStorage request coalescing & smart VRAM compaction, 4K/Ultrawide-hardened `GI Ultra`, runtime stability shields, High-Res CSM, Clean-Room Raw Reflections, `Augur Sentinel` diagnostics, two-plane HDR10, Windows 10 + 11 ReBAR & VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup, 1:1 console presets, and Prepare Game, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and zero-drop async frosted `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT tiling math and FFmpeg LGPL-2.1/GPL WMA numeric tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

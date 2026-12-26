<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.5.0</h1>

<p align="center">
  <strong>Beyond Console. Built From Scratch. Zero Setup Headaches.</strong><br />
  <sub>
    <strong>Native PE Mode</strong> &bull;
    <strong>Compiler 4.1</strong> &bull;
    <strong>DLSS-RR 2.0 Guides</strong> &bull;
    <strong>Instant Full-Shader Pack</strong> &bull;
    <strong>2x–6x Frame Gen + Sub-2ms Mouse Feel</strong> &bull;
    <strong>1-Click PS5 Pro Mode</strong> &bull;
    <strong>Built-In F1/F5 Trainer</strong> &bull;
    <strong>NVIDIA / AMD / Intel (8 GB+ Ready)</strong>
  </sub>
</p>

Not another tweaked fork — built clean-room from the ground up with original self-made Rust, native PC shaders, and zero copy-pasted fork code (independently audited at `0.8%` Rust / `1.1%` shader overlap). PegasusVI runs your legal Xbox Series title natively on Windows Direct3D 12 with pure Xbox Series X stock defaults out of the box and optional PC upgrades that push far past console hardware.

- **Non-Destructive Native PE Mode (`pegasus_runtime.dll`):** Boots your title natively on Windows with zero modification to game files, faster startup, lower per-frame overhead, and instant `--classic-loader` fallback whenever needed.
- **Direct Engine Pipeline, Lock-Free Draw State & Instant Full-Shader Pack:** Eliminates lock contention on hot draw paths and expands **Prepare Game** into an instant memory-mapped shader pack covering the entire title's shaders for near-instant boots and zero in-world compile stutters.
- **`Compiler 4.1` Native Engine + `21` Self-Made Native PC Shaders (`46` Dual-Heap `.dxil` Variants):** Pairs Wave32 mesh shader optimization and cross-vendor NVIDIA / AMD RX 6000–9000 / Intel / Linux Proton RADV hardening with `AegisDAG 2.0` live GPU framegraph wave-packing, a hardware-accelerated descriptor allocator, DirectStorage request coalescing, smart VRAM compaction, and Multi-CCD AMD X3D / Intel hybrid P+E core placement.
- **DLSS Ray Reconstruction 2.0 Guides, Latency Lead Pacer & Exclusive `WarpForge v2`:** Upgraded denoiser guides deliver sharper moving-object reflections, cleaner glass and water translucency, firefly suppression, and vendor-agnostic Ray Regeneration readiness — paired with a smarter Frame Generation Latency Lead Pacer and opt-in `WarpForge v2` HUD-less Frame Warp (`~0.45–1.95 ms` camera turn latency *with* `2x–6x` Multi-FG active + HDR10).
- **Visual Breakthroughs & Stability Beyond Console (Strict Series X Stock Defaults):** 4K/Ultrawide-hardened full-resolution **`GI Ultra`**, `4` automatic runtime stability shields, High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) + cascade split tuning, Clean-Room Raw Reflections, opt-in sharper high-speed mip streaming (`Upscaler Mip Scale` + `Fast-Drive Mip Pop-In Fix`), `5` zero-cost post-processing toggles, **1:1 Console Presets (`Series S` / `Series X` / `Purified PS5 Pro`)**, two-plane native HDR10, and Ultrawide (`16:10`, `21:9`, `32:9`).
- **All-In-One Command Deck & Cryptographically Provable Releases:** Zero-WebView2 native Rust Direct2D Launcher with 1-click Easy Setup, 1-click NVIDIA / AMD / Intel upscaler installers, PC Health Auto-Fix, Windows 10 + 11 ReBAR support, zero-spin CPU sync, 7-language frosted `F1` Settings Menu, live `F2` 6-stage Latency & `FT/50ms` HUD, built-in toggleable `F5` Cheat & Director Menu, `Augur Sentinel` blackbox diagnostics, native KBM + DualSense adaptive triggers, and GitHub Immutable Releases with SLSA Build Provenance.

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

## What's New in `v3.5.0`

- **Non-Destructive Native PE Mode (`pegasus_runtime.dll`):** Runs your title natively on Windows without touching retail game files — cutting startup time and per-frame runtime overhead automatically whenever `bin\pegasus_runtime.dll` is present, with instant `--classic-loader` fallback available anytime.
- **Direct Engine Pipeline, Lock-Free Draw State & Instant Memory-Mapped Shader Pack:** Cuts per-frame CPU overhead across draw recording, resource tracking, and streaming uploads, while upgrading **Prepare Game** with an instant memory-mapped dual-heap shader pack covering all game shaders for zero in-world shader compile stutters.
- **`Compiler 4.1` Native Shader Optimizer:** Adds Wave32 mesh shader optimization and cross-vendor safety hardening across NVIDIA RTX, AMD Radeon RX 6000 / 7000 / 9000, Intel Arc, and Linux/Proton RADV.
- **DLSS Ray Reconstruction 2.0 Guides & Frame Generation Latency Lead Pacer:** Upgraded denoiser guides sharpen moving-object reflections, clean up glass and water translucency, suppress bright fireflies, and lay vendor-agnostic Ray Regeneration foundations — paired with a smarter Frame Generation Latency Lead Pacer for steadier frame pacing.
- **DirectStorage Request Coalescing & Smart VRAM Compaction:** Batches storage reads and compacts GPU texture memory automatically to smooth world traversal and reduce VRAM fragmentation.
- **4K / Ultrawide `GI Ultra` Hardening & `4` Runtime Stability Shields:** Eliminates high-resolution `GI Ultra` artifacts and live quality-downgrade glitches while adding four automatic runtime stability shields guarding against rare streaming and memory crashes.
- **Windows 10 ReBAR, Zero-Spin CPU Sync, Sharper High-Speed Mip Streaming & `5` Zero-Cost Post-Processing Toggles:** Extends ReBAR acceleration to Windows 10, removes idle CPU spin overhead during GPU waits, adds opt-in sharper upscaled/high-speed texture streaming (`Upscaler Mip Scale` and `Fast-Drive Mip Pop-In Fix`), and adds five zero-cost post-processing toggles (`CPU Vignette`, `Screen Dark Edges`, `Optical Lens Flare`, `Atmospheric Heat Haze`, and `Cutscene Letterbox Bars`) localized across all `7` languages (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`) with pure Xbox Series X stock defaults preserved.

### Previous Releases (`v3.4.x`, `v3.2.0`, `v3.1.x` & `v3.0.x`)

See [CHANGELOG.md](CHANGELOG.md) for the complete version history across `v3.4.x` (`Compiler 4.0`, `AegisDAG 2.0`, `WarpForge v2`, cured `GI Ultra`, High-Res CSM, Clean-Room Raw Reflections, smooth non-RR reflections), `v3.2.0` (LPT subrender scheduler, Wave32 LDS barrier synthesis, dedicated `present_queue` FG pacer, zero-drop async `F1`/`F5` UI), `v3.1.x` (HDR two-plane UI fix, AMD RDNA 2 RT errata protection, `Chronos` scheduler, 1-click vendor packs, SLSA CI), and `v3.0.x` (native RDNA2 BVH4 &rarr; DXR `RayQuery` compiler, Easy Setup, Prepare Game).

---

## Downloads & Quick Start (`v3.5.0`)

Portable releases ship as a plug-and-play Core archive (`< 100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** Download and extract **`PegasusVI-v3.5.0-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll` (Native PE runtime), built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.5.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v3.5.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.5.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.5.0-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v3.5.0-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, pick your 1:1 console preset, optionally import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v3.5.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.5.0-*.zip | Format-Table Hash, Path -AutoSize
Get-Content SHA256SUMS.txt
```

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (async frosted left panel, `50%` default translucency, unlocks cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** (`50%` default translucency) |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` &rarr; `Medium` with `FT/50ms` graph &rarr; `Extended` with 6-stage pipeline latency & shader-heap telemetry) |
| **`F3`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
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
| **[Changelog](CHANGELOG.md)** | Complete release notes across `v3.5.0`, `v3.4.x`, `v3.2.0`, `v3.1.x`, and `v3.0.x` |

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
.\scripts\package-release.ps1 -Tag v3.5.0 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## License & Open-Source Attribution

Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback driving verifiable CI releases, multi-vendor stability, and visual/correctness breakthroughs.

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for complete upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, `21` clean-room dual-heap replacement shaders (`46` `.dxil` variants), and original **PegasusVI** engineering (Non-Destructive Native PE mode & `pegasus_runtime.dll`, `Compiler 4.1` native RDNA2 BVH4 &rarr; DXR `RayQuery` & Wave32 mesh optimizer, original `O(1)` GFX10 ISA catalog, `AegisDAG 2.0` live GPU framegraph, Direct Engine Pipeline & Lock-Free Draw State, instant memory-mapped full-shader pack, hardware-accelerated descriptor allocator, Multi-CCD/hybrid topology placement, DLSS Ray Reconstruction 2.0 guides & Frame Generation Latency Lead Pacer, `WarpForge v2` HUD-less Frame Warp, DirectStorage request coalescing & smart VRAM compaction, 4K/Ultrawide-hardened `GI Ultra`, runtime stability shields, High-Res CSM, Clean-Room Raw Reflections, `Augur Sentinel` diagnostics, two-plane HDR10, Windows 10 + 11 ReBAR & VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup, 1:1 console presets, and Prepare Game, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and zero-drop async frosted `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT tiling math and FFmpeg LGPL-2.1/GPL WMA numeric tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

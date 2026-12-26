<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.4.2</h1>

<p align="center">
  <strong>Beyond Console. Built From Scratch. Zero Setup Headaches.</strong><br />
  <sub>
    <strong>1-Click Launcher</strong> &bull;
    <strong>21 Native PC Shaders</strong> &bull;
    <strong>World's First GPU Framegraph</strong> &bull;
    <strong>2x–6x Frame Gen + Sub-2ms Mouse Feel</strong> &bull;
    <strong>Fixed Ultra GI &amp; Razor-Sharp Shadows</strong> &bull;
    <strong>1-Click PS5 Pro Mode</strong> &bull;
    <strong>Built-In F1/F5 Trainer</strong> &bull;
    <strong>NVIDIA / AMD / Intel (8 GB+ Ready)</strong>
  </sub>
</p>

Not another tweaked fork — built clean-room from the ground up with original self-made Rust, native PC shaders, and zero copy-pasted fork code (independently audited at `0.8%` Rust / `1.1%` shader overlap). PegasusVI runs your legal Xbox Series title natively on Windows Direct3D 12 with pure Xbox Series X stock defaults out of the box and optional PC upgrades that push far past console hardware.

- **`21` Self-Made Native PC Shaders (`46` Dual-Heap `.dxil` Variants):** Replaces the heaviest emulated console bottlenecks (shadows, RT passes, hair shadows, and 4K post-processing) with hand-written native PC Shader Model 6.6 HLSL — 100% original clean-room shaders (`1.1%` overlap on independent audit) compiled natively for both **NVIDIA (`1M` Wave32)** and **AMD / Linux Proton RADV (`2M` Wave64)**.
- **World's First Live GPU Framegraph (`AegisDAG 2.0`) + `Compiler 4.0` Native Engine:** Compiles live frame passes, packs independent GPU work cleanly, runs our multi-stage clean-room RDNA2 &rarr; DXIL / DXR `RayQuery` shader optimizer across the entire game (`-34%` CFG blocks, `-10%` peak register pressure), and pairs a next-gen hardware-accelerated descriptor allocator with clean-room shader/texture streaming and Multi-CCD AMD X3D / Intel hybrid P+E core placement.
- **Exclusive `WarpForge v2` — Sub-2ms Frame Warp *Alongside* `2x–6x` Multi-Frame Gen:** Clean-room HUD-less Frame Warp delivering **`~0.45–1.95 ms` camera turn latency *with* Multi-FG active**, crisp unwarped 4K UI, smooth tremor-free camera motion, and full HDR10 support.
- **Visual Breakthroughs Beyond Console (Strict Series X Stock Defaults):** Cured full-resolution **`GI Ultra`** (kills blowout, blocky shadows, and motion smearing), **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) + cascade split tuning**, **Clean-Room Raw Reflections** for sharper DLSS Ray Reconstruction (zero double-denoised chrome/water blur), **1:1 Console Presets (`Series S` / `Series X` / `Purified PS5 Pro`)**, **two-plane native HDR10**, and **Ultrawide (`16:10`, `21:9`, `32:9`)**.
- **All-In-One Command Deck (Zero External Tools, Zero INI-Hunting):** Zero-WebView2 native Rust Direct2D Launcher with 1-click Easy Setup, 1-click NVIDIA / AMD / Intel upscaler installers, PC Health Auto-Fix, zero-drop 7-language frosted `F1` Settings Menu, live `F2` 6-stage Latency & `FT/50ms` HUD, built-in toggleable `F5` Cheat & Director Menu, `Augur Sentinel` live flicker/crash blackbox diagnostics, and native KBM + DualSense adaptive triggers + auto-switching 6-context prompts.
- **Built for Every Rig & Cryptographically Provable:** Native NVIDIA RTX 20–50 (`DLSS 4.5 + DXR 1.2 OMM`), `100%` AMD RDNA 2–4 (`2M` heap + Wave64 + Linux/Proton RADV + FSR `v2.4.0`), Intel Arc (`XeSS 3.0.2`), 8 GB VRAM Survival + VRAM-Resident Mode, opt-in hardware `ray_tracing` switch, and GitHub Immutable Releases with SLSA Build Provenance — compiled openly in CI, zero mystery binaries.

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

## What's New in `v3.4.2`

- **Smooth Non-RR Reflections Across All GPUs (`v3.4.2` Hotfix):** Fixed shimmering and grainy reflections when DLSS Ray Reconstruction is disabled — restoring smooth, console-accurate reflections across NVIDIA (non-RR), AMD Radeon, and Intel Arc GPUs on Xbox Series S, Xbox Series X, PS5 Pro, and full-res `GI Ultra`, with automatic stale-shader cleanup on upgrade, zero shader cache rebuild from `v3.4.1`, and zero regression to DLSS Ray Reconstruction + Clean-Room Raw Reflections.
- **`Compiler 4.0` Native Shader Optimizer (`37,864 / 37,864` Dual-Mode Validated):** Next-generation multi-stage clean-room shader optimizer validated across the full game shader corpus in both NVIDIA Wave32 (`1M`) and AMD Wave64 (`2M`) modes (`-34%` CFG blocks, `-10%` peak register pressure), with automatic shader cache versioning.
- **`AegisDAG 2.0`, Next-Gen Descriptor Engine & CPU Topology Placement:** Added live GPU framegraph wave-packing and redundant barrier elimination, a massively faster hardware-accelerated descriptor allocator across `1M`/`2M` heaps, faster command-list submission, intelligent Multi-CCD AMD X3D / Intel hybrid P+E core placement, and opt-in extra CPU worker scaling.
- **Cured `GI Ultra`:** Unlocked full-resolution **`GI Ultra`** cleanly across all GPUs — eliminating the blowout, blocky shadows, live-toggle instability, and motion smearing that previously held Ultra back.
- **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) & Clean-Room Raw Reflections:** Added High-Res CSM resolution overrides and cascade split tuning (`Stock` / `0.78` / `0.85`) preventing console low-resolution shadow downgrades, plus Clean-Room **Raw Reflections** for DLSS Ray Reconstruction eliminating double-denoised chrome and water blur (strictly no-op when Ray Reconstruction is off).
- **Engine Overdrive, Upscaler Modernization & Exclusive `WarpForge v2`:** Eliminated GPU submission bubbles, cut Frame-Generation overhead by over half with `Spaced` Multi-FG pacing, hardened live FG ON/OFF toggling, and introduced opt-in **`WarpForge v2`** clean-room HUD-less Frame Warp (`~0.45–1.95 ms` camera turn latency *with* `2x–6x` Multi-FG active, crisp unwarped 4K UI, and HDR10 support).
- **Purified `PS5 Pro` Preset & Visual Correctness Fixes:** Purified the `PS5 Pro` preset with decoupled hair shadows and 3-tier `water_lighting`, retired broken legacy toggles, and fixed shadow atlas flicker, blocky volumetric clouds, Ultra tree LOD pop-ins, local shadow barrier crashes, nighttime lamp flicker, and in-vehicle phone blackouts.
- **Diagnostics, Multi-Vendor Polish & Clean-Room Core:** Added opt-in **`Augur Sentinel`** live visual anomaly & crash blackbox diagnostics, enhanced `F10` / `Shift+F10` snapshots (including High-Res CSM capture), Extended `F2` 6-stage pipeline latency bar + NVIDIA shader-heap telemetry, opt-in hardware `ray_tracing` switch, improved Launcher CDN fallback + AMD FSR4 Crash Doctor diagnostics, clean-room rebuilt shader disassembly & faster texture decompression, and 7-language localization across every new setting.

### Previous Releases (`v3.2.0`, `v3.1.x` & `v3.0.x`)

See [CHANGELOG.md](CHANGELOG.md) for the complete version history across `v3.2.0` (LPT subrender scheduler, Compiler 3.x, Wave32 LDS barrier synthesis, dedicated `present_queue` FG pacer, zero-drop async `F1`/`F5` UI), `v3.1.x` (HDR two-plane UI fix, AMD RDNA 2 RT errata protection, `Chronos` scheduler, 1-click vendor packs, SLSA CI), and `v3.0.x` (native RDNA2 BVH4 &rarr; DXR `RayQuery` compiler, Easy Setup, Prepare Game).

---

## Downloads & Quick Start (`v3.4.2`)

Portable releases ship as a plug-and-play Core archive (`< 100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** Download and extract **`PegasusVI-v3.4.2-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.4.2-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v3.4.2-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.4.2-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.4.2-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v3.4.2-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, pick your 1:1 console preset, optionally import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v3.4.2-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.4.2-*.zip | Format-Table Hash, Path -AutoSize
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
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), Easy Setup, 1:1 Series S / Series X / PS5 Pro presets, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, cured `GI Ultra`, High-Res CSM, Raw Reflections, `WarpForge v2`, HDR10, Resident Mode, DLSS / AMD FSR / Intel XeSS DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, `F5` Menu, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, `[SILENT_EXIT]` Crash Doctor, `Augur Sentinel`, NVIDIA shader heap, AMD `2M` heap & FSR4 diagnostics, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |
| **[Changelog](CHANGELOG.md)** | Complete release notes across `v3.4.2`, `v3.4.1`, `v3.2.0`, `v3.1.x`, and `v3.0.x` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`rust-toolchain.toml` pins the tested MSVC toolchain, target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` (and optional `d3d12SDKLayers.dll`) from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (fetched and SHA-256 verified automatically by `scripts\package-release.ps1`)

### Build Commands

```powershell
# Portable x86-64 release build (pegasus.exe + pegasus-launcher.exe + pegasus_trainer.dll + 46 dual-heap .dxil shaders)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite
.\build.ps1 -Test
```

The build script compiles `pegasus.exe`, `pegasus-launcher.exe`, and `pegasus_trainer.dll` with full `--remap-path-prefix` and stripped local PDB paths, compiles all `21` clean-room HLSL replacement shaders in `shaders/replace/` (`46` `.dxil` variants across `1M` and `heap-2097152` `2M` heaps plus `full-rt` specialized builds) with `dxc.exe`, and stages `pegasus-launcher.exe`, `mods\pegasus_trainer.dll`, `bin\pegasus.exe`, `bin\prepare.recipes`, and `bin\shader-replace\` cleanly (configurable with `-OutDir`).

To reproduce the official release archives locally with fail-closed SHA-256 and Authenticode checks:

```powershell
.\scripts\package-release.ps1 -Tag v3.4.2 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## License & Open-Source Attribution

Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback driving verifiable CI releases, multi-vendor stability, and visual/correctness breakthroughs.

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for complete upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, `21` clean-room dual-heap replacement shaders (`46` `.dxil` variants), and original **PegasusVI** engineering (`Compiler 4.0` native RDNA2 BVH4 &rarr; DXR `RayQuery` & IR optimizer, original `O(1)` GFX10 ISA catalog, `AegisDAG 2.0` live GPU framegraph, `TZCNT`/`BLSR` descriptor allocator, Multi-CCD/hybrid topology placement, `WarpForge v2` HUD-less Frame Warp, cured `GI Ultra`, High-Res CSM, Clean-Room Raw Reflections, `Augur Sentinel` diagnostics, two-plane HDR10, VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup, 1:1 console presets, and Prepare Game, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and zero-drop async frosted `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT tiling math and FFmpeg LGPL-2.1/GPL WMA numeric tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

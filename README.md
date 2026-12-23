<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v3.2.0</h1>

<p align="center">
  <strong>Native RDNA2 BVH4 &rarr; DXR RayQuery Compiler &bull; Async Frame-Generation Pacer &bull; 21 Clean-Room Dual-Heap Shaders &bull; 1:1 Console Presets &bull; Verifiable SLSA Releases</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the **VIctory** base with rewritten core subsystems (loader, PE parser, HLE OS/IO/storage/audio/input/prompts, Direct3D 12 GPU backend, texture/BCPack codecs, and shader compiler passes), **`21` clean-room dual-heap replacement shaders (`48` `.dxil` variants)**, and preserved attributed third-party tables (AMD AddrLib, FFmpeg WMA tables, and Mesa/Valve generated RDNA2 opcode tables) — featuring a **native RDNA2 BVH4 &rarr; DXR 1.1/1.2 RayQuery + Triangle Positions Pool shader compiler**, a **deadlock-free LPT subrender scheduler**, a **dedicated `present_queue` async Frame-Generation pacer**, a **zero-drop async frosted left-panel UI (`F1` / `F2` / `F5` at `50%` default translucency + pure-Rust Direct2D launcher with 1:1 Series S / Series X / PS5 Pro presets)**, a **built-in toggleable `F5` Cheat & Director Menu (`mods\pegasus_trainer.dll`)**, **`100%` AMD Wave64 shader parity & RDNA 2 crash hardening**, **First-Time Easy Setup** & **Prepare Game**, **two-plane native HDR10**, **native wide and tall aspect ratios (`16:10`, `21:9`, `32:9`)**, **live zero-restart PC visual controls**, **plug-and-play NVIDIA DLSS plus official AMD FSR `v2.4.0` and Intel XeSS `v3.0.2` vendor packs**, **VRAM-resident mode**, **native PC keyboard-and-mouse controls with live 6-context button prompts**, **hardware DXR 1.2 Opacity Micromaps**, DirectX 12 Agility SDK `1.621.0`, and **verifiable GitHub Actions CI + SLSA Build Provenance + Immutable Releases**.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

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

## What's New in `v3.2.0`

- **RAGE CPU & LPT Subrender Liberation:** Fixed OS thread priority inversion on render/submit/audio threads, lowered spin-wait overhead via `MWAITX` / `UMWAIT`, resolved `reflex=default` queue starvation, added a deadlock-free Longest-Processing-Time (LPT) subrender scheduler (`subrender_sched.rs`), overlapped early `DeferredClose` command-list replay, cut `draw::bind` / descriptor CPU overhead, and fixed an allocator prefetch race, stale TLAS keeps, and RAGE thread-marker TLS validation.
- **Shader Compiler 3.x & `4` New Clean-Room Tier-S Dual-Heap Shaders (`21` Shaders / `48` `.dxil` Variants):** Added `4` Wave32/Wave64-portable SM 6.6 dual-heap (`1M` NVIDIA + `2M` AMD/RADV) replacement shaders (`02384a60fda6f2d0` defrag relocation, `240cb516c1af0bc3` tiled hair shadow, `2620618869072a85` RT shadow tile classification, `31d703207b51549a` tiled alpha shadow), Compiler 3.x occupancy / bounds / bitcast / compute `CBV8` diet (with `retype_typed_loads` aliasing fix), and a surgical fullscreen 16:9 Bink2 FMV gate (`131` clips).
- **Wave32 LDS Barrier Synthesis & Daylight Shadow Block Fix:** Synthesized intra-wave DXIL barriers for single-wave Wave32 compute shaders (`group <= 32`, `lds > 0`, `s_barrier == 0`) eliminating NVIDIA ITS LDS races in volumetric clouds, shadows, and global illumination; fixed live `F1` reset eviction and `CS_SortRayTiles`; eliminated daylight `16×16` directional shadow blocks in tiled misc shaders.
- **Silk Road Dedicated `present_queue` FG Pacer & Live `FT/50ms` Medium HUD Graph:** Decoupled Frame-Generation pacing onto a dedicated `present_queue` async pacer with cooperative `+1` streaming tier and commit-dip mip residency guard, and added a live 160-frame `FT/50ms` frametime sparkline graph to the `F2` Medium Performance HUD.
- **Zero-Drop Async `F1`/`F5` Menus & `50%` Default Translucency:** Offloaded `F1` Settings Menu and `F5` Cheat & Director Menu rasterization onto a zero-drop background worker with cached crest rendering, reused `F5` scratch surface, and run-length HDR10 PQ packing (eliminating frame drops when opening menus), and defaulted menu & HUD translucency to **`50%`** (`0%–70%` live).
- **Four-Gate Correctness Hardening & Exact `2/3` Console Default Scale:** Enforced unconditional pipeline compilation waits (no half-drawn startup/streaming frames), removed the default AMD glass-prepass pipeline skip (`cad3ecfdcdcf2a7d`), adopted cooperative present waits with zero forced presents, removed artificial shader loop caps (`DEFAULT_LOOP_LIMIT=0`), widened guarded `v_readfirstlane_b32` inner loops in split Wave64-on-Wave32 shaders to prevent inactive-lane TDR hangs, fixed 3D/indirect `DispatchMeshX`, and aligned default upscaler scale to Rockstar's exact `2/3` console ratio (`720p` on Series S / `1440p` on Series X).
- **Launcher 1:1 Console Preset Switcher:** Added true 1:1 **Xbox Series S / Xbox Series X / PlayStation 5 Pro** console preset switching in `pegasus-launcher.exe` with lossless `settings.ini` synchronization and hardened hardware probing.
- **Cross-Vendor `<= 10 GiB` VRAM, AMD `2M` Heap & Live Stability Hardening:** Added `<= 10 GiB` swap-chain memory protection, AMD `2M` (`heap-2097152`) offline translation & heap verification tests, restored `RENDER_TARGET` barrier layout in the `2x` Frame-Generation pre-HUD snapshot (zero D3D12 Debug Layer `id=1334` errors), fixed live Frame Generation ON/OFF swap-chain recreation (`0x887A0001` eliminated), relaxed Resident Mode commit-spare hysteresis on abundant RAM (eliminating false emergency eviction thrash) with 8/16 GB Series S slab halving, moved `fg_rt_water`/`fg_rt_lights` variant PSO compilation onto background workers (`0 ms` render-thread stall), guarded device-lost waits, and resolved all `514` workspace Clippy warnings to `0`.

### Previous Releases (`v3.1.x` & `v3.0.x`)

See [CHANGELOG.md](CHANGELOG.md) for the complete version history across `v3.1.1` (HDR two-plane UI fix, AMD RDNA 2 RT errata protection, atomic crash logging), `v3.1.0` (fast-path `ExecuteIndirect`, redundant global barrier pruning, `Chronos` scheduler, 1-click multi-vendor upscaler installers, built-in `F5` menu, `100%` AMD Wave64 parity, SLSA CI), and `v3.0.x` (native RDNA2 BVH4 &rarr; DXR `RayQuery` compiler, Easy Setup, Prepare Game).

---

## Core Platform Highlights

### 1. Execution Engine, Shader Compiler & Ray Tracing
- **Frame-Graph Scheduler, LPT Subrender & Parallel Replay:** Compiles passes and barriers across each frame with deadlock-free LPT subrender scheduling, overlapped parallel `DeferredClose` replay, adaptive `Chronos` pacing, zero-allocation multi-argument indirect draw collapsing, and RT BLAS super-batching.
- **Async Compute Ray Tracing & Hardware DXR 1.2 Opacity Micromaps:** Overlaps acceleration structure builds with graphics rendering and uses hardware Opacity Micromaps where supported, with automatic wave-agnostic DXR 1.1 fallback on RTX 20/30, AMD RDNA 2/3/3.5/4, Intel Arc, and Linux/Proton RADV.
- **Direct Root Binding & Dual-Heap Shaders:** Reduces GPU register pressure and binds promoted compute constant tables directly across both NVIDIA `1M`-view and AMD/RADV `2M`-view (`heap-2097152`) descriptor heaps (`21` clean-room shaders, `48` `.dxil` variants).

### 2. Visuals, Displays & Profiles (Pure Series X Defaults)
- **1:1 Console Presets:** Switch cleanly between **Xbox Series X** (default, `1440p` exact `2/3` scale), **PlayStation 5 Pro**, and **Xbox Series S** (`720p` exact `2/3` scale) directly in `pegasus-launcher.exe` or the `F1` menu.
- **Two-Plane Native HDR10:** Calibrated BT.2020 PQ HDR10 presentation with an independent paper-white UI plane so HUD and menus remain crisp without over-brightening.
- **Native Wide & Tall Displays (`16:10`, `21:9`, `32:9`):** Hor+ gameplay field of view and proportional HUD safe-frame placement for ultrawide and super-ultrawide monitors.
- **Live Zero-Restart PC Visual Controls (`F1` &rarr; Graphics):** Live adjustments for Film Grain, Chromatic Aberration, Vignette, Extended RT Reflection Roughness, GI Probe Bounce, Water Clarity, Smooth SLOD Fade, and Extended RT BVH Distance — all defaulting to exact console output with zero game-file edits.

### 3. Native PC Controls, Memory Residency & Diagnostics
- **Native PC Keyboard & Mouse Controls:** Dedicated raw-mouse thread, unarmed `RMB` lock-on, centered window-clipped `Tab` radial wheel cursor, vehicle and aircraft PC bindings, and instant zero-restart **Auto KBM / Xbox / PlayStation** button prompt switching across 6 gameplay contexts.
- **VRAM-Resident Mode & 8 GB VRAM Survival:** Reclaims redundant host RAM once assets settle in VRAM, enforces separate GPU VRAM and system RAM pressure domains with commit-spare hysteresis, locks Resident Mode automatically below `20 GiB` VRAM, and activates 8 GB VRAM survival tuning automatically on `<= 10 GiB` cards.
- **Zero-Drop `F1`/`F5` Overlays, `F2` `FT/50ms` HUD, `F10` Snapshot & Crash Doctor:** Async-rendered frosted menus (`50%` default translucency), live `FT/50ms` Medium HUD frametime graph, toggleable built-in `F5` Cheat & Director Menu (`mods\pegasus_trainer.dll`), 1-key `F10` diagnostic snapshots, and automatic `[SILENT_EXIT]` Crash Doctor diagnostics.

---

## Multi-Hardware Portability

- **NVIDIA RTX 20 / 30 / 40 / 50 (`1M` view heap):** Plug-and-play signed DLSS `v310.9.16` (Super Resolution, dedicated `present_queue` Multi-Frame Generation `2x`–`6x` HUD-less, Ray Reconstruction) included in Core, opt-in DLSS 5 Neural Rendering pack, Reflex, Wave32 intra-wave LDS barrier synthesis, and hardware DXR 1.2 OMM with automatic DXR 1.1 fallback.
- **AMD RDNA 2 / 3 / 3.5 / 4 (Windows & Linux/Proton RADV):** Native `heap-2097152` (`2M`) dual-heap support across all `21` clean-room shaders (`48` `.dxil`s), `100%` Wave64 shader parity, zero default AMD pipeline skips, RDNA 2 RT errata & SEH/FSR crash hardening, official **AMD FidelityFX SDK `v2.4.0`** optional pack, and `MWAITX` submit synchronization.
- **Intel Core & Intel Arc:** Automatic Intel `CLZERO` patching, `UMWAIT` submit synchronization, hybrid P+E core affinity, official **Intel XeSS SDK `v3.0.2`** optional pack (SR + FG + XeLL), and portable baseline `x86-64` binaries with runtime `CPUID` feature dispatch.

---

## Downloads & Quick Start (`v3.2.0`)

Portable releases ship as a plug-and-play Core archive (`< 100 MiB`) plus optional vendor upscaler packs:

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** Download and extract **`PegasusVI-v3.2.0-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, built-in toggleable `mods\pegasus_trainer.dll` (`F5` Menu), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`bin\dlss\{nvngx_dlss,nvngx_dlssg,nvngx_dlssd}.dll`), docs, and all `21` clean-room dual-heap shaders (`48` `.dxil`s).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.2.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
3. **Optional (Intel Arc — XeSS SDK `v3.0.2`):** **`PegasusVI-v3.2.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — install with 1 click inside Launcher **Easy Setup / PC Health / Updates** or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.2.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.2.0-optional-dlss-sr-fg.zip`** (`nvngx_dlss.dll` + `nvngx_dlssg.dll`) and **`PegasusVI-v3.2.0-optional-dlss-rr.zip`** (`nvngx_dlssd.dll`) — already bundled inside Core, kept available for 1-click launcher Easy Setup & Updates. *(Source checkouts contain no `.dll` binaries.)*
6. Launch **`pegasus-launcher.exe`**, complete **Easy Setup** (select your unpacked game directory, pick your 1:1 console preset, optionally import saves, and optionally run **Prepare Game**), run **PC Health &rarr; Auto-Fix** on NVIDIA GPUs for the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**.

---

## Verifying Official Releases

Official PegasusVI releases are built on GitHub Actions from public source, signed with **SLSA Build Provenance attestations**, and published as **GitHub Immutable Releases**.

Verify provenance with the [GitHub CLI (`gh`)](https://cli.github.com/):

```powershell
gh attestation verify PegasusVI-v3.2.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local SHA-256 digests against the release `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.2.0-*.zip | Format-Table Hash, Path -AutoSize
Get-Content SHA256SUMS.txt
```

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (async frosted left panel, `50%` default translucency, unlocks cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** (`50%` default translucency) |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` &rarr; `Medium` with `FT/50ms` graph &rarr; `Extended`) |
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
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), Easy Setup, 1:1 Series S / Series X / PS5 Pro presets, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, live visual controls, HDR10, High-VRAM Resident Mode, DLSS / AMD FSR / Intel XeSS DLLs |
| **[Controls & Input](docs/controls.md)** | Native PC KB+M bindings, live zero-restart 6-context button prompts, `controls.ini`, `F5` Menu, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Exit codes, `[SILENT_EXIT]` Crash Doctor, NVIDIA shader heap, AMD `2M` heap & Wave64/SEH isolation, Intel `CLZERO`, 8 GB VRAM survival, `zip-logs` |
| **[Changelog](CHANGELOG.md)** | Complete release notes across `v3.2.0`, `v3.1.x`, and `v3.0.x` |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`rust-toolchain.toml` pins the tested MSVC toolchain, target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker, `cl.exe`, and Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` (and optional `d3d12SDKLayers.dll`) from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (fetched and SHA-256 verified automatically by `scripts\package-release.ps1`)

### Build Commands

```powershell
# Portable x86-64 release build (pegasus.exe + pegasus-launcher.exe + pegasus_trainer.dll + 48 dual-heap .dxil shaders)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite
.\build.ps1 -Test
```

The build script compiles `pegasus.exe`, `pegasus-launcher.exe`, and `pegasus_trainer.dll` with full `--remap-path-prefix` and stripped local PDB paths, compiles all `21` clean-room HLSL replacement shaders in `shaders/replace/` (`48` `.dxil` variants across `1M` and `heap-2097152` `2M` heaps plus specialized variants) with `dxc.exe`, and stages `pegasus-launcher.exe`, `mods\pegasus_trainer.dll`, `bin\pegasus.exe`, `bin\prepare.recipes`, and `bin\shader-replace\` cleanly (configurable with `-OutDir`).

To reproduce the official release archives locally with fail-closed SHA-256 and Authenticode checks:

```powershell
.\scripts\package-release.ps1 -Tag v3.2.0 -StagingDir ..\pegasus-public -OutDir ..\release-assets
```

---

## Acknowledgments & Open-Source Attribution

Special thanks to **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback driving verifiable CI releases, multi-vendor stability, and correctness hardening.

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base with rewritten core subsystems, clean-room replacement shaders, and original **PegasusVI** engineering (native RDNA2 BVH4 &rarr; DXR RayQuery & Positions Pool compiler, frame-graph scheduler with LPT subrender scheduling, adaptive `Chronos` pacing, dedicated `present_queue` async FG pacer, and parallel replay, async compute ray tracing, two-plane HDR10, live visual controls, VRAM-resident mode, native PC KB+M and live 6-context prompts, hardware DXR 1.2 OMM, pure-Rust Direct2D launcher with Easy Setup, 1:1 console presets, and Prepare Game, built-in `F5` Cheat & Director Menu, Agility SDK `1.621.0`, multi-vendor PC support, and zero-drop async frosted left-panel `F1`/`F2`/`F5` TrueType UI), together with attributed third-party tables (AMD AddrLib MIT, FFmpeg LGPL-2.1/GPL WMA tables, and Mesa/Valve MIT generated RDNA2 opcode tables) and permissive libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

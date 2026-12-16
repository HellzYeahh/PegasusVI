<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI v2.6.3</h1>

<p align="center">
  <strong>Operation Iron Purity &bull; CBV Stream-Bypass &amp; Barrier Integrity &bull; Zero-Thrash RT/OMM &bull; Commit-Aware Streaming &bull; Flat Frame Pacing</strong>
</p>

A native Windows Direct3D 12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an independent open-source **GPL-3.0-or-later** project built upon the original **VIctory** foundation and re-engineered from the ground up with clean-room PegasusVI subsystems — featuring **Resident Mode 2.0** (`uma_reclaim` + `2.6×` RAGE streaming pool + Compacted BLAS Vault), **Official-Grade Rockstar PC Native KB+M Controls + World-First Live Zero-Restart 6-Context Scaleform Button Prompts**, **Shader Compiler 2.2 + Wave32/FP16 `91 KB` LDS GI Resolve**, **World-First Live Hardware DXR 1.2 `OC1_4_STATE` Opacity Micromaps**, **CPU & Submission Overdrive** (`pegasus_coalesce 2.0` + Cross-Vendor Ring-3 `AMD-MWAITX` / `Intel-UMWAIT` submit sync), a **`~1.62 MiB` pure-Rust Native Direct2D Launcher (`pegasus-launcher.exe`)** (zero WebView2 bloat), DirectX 12 Agility SDK `1.621.0`, an honest `1.0.2.1` graphics engine, and Universal PC Fortification across NVIDIA, AMD, Intel, and 8 GB VRAM rigs.

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## What's New in `v2.6.3` — Operation Iron Purity (Zero Shader-Cache Rebuild from `v2.6.1` / `v2.6.2`!)

- **Pass S1 — CBV Stream-Bypass & Barrier Integrity:** Fixed Coalesce 2.0 stream-bypass CBV drops, restored sound copy and RT barriers, and disabled lossy far-cascade CSM stagger and foliage refit decimation by default so out-of-the-box visuals preserve pure console fidelity (still opt-in for low-end tuning).
- **Pass S2 — Zero-Thrash RT/OMM & Commit-Aware Streaming:** Eliminated refused BLAS builds and OMM eviction thrash, unified commit-aware Resident Mode and TTDB streaming budgets across all VRAM tiers, and restored live `dstorage` streaming priority to keep textures and geometry crisp under traversal load.
- **Pass S3 — Smooth Submission Cadence & Flat Frame Pacing:** Smoothed `pegasus_coalesce 2.0` command-list submission cadence, eliminated flip-queue present bursts, and unified NVIDIA Reflex, DXGI waitable swap-chain, and QPC pacing for consistent frametimes.
- **Launcher Polish & Zero-Rebuild `PEGMAN02` Compatibility:** Fixed the Launcher's D3D12 Debug Layer toggle to pass `PEGASUS_D3D12_DEBUG=1` matching the engine and derived WinHTTP `User-Agent` dynamically from `pegasus_core::VERSION` — keeping the identical `PEGASUS_SHADER_ABI_V1` digest so `v2.6.1` / `v2.6.2` shader caches stay **`WARM & FRESH`** with zero rebuild.

### Previous (`v2.6.2`) Highlights

- **Zero-Rebuild `PEGMAN02` Shader-ABI Warm Manifest & Launcher Match:** Deterministic `shader_abi_digest` (`pegasus.exe shader-abi`) keeps `86,000+` warm-manifest skip entries intact (**`~12.8s` warm boot**, `created_without_blob = 0`).
- **1-Key `F10` Black-Box Forensic Snapshot (`~0.5 ns` idle overhead):** Captures lossless 4K PNG, 1-frame GPU-timed shader/pass X-ray (`passes.json`/`passes.txt`), intermediate targets, privacy-sanitized `state.json`, 300-frame `frametimes.csv`, and `tail.log` in `captures\diag_<ts>_f<frame>\`.
- **Scoped Enhanced Barriers, Lock-Free Host Overdrive & `Disable Local Exposure`:** Tightly scoped Enhanced Buffer & RT UAV barriers, EcoQoS disabled by default for crackle-free audio, lock-free `HostHeap` fast path, 3-level 64 KiB `PageBits` radix table, thread-local `titleviews` span cache, hardened read-only `mods\vfs\data\ttdb\*.ttpf` shadowing, and opt-in `Disable Local Exposure` in `F1 → Graphics`.

---

## Flagship Highlights (`v2.6.x`)

### 1. Pass 11 — Memory & Residency 2.0
- **`uma_reclaim` DDR5 Reclamation:** Reclaims **`-440 to -960 MB`** of redundant host system RAM once textures and geometry settle into dedicated VRAM.
- **`2.6×` Bidirectional RAGE Streaming Pool:** Expands the streaming pool from **`6.2 GB → 16.4 GB`** on high-VRAM GPUs — automatically tiered across **8–32 GB VRAM** cards so 8–16 GB GPUs stay completely safe while 24–32 GB GPUs crush pop-in.
- **Zero-`SHARED` ReBAR Staging (`-39–45%`):** Moves eligible transient transfers out of `SHARED` system memory straight into lock-free ReBAR `GPU_UPLOAD` memory, with clean automatic fallback on non-ReBAR GPUs.
- **Agility `1.621` `TIGHT_ALIGNMENT` Tier 1 & Compacted GDDR7 BLAS Vault (`-179–191 MB`):** Tightly aligned GPU placements plus a persistent compacted BLAS vault and distant wind-foliage refit decimation to reclaim VRAM and cut RT rebuild churn.

### 2. Official-Grade Rockstar PC Native KB+M Controls & World-First Live Zero-Restart 6-Context Scaleform Prompts
- **True Rockstar PC Control Scheme (Default ON):** RDR2 PC on-foot feel, **`RMB` unarmed lock-on** (`E`/`F`/`R`/`Q`), visible centered window-clipped **`Tab` radial wheel cursor** (`R` switch wheel, `Q`/`E` or Scroll cycle, `LMB`/`F`/`Space` toggle mask/hat/equip), **GTA V PC vehicle driving & pilot-seat aircraft** bindings, and native **PC menus** (`Enter`/`Esc`/`Q`/`E`) — powered by a dedicated `HWND_MESSAGE` raw-mouse thread (`0` drops @ 8 kHz) and uncapped 1:1 camera look.
- **Live Zero-Restart Scaleform GFx 4 Prompt Hooks (`34–126 µs`, `< 0.13 ms`):** **7 byte-verified Scaleform GFx 4 hooks** swap already-loaded HUD, menu, and radial wheel button prompts live with **zero restart**:
  - Instant **`Auto` KBM ↔ Xbox ↔ PlayStation** glyph hot-switching the moment you touch a key or stick.
  - Instant **`F1 → Controls`** live keybind refresh (`[LIVE]`, no `[RESTART]` required).
  - **6 true context-aware PC glyph profiles:** On-Foot, Menus & World Map (`[Q]`/`[E]` tabs), `Tab` Radial Wheel (`[R]` switch wheel), `RMB` Lock-On (`[E]`/`[F]`/`[R]`/`[Q]`), Vehicles, and Pilot-Seat Aircraft.

### 3. Pass 12A + 12B — Shader & GPU Breakthrough + World-First Live Hardware DXR 1.2 OMM
- **Shader Compiler 2.2:** Cuts **`-23,660` DXIL ops (`-6.66%`)**, reduces `heap_handles` by **`-51.9%`** and `annotate_handles` by **`-54.5%`**, with **`0` night fireflies** and NaN-safe lowering (`HOST_FLOAT=0x3F7`).
- **Selective Far-Cascade CSM Stagger:** Trims **`-727 to -844` shadow draws/frame** on distant cascades without degrading near-field shadow crispness.
- **Wave32 + FP16 Agility `1.621` `91 KB` LDS GI Resolve (`var-lds/`):** Dual-heap SM 6.6 `VariableGroupSharedLimits` screen-probe temporal resolve cutting GI resolve GPU time by **`-11.7%` to `-27.0%`**.
- **DLSS-RR `SpecularHitDistance` & Poisson Shadow Denoiser Bypass + TTDB Uplift:** Feeds cleaner hit-distance signals to DLSS Ray Reconstruction (`nvngx_dlssd.dll`), bypasses redundant Poisson passes where appropriate, and scales TTDB streaming budgets cleanly by GPU VRAM.
- **World-First Live Hardware DXR 1.2 `OC1_4_STATE` Opacity Micromaps (OMM) + Tier-0 `FORCE_OPAQUE`:** GPU-baked dual-heap (`1M`/`2M`) `OC1_4_STATE` micromaps achieving **`110k–290k` zero-rebake wind-foliage refit reuses** in just **`9–14 MB`** of VRAM — accelerating RT shaders by up to **`-10.7%`** with clean automatic **DXR 1.1 fallback** on RTX 20/30, AMD RDNA 2/3/3.5, Intel Arc, and Linux/Proton RADV.

### 4. Pass 13 — CPU & Submission Overdrive
- **`pegasus_coalesce 2.0` (`-60–62%` Command Lists/Frame):** Collapses D3D12 command-list submission overhead from **`93 → 37`** / **`86 → 33`** lists per frame.
- **Cross-Vendor Ring-3 `AMD-MWAITX` / `Intel-UMWAIT` Submit Sync:** Replaces hot spin/sleep jitter with hardware power-efficient Ring-3 wait instructions — slashing **`between lists` wait by `-72.5%`** and **`not yet sent` latency by `-81.4%`**, lifting Scene A from **`43.5 → 50.1 FPS` (`+15.2%`)** with **`0/9` `>33.3 ms` hitches**.
- **Opt-In `2 MiB` `MEM_LARGE_PAGES` & Wide-Core Scaling:** Unlocks **`10–12` title workers on 12C–24C CPUs** while preserving optimal 8C scheduling, adds **dual-CCD X3D & Intel hybrid P+E** background decompression core pinning, plus runtime-probed **`AVX2+BMI2` `BC1` BCPack (`1.25×` terrain)** and TLS **`zlib-rs`** streaming.

---

## Universal Multi-Hardware & Clean-Room Guarantee

- **100% Clean-Room Modular Engine (`0%` LarpCity, `0%` Darner):** **`477` clean modular GPU Rust files across `34` domain folders**, **`90` dual-heap HLSL replacement shaders**, and **`1,565` passing automated tests (`0` warnings)** — never a recycled `16,500`-line monolith.
- **Native `~1.62 MiB` Pure-Rust Direct2D Launcher (`pegasus-launcher.exe`, Zero WebView2):** Full 6-tab Obsidian & Gold GUI (Win32 + Direct2D + DirectWrite + WinHTTP) with lossless Quick Config, 1-Click PC Health & `nv-profile` Auto-Fix, Commit-Aware Shader Pre-Warmer, Backup-First SHA-256 Save/Mod Manager, Plain-English Crash Doctor, and strictly On-Demand GTAHub Updater + 1-Click DLSS Installer + Atomic Rollback (`0` background telemetry).
- **Multi-Hardware Portability Out of the Box:**
  - **NVIDIA RTX 20 / 30 / 40 / 50 (`1M` heap):** Hardware DXR 1.2 OMM on supported RTX GPUs with automatic DXR 1.1 fallback on RTX 20/30, opt-in Full RT, DLSS SR + Multi-FG (`2×–6×` HUD-less) + DLSS Ray Reconstruction (`310.9.16.0`), and boost-safe Reflex.
  - **AMD RDNA 2 / 3 / 3.5 / 4 (Windows & Linux/Proton RADV):** Native `heap-2097152` (`2M`) dual-heap shaders across all `90` replacements (including `var-lds/` & embedded `2M` OMM baker), `amdxc64` SEH PSO crash isolation, and `AMD-MWAITX` Ring-3 submit sync.
  - **Intel Core & Intel Arc:** Automatic **`10/10` Intel `CLZERO` static binary patching** (`0` VEH trap overhead), `Intel-UMWAIT` Ring-3 submit sync, hybrid P+E core pinning, and portable baseline `x86-64` binaries with runtime `CPUID` dispatch (`0` unguarded AVX2/AVX-512 instructions).
  - **8 GB VRAM Survival Kit & Pure Series X Defaults:** Automatic `< 10 GiB` VRAM survival tuning, pure Series X graphics/display defaults (`high_vram_resident = off`, automatic `< 20 GiB` safety lock), `100%` honest `1.0.2.1` graphics menu (6 unlocked real dials, BVH Extreme, 15 dead console stubs hidden), fixed shipping local-RT shadow rings (`Detour 7`), and crackle-free `TIME_CRITICAL` + MMCSS `"Pro Audio"` sound.

---

## Downloads & Quick Start (`v2.6.3`)

Portable builds are split into `< 50 MiB` archives for fast downloads — **download ONLY `core-win64-portable.zip` first** (the Launcher installs optional NVIDIA DLSS packs in 1 click with SHA-256 verification):

1. **Required (All GPUs — AMD, NVIDIA, Intel, Windows & Linux/Proton):** Download and extract **`PegasusVI-v2.6.3-core-win64-portable.zip`** (universal portable `x86-64` `pegasus-launcher.exe` + `bin\pegasus.exe`, Agility SDK `1.621.0`, `SDL3.dll`, VC++ runtime, docs, and all dual-heap `1M` + `heap-2097152` replacement shaders including `var-lds/` & `no-local-exposure/`).
2. **Optional (NVIDIA RTX — DLSS Super Resolution & Frame Generation `310.9.16.0`):** Extract **`PegasusVI-v2.6.3-optional-dlss-sr-fg.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlss.dll` + `nvngx_dlssg.dll`) — or install in 1 click from the launcher's **Updates** tab.
3. **Optional (NVIDIA RTX — DLSS Ray Reconstruction `310.9.16.0`):** Extract **`PegasusVI-v2.6.3-optional-dlss-rr.zip`** into the same PegasusVI folder (`bin\dlss\nvngx_dlssd.dll`) — or install in 1 click from the launcher's **Updates** tab.
4. **Optional (AMD FSR 3.1):** Drop user-supplied `amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, and `amd_fidelityfx_framegeneration_dx12.dll` into `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
5. Launch **`pegasus-launcher.exe`** (or run **`configure.cmd`** + **`play.cmd`** for CLI workflows), point it to your unpacked game directory (containing `game_scarlett_master.exe` and `.rpf` archives), run **PC Health → Auto-Fix** on NVIDIA GPUs to set the `2048 MiB` shader heap (`--mb 1024` on 8 GB cards), and click **Play**. Wait for the top pipeline compilation bar to reach 100% before pressing input.

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (unlocks mouse cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` → `Medium` → `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` → `Off` → `On`) |
| **`F10`** | Capture a 1-key **Black-Box Forensic Snapshot** (`4K PNG` + 1-frame GPU pass X-ray + intermediate targets + sanitized state/log) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout (`pegasus-launcher.exe` + `bin\pegasus.exe`), initial setup, Series S vs Series X profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, honest `1.0.2.1` graphics dials, High-VRAM Resident Mode, `PEGASUS_*` env vars, optional DLSS/FSR DLLs |
| **[Controls & Input](docs/controls.md)** | Rockstar PC Native KB+M bindings, live zero-restart 6-context Scaleform prompts, `controls.ini`, DualSense & XInput controllers |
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

# Build and run the full workspace test suite (1,565 tests)
.\build.ps1 -Test
```

The build script compiles both `pegasus.exe` and `pegasus-launcher.exe` with path-prefix remapping and stripped local PDB paths, compiles all `90` HLSL replacement shaders in `shaders/replace/` (both `1M` and `heap-2097152` `2M` variants plus `var-lds/`, `nvidia-od/`, `full-rt/`, and `counts/` builds) with `dxc.exe`, and stages `pegasus-launcher.exe` at `..\pegasus-public\` alongside `bin\pegasus.exe` and `bin\shader-replace\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is built upon the original **GPL-3.0-or-later VIctory** Xbox Series compatibility layer base combined with original clean-room **PegasusVI** engineering (Resident Mode 2.0, Rockstar PC Native KB+M & Live Zero-Restart 6-Context Scaleform Prompts, Shader Compiler 2.2 & Wave32/FP16 `91 KB` LDS GI Resolve, Live Hardware DXR 1.2 OMM, `pegasus_coalesce 2.0` & Ring-3 `AMD-MWAITX`/`Intel-UMWAIT` Sync, Pure-Rust Native Direct2D Launcher, local-RT shadow denoiser bug fix, Agility SDK `1.621.0`, honest `1.0.2.1` graphics engine, Universal PC Fortification, and `F1`/`F2` TrueType UI), together with permissive third-party libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib).

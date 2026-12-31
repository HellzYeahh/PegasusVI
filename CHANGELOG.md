# Changelog

All notable changes to **PegasusVI** are documented in this file.

---

## [v4.1.0] — 2026-12-31

### Native Engine Architecture & Stutter-Free Open-World Streaming
- **Next-Generation Native D3D12 Engine Core:** Introduced clean-room native resource tracking, direct hardware descriptor copies across `1M` (`NVIDIA` / `Intel Arc`) and `2M` (`AMD`) heaps, zero-replay direct command recording on heavy draw lists, pooled GPU upload staging, and asynchronous off-thread host memory reclamation — slashing CPU frame preparation overhead, eliminating drive-time upload stalls, and keeping frametimes rock-solid at high speed.
- **Adaptive Predictive Pipeline Warmer:** Rebuilt background pipeline warming to run silently and adaptively across all target framerates (`PS5 Pro`, `High`, `Ultra`, and `4K`), warming cached pipelines ahead of open-world driving with zero dropped draws, zero shader-compiler contention, and dramatically smoother highway & city traversal.
- **Zero-Bake GPU Compute Texture Detiling (`0 GB` Extra Disk):** Added cross-vendor GPU compute texture unscrambling out of the box so every player — NVIDIA, AMD, Intel Arc, and Steam Deck/Proton — enjoys crisp streaming with zero extra disk usage, while preserving optional DirectStorage `1.4.0` pre-baked texture and geometry packs for maximum NVMe-to-VRAM speed.

### `Compiler 6.1`, Native RT Shaders & Opt-In Multi-Bounce RT Overdrive
- **`Compiler 6.1` Clean-Room Shader Optimizer:** Upgraded the dual-heap (`1M` Wave32 + `2M` Wave64) shader compiler with tighter code generation, cross-vendor driver safety guards, and 100% native translation of the remaining standalone ray-traced local-shadow shaders — cutting active GPU frame time cleanly across NVIDIA, AMD, and Intel GPUs.
- **Opt-In Multi-Bounce RT Overdrive (`F1 → Lighting / Ray Tracing`):** Added an optional clean-room multi-bounce ray-traced diffuse global illumination mode (`Off` by default, zero cost when disabled) with spatiotemporal stabilization that feeds directly into the title's native temporal resolver and Ray Reconstruction.

### CPU Acceleration, 8 GB VRAM Survival & High-FPS Polish
- **Portable Runtime-Dispatched CPU SIMD & Hybrid Scheduling:** Added clean-room runtime-probed `AVX-512` / `AVX2` / scalar CPU offloads for heavy visibility and ray-tracing gather workloads, unlocked non-hyperthreaded hybrid CPUs (Intel Core Ultra `225F`/`245K`/`265K`/`285K` — credit **`@MAlexC`**), eliminated hot-path thread spin/lock storms across frame pacing, audio, input, and storage, and added high-FPS title stability fixes + expanded runtime crash shields.
- **8 GB VRAM Survival v2 & `D3D12_DEBUG=1` Zero-Error Hardening:** Overhauled low-VRAM (`< 10 GiB`) block sizing, warm slab retention, kept-mip floor hysteresis, and pressure-transition safety (eliminating 8 GB VRAM thrash and transition stalls while preserving full texture detail), fixed ray-tracing Opacity Micromap lifetime & summary polling, and verified **zero D3D12 Debug Layer errors** across `Series X`, `PS5 Pro`, and `AnvilSim 8 GB`.
- **Golden Hour Launcher Safety & Native Prepare Polish:** Added free-disk-space guards on **Native Render Bake** confirmation, live geometry pack readiness detection, integrity verification exit checks, and full 7-language localization across all new `v4.1.0` controls.

---

## [v3.7.0] — 2026-12-28

### Golden Hour Launcher Edition
- **Ground-Up Animated Golden Hour Home:** Reworked the native pure-Rust Direct2D launcher with an animated Vice City skyline, glowing Pegasus sunrise backdrop, shimmering ocean reflections, and a unified 4-card quick settings dock (**Graphics preset**, **Upscaling**, **Frame generation**, **All options**).
- **Instant Startup & Fluid `120 FPS` Navigation:** Draws the first prepared frame before window reveal and defers non-blocking hardware/health checks off startup for near-instant launch and butter-smooth frame-paced tab and modal transitions across **Play**, **PC check**, **Prepare game**, **Saves & mods**, **Diagnostics**, **Crash help**, and **Updates**.

### Optional Native Render Bake & DirectStorage `1.4.0` GPU Streaming
- **1-Click `Native Render Bake` (`Play` & `Easy Setup`):** Added an optional native PC texture pack baker accessible directly from **Play** and **Easy Setup**, complete with an automatic confirmation modal displaying estimated disk size, remaining packs, free disk space, and the optimal codec for your machine — while preserving zero-bake instant play as the default.
- **1-Click Microsoft DirectStorage `1.4.0` Installer & Cross-Vendor Codecs:** Added SHA-256-verified 1-click DirectStorage `1.4.0` installation inside **Prepare game** for GPU-accelerated `Zstd` / `GDeflate` NVMe-to-VRAM streaming, paired with automatic cross-vendor `Zlib` / ReBAR fallback, resumable crash-safe baking, integrity verification, and persistent custom pack directory support with zero modification to retail game files.

### `Compiler 5.0` & Full 6-Subsystem Engine Modernization
- **`Compiler 5.0` Clean-Room Shader Optimizer:** Upgraded the native shader compiler across both `1M` Wave32 and `2M` Wave64 heaps to reduce redundant math, loop uniform loads, and branch/select overhead for higher native FPS and faster shader compilation.
- **Complete Core Runtime Modernization:** Modernized all six core legacy engine subsystems end-to-end — host queue submission & lock topology, per-draw coalescing & view-binding hot loops (eliminating location-specific FPS dips), unified framegraph & GPU barrier tracking with redundant transition pruning, and zero-allocation SIMD-accelerated GPU readback & copyback pipelines.

---

## [v3.6.2] — 2026-12-26

### Native PE Mode, Smart Prewarm & Ultra-Low-Latency Pacing
- **Non-Destructive Native PE Mode (`bin\pegasus_runtime.dll`):** Runs the title natively on Windows with zero modification to retail game files, delivering faster startup and lower per-frame overhead automatically whenever `pegasus_runtime.dll` is present beside `pegasus.exe`, with instant `--classic-loader` fallback anytime.
- **Smart Prewarm, Instant Full-Shader Pack & `1 ms` Cold PSO Budget:** Upgrades **Prepare Game** with an instant memory-mapped dual-heap shader pack, **Smart Prewarm** prioritizing active shaders for rapid startup, resilient single-recipe skip handling, and a hard `1 ms` per-frame cold graphics pipeline wait budget that prevents mid-drive shader compile stutters.
- **Butter-Smooth Reflex Boost Pacing, Auto-Monitor VRR & Live Hardware `PC LATENCY`:** Pairs synchronized NVIDIA Reflex On + Boost pacing with automatic native monitor resolution matching (`1080p` / `1440p` / `4K` / Ultrawide) for instant Direct-Flip VRR, adaptive swap-chain headroom for non-tearing / supersampled displays, live driver-measured **`PC LATENCY (REFLEX)`** telemetry on NVIDIA (plus accurate cross-vendor latency estimates on AMD and Intel), automatic Frame Generation pause in menus, and unfocused `30 FPS` power saving.

### Memory Efficiency & Lock-Free CPU Core
- **Dramatic RAM & VRAM Footprint Reduction:** Adds safe lazy memory commitment, GPU-fenced host RAM reclamation, static Ray Tracing compaction, proactive idle VRAM slack trimming, sparse texture-heap compaction, asynchronous game saves and audio DSP, and a unified async timer wheel.
- **Lock-Free CPU, High-Draw `LOD 4x` Headroom & Submission Core:** Eliminates sudden downtown and bridge CPU FPS drops in dense high-draw scenes (`LOD 4x`) through RAM-scaled transient rendering capacity and pressure-aware worker scheduling, alongside lock-free region lookups, thread-local shadow caches, 4-way striped descriptor heaps, batched descriptor copies, pooled mip streaming buffers, smooth memory-pressure backoff, unlock-before-wake scheduling, phase-aware synchronization, and cooperative multi-CCD/hybrid CPU placement.

### Visual Breakthroughs, `Compiler 4.1` & Cross-Vendor Hardening
- **`LOD 4x` Clarity, `PC Ultra` Streaming & Native Mip Fidelity:** Restores full native upscaled texture sharpness, persists custom `LOD` scales up to `4x` across save loads, adds an opt-in **PC Ultra** streaming bundle, live **`16x` Anisotropic Filtering**, live **Texture Mip Bias**, **Full-Rate Distant RT Shadows**, opt-in **Standalone RT Ambient Occlusion**, High-Res `4096` CSM shadow stability & VRAM savings, 4K/Ultrawide `GI Ultra` hardening, `203`-nit HDR10 with selectable tone mapping, and `5` zero-cost post-processing toggles — while keeping pure Xbox Series X, Series S (including native Series S upscaling), and PS5 Pro defaults untouched.
- **`Compiler 4.1`, DLSS-RR 2.0 Guides & Intel Arc B580 Hardening:** Adds Wave32 mesh shader optimization, upgraded Ray Reconstruction 2.0 denoiser guides, Windows 10 + 11 ReBAR support, `4` automatic runtime stability shields, and dedicated **Intel Arc Alchemist & Battlemage (B580)** hang and diagnostics fixes (credit **`@parMaster`**).

### `F1` Menu Overhaul, `PegasusVI Inquisitor` & Packaging
- **First-Class `F1` Menu & `Mini` `F2` HUD:** Adds **`Exit Game [F4]`**, **`Hold Space to peek`**, **`Simple / Advanced`** view mode, per-row live/restart badges, pending-restart banner, **`Export Preset`**, and a compact **`Mini` `F2` HUD** localized across all `7` languages (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).
- **`PegasusVI Inquisitor` & Launcher `Diagnostics` Command Deck:** Adds an opt-in (`default OFF`) live anomaly watchdog with calibrated high-impact alerting, zero-copy visual telemetry ring buffers, stack-walking profiler, and a dedicated Direct2D Launcher **Diagnostics** tab alongside `Augur Sentinel` and 1-click privacy-scrubbed verdict copying.
- **Updated Core Portable Bundle & SLSA Provenance:** Bundles `bin\pegasus_runtime.dll` alongside `bin\pegasus.exe` in the plug-and-play Core archive with full SLSA Build Provenance attestations and seamless atomic Launcher rollbacks.

---

## [v3.4.2] — 2026-12-25

### Reflection Quality & Upgrade Safety Hotfix
- **Smooth Non-RR Reflections Across All GPUs:** Fixed shimmering and grainy reflections when DLSS Ray Reconstruction is disabled — restoring smooth, console-accurate reflections across NVIDIA (non-RR), AMD Radeon, and Intel Arc GPUs on Xbox Series S, Xbox Series X, PS5 Pro, and full-res `GI Ultra`.
- **Automatic Stale-Shader Cleanup on Upgrade (`21` Native Shaders / `46` `.dxil` Variants):** Automatically prunes retired shader binaries during in-place upgrades via both the Launcher updater and runtime startup guard while keeping custom user mods intact.
- **Zero Cache Rebuild & Full DLSS-RR Parity:** Upgrades cleanly from `v3.4.1` with zero shader cache rebuild required and zero regression to DLSS Ray Reconstruction + Clean-Room Raw Reflections.

---

## [v3.4.1] — 2026-12-25

### Core Engine, Compiler 4.0 & Framegraph
- **`Compiler 4.0` Native Shader Optimizer (`37,864 / 37,864` Dual-Mode Validated):** Added our next-generation multi-stage clean-room shader optimizer across the entire game shader corpus in both NVIDIA Wave32 (`1M`) and AMD Wave64 (`2M`) modes (`-34%` CFG blocks, `-10%` peak register pressure), with automatic shader cache versioning.
- **`AegisDAG 2.0` & Engine Overdrive:** Added live GPU framegraph wave-packing and redundant barrier elimination, eliminated GPU submission bubbles, hardened barrier ordering, and further optimized hot native PC replacement shaders.
- **Next-Gen Hardware-Accelerated Descriptor Engine & Command Recording:** Replaced linear descriptor allocation with a massively faster hardware-accelerated bitset allocator across both `1M` and `2M` heaps, paired with streamlined low-allocation command-list submission.
- **Multi-CCD AMD X3D / Intel Hybrid P+E Topology & Opt-In Worker Scaling:** Added automatic OS CPU topology placement keeping critical game, render, and audio work on V-Cache / P-cores while routing background jobs to secondary CCDs / E-cores, plus opt-in extra CPU worker scaling.
- **Clean-Room Core Upgrades:** Rebuilt core shader disassembly (removing legacy third-party opcode tables) and accelerated texture decompression cleanly from scratch for smaller binaries and faster asset streaming.

### Visual Breakthroughs & Correctness Fixes
- **Cured `GI Ultra` (`24` Native Shaders / `52` `.dxil` Variants):** Unlocked full-resolution `GI Ultra` cleanly across all GPUs — eliminating blowout, blocky shadows, live-toggle instability, and motion smearing, backed by `3` new clean-room dual-heap (`1M` + `2M`) native PC shaders.
- **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) & Cascade Split Tuning:** Added clean-room High-Res CSM resolution overrides (`Stock` / `2048` / `3072` / `4096`) and cascade split tuning (`Stock` / `0.78` / `0.85`) preventing console low-resolution shadow downgrades.
- **Clean-Room Raw Reflections for DLSS Ray Reconstruction:** Feeds clean reflection data straight into DLSS Ray Reconstruction while avoiding double-denoised chrome and water blur (strictly no-op when Ray Reconstruction is off).
- **Purified `PS5 Pro` Preset & Stability Fixes:** Purified `PS5 Pro` with decoupled hair shadows and 3-tier `water_lighting`, retired broken legacy settings, and fixed shadow atlas flicker, blocky volumetric clouds, Ultra tree LOD pop-ins, nighttime lamp flicker, local shadow barrier crashes, and in-vehicle phone blackouts.

### Upscaling, `WarpForge v2`, Diagnostics & Launcher
- **Upscaler Modernization & `WarpForge v2`:** Cut Frame-Generation barrier overhead by over half, added `Spaced` Multi-FG pacing, hardened live FG ON/OFF toggling (`0x887A0001` eliminated), and introduced opt-in **`WarpForge v2`** clean-room HUD-less Frame Warp (`~0.45–1.95 ms` camera turn latency alongside `2x`–`6x` Multi-FG + HDR10).
- **`Augur Sentinel`, Enhanced `F10` / `Shift+F10` & Extended `F2` HUD:** Added opt-in `Augur Sentinel` live visual anomaly & crash blackbox recorder (default OFF), enhanced `F10` snapshots (including High-Res CSM + nighttime preview + `Shift+F10` anomaly marking), and Extended `F2` 6-stage pipeline latency bars + NVIDIA shader-heap telemetry.
- **Launcher, CDN & Multi-Vendor Polish:** Hardened mirror CDN redirects with automatic GitHub Releases fallback, added AMD FSR4 Crash Doctor diagnostics, added an opt-in hardware `ray_tracing` toggle, overhauled Crash Doctor history management, and updated all `7` locales (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).

### Credits
- Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, cross-hardware diagnostics, and feedback.

---

## [v3.2.0] — 2026-12-23

### Performance & Architecture
- **RAGE CPU & LPT Subrender Liberation:** Fixed OS thread priority inversion across render, submit, and audio threads; replaced hot spin-waits with `MWAITX` / `UMWAIT`; fixed `reflex=default` queue starvation; added a deadlock-free Longest-Processing-Time (LPT) subrender scheduler (`subrender_sched.rs`); overlapped early `DeferredClose` command-list replay; reduced `draw::bind` and descriptor CPU overhead; and fixed an allocator prefetch race, stale TLAS keeps, and RAGE thread-marker TLS checks.
- **Shader Compiler 3.x & `4` New Clean-Room Dual-Heap Shaders (`21` Shaders / `48` `.dxil` Variants):**
  - Added `4` Wave32/Wave64-portable SM 6.6 dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders: `02384a60fda6f2d0` (`CS_DefragHeap_ComputeRelocations`), `240cb516c1af0bc3` (`CS_ShadowRenderTiledMiscHair`), `2620618869072a85` (`CS_RTConstantCostShadowsTileClassificationNormalCones`), and `31d703207b51549a` (`CS_ShadowRenderTiledMiscAlpha`).
  - Added Compiler 3.x occupancy, bounds, bitcast, and compute `CBV8` optimization passes (including `retype_typed_loads` aliasing fix).
  - Added a surgical fullscreen 16:9 Bink2 FMV gate (`131` clips) with clean default behavior.
- **Silk Road Dedicated `present_queue` Async Frame-Generation Pacer:** Moved Frame-Generation pacing onto a dedicated `present_queue` worker with cooperative `+1` streaming tier and commit-dip mip residency protection.
- **Async RT Plug-In PSO Compilation:** Moved `fg_rt_water` and `fg_rt_lights` compute PSO variant compilation onto background worker threads (`AsyncVariantSlot`), eliminating the multi-second main-thread stall on toggle (`0 ms` render-thread block).

### Visuals & Correctness Hardening
- **Wave32 Intra-Wave LDS Barrier Synthesis:** Synthesized DXIL `dx.op.barrier(80, 9)` for single-wave Wave32 compute shaders (`group <= 32`, `lds > 0`, `s_barrier == 0`), fixing NVIDIA Independent Thread Scheduling (ITS) LDS races in volumetric clouds, shadows, and global illumination.
- **Daylight Shadow Block Fix:** Eliminated `16×16` directional shadow block artifacts in tiled misc shaders.
- **Four-Gate Correctness Hardening:**
  - Enforced unconditional pipeline compilation waits (eliminating half-drawn startup/streaming frames).
  - Removed the default AMD glass-prepass pipeline skip (`cad3ecfdcdcf2a7d`).
  - Switched to cooperative present waits with zero forced presents.
  - Removed artificial compute/pixel shader loop caps (`DEFAULT_LOOP_LIMIT=0`), widened guarded `v_readfirstlane_b32` inner loops in split Wave64-on-Wave32 shaders to prevent inactive-lane TDR hangs, and fixed 3D/indirect `DispatchMeshX`.
  - Aligned default upscaler render scale to Rockstar's exact `2/3` console ratio (`720p` on Series S / `1440p` on Series X).
- **2x Frame-Generation HUD-Less Snapshot Barrier Fix:** Restored `RENDER_TARGET` barrier layout on RTV0 in the pre-HUD snapshot (zero D3D12 Debug Layer `id=1334` errors).
- **Live `F1` Reset Eviction & `CS_SortRayTiles`:** Fixed live setting reset cache eviction and `CS_SortRayTiles` handling.

### UI, Launcher & Overlays
- **Zero-Drop Async `F1` / `F5` Menus & `50%` Default Translucency:** Moved `F1` Settings Menu and `F5` Cheat & Director Menu rasterization onto a zero-drop background worker with cached Pegasus crest rendering, reused `F5` scratch surface, and run-length HDR10 PQ packing; defaulted `menu_transparency` and `hud_transparency` to `50%` (`0%–70%` live).
- **Live `FT/50ms` Medium HUD Frametime Graph:** Added a live 160-frame `FT/50ms` frametime sparkline graph to the `F2` Medium Performance HUD.
- **Launcher 1:1 Console Preset Switcher:** Added true 1:1 **Xbox Series S / Xbox Series X / PlayStation 5 Pro** console preset switching in `pegasus-launcher.exe` with lossless `settings.ini` sync and hardened GPU/driver probes.

### Cross-Vendor Stability & Code Health
- **Live Frame-Generation Toggle Swap-Chain Fix (`0x887A0001`):** Added `dlssfg::release_for_swap_chain_recreate()`, dedicated unpinned presenter allocators, thread/reaper flushes, and deterministic Presenter COM back-buffer teardown order so live FG ON/OFF toggles never crash on swap-chain recreation.
- **Cross-Vendor `<= 10 GiB` VRAM & AMD `2M` Hardening:** Added `<= 10 GiB` swap-chain memory guard, 8/16 GB Series S slab halving, process-aware VRAM/RAM telemetry clamping, Resident Mode commit-spare hysteresis (eliminating false emergency eviction thrash on abundant RAM), device-lost wait guards, and offline AMD `2M` (`heap-2097152`) shader translation & heap tests.
- **Zero Clippy Warnings & Deterministic Parallel Tests:** Resolved all `514` workspace Clippy warnings to `0` (`MSRV 1.95`), serialized global emit host state across parallel `pegasus-shader` tests, and matched WARP backend reference output in native FP16 GPU tests.

### Credits
- Special thanks to **`Master-Variety3841`** and **`Marcoc2`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## [v3.1.1] — 2026-12-21
- **Display & HDR Two-Plane UI Fix (GH #2, `@Art3mis-Ghub`):** Fixed Xbox Series X|S HDR two-plane order reversal (`[UI, World]` vs SDR `[World, UI]`) on non-4K 16:9 resolutions (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`), UI-only frame drops, HDR10 swap-chain format preservation, concrete `_SRGB` SRV double-gamma, and stale resize state.
- **AMD RDNA 2 (`RX 6000`) RT Errata Protection & Atomic Crash Logging (GH #1, `@sl4y3r3343`):** Added exact PCI Device-ID RDNA 2 classifier (`PEGASUS_RDNA2_RT_SAFE=0|1`), deferred barrier flush before RT prep, compute-to-RT UAV barriers, `<= 4` serialized inline RT build/compaction chunking, `DEFAULT` UAV post-build staging, Tier-0 OMM atomic skip on RDNA 2, FSR 3.1.x FG version-tag fallback + `delta_ms` guard, and serialized `logs\crashes.log` writes.

---

## [v3.1.0] — 2026-12-21
- Fast-path `ExecuteIndirect` CPU recording diet, lock-free `kept_lately` resource cache, inline `CmdSigCache`, and D3D12-legal consecutive zero-work global barrier unioning & subsumption (`-27.5%` city frametime jitter).
- VRAM-first kept-mip residency, smoothed DLSS Frame Generation pacing, opaque `MegaIndirect` flush elision, and VRAM-tiered async RT superbatching.
- 1-click SHA-256 verified AMD FidelityFX SDK `v2.4.0` & Intel XeSS SDK `v3.0.2` installers in `pegasus-launcher.exe`, live `F2` HUD transparency, frosted left-panel UI, built-in toggleable `F5` Cheat & Director Menu (`mods\pegasus_trainer.dll`), `F3` Save & Restart, `100%` AMD Wave64 shader parity, `[SILENT_EXIT]` Crash Doctor, `Chronos` frame scheduler, and verifiable GitHub Actions SLSA Immutable Releases.

---

## [v3.0.1] — 2026-12-20
- Resolution scaling fixes, OneDrive cloud-placeholder resilience, hardened updater with GitHub Releases fallback and disk-streamed SHA-256 verification, and wave-agnostic GPU/shader updates.

---

## [v3.0.0] — 2026-12-20
- Native RDNA2 BVH4 &rarr; DXR 1.1/1.2 `RayQuery` & Triangle Positions Pool shader compiler (`31%–40%` RT speedup across all `59` console RT shaders), rewritten core subsystems, clean-room dual-heap shaders, First-Time Easy Setup, and offline **Prepare Game** via `bin\prepare.recipes`.

# Changelog

All notable changes to **PegasusVI** are documented in this file.

---

## [v3.4.1] — 2026-12-25

### Core Engine, Compiler 4.0 & Framegraph
- **`Compiler 4.0` Native Shader Optimizer (`37,864 / 37,864` Dual-Mode Validated):** Added a 4-stage clean-room DXIL IR optimizer (dominator GVN/LICM, live-range compression with BURR DAG register-pressure scheduling, CFG/algebraic folding with `0`-ULP powers-of-two `FMad` fusion, and SM 6.2 FP16 + wave-agnostic atomic reductions) reducing CFG blocks by `34%` and peak VGPRs by `10%` across all `19,051` shaders in Wave32-1M and Wave64-2M modes, with automatic shader ABI digest bumping.
- **`AegisDAG 2.0` & Engine Overdrive:** Added disjoint-UAV compute wave-packing and barrier dominance pruning, eliminated inter-ECL GPU bubbles with `ZeroWorkBarrierBatcher`, preserved cross-cache RAR and aliasing barrier ordering, and optimized hot Tier-S shaders (`b1eb5db3`, `c0782359`, `7c649c42`).
- **`1,840x` Faster `TZCNT`/`BLSR` Descriptor Allocator & Inline SoA `HeldArgs`:** Replaced linear descriptor scanning with a 2-level hardware `TZCNT`/`BLSR` bitset ring across `1M` and `2M` heaps, paired with 64-dword inline SoA `HeldArgs` and MRU command-list caches.
- **Multi-CCD AMD X3D / Intel Hybrid P+E Topology & Opt-In RAGE Worker Scaling:** Added OS CPU topology discovery and thread placement for title, render, audio, and background threads plus byte-verified opt-in RAGE `sysDependencyScheduler` Pool 0/1 worker scaling (`PEGASUS_RAGE_EXTRA_WORKERS`).
- **Clean-Room Core Upgrades:** Replaced generated Mesa/Valve opcode tables with an original `29.7 KB` `O(1)` GFX10 ISA catalog, moved DXBC/DXIL parsing to zero-copy slices, and implemented a compact SIMD AVX2/BMI2 BCPack decoder (`-64.1%` archive size, `+9–36%` faster).

### Visual Breakthroughs & Correctness Fixes
- **4-Part Cured `GI Ultra` (`24` Native Shaders / `52` `.dxil` Variants):** Patched degenerate Q3 `.data` vectors & `32 -> 16` tile size, cleared redundant full-res `SR_UPSCALE`, deduplicated aliased `SR_DESTROY` pointers for safe live toggling, and added `3` new dual-heap (`1M` + `2M`) SM 6.6 temporal resolve replacement shaders (`4031c6c05fa7ec48`, `71883e40620a567a`, `81c535cf85fd9fd5`).
- **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) & PSSM Lambda:** Added clean-room CSM resolution overrides (`Stock` / `2048` / `3072` / `4096`), PSSM cascade split lambda (`Stock` / `0.78` / `0.85`), and `OPTI_cascades_low_resolution` downgrade blocking.
- **Clean-Room Raw Reflections for DLSS Ray Reconstruction:** Captures raw pre-denoiser RT specular radiance, linear hit distance, and packed ray direction straight into DLSS Ray Reconstruction (`1M`/`2M` SM 6.6 + `cs_5_1` fallback) while suppressing redundant console denoisers (strict no-op when Ray Reconstruction is off).
- **Purified `PS5 Pro` Preset & Stability Fixes:** Purified `PS5 Pro` with decoupled hair shadows and 3-tier `water_lighting`, retired `disable_local_exposure`, and fixed `a7ea75e2` shadow atlas flicker, `022eb453` volumetric cloud overflow, Ultra tree LOD clamping, nighttime lamp flicker, `#1331` `local_shadow_mask` barrier crashes, and in-vehicle phone-draw blackouts.

### Upscaling, `WarpForge v2`, Diagnostics & Launcher
- **Upscaler Modernization & `WarpForge v2`:** Cut Frame-Generation barrier overhead by `54%`, added `Spaced` Multi-FG pacing, hardened live FG ON/OFF swap-chain recreation (`0x887A0001` eliminated), and added opt-in **`WarpForge v2`** clean-room HUD-less 3D spherical Frame Warp (`~0.45–1.95 ms` camera turn latency alongside `2x`–`6x` Multi-FG + HDR10 PQ).
- **`Augur Sentinel`, Enhanced `F10` / `Shift+F10` & Extended `F2` HUD:** Added opt-in `Augur Sentinel` live visual anomaly & blackbox recorder (default OFF), enhanced `F10` snapshots (`3072`/`4096` CSM + Reinhard nighttime preview + `Shift+F10` anomaly mark), and Extended `F2` 6-stage pipeline latency bars + NVIDIA shader-heap telemetry.
- **Launcher, CDN & Multi-Vendor Polish:** Allowlisted `lucia.st` CDN redirects with automatic GitHub Releases fallback, added AMD FSR4 ACO Crash Doctor diagnostics, added opt-in hardware `ray_tracing` toggle (`PEGASUS_RAY_TRACING=off`), overhauled Crash Doctor history management, and updated all `7` locales (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).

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

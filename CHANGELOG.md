# Changelog

All notable changes to **PegasusVI** are documented in this file.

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

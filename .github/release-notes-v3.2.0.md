# PegasusVI v3.2.0 — CPU/LPT Liberation, Compiler 3.x & 4 New Tier-S Shaders, Async FG Pacer, 1:1 Console Presets & Cross-Vendor Hardening

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`48` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## Highlights in `v3.2.0`

- **RAGE CPU & LPT Subrender Liberation:**
  - Fixed OS thread priority inversion across render, submit, and audio threads, lowered spin-wait overhead with `MWAITX` / `UMWAIT`, and fixed `reflex=default` queue starvation.
  - Added a deadlock-free Longest-Processing-Time (LPT) subrender scheduler (`subrender_sched.rs`), overlapped early `DeferredClose` command-list replay, reduced `draw::bind` / descriptor CPU overhead, and fixed an allocator prefetch race, stale TLAS keeps, and RAGE thread-marker TLS validation.
- **Shader Compiler 3.x & `4` New Clean-Room Dual-Heap Shaders (`21` Shaders / `48` `.dxil` Variants):**
  - Added `4` Wave32/Wave64-portable SM 6.6 dual-heap (`1M` NVIDIA + `2M` AMD/RADV) replacement shaders: `02384a60fda6f2d0` (`CS_DefragHeap_ComputeRelocations`), `240cb516c1af0bc3` (`CS_ShadowRenderTiledMiscHair`), `2620618869072a85` (`CS_RTConstantCostShadowsTileClassificationNormalCones`), and `31d703207b51549a` (`CS_ShadowRenderTiledMiscAlpha`).
  - Added Compiler 3.x occupancy, bounds, bitcast, and compute `CBV8` diet passes (with `retype_typed_loads` aliasing fix) plus a surgical fullscreen 16:9 Bink2 FMV gate (`131` clips).
- **Wave32 LDS Barrier Synthesis & Daylight Shadow Block Fix:**
  - Synthesized intra-wave DXIL barriers (`dx.op.barrier(80, 9)`) for single-wave Wave32 compute shaders (`group <= 32`, `lds > 0`, `s_barrier == 0`), fixing NVIDIA ITS LDS races in volumetric clouds, shadows, and GI; fixed live `F1` reset eviction and `CS_SortRayTiles`.
  - Eliminated daylight `16×16` directional shadow blocks in tiled misc shaders.
- **Silk Road Async Frame-Generation Pacer & Live `FT/50ms` Medium HUD Graph:**
  - Moved Frame-Generation pacing onto a dedicated `present_queue` async pacer with cooperative `+1` streaming tier and commit-dip mip residency guard.
  - Added a live 160-frame `FT/50ms` frametime sparkline graph to the `F2` Medium Performance HUD.
- **Zero-Drop Async `F1`/`F5` Overlays & `50%` Default Translucency:**
  - Moved `F1` Settings Menu and `F5` Cheat & Director Menu rasterization onto a zero-drop background worker with cached Pegasus crest rendering, reused `F5` scratch surface, and run-length HDR10 PQ packing (eliminating frame drops when opening menus).
  - Defaulted `menu_transparency` and `hud_transparency` to **`50%`** (`0%–70%` live in `F1 → Overlay` and Launcher **Play**).
- **Four-Gate Correctness Hardening & Exact `2/3` Console Default Scale:**
  - Enforced unconditional pipeline compilation waits, removed the default AMD glass-prepass pipeline skip (`cad3ecfdcdcf2a7d`), switched to cooperative present waits with zero forced presents, removed artificial shader loop caps (`DEFAULT_LOOP_LIMIT=0`), widened guarded `v_readfirstlane_b32` inner loops in split Wave64-on-Wave32 shaders to prevent inactive-lane TDR hangs, fixed 3D/indirect `DispatchMeshX`, and aligned default upscaler scale to Rockstar's exact `2/3` console ratio (`720p` Series S / `1440p` Series X).
- **Launcher 1:1 Console Preset Switcher:**
  - Added true 1:1 **Xbox Series S / Xbox Series X / PlayStation 5 Pro** console preset switching directly inside `pegasus-launcher.exe` with lossless `settings.ini` sync and hardened GPU/driver probing.
- **Cross-Vendor `<= 10 GiB` VRAM, AMD `2M` Heap & Live Stability Hardening:**
  - Added `<= 10 GiB` swap-chain memory protection, 8/16 GB Series S slab halving, process-aware VRAM/RAM telemetry clamping, and AMD `2M` (`heap-2097152`) offline translation & heap verification tests.
  - Restored `RENDER_TARGET` barrier layout in the `2x` Frame-Generation pre-HUD snapshot (zero D3D12 Debug Layer `id=1334` errors).
  - Fixed live Frame Generation ON/OFF swap-chain recreation (`0x887A0001` eliminated via `dlssfg::release_for_swap_chain_recreate()`, dedicated presenter allocators, and deterministic back-buffer teardown).
  - Relaxed Resident Mode commit-spare hysteresis on abundant RAM (eliminating false emergency eviction thrash) and moved `fg_rt_water`/`fg_rt_lights` variant PSO compilation onto async background workers (`0 ms` render-thread stall).
  - Guarded device-lost waits and cleaned all `514` workspace Clippy warnings to `0`.

---

## Credits

- Special thanks to **`Master-Variety3841`** and **`Marcoc2`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.2.0-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`48` `.dxil`s).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.2.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.2.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.2.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.2.0-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.2.0-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.2.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.2.0-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

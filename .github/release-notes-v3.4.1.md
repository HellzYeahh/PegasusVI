# PegasusVI v3.4.1 — Compiler 4.0, AegisDAG 2.0, WarpForge v2, 24 Native Shaders, Cured GI Ultra, High-Res CSM & Raw Reflections

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`24` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`52` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## Highlights in `v3.4.1`

### 1. Core Engine, Compiler 4.0 & GPU Framegraph
- **`Compiler 4.0` Native Shader Optimizer (`37,864 / 37,864` Dual-Mode Validated):** Four-stage clean-room DXIL IR optimization pipeline — dominator GVN & pressure-budgeted LICM, live-range compression with BURR DAG min-register-pressure scheduling, CFG/algebraic simplification with `0`-ULP powers-of-two `FMad` fusion, and SM 6.2 FP16 + wave-agnostic atomic reductions (`-34%` CFG blocks, `-10%` peak VGPRs across all `19,051` shaders in Wave32-1M and Wave64-2M modes). Automatically advances the static shader ABI digest so existing caches rebuild cleanly.
- **`AegisDAG 2.0` Live GPU Framegraph & Engine Overdrive:** Added disjoint-UAV compute wave-packing and barrier dominance pruning, eliminated inter-ECL GPU bubbles with `ZeroWorkBarrierBatcher`, fixed cross-cache read-after-read and aliasing barrier ordering, and optimized hot Tier-S replacement shaders (`b1eb5db3`, `c0782359`, `7c649c42`).
- **`1,840x` Faster Hardware `TZCNT`/`BLSR` Descriptor Allocator & Inline SoA `HeldArgs`:** Replaced linear descriptor slot scanning with a 2-level hardware `TZCNT`/`BLSR` bitset ring across both `1M` and `2M` heaps, paired with inline 64-dword SoA `HeldArgs` and MRU command-list caches.
- **Multi-CCD AMD X3D / Intel Hybrid P+E Topology & Opt-In RAGE Worker Scaling:** Places critical title, render, and audio threads onto V-Cache / P-core clusters while steering background decompression and I/O onto secondary CCDs / E-cores (without over-pinning submit FIFO workers), plus byte-verified opt-in RAGE `sysDependencyScheduler` Pool 0/1 worker scaling (`PEGASUS_RAGE_EXTRA_WORKERS`).

### 2. Visual Breakthroughs & Correctness Fixes (Strict Xbox Series X Stock Defaults)
- **4-Part Cured `GI Ultra` (`24` Native Shaders / `52` `.dxil` Variants):** Unlocked full-resolution `global_illumination_quality = ultra` cleanly across all GPUs by patching degenerate Q3 `.data` vectors & `32 -> 16` tile size, clearing redundant full-res `SR_UPSCALE`, deduplicating aliased `SR_DESTROY` pointers for crash-free live toggling, and adding `3` new dual-heap (`1M` + `2M`) SM 6.6 temporal resolve replacement shaders (`4031c6c05fa7ec48`, `71883e40620a567a`, `81c535cf85fd9fd5`).
- **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) & PSSM Cascade Lambda:** Added clean-room High-Res CSM resolution overrides (`Stock` / `2048` / `3072` / `4096`), PSSM cascade split lambda (`Stock` / `0.78` / `0.85`), and blocking of console `OPTI_cascades_low_resolution` downgrades.
- **Clean-Room Raw Reflections for DLSS Ray Reconstruction:** Captures RAGE's pre-denoiser RT specular radiance, linear `SpecularHitDistance`, and packed ray direction directly before console spatial/temporal denoisers overwrite them (`1M`/`2M` SM 6.6 + `cs_5_1` fallback), eliminating double-denoised chrome and water blur while remaining a strict no-op when Ray Reconstruction is off.
- **Purified `PS5 Pro` Preset & Live Visual Bug Fixes:**
  - Purified the `PS5 Pro` preset with decoupled hair shadows and 3-tier `water_lighting`, retiring obsolete always-off footgun settings (`disable_local_exposure`).
  - Fixed `a7ea75e2` shadow atlas flicker, `022eb453` volumetric cloud overflow, Ultra tree LOD clamping, nighttime lamp flicker, `#1331` `local_shadow_mask` barrier crashes, and in-vehicle phone-draw blackouts (`HostList` plane-pass state peek vs sole-consumer take + `plane_uav_used` gating).

### 3. Upscaler Modernization & Exclusive `WarpForge v2`
- **Upscaler & Multi-FG Modernization:** Batched legacy upscaler/FG transitions (`-54%` FG barriers), added `Spaced` Multi-FG pacing, modernized NVIDIA DLSS 4.5 / AMD FSR 4 / Intel XeSS 3 integration, and hardened live FG ON/OFF swap-chain recreation (`0x887A0001` eliminated).
- **Opt-In `WarpForge v2` Native HUD-Less Frame Warp:** Clean-room 3D spherical camera reprojection with an 8 kHz raw-mouse ring, 32-frame zero-tremor pose history, exact Multi-FG `2x`–`6x` interpolated slot poses, online `WorldToViewMatrix` auto-calibration, unwarped 4K UI, and full HDR10 PQ support (`~0.45–1.95 ms` camera turn latency alongside Multi-FG).

### 4. Diagnostics, Launcher Polish & Clean-Room Core Upgrades
- **`Augur Sentinel` & Enhanced `F10` / `F2` Diagnostics:** Added opt-in `Augur Sentinel` live visual anomaly & `CRASH_BLACKBOX.json` recorder (default OFF, zero overhead when off), enhanced `F10` forensic snapshots (supporting `3072`/`4096` CSM capture + nighttime Reinhard/log preview) with `Shift+F10` anomaly marking, and Extended `F2` HUD 6-stage pipeline latency bars + NVIDIA shader-heap telemetry.
- **Launcher, CDN & Multi-Vendor Hardening:** Allowlisted `lucia.st` CDN redirects with automatic GitHub Releases fallback when a mirror omits optional packs, added AMD FSR4 ACO Crash Doctor diagnostics (never offering NVIDIA heap fixes on AMD logs), added an opt-in `ray_tracing` master hardware DXR toggle (`PEGASUS_RAY_TRACING=off`), overhauled Crash Doctor with reparse-safe history clearing, and updated all `7` locales (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).
- **Clean-Room Core Upgrades:** Replaced generated Mesa/Valve opcode tables with an original `29.7 KB` `O(1)` GFX10 ISA catalog, moved DXBC/DXIL container parsing to zero-copy slices, and replaced BCPack decoding with a compact SIMD AVX2/BMI2 decoder (`-64.1%` table archive size, `+9–36%` faster).

---

## Credits

- Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.4.1-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `24` clean-room dual-heap shaders (`52` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.4.1-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.4.1-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.4.1-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.4.1-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.4.1-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.4.1-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.4.1-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

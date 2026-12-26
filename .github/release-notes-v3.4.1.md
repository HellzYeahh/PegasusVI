# PegasusVI v3.4.1 — Compiler 4.0, AegisDAG 2.0, WarpForge v2, 24 Native Shaders, Cured GI Ultra, High-Res CSM & Raw Reflections

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`24` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`52` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## Highlights in `v3.4.1`

### 1. Core Engine, Compiler 4.0 & GPU Framegraph
- **`Compiler 4.0` Native Shader Optimizer (`37,864 / 37,864` Dual-Mode Validated):** Next-generation multi-stage clean-room shader optimizer validated across the entire game shader corpus in both NVIDIA Wave32 (`1M`) and AMD Wave64 (`2M`) modes (`-34%` CFG blocks, `-10%` peak register pressure). Automatically advances the shader cache version so existing caches rebuild cleanly.
- **`AegisDAG 2.0` Live GPU Framegraph & Engine Overdrive:** Added GPU framegraph wave-packing and redundant barrier elimination, eliminated GPU submission bubbles, hardened cross-pass barrier ordering, and further optimized hot native PC replacement shaders.
- **Next-Gen Hardware-Accelerated Descriptor Engine & Command Recording:** Replaced linear descriptor allocation with a massively faster hardware-accelerated allocator across both `1M` and `2M` heaps, paired with streamlined low-allocation command-list submission.
- **Multi-CCD AMD X3D / Intel Hybrid P+E Topology & Opt-In Worker Scaling:** Keeps critical game, render, and audio threads on V-Cache / P-core clusters while routing background decompression and I/O onto secondary CCDs / E-cores, plus opt-in extra CPU worker scaling.

### 2. Visual Breakthroughs & Correctness Fixes (Strict Xbox Series X Stock Defaults)
- **Cured `GI Ultra` (`24` Native Shaders / `52` `.dxil` Variants):** Unlocked full-resolution `global_illumination_quality = ultra` cleanly across all GPUs — eliminating blowout, blocky shadows, live-toggle instability, and motion smearing, backed by `3` new clean-room dual-heap (`1M` + `2M`) native PC shaders.
- **High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) & Cascade Split Tuning:** Added clean-room High-Res CSM resolution overrides (`Stock` / `2048` / `3072` / `4096`) and cascade split tuning (`Stock` / `0.78` / `0.85`) preventing console low-resolution shadow downgrades.
- **Clean-Room Raw Reflections for DLSS Ray Reconstruction:** Feeds clean reflection data straight into DLSS Ray Reconstruction while avoiding double-denoised chrome and water blur, remaining a strict no-op when Ray Reconstruction is off.
- **Purified `PS5 Pro` Preset & Live Visual Bug Fixes:**
  - Purified the `PS5 Pro` preset with decoupled hair shadows and 3-tier `water_lighting`, retiring broken legacy settings.
  - Fixed shadow atlas flicker, blocky volumetric clouds, Ultra tree LOD pop-ins, nighttime lamp flicker, local shadow barrier crashes, and in-vehicle phone blackouts.

### 3. Upscaler Modernization & Exclusive `WarpForge v2`
- **Upscaler & Multi-FG Modernization:** Cut Frame-Generation barrier overhead by over half, added `Spaced` Multi-FG pacing, modernized NVIDIA DLSS 4.5 / AMD FSR 4 / Intel XeSS 3 integration, and hardened live FG ON/OFF toggling (`0x887A0001` eliminated).
- **Opt-In `WarpForge v2` Native HUD-Less Frame Warp:** Clean-room HUD-less Frame Warp delivering `~0.45–1.95 ms` camera turn latency *with* `2x`–`6x` Multi-FG active, crisp unwarped 4K UI, smooth tremor-free camera motion, and full HDR10 support.

### 4. Diagnostics, Launcher Polish & Clean-Room Core Upgrades
- **`Augur Sentinel` & Enhanced `F10` / `F2` Diagnostics:** Added opt-in `Augur Sentinel` live visual anomaly & crash blackbox recorder (default OFF, zero overhead when off), enhanced `F10` / `Shift+F10` forensic snapshots (including High-Res CSM capture and nighttime preview), and Extended `F2` HUD 6-stage pipeline latency bars + NVIDIA shader-heap telemetry.
- **Launcher, CDN & Multi-Vendor Hardening:** Hardened mirror CDN redirects with automatic GitHub Releases fallback when a mirror omits optional packs, added AMD FSR4 Crash Doctor diagnostics (never offering NVIDIA heap fixes on AMD logs), added an opt-in `ray_tracing` master hardware DXR toggle, overhauled Crash Doctor history clearing, and updated all `7` locales (`en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).
- **Clean-Room Core Upgrades:** Rebuilt core shader disassembly (removing legacy third-party opcode tables) and accelerated texture decompression cleanly from scratch for smaller binaries and faster asset streaming.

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

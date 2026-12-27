# PegasusVI v3.5.0 — Native PE Mode, Ultra-Low Latency, 8 GB RAM Diet, `LOD 4x` Clarity & Multi-Vendor Hardening

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`46` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## What's New in `v3.5.0`

- **Non-Destructive Native PE Mode (`bin\pegasus_runtime.dll`) & Smart Prewarm:** Runs your title natively on Windows with zero modification to retail game files, fast startup via **Smart Prewarm** and an instant memory-mapped full-shader pack, resilient **Prepare Game** handling, and instant `--classic-loader` fallback anytime.
- **Ultra-Low-Latency Frame Pacing & `1 ms` Cold Pipeline Cap:** Pairs native **NVIDIA Reflex On + Boost** minimum-queue pacing, 3-buffer tearing VRR presentation, automatic Frame Generation pause in menus, and unfocused `30 FPS` power saving with a hard **`1 ms` per-frame cold pipeline wait cap** eliminating mid-drive shader compile stutters.
- **Dramatic RAM & VRAM Efficiency Diet:** Introduces safe lazy memory commitment, GPU-fenced host RAM reclamation, static Ray Tracing BLAS compaction, proactive age-tiered VRAM trimming, sparse texture-heap compaction, asynchronous game saves & audio DSP, and a unified async timer engine.
- **Lock-Free CPU Core, Modernized Mip Streaming & Optional Project Hyperion:** Eliminates hot CPU lock contention with lock-free region lookups, thread-local shadow caches, 4-way striped descriptor heaps, batched descriptor copies, pooled mip buffers, unlock-before-wake scheduling, and cooperative multi-CCD/hybrid CPU placement — plus optional **Project Hyperion** GPU-accelerated texture pack streaming (`pegasus bake-packs`, zero-bake instant play preserved as default).
- **`LOD 4x` Clarity, `PC Ultra` Streaming & Visual/RT Breakthroughs:** Restores full native upscaled texture sharpness, persists custom `LOD` scales up to **`4x`** across save loads, adds an opt-in **`PC Ultra`** streaming bundle, live **`16x` Anisotropic Filtering**, live **Texture Mip Bias**, **Full-Rate Distant RT Shadows**, opt-in **Standalone RT Ambient Occlusion**, `4096` Cascaded Shadow Map stability & VRAM savings, 4K/Ultrawide `GI Ultra` hardening, `203`-nit HDR10 with selectable tone mapping, and `5` zero-cost post-processing toggles — while preserving pure Xbox Series X, Series S (including native Series S upscaling), and PS5 Pro defaults.
- **`Compiler 4.1`, DLSS-RR 2.0 Guides & Intel Arc B580 Hardening:** Adds Wave32 mesh shader optimization, upgraded Ray Reconstruction 2.0 denoiser guides, Windows 10 + 11 ReBAR support, `4` automatic runtime stability shields, and dedicated **Intel Arc Alchemist & Battlemage (B580)** stability and Crash Doctor fixes.
- **`F1` Menu UX Overhaul, `PegasusVI Inquisitor` & Launcher `Diagnostics` Tab:** Adds **`Exit Game [F4]`**, **`Hold Space to peek`**, **`Simple / Advanced`** view mode, per-row live/restart badges, pending-restart banner, **`Export Preset`**, compact **`Mini` `F2` HUD**, and the opt-in **`PegasusVI Inquisitor`** root-cause watchdog + Launcher **`Diagnostics`** Command Deck (default OFF).

---

## Credits

- Special thanks to **`@parMaster`** (Intel Arc B580 diagnostics & verification), **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.5.0-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.5.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.5.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.5.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.5.0-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.5.0-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.5.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.5.0-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

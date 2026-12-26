# PegasusVI v3.5.0 — Native PE Mode, Compiler 4.1, DLSS-RR 2.0 Guides & Stability Upgrades

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`46` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## What's New in `v3.5.0`

- **Non-Destructive Native PE Mode (`bin\pegasus_runtime.dll`):** Runs your title natively on Windows with zero modification to retail game files, delivering faster startup and lower per-frame overhead automatically out of the box, with instant `--classic-loader` fallback available anytime.
- **Direct Engine Pipeline, Lock-Free Draw State & Instant Memory-Mapped Shader Pack:** Eliminates hot CPU lock contention across draw submission and resource updates while upgrading **Prepare Game** with a dual-heap memory-mapped shader pack covering all game shaders for near-instant boots and zero in-world compile stutters.
- **`Compiler 4.1` Native Shader Optimizer:** Adds Wave32 mesh shader optimization and cross-vendor hardening across NVIDIA RTX, AMD Radeon RX 6000 / 7000 / 9000, Intel Arc, and Linux/Proton RADV.
- **DLSS Ray Reconstruction 2.0 Guides & Frame Generation Latency Lead Pacer:** Upgraded denoiser guides sharpen reflections on moving objects, clean up glass and water translucency, suppress fireflies, and prepare vendor-agnostic Ray Regeneration support — paired with a smarter Frame Generation Latency Lead Pacer for smoother frame delivery.
- **DirectStorage Request Coalescing & Smart VRAM Compaction:** Batches streaming reads and compacts texture memory intelligently to smooth traversal and reduce VRAM fragmentation.
- **4K / Ultrawide `GI Ultra` Hardening & `4` Runtime Stability Shields:** Eliminates high-resolution `GI Ultra` artifacts and live quality-downgrade glitches while adding four automatic runtime stability shields guarding against rare streaming and memory crashes.
- **Windows 10 ReBAR Support, Zero-Spin CPU Sync, Sharper High-Speed Mip Streaming & `5` Zero-Cost Post-Processing Toggles:** Extends ReBAR acceleration to Windows 10, cuts idle CPU spin overhead during GPU waits, adds opt-in **Upscaler Mip Scale** and **Fast-Drive Mip Pop-In Fix** for sharper textures at high speed, and introduces five zero-cost post-processing toggles (**CPU Vignette**, **Screen Dark Edges**, **Optical Lens Flare**, **Atmospheric Heat Haze**, and **Cutscene Letterbox Bars**) across all `7` languages — keeping pure Xbox Series X stock defaults untouched until enabled.

---

## Credits

- Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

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

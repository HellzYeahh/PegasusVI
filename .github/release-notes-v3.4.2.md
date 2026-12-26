# PegasusVI v3.4.2 — Smooth Non-RR Reflections Hotfix (All GPUs)

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`46` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## What's Fixed in `v3.4.2`

- **Smooth Non-RR Reflections Across All GPUs:** Fixed shimmering and grainy reflections when DLSS Ray Reconstruction is disabled — restoring smooth, console-accurate reflections across NVIDIA (non-RR), AMD Radeon, and Intel Arc GPUs on **Xbox Series S**, **Xbox Series X**, **PS5 Pro**, and full-res **`GI Ultra`**.
- **Automatic Stale-Shader Cleanup on Upgrade (`21` Native Shaders / `46` `.dxil` Variants):** Automatically prunes retired shader binaries during in-place upgrades (both inside the Launcher updater and at runtime startup) while keeping custom user mods untouched.
- **Zero Cache Rebuild From `v3.4.1` & Full DLSS-RR Parity:** Upgrades cleanly from `v3.4.1` without forcing a shader cache rebuild and with zero regression to DLSS Ray Reconstruction + Clean-Room Raw Reflections.

---

## Included From `v3.4.1`

- **`Compiler 4.0` & `AegisDAG 2.0`:** Next-generation clean-room shader optimizer (`37,864 / 37,864` dual-mode validated across NVIDIA Wave32 `1M` and AMD Wave64 `2M`), live GPU framegraph wave-packing and redundant barrier elimination, hardware-accelerated descriptor engine, and Multi-CCD AMD X3D / Intel hybrid P+E core placement.
- **Visual Upgrades Beyond Console (Pure Xbox Series X Stock Defaults):** Cured full-resolution **`GI Ultra`**, High-Res Cascaded Shadow Maps (`2048` / `3072` / `4096`) + cascade split tuning, Clean-Room Raw Reflections for DLSS Ray Reconstruction, purified `PS5 Pro` preset, two-plane native HDR10, and Ultrawide (`16:10`, `21:9`, `32:9`).
- **Upscaler Modernization, `WarpForge v2` & Diagnostics:** Faster Multi-FG (`2x`–`6x`) with `Spaced` pacing and hardened live toggling, opt-in **`WarpForge v2`** clean-room HUD-less Frame Warp (`~0.45–1.95 ms` camera turn latency alongside Multi-FG + HDR10), opt-in **`Augur Sentinel`** anomaly & crash blackbox diagnostics, enhanced `F10` / `Shift+F10` snapshots, Extended `F2` 6-stage pipeline latency HUD, and 7-language localization.

---

## Credits

- Special thanks to **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.4.2-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.4.2-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.4.2-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.4.2-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.4.2-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.4.2-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.4.2-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.4.2-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

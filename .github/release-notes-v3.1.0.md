# PegasusVI v3.1.0 — CPU/Barrier Overdrive, Smooth FG Pacing, Multi-Vendor 1-Click Launcher, Built-In F5 Menu, AMD Wave64 Parity & Verifiable SLSA Releases

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`17` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`40` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## Highlights in `v3.1.0`

- **Fast-Path `ExecuteIndirect` CPU Recording Diet & Redundant Global Barrier Pruning:**
  - Introduced a lock-free `kept_lately` resource cache, zero-`Arc` indirect argument resolution, inline `CmdSigCache`, full-epoch same-state bind fast-path, precomputed PSO hook metadata, and zero-alloc command-list replay scratch reuse (`PEGASUS_FAST_INDIRECT`, default ON).
  - Added D3D12-legal zero-work consecutive global barrier unioning and subsumption (`PEGASUS_PRUNE_REDUNDANT_BARRIERS`, default ON; `PEGASUS_EARLY_KICK` default OFF after bisect), cutting frametime jitter (`sd`) by **`-27.5%`** and boosting 1% lows on dense 8,400-draw city scenes with **`0`** D3D12 debug errors.
- **VRAM-First Kept-Mip Residency, Smooth DLSS Frame Generation Pacing & Async RT Superbatching:**
  - Switched kept-mip residency to a VRAM-first policy, eliminating the `0 MB` texture eviction storm under Windows commit pressure.
  - Smoothed DLSS Frame Generation pacing via Reflex + anchored present rescheduling + submit-ordered draw attribution (eliminating alternating `19↔46 ms` pacing sawtooth), added opaque `MegaIndirect` flush elision, and added VRAM-tiered async RT superbatching with batched TLAS snapshots.
- **Multi-Vendor 1-Click Launcher Packs & Live `F2` Stats Overlay Transparency:**
  - Added **1-click SHA-256 verified AMD FidelityFX SDK `v2.4.0` and Intel XeSS SDK `v3.0.2`** pack installers in `pegasus-launcher.exe` (**Easy Setup**, **PC Health**, and **Updates**) alongside plug-and-play Core **NVIDIA DLSS** detection.
  - Added live **Stats Overlay Transparency** (`[overlay] hud_transparency`, `0%–70%`) in `F1 → Overlay` and Launcher Tab 1 **Play** across Simple, Medium, and Extended `F2` Performance HUDs in both SDR and HDR10.
- **Adaptive `Chronos` Frame Scheduler & Clean-Room Shader Overhaul:**
  - Added the adaptive `Chronos` frame scheduler with 24-frame hysteresis, EMA smoothing, exit deadbands, and stall forensics for steadier frametimes under dense streaming and draw spikes.
  - Added two clean-room wave-portable projected decal compute shaders (`1f1fbd86` and `e4a9f58e`, delivering **`27×`–`61×`** projected decal speedups) and a structured clean-room rewrite of `65de113e23fa4fdd` (**`-93.3%`** branches) — expanding PegasusVI to **`17` clean-room dual-heap shaders (`40` `.dxil` variants)**.
- **Frosted Translucent Left-Panel UI & Launcher Polish:**
  - Reworked the in-game `F1` Settings Menu, `F2` Performance HUD, `F5` Cheat & Director Menu, and `pegasus-launcher.exe` with frosted translucent left-panel navigation, live transparency, the Pegasus crest header, and smooth motion polish.
- **Built-In Toggleable `F5` Cheat & Director Menu & `F3` Save & Restart:**
  - Bundled the open-source **`F5` Cheat & Director Menu** (`mods\pegasus_trainer.dll`) directly in Core with zero external injector and a 1-click ON/OFF toggle in `pegasus-launcher.exe` → **Mods & Saves** (automatically pausing XeSS Frame Generation while the menu is open).
  - Moved the `F1` Settings Menu **Save & Restart** shortcut to **`F3` / `Y`** so `F5` cleanly controls the built-in Cheat & Director Menu, alongside hardened trainer/runtime IPC and ABI boundaries.
- **AMD RDNA 2 Stability, `100%` Wave64 Shader Parity & `[SILENT_EXIT]` Crash Doctor:**
  - Fixed all **`4` Wave64 shader translation failures** for **`100%` Wave64 shader parity** on AMD GPUs.
  - Hardened AMD RDNA 2 world-load SEH and FSR crash paths, scrubbed local paths from diagnostics, and added `[SILENT_EXIT]` synthesis to **Crash Doctor** so unexpected non-zero exits are automatically recorded and explained.
- **Verifiable GitHub Actions CI, SLSA Build Provenance & Immutable Releases:**
  - Official releases are now built transparently from public source on GitHub Actions, validated against the full automated workspace test suite prior to packaging, signed with **SLSA Build Provenance attestations** (`actions/attest-build-provenance@v2`), and published atomically as **GitHub Immutable Releases**.
  - Every third-party redistributable DLL (Agility SDK `1.621.0`, SDL3 `3.4.20`, NVIDIA DLSS `v310.9.16`, AMD FidelityFX `v2.4.0`, Intel XeSS `v3.0.2`, and optional NVIDIA DLSS 5 NR `v310.8.0.0`) is fetched from its pinned official upstream URL and fail-closed verified by exact SHA-256 and Authenticode signature status via `scripts/package-release.ps1`.
- **Plug-and-Play Multi-Vendor Upscaler Packaging:**
  - **Core (`PegasusVI-v3.1.0-core-win64-portable.zip`, `< 100 MiB`)** now bundles verified official signed **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`) out of the box alongside `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, and all `40` `.dxil` shaders.
  - Separate optional packs ship for **NVIDIA DLSS SR + FG**, **NVIDIA DLSS RR** (maintaining 100% compatibility with `v3.0.x` launcher Easy Setup & Updates), **NVIDIA DLSS 5 Neural Rendering (`v310.8.0.0`)**, **AMD FidelityFX SDK `v2.4.0` (FSR 3.1/4 + FG)**, and **Intel XeSS SDK `v3.0.2` (SR + FG + XeLL)**.

---

## Credits

- Special thanks to **`Master-Variety3841`** for the security audit that inspired verifiable GitHub Actions CI builds, SLSA build provenance attestations (`gh attestation verify`), and GitHub Immutable Releases.
- Special thanks to **`Marcoc2`** for inspiring DLSS 5 Neural Rendering integration in PegasusVI.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.1.0-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `17` clean-room dual-heap shaders (`40` `.dxil`s).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.1.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.1.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.1.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.1.0-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.1.0-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.1.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.1.0-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

# PegasusVI v3.1.1 — HDR Two-Plane UI Fix, AMD RDNA 2 RT Errata Protection & Atomic Crash Logging

> **Open-source `GPL-3.0-or-later` verifiable release.** Built cleanly from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`), `bin\prepare.recipes`, DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`17` clean-room dual-heap (`1M` + `heap-2097152` `2M`) replacement shaders (`40` compiled `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, separate official **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** vendor packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

---

## Highlights in `v3.1.1`

- **Display & HDR Two-Plane UI Fix (GH #2, reported by `@Art3mis-Ghub`):**
  - Fixed Xbox Series X|S HDR two-plane order reversal (`[UI, World]` in HDR vs `[World, UI]` in SDR) on non-4K 16:9 resolutions (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`), resolving black startup screens, black main menu / loading screens, and missing pause-menu options.
  - Fixed UI-only frame drops with back-buffer clear and HDR10 swap-chain format preservation (eliminating monitor mode-bouncing), concrete `_SRGB` SRV double-gamma (`FLAG_SRC_LINEAR`), and stale swap-chain resize state.
- **AMD RDNA 2 (`RX 6000`) Hardware RT Build Errata Protection & Atomic Crash Logging (GH #1, reported by `@sl4y3r3343`):**
  - Added an exact PCI Device-ID GPU family classifier (`GpuFamily::AmdRdna2`, strictly scoped to RDNA 2 — zero overhead or behavior change on NVIDIA, Intel, RDNA 3, or RDNA 4; runtime override `PEGASUS_RDNA2_RT_SAFE=0|1`).
  - Flushes deferred title barriers before RT host prep, adds explicit UAV barriers between decode/position compute and `BuildRaytracingAccelerationStructure`, caps concurrent/batched RT builds and compactions to `<= 4` serialized inline on RDNA 2, moves RT post-build compacted-size writes off L0 system RAM onto zero-initialized `DEFAULT` UAV staging, and disables mid-RT Tier-0 OMM L0 UAV atomics on RDNA 2.
  - Added AMD FSR 3.1.x frame-generation version-tag fallback and `delta_ms` guard, and serialized multi-thread writes to `logs\crashes.log` (`CrashLogLockGuard`) to eliminate interleaved crash log entries.
- **Zero Shader Cache Invalidation:**
  - `SHADER_ABI` is unchanged from `v3.1.0` — existing `v3.1.0` shader caches carry over cleanly with zero recompilation.
- **Verification Summary:**
  - Clean D3D12 Debug Layer (`CORRUPTION=0`, `APP_ERR=0`) across `2560x1440` HDR10 startup, menus, gameplay, and pause menu, and under forced `PEGASUS_RDNA2_RT_SAFE=1` (`1,702` active RT frames).
  - Full automated workspace unit & WARP test suite (`2,272+` tests passing), verifiable GitHub Actions Immutable Release, and SLSA build provenance attestation (`gh attestation verify`).

---

## Credits

- Special thanks to **`@Art3mis-Ghub`** (GH #2) for reporting and re-testing the non-4K HDR10 UI plane bug.
- Special thanks to **`@sl4y3r3343`** (GH #1) for detailed RX 6900 XT diagnostic reports driving the RDNA 2 hardware RT errata protection and atomic crash logging.

---

## Release Archives

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.1.1-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `17` clean-room dual-heap shaders (`40` `.dxil`s).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.1.1-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.1.1-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.1.1-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.1.1-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.1.1-optional-dlss-rr.zip`** (already included inside Core).

---

## Verifying Official Releases (SLSA Provenance & SHA-256)

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.1.1-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.1.1-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

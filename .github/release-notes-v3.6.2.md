<p align="center">
  <img src="https://img.shields.io/badge/PegasusVI-v3.6.2-D4AF37?style=for-the-badge&labelColor=1A1614" alt="PegasusVI v3.6.2" />
  <img src="https://img.shields.io/badge/Frame_Pacing-Butter_Smooth_VRR-5AD29D?style=for-the-badge&labelColor=1A1614" alt="Butter Smooth VRR" />
  <img src="https://img.shields.io/badge/Latency-Hardware_Reflex_PC_Latency-6FB2F4?style=for-the-badge&labelColor=1A1614" alt="Hardware Reflex PC Latency" />
  <img src="https://img.shields.io/badge/Memory-8_GB_RAM_Diet-E8C56C?style=for-the-badge&labelColor=1A1614" alt="8 GB RAM Diet" />
  <img src="https://img.shields.io/badge/Provenance-SLSA_Immutable-2EA043?style=for-the-badge&labelColor=1A1614" alt="SLSA Immutable" />
</p>

# $\color{#D4AF37}{\textsf{\textbf{PegasusVI v3.6.2}}}$ — Butter-Smooth Frame Pacing, Huge Performance & Latency Upgrade, 8 GB RAM Diet & Image Stability Overhaul

> [!IMPORTANT]
> **Our biggest smoothness, responsiveness, and visual-clarity leap since `v3.0.0`.** Built 100% clean-room from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `2M`) native PC shaders (`46` `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, optional **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

| Pillar | What You Feel In-Game |
| :--- | :--- |
| **Smoothness & Zero Sawtooth** | Silky-flat frame pacing with Frame Generation & VRR, zero compile hitches (`1 ms` cold pipeline cap), and zero heavy driving micro-stutters |
| **Massive Latency Cut** | True **NVIDIA Reflex On + Boost** synchronization, automatic native monitor Direct-Flip VRR, and live hardware **`PC LATENCY (REFLEX)`** telemetry in the `F2` HUD |
| **Huge Performance & Memory Upgrade** | Non-destructive **Native PE Mode**, eliminated downtown/bridge high-draw `LOD 4x` CPU cliffs, lock-free CPU hot paths, **~8 GB RAM footprint**, compacted Ray Tracing VRAM, and proactive VRAM reclamation |
| **Image Stability & `LOD 4x` Clarity** | Razor-sharp upscaled textures, persistent **`LOD 4x`**, opt-in **`PC Ultra`** streaming, live **`16x` Aniso & Mip Bias**, `4096` CSM shadow stability, and hardened `GI Ultra` |
| **Next-Gen UX & Multi-Vendor Polish** | **`Exit Game [F4]`**, **`Hold Space to peek`**, `Simple / Advanced` `F1` menu, compact **`Mini` `F2` HUD**, **`PegasusVI Inquisitor`** diagnostics, and **Intel Arc B580** hardening |

---

## ⚡ $\color{#5AD29D}{\textsf{\textbf{Ultra-Low Latency, Butter-Smooth Pacing \& Automatic Native VRR}}}$

- **Zero-Sawtooth Frame Generation & Reflex On + Boost:** Tightly synchronized low-latency frame pacing across `2x–6x` Frame Generation and native rendering — cutting real input-to-photon latency dramatically while keeping GPU utilization pinned high with ruler-flat frame delivery.
- **Automatic Native Monitor Resolution & Direct-Flip VRR:** Automatically matches your display's physical resolution (`1080p`, `1440p`, `4K`, `16:10`, `21:9`, `32:9`) out of the box so Variable Refresh Rate (G-SYNC / FreeSync) and Direct Flip engage immediately — while keeping `4K` supersampling (`3840x2160`) and stock console output one click away in `F1 → Display`.
- **Adaptive Swap-Chain Headroom & Live Hardware `PC LATENCY` Readout:** Automatically pairs ultra-low-latency triple buffering on VRR displays with smooth extra headroom for non-tearing / supersampled displays, plus real driver-measured **`PC LATENCY (REFLEX)`** on NVIDIA GPUs and accurate cross-vendor latency estimates on AMD and Intel in the `F2` HUD.
- **Hard `1 ms` Cold Pipeline Cap & Smart Prewarm:** Prioritizes active shaders during startup and enforces a strict `1 ms` per-frame budget on background graphics pipeline compilation so driving into new neighborhoods stays hitch-free, alongside automatic Frame Generation pause in menus and `30 FPS` power saving while alt-tabbed.

---

## 🚀 $\color{#6FB2F4}{\textsf{\textbf{Huge Performance Upgrade, Native PE Mode \& 8 GB RAM Diet}}}$

- **Non-Destructive Native PE Mode (`bin\pegasus_runtime.dll`):** Runs your title natively on Windows with zero modification to retail game files, delivering faster boot times and lower per-frame CPU overhead automatically with instant `--classic-loader` fallback anytime.
- **Massive RAM & VRAM Efficiency Cut:** Safe lazy memory commitment, GPU-fenced host RAM reclamation, static Ray Tracing acceleration-structure compaction, proactive idle VRAM slack trimming, sparse texture-heap compaction, and off-thread game saves & audio DSP dramatically lower system RAM (`~8–9 GB`) and VRAM pressure across 8–32 GB GPUs.
- **High-Draw Downtown & Bridge CPU Cliff Fix (`LOD 4x` Scaling):** Expands per-frame transient rendering headroom proportionally to your system RAM and pairs it with pressure-aware worker scheduling so heavy city corridors and bridge crossings at `LOD 4x` stay smoothly GPU-driven instead of suddenly dropping below `30 FPS`.
- **Lock-Free CPU & Submission Overhaul:** Eliminates hot CPU lock contention, mid-frame GPU drain stalls, and abrupt memory-pressure downgrade cliffs across resource tracking, shadow lookups, striped descriptor heaps, texture mip streaming, and multi-CCD AMD X3D / Intel hybrid P+E core placement.
- **`Compiler 4.1`, Smart Prewarm & Resilient `Prepare Game`:** Adds Wave32 mesh shader optimization, an instant memory-mapped full-shader pack, and resilient handling in **Prepare Game** so a single stale local recipe never aborts a full pre-warm.

---

## ✨ $\color{#F2D27A}{\textsf{\textbf{Image Stability, LOD 4x Clarity \& Multi-Vendor Hardening}}}$

- **`LOD 4x` & Sharp Upscaled Textures:** Restores full native upscaled texture sharpness under DLSS, FSR, and XeSS, persists custom `LOD` scales up to **`4x`** across save loads, and unlocks an opt-in **`PC Ultra`** high-speed texture streaming bundle while keeping pure **Xbox Series X**, **Series S** (including native Series S upscaling), and **PS5 Pro** presets untouched.
- **Live Visual Controls & Ray Tracing Upgrades:** Live zero-restart **`16x` Anisotropic Filtering** and **Texture Mip Bias**, **Full-Rate Distant RT Shadows**, opt-in **Standalone RT Ambient Occlusion**, upgraded **DLSS Ray Reconstruction 2.0** denoiser guides, rock-solid `4096` Cascaded Shadow Maps with lower VRAM cost, 4K/Ultrawide **`GI Ultra`** hardening, `203`-nit HDR10 with selectable tone mapping, and **`5` zero-cost post-processing toggles**.
- **Cross-Vendor & Intel Arc B580 Hardening:** Adds Windows 10 + 11 ReBAR support, `4` automatic runtime crash shields, and dedicated **Intel Arc Alchemist & Battlemage (B580)** GPU stability and Crash Doctor fixes.

---

## 🎛️ $\color{#E8C56C}{\textsf{\textbf{First-Class F1 Menu UX, Mini HUD \& Diagnostics Command Deck}}}$

- **Upgraded 7-Language `F1` Settings Menu:** Adds a working **`Exit Game [F4]`** button with clean save/settings flush, **`Hold Space to peek`** live scene preview, **`Simple / Advanced`** mode toggle, tinted `• Live / • Resets frame / • Restart` row pills, pending-restart banner, **`Export Preset`**, and a clean new **`Mini` `F2` HUD** style.
- **`PegasusVI Inquisitor` & Launcher `Diagnostics` Tab (Opt-In, Default OFF):** Moves diagnostic tooling cleanly into a dedicated Direct2D Launcher **Diagnostics** tab with calibrated live anomaly detection, zero-copy visual telemetry buffers, stack-walking profiler, `Augur Sentinel`, and 1-click privacy-scrubbed report copying (`0` overhead when off).

> [!TIP]
> **Upgrading from `v3.4.x` or earlier?** Extract the Core archive over your PegasusVI folder (or use the Launcher's 1-click **Updates** tab). On 1440p and 1080p monitors, leaving **Display Resolution** on **Auto** now automatically unlocks native resolution + Direct-Flip VRR for maximum smoothness and lowest latency!

---

## 🏆 $\color{#D4AF37}{\textsf{\textbf{Credits}}}$

Special thanks to **`@parMaster`** (Intel Arc B580 diagnostics & verification), **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## 📦 $\color{#D4AF37}{\textsf{\textbf{Release Archives}}}$

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.6.2-core-win64-portable.zip`** — universal portable `x86-64` `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.6.2-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.6.2-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC Health / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.6.2-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.6.2-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.6.2-optional-dlss-rr.zip`** (already included inside Core).

---

## 🔐 $\color{#5AD29D}{\textsf{\textbf{Verifying Official Releases (SLSA Provenance \& SHA-256)}}}$

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.6.2-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.6.2-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

<p align="center">
  <img src="https://img.shields.io/badge/PegasusVI-v3.7.0-D4AF37?style=for-the-badge&labelColor=1A1614" alt="PegasusVI v3.7.0" />
  <img src="https://img.shields.io/badge/Launcher-Golden_Hour_Edition-F2D27A?style=for-the-badge&labelColor=1A1614" alt="Golden Hour Launcher" />
  <img src="https://img.shields.io/badge/Shaders-Compiler_5.0-6FB2F4?style=for-the-badge&labelColor=1A1614" alt="Compiler 5.0" />
  <img src="https://img.shields.io/badge/Textures-Native_Render_Bake_+_DirectStorage_1.4-5AD29D?style=for-the-badge&labelColor=1A1614" alt="Native Render Bake + DirectStorage 1.4" />
  <img src="https://img.shields.io/badge/Provenance-SLSA_Immutable-2EA043?style=for-the-badge&labelColor=1A1614" alt="SLSA Immutable" />
</p>

# $\color{#D4AF37}{\textsf{\textbf{PegasusVI v3.7.0}}}$ — Golden Hour Launcher Rework, Compiler 5.0, Native Render Bake + DirectStorage 1.4.0 & Full 6-Subsystem Engine Overhaul

> [!IMPORTANT]
> **Our biggest platform, shader, and streaming milestone since `v3.0.0`.** Built 100% clean-room from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `2M`) native PC shaders (`46` `.dxil` variants)**, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, optional **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

| Pillar | What You Feel In-Game & In-Launcher |
| :--- | :--- |
| **Golden Hour Launcher Edition** | Ground-up animated Vice City sunrise home screen, instant `~20 ms` first-frame startup, fluid `120 FPS` transitions, streamlined 4-card quick settings dock, and effortless navigation |
| **Native Render Bake + DirectStorage 1.4.0** | Optional 1-click PC texture baking right from **Play** or **Easy Setup** with GPU-accelerated **DirectStorage `1.4.0`** (`Zstd` / `GDeflate`) & cross-vendor `Zlib` streaming — while keeping zero-bake instant play default |
| **`Compiler 5.0` Shader Engine** | Next-generation clean-room shader compiler cutting GPU instructions, register pressure, and loop overhead across the entire title for higher native FPS on NVIDIA, AMD, and Intel GPUs |
| **Complete 6-Subsystem Engine Modernization** | All six core legacy runtime pillars modernized end-to-end — host queues, draw/view hot loops, unified GPU barriers, GPU readback/copyback, shader compilation, and native texture streaming |
| **Multi-Preset Stability & Zero-Regression Polish** | Proven across **Xbox Series X** stock, **Purified PS5 Pro**, and **PC Ultra `4x` LOD** with zero D3D12 errors, cured area-specific FPS dips, and zero modification to retail game files |

---

## 🌅 $\color{#F2D27A}{\textsf{\textbf{Golden Hour Launcher Edition + Instant Fluid Navigation}}}$

- **Animated Vice City Golden Hour Home:** Completely reworked native Direct2D **Play** experience featuring a glowing golden sun, animated Pegasus silhouette, Vice City skyline, shimmering water reflections, and crisp typography — running natively in pure Rust with zero WebView2 or browser bloat.
- **Instant Startup & Silky `120 FPS` Interactions:** Renders the first frame before window reveal and defers advisory hardware/health checks off the startup path so the launcher pops open instantaneously and glides smoothly between tabs, modals, and drawers.
- **Streamlined Quick Settings Dock & Clear Top Navigation:** Jump straight into **Graphics preset**, **Upscaling**, **Frame generation**, or **All options** from the unified 4-card dock on **Play**, alongside clean top navigation for **PC check**, **Prepare game**, **Saves & mods**, **Diagnostics**, **Crash help**, and **Updates**.

---

## ⚡ $\color{#5AD29D}{\textsf{\textbf{Native Render Bake + DirectStorage 1.4.0 GPU Streaming}}}$

- **Optional 1-Click `Native Render Bake` (Zero-Bake Instant Play Still Default):** Click the new gold **`Native Render Bake`** button directly on **Play** or inside **Easy Setup** to see an automatic **Confirm Bake** prompt displaying exact estimated disk usage, remaining packs, available disk space, and the best codec for your hardware — with full pause, cancel, resume, and integrity verification anytime.
- **1-Click Microsoft DirectStorage `1.4.0` Installer & Cross-Vendor Codecs:** Install official signed Microsoft **DirectStorage `1.4.0`** directly inside **Prepare game** with SHA-256 verification to stream baked native PC textures straight from NVMe into VRAM via GPU-accelerated `Zstd` or `GDeflate`, with seamless automatic cross-vendor `Zlib` & ReBAR fallback on every PC GPU.
- **Non-Destructive & Crash-Safe:** Retail game files are never modified, custom pack directories are supported and remembered across sessions, and every streamed texture mip is strictly synchronized and integrity-verified with zero pop-in stalls or black-surface artifacts.

---

## 🚀 $\color{#6FB2F4}{\textsf{\textbf{Compiler 5.0 + Complete 6-Subsystem Legacy Engine Overhaul}}}$

- **`Compiler 5.0` Next-Generation Shader Optimizer:** Upgrades our clean-room shader compiler across the entire retail shader corpus for both NVIDIA Wave32 (`1M`) and AMD/Intel Wave64 (`2M`) heaps — cutting redundant arithmetic, loop uniform fetches, and branch/select overhead for measurable native average and peak FPS gains with faster compilation throughput.
- **Streamlined Draw, Coalescing & View-Binding Hot Loops:** Modernized per-draw state batching, descriptor table filling, and slot reclamation on the heaviest city draw paths — boosting frame consistency and eliminating stubborn location-specific FPS dips.
- **Unified GPU Barrier, Submission & Readback Architecture:** Modernized host queue submission locks, unified framegraph barrier scheduling with redundant transition pruning and zero-overhead copy barriers, and overhauled GPU-to-CPU readback and copyback paths with SIMD-accelerated change scanning and lock-free fast exits.

---

## 🛡️ $\color{#E8C56C}{\textsf{\textbf{Upgrade Notes + Multi-Preset Verification}}}$

> [!TIP]
> **Upgrading from `v3.6.2` or earlier?**
> 1. Extract the Core archive over your PegasusVI folder (or use the Launcher's 1-click **Updates** tab).
> 2. Because **`Compiler 5.0`** upgrades the full shader pipeline for better performance, run **Prepare game** once (or let your first launch refresh your shader cache) to unlock the full speedup.
> 3. **Optional Native Render Bake:** Completely optional — you can play immediately without baking, or click **`Native Render Bake`** on **Play** anytime when you have ~60 GB of spare SSD space for ultra-fast native texture streaming.

---

## 🏆 $\color{#D4AF37}{\textsf{\textbf{Credits}}}$

Special thanks to **`@parMaster`** (Intel Arc B580 diagnostics & verification), **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## 📦 $\color{#D4AF37}{\textsf{\textbf{Release Archives}}}$

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v3.7.0-core-win64-portable.zip`** — universal portable `x86-64` **Golden Hour** `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v3.7.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC check / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v3.7.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC check / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v3.7.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v3.7.0-optional-dlss-sr-fg.zip`** and **`PegasusVI-v3.7.0-optional-dlss-rr.zip`** (already included inside Core).

---

## 🔐 $\color{#5AD29D}{\textsf{\textbf{Verifying Official Releases (SLSA Provenance + SHA-256)}}}$

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v3.7.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v3.7.0-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

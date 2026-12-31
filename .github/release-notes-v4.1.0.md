<p align="center">
  <img src="https://img.shields.io/badge/PegasusVI-v4.1.0-D4AF37?style=for-the-badge&labelColor=1A1614" alt="PegasusVI v4.1.0" />
  <img src="https://img.shields.io/badge/Engine-Native_D3D12_Core-F2D27A?style=for-the-badge&labelColor=1A1614" alt="Native D3D12 Core" />
  <img src="https://img.shields.io/badge/Shaders-Compiler_6.1-6FB2F4?style=for-the-badge&labelColor=1A1614" alt="Compiler 6.1" />
  <img src="https://img.shields.io/badge/Streaming-Zero--Bake_GPU_Detiler_+_Stutter--Free_PSOs-5AD29D?style=for-the-badge&labelColor=1A1614" alt="GPU Detiler + Stutter-Free PSOs" />
  <img src="https://img.shields.io/badge/Lighting-Opt--In_Multi--Bounce_RT_Overdrive-B18CFF?style=for-the-badge&labelColor=1A1614" alt="Multi-Bounce RT Overdrive" />
  <img src="https://img.shields.io/badge/Provenance-SLSA_Immutable-2EA043?style=for-the-badge&labelColor=1A1614" alt="SLSA Immutable" />
</p>

# $\color{#D4AF37}{\textsf{\textbf{PegasusVI v4.1.0}}}$ — Next-Gen Native D3D12 Engine, Compiler 6.1, Zero-Bake GPU Detiler, Stutter-Free Open-World Streaming + Opt-In Multi-Bounce RT Overdrive

> [!IMPORTANT]
> **Our biggest architectural leap since `v3.0.0`.** Built 100% clean-room from public source on GitHub Actions (`windows-latest`) with universal portable `x86-64` binaries (`pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`), DirectX 12 Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), **`21` clean-room dual-heap (`1M` + `2M`) native PC shaders (`46` `.dxil` variants)**, built-in GPU compute texture detiling & optional Multi-Bounce RT Overdrive, plug-and-play signed **NVIDIA DLSS `v310.9.16`** in Core, optional **AMD FidelityFX SDK `v2.4.0`** and **Intel XeSS SDK `v3.0.2`** packs, **SLSA Build Provenance attestations**, and **GitHub Immutable Releases**.

| Pillar | What You Feel In-Game + In-Launcher |
| :--- | :--- |
| **Native D3D12 Engine Core** | Direct hardware descriptor copies (`1M` & `2M`), zero-replay command recording on heavy draw lists, pooled GPU upload staging, and asynchronous off-thread host memory reclamation for higher native FPS and flatter frametimes |
| **Stutter-Free Open-World Driving** | Rebuilt adaptive predictive pipeline warmer silently primes cached pipelines across all framerates (`PS5 Pro`, `High`, `Ultra`, `4K`) with zero dropped draws — eliminating highway and city shader stalls |
| **`Compiler 6.1` + 100% Native RT Shaders** | Next-generation clean-room shader compiler cutting GPU frame time cleanly across NVIDIA Wave32 (`1M`) and AMD/Intel Wave64 (`2M`), with full native translation of all standalone RT local-shadow shaders |
| **Zero-Bake GPU Compute Texture Detiler** | Plays right out of the box with **`0 GB` extra disk space** using cross-vendor GPU compute texture unscrambling — alongside optional **DirectStorage `1.4.0`** native texture and geometry packs |
| **Opt-In Multi-Bounce RT Overdrive** | Optional clean-room multi-bounce ray-traced diffuse global illumination (`Off` by default, zero cost when disabled) integrated directly into the title's native temporal resolver and Ray Reconstruction |
| **8 GB VRAM Survival v2 + Hybrid CPU Liberation** | Overhauled `< 10 GiB` VRAM memory handling, unlocked non-HT Intel Core Ultra hybrid CPUs (`225F–285K`), runtime-dispatched `AVX-512` / `AVX2` / scalar CPU acceleration, high-FPS stability shields, and **zero D3D12 Debug Layer errors** |

---

## 🏎️ $\color{#5AD29D}{\textsf{\textbf{Stutter-Free Open-World Driving + Native D3D12 Seam Engine}}}$

- **Adaptive Predictive Pipeline Warmer (Zero Dropped Draws):** Completely overhauled background pipeline warming so it stays active across every performance tier (`PS5 Pro`, `High`, `Ultra`, and `4K`), yields cleanly during genuine frame spikes, prioritizes open-world mesh pipelines ahead of exploration, and pairs fading variants concurrently — dramatically cutting open-world highway driving hitches while keeping unconditional zero-drop pipeline correctness intact.
- **Native Resource Book, Direct Hardware Descriptors + Zero-Replay Commands:** Replaces heavy per-frame indirection with direct hardware descriptor copies across both `1M` (`NVIDIA` / `Intel Arc`) and `2M` (`AMD`) heaps, hierarchical invalidation, zero-replay direct command recording on dense draw lists, and pooled upload staging (`-94%` upload allocation churn during high-speed traversal).
- **Asynchronous Off-Thread Memory Reclamation:** Moves host memory reclamation off the main render thread so gigabytes of streamed assets recycle silently in the background with zero main-thread stalls.

---

## 🚀 $\color{#6FB2F4}{\textsf{\textbf{Compiler 6.1 + Zero-Bake GPU Detiler + Portable SIMD CPU Core}}}$

- **`Compiler 6.1` Clean-Room Shader Optimizer:** Delivers tighter code generation and cross-vendor driver safety guards across both NVIDIA Wave32 (`1M`) and AMD/Intel Wave64 (`2M`) heaps, reducing active GPU work cleanly across all presets — plus 100% native translation of the remaining standalone ray-traced local-shadow shaders.
- **Zero-Bake GPU Compute Texture Detiling (`0 GB` Extra Disk):** Unscrambles streamed textures directly on the GPU out of the box on NVIDIA, AMD, Intel Arc, and Linux/Proton RADV — while optional **Native Render Bake** (DirectStorage `1.4.0` textures + optional geometry packs) remains 1 click away in the Golden Hour Launcher for players who want maximum NVMe-to-VRAM streaming speed.
- **Portable Runtime-Dispatched CPU Acceleration + Hybrid CPU Unlock:** Adds runtime-probed `AVX-512` / `AVX2` / scalar CPU offloads for visibility and ray-tracing gather work, unlocks non-hyperthreaded Intel hybrid CPUs (`Core Ultra 225F / 245K / 265K / 285K`), cuts hot-path thread spin & storage lock contention, and expands high-FPS title stability shields.

---

## ✨ $\color{#B18CFF}{\textsf{\textbf{Opt-In Multi-Bounce RT Overdrive + 8 GB VRAM Survival v2}}}$

- **Opt-In Multi-Bounce RT Overdrive (`F1 → Lighting / Ray Tracing`):** Experience real multi-bounce ray-traced diffuse global illumination stabilized directly through the game's native temporal resolver and DLSS Ray Reconstruction (`Off` by default — zero performance impact unless enabled).
- **8 GB VRAM Survival v2 + Hardware Polish:** Halves low-VRAM (`< 10 GiB`) texture block sizing, retains warm slabs, adds smooth pressure hysteresis and deadlock-free transitions (keeping full console texture detail without OOM or eviction storms), hardens hardware DXR 1.2 Opacity Micromap lifetimes, and adds free-disk-space and geometry-pack readiness guards to the **Golden Hour** Launcher.

---

## 🛡️ $\color{#E8C56C}{\textsf{\textbf{Upgrade Notes + Multi-Preset Verification}}}$

> [!TIP]
> **Upgrading from `v3.7.0` or earlier?**
> 1. Extract the Core archive over your PegasusVI folder (or use the Launcher's 1-click **Updates** tab).
> 2. Because **`Compiler 6.1`** upgrades the full shader and pipeline format for higher GPU performance, run **Prepare game** once (or let your first launch refresh your shader cache) to unlock the full `v4.1.0` speedup and stutter-free predictive warming.
> 3. **Zero-Bake Instant Play Default:** GPU compute texture detiling works automatically with `0 GB` extra disk space. If you already baked `v3.7.0` DirectStorage texture packs, your existing packs work seamlessly with zero re-baking needed!
> 4. **Verified Zero-Error Across Hardware Presets:** Proven clean across **Xbox Series X Stock (`D3D12_DEBUG=1`: `0` errors)**, **Stock `PS5 Pro` + `1.25x` LOD** (both Native and `2x` Frame Generation), and **8 GB VRAM (`AnvilSim 8 GB`)**.

---

## 🏆 $\color{#D4AF37}{\textsf{\textbf{Credits}}}$

Special thanks to **`@MAlexC`** (RTX 5060 `8 GB` + Intel Core Ultra `225F` diagnostics & testing that drove our hybrid CPU & 8 GB VRAM breakthroughs), **`@parMaster`** (Intel Arc B580 diagnostics), **`LongjumpingRelease32`**, **`Master-Variety3841`**, **`Marcoc2`**, **`@Art3mis-Ghub`**, and **`@sl4y3r3343`** for community testing, verifiable release feedback, and cross-hardware diagnostics.

---

## 📦 $\color{#D4AF37}{\textsf{\textbf{Release Archives}}}$

1. **Required (All GPUs — Plug-and-Play Core, `< 100 MiB`):** **`PegasusVI-v4.1.0-core-win64-portable.zip`** — universal portable `x86-64` **Golden Hour** `pegasus-launcher.exe`, `bin\pegasus.exe`, `bin\pegasus_runtime.dll`, `mods\pegasus_trainer.dll`, `bin\prepare.recipes`, Agility SDK `1.621.0`, `SDL3.dll` (`3.4.20`), VC++ runtime, verified official **NVIDIA DLSS `v310.9.16`** (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`), docs, and all `21` clean-room dual-heap shaders (`46` `.dxil` variants).
2. **Optional (AMD Radeon — FidelityFX SDK `v2.4.0`):** **`PegasusVI-v4.1.0-optional-amd-fsr.zip`** (`bin\fsr\amd_fidelityfx_{loader,upscaler,framegeneration}_dx12.dll`) — 1-click install via Launcher **Easy Setup / PC check / Updates**, or extract into your PegasusVI root folder.
3. **Optional (Intel Arc / XeSS SDK `v3.0.2`):** **`PegasusVI-v4.1.0-optional-intel-xess.zip`** (`bin\xess\{libxell,libxess,libxess_fg}.dll`) — 1-click install via Launcher **Easy Setup / PC check / Updates**, or extract into your PegasusVI root folder.
4. **Optional (NVIDIA RTX — DLSS 5 Neural Rendering `v310.8.0.0`):** **`PegasusVI-v4.1.0-optional-dlss-nr.zip`** (`bin\dlss\nvngx_dlssnr.dll`) — extract into your PegasusVI root folder or install via Easy Setup / Updates.
5. **Optional Standalone NVIDIA DLSS Packs (`v3.0.x` Launcher Compatibility):** **`PegasusVI-v4.1.0-optional-dlss-sr-fg.zip`** and **`PegasusVI-v4.1.0-optional-dlss-rr.zip`** (already included inside Core).

---

## 🔐 $\color{#5AD29D}{\textsf{\textbf{Verifying Official Releases (SLSA Provenance + SHA-256)}}}$

Verify that any official archive or binary was built directly from this repository on GitHub Actions using the GitHub CLI:

```powershell
gh attestation verify PegasusVI-v4.1.0-core-win64-portable.zip --repo HellzYeahh/PegasusVI
```

Verify local archive SHA-256 digests against `SHA256SUMS.txt`:

```powershell
Get-FileHash -Algorithm SHA256 PegasusVI-v4.1.0-*.zip | Format-Table Hash, Path -AutoSize
```

---

## Checksums (SHA-256)

```text
<!-- SHA256SUMS -->
```

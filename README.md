<p align="center">
  <img src="assets/pegasus-logo.png" alt="PegasusVI Logo" width="220" />
</p>

<h1 align="center">PegasusVI</h1>

<p align="center">
  <strong>Native Windows D3D12/DXR Compatibility Layer &bull; Obsidian-Gold TrueType UI &bull; Hardware Async Compute</strong>
</p>

A native Windows D3D12 compatibility layer that runs a user-supplied Xbox Series title on PC.

PegasusVI is an open-source **GPL-3.0-or-later** fork building on **VIctory and Darner** foundations, extended with substantial PegasusVI optimizations including DirectX 12 Agility SDK `1.621.0`, Blackwell/Wave32 shader diet & fixes, RAGE AVX-512 hooks, an Obsidian-Gold `F1`/`F2` TrueType UI & telemetry HUD, and full PC Mouse & Keyboard support.

**v2.1.0 is a full rewrite of the Rust runtime.** The Rust code that came from the LarpCity fork has been replaced, module by module, with PegasusVI's own code: by the project's line-matching audit, 0.33% of the Rust lines (attributes, module declarations and names fixed by outside APIs, plus the shader translator's lowering code) still coincide with the old fork's text. The HLSL replacement shaders under `shaders/replace/` and the bundled third-party libraries are not part of the rewrite; the shader files that originate from LarpCity stay credited in [NOTICE](NOTICE).

**This repository contains no game files, code, or copyrighted assets.** You must supply your own legal copy of the game. PegasusVI is an independent open-source project and is not affiliated with or endorsed by any game developer, publisher, or console manufacturer.

---

## Highlights

- **Interactive Mouse-Driven Settings Menu (`F1`)** — Modern Obsidian & Gold modal UI with crisp anti-aliased TrueType typography (`Bahnschrift` + `Cascadia Mono`), five category tabs (`Display`, `Overlay`, `Graphics`, `Advanced`, `Controls`), interactive floating dropdown popups, single-click toggles, live click-to-rebind keyboard/mouse capture, mouse-wheel scrolling, full keyboard/gamepad navigation, zero `[LOCKED]` items even when launch environment overrides are active, and one-click **Save & Restart** (`F5` / `Y`) for startup-only options such as output resolution or `Profile Type` (`Series X` / `Series S`).
- **Performance Telemetry HUD (`F2` / `Shift+F2`)** — Three live modes (`Simple` horizontal telemetry pill, `Medium` compact card, `Extended` VRAM pool breakdown + rolling sparklines + host hardware summary) with asynchronous off-thread rasterization and ring-buffered upload (`pegasus-overlay`) so the Present thread never stalls, and zero overhead when hidden.
- **Modern Upscaling, Ray Reconstruction & HUD-less Frame Generation** — Drop-in support for NVIDIA DLSS (including live **CNN** Preset E / **Transformer** Preset M switching, **Native (DLAA)**, live fixed **Render resolution**, opt-in live **DLSS Ray Reconstruction** (`nvngx_dlssd.dll`) driven by the title's unpacked G-buffer with clean non-RTX fallback, and **2×–6×** multi-frame generation with automatic **HUD-less capture** via `PEGASUS_FG_HUDLESS`), AMD FSR, NVIDIA Reflex, post-upscale sharpening (NIS / RCAS), and live EV exposure adjustment.
- **Wave32 Shadows & Global Illumination Fixes** — Complete **`DROPPED: 0`** Wave32 shadow tile classification shader replacements restoring tiled sun and ray-traced shadow lists on NVIDIA 32-lane GPUs, automatic Blackwell `-Od` shadow sidecar workaround, and fixed `global_illumination_quality = ultra` 8-pixel stripes and glass speckles across all GPUs.
- **DirectX 12 Agility SDK `1.621.0` & GPU Pipeline Architecture** — Native single-plane depth UAVs (`D3D12_FEATURE_UAV_OF_DEPTH_STENCIL`, removing colour-twin copies), `ID3D12GraphicsCommandList12` batched async copies (`CopyBufferRegions` / `CopyTextureRegions` / `CopyResources`), `OPTIONS22` wide single-pass 1D dispatches, coalesced `ExecuteCommandLists` ahead layer submissions, RT & global barrier coalescing, D3D12 background shader recompilation stutter fix (`PEGASUS_D3D_BG_OPT`), NVIDIA fast-float / native FP16 / FTZ shader lowering (`PEGASUS_HOST_FLOAT`), and single-strip 4-vertex rect geometry.
- **CPU, Memory & Runtime Optimizations** — True hardware `D3D12_COMMAND_LIST_TYPE_COMPUTE` async queue (`PEGASUS_ASYNC_COMPUTE=1` or `F1` → `Advanced`, with `PEGASUS_ASYNC_COMPUTE_DIRECT=1` fallback), VEH-protected in-place `safecopy` eliminating `ReadProcessMemory` syscall storms, RAGE console `clwb` cache-writeback bypass and runtime-detected AVX-512 sphere culling & partitioned audio convolution, 64-shard global table locks, sharded lock-free heap-feed copy gate, cached warm pipeline manifests, 240 Hz+ DSC borderless fullscreen stability, and opt-in multi-worker async APU decoding (`PEGASUS_ASYNC_APU`).
- **Full PC Mouse & Keyboard + Controller Support** — True 1:1 Direct Raw Mouse camera (`PEGASUS_MOUSE_CAMERA=direct|stick`), native world map mouse (click waypoint, 1:1 drag pan, cursor-pivot wheel zoom), live in-game `F1 → Controls` key/mouse rebinding (`Mouse1..Mouse5`, `Modern PC` / `Classic PC` / `Custom` profiles, separate ADS sensitivity, opt-in walk key, unarmed LMB melee, 1-button Focus `LS+RS`, keyboard driving & 1.5 s vehicle camera auto-center), dynamic button prompts (`PEGASUS_PROMPTS=auto|pc|xbox|playstation`) matching your live `controls.ini` binds, native DualSense / DualShock 4 HID (USB & Bluetooth) with adaptive triggers, and XInput / SDL3 gamepads.
- **7-Language UI Localization** — English, Deutsch, Français, Polski, Türkçe, 简体中文, and 繁體中文 with automatic OS language detection.
- **Built-in Utilities** — `pegasus.exe nv-profile` (configures NVIDIA's driver shader heap via NVAPI), `pegasus.exe zip-logs` (sanitized bug-report archive), and `pegasus.exe config`.

---

## Quick Start

1. Download or build the PegasusVI release bundle (`pegasus-public\`).
2. Run **`configure.cmd`** and point it to your unpacked game directory (the folder containing `game_scarlett_master.exe` and the game's `.rpf` archives).
3. *(Optional, NVIDIA GPUs)* Configure the driver shader heap once from an **Administrator PowerShell** prompt to avoid `0x887A0005` Device Removed errors:
   ```powershell
   .\bin\pegasus.exe nv-profile --mb 2048
   ```
   *(Use `--mb 1024` on 8 GB VRAM GPUs.)*
4. *(Upscalers & Frame Generation)* The portable release bundle includes official signed NVIDIA DLSS / Ray Reconstruction / Frame Generation DLLs in `bin\dlss\` (`nvngx_dlss.dll`, `nvngx_dlssg.dll`, `nvngx_dlssd.dll`). AMD FSR 3.1 DLLs are optional — drop `amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll`, and `amd_fidelityfx_framegeneration_dx12.dll` into `bin\fsr\` (or set `PEGASUS_FSR_PATH`). *(Source checkouts contain no `.dll` binaries.)*
5. Launch **`play.cmd`**. Wait for the top pipeline compilation bar to reach 100% before pressing input.

---

## Hotkeys

| Key | Action |
|---|---|
| **`F1`** | Open / close the **PegasusVI Settings Menu** (unlocks mouse cursor automatically) |
| **`F2`** | Show / hide the **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD mode (`Simple` → `Medium` → `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Open / close the **PegasusVI Settings Menu** (`LB + RB + View` also works) |

---

## Documentation

| Guide | Topics |
|---|---|
| **[Quick Start](docs/quickstart.md)** | Folder layout, initial setup, Series S vs Series X profiles, save locations |
| **[Configuration](docs/configuration.md)** | `settings.ini`, `PEGASUS_*` environment variables, recommended GPU settings, optional DLSS/FSR DLLs |
| **[Controls & Input](docs/controls.md)** | Hotkeys, Raw Input Mouse & Keyboard, `controls.ini`, DualSense & XInput controllers |
| **[Troubleshooting](docs/troubleshooting.md)** | Common exit codes, NVIDIA shader heap, VRAM budgeting, `zip-logs` diagnostics |

---

## Building from Source

### Prerequisites

- Windows 10 / 11 (x64)
- Rust toolchain (`1.88+`, MSVC target `x86_64-pc-windows-msvc`)
- Visual Studio C++ Build Tools (MSVC linker & Windows SDK with `dxc.exe` and `rc.exe`)
- **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`): place the redistributable x64 `D3D12Core.dll` and `d3d12SDKLayers.dll` from `Microsoft.Direct3D.D3D12` `1.621.0` into `bin\D3D12\` beside `pegasus.exe` (already included in portable release bundles)

### Build Commands

```powershell
# Portable x86-64 release build + compiled replacement shaders (runs on any x64 CPU)
.\build.ps1

# Local CPU-tuned build (enables instructions specific to the build machine)
.\build.ps1 -Native

# Build and run the full workspace test suite
.\build.ps1 -Test
```

The build script compiles `pegasus.exe` with path-prefix remapping and stripped local PDB paths, compiles all HLSL replacement shaders in `shaders/replace/` with `dxc.exe`, and stages the binary and shaders into `..\pegasus-public\bin\` (configurable with `-OutDir`).

---

## License & Open-Source Attribution

PegasusVI is free software released under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream and third-party component attributions.

PegasusVI is an open-source **GPL-3.0-or-later** fork building directly upon **VIctory, Darner (TrustNo1), and upstream community contributors**, substantially extended with PegasusVI optimizations (Agility SDK `1.621.0`, Blackwell/Wave32 shader diet, RAGE AVX-512 hooks, `F1`/`F2` TrueType UI, and full PC KB+M support), together with permissive third-party libraries including D3D12 Memory Allocator (MIT), NVIDIA Image Scaling (MIT), `opus-pure` (BSD-3-Clause), `zlib-rs` (Zlib), `iced-x86` (MIT), and SDL3 (Zlib). The Rust code that came from LarpCity was replaced in v2.1.0; the HLSL replacement shaders that originate from LarpCity remain under GPL-3.0-or-later and are credited in [NOTICE](NOTICE).

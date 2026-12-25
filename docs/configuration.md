# Configuration Reference

PegasusVI can be configured through:
1. **In-game `F1` Settings Menu** (recommended — mouse-driven tabs and dropdowns; writes immediately to `settings.ini`).
2. **`data\<TitleID>\settings.ini`** (plain INI file; see [`settings.example.ini`](../settings.example.ini)).
3. **`PEGASUS_*` Environment Variables** (override `settings.ini` when set).

---

## Recommended GPU Guidelines

- **Global Illumination (`global_illumination_quality`):** **`high`** keeps traced lighting at half resolution (Xbox Series X default); **`ultra`** runs full-resolution traced lighting cleanly across all GPUs with PegasusVI's 4-part clean-room `GI Ultra` fix (Q3 `.data` vector & tile patch, full-res upscale bypass, alias-safe live pointer deduplication, and `3` dual-heap SM 6.6 temporal resolve shaders eliminating stripes, blowout, and motion trails).
- **High-Res Cascaded Shadow Maps (`csm_resolution`, `csm_cascade_lambda`):** Upgrade shadow cascades to `2048`, `3072`, or `4096` and tune PSSM cascade split lambda (`0.78` / `0.85`) cleanly while blocking console low-res cascade downgrades (defaults to exact Stock console shadows).
- **Clean-Room Raw Reflections (`raw_reflections`):** When DLSS Ray Reconstruction is enabled, feeds sanitized pre-denoiser RT specular radiance and linear hit distance directly into `nvngx_dlssd.dll` (zero double-denoised chrome/water blur; strict no-op when Ray Reconstruction is off).
- **Hardware Ray Tracing (`ray_tracing`):** Defaults to `on` (Xbox Series X parity); set to `off` (or `PEGASUS_RAY_TRACING=off`) at launch on constrained GPUs to skip DXR BLAS/TLAS builds and ray-query dispatches cleanly.
- **Console Profile & Live `CTimecycle` Dials:** Prefer `console_profile = ps5-pro` (purified with decoupled hair shadows and 3-tier `water_lighting`) plus the live `CTimecycle` PC visual dials (`tc_rt_reflection_roughness`, `tc_gi_probe_bounce`, `tc_crystal_water`, `tc_rt_bvh_distance`, `tc_smooth_slod_fade`, `tc_film_grain`, `tc_chromatic_aberration`, `tc_vignette`). Legacy `full_rt` and `disable_local_exposure` entries in older `settings.ini` files are retired and silently ignored.
- **8–12 GB VRAM GPUs:** Use `PEGASUS_CONSOLE=series-s`, set `texture_detail = 1 level down` (or `full` with `--stream-budget 2500`), and monitor VRAM usage with the `F2` Performance HUD.
- **High-Refresh Displays:** Set `frame_rate = 0 (Uncapped)` (or `120`) in `Display` and pair with DLSS/FSR upscaling and optional Frame Generation.

---

## Menu Rows in Full

The `F1` menu's footer has two lines for a row's description, so the menu states these rows briefly. In full:

- **DLSS Ray Reconstruction (`ray_reconstruction`):** replaces DLSS Super Resolution with DLSS Ray Reconstruction, NVIDIA's AI denoiser and upscaler in one, guided by the game's own surface data (albedo, normals, roughness). It needs DLSS as the upscaler, an NVIDIA RTX GPU, a current driver and `nvngx_dlssd.dll` beside the DLSS model, and applies live. Off leaves DLSS exactly as before. When a requirement is not met, the row's status line says which.
- **NVIDIA Reflex (`reflex`):** the driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. `boost` also holds the card at its highest clock. NVIDIA cards only.
- **Upscaler sharpening (`upscaler_sharpening`):** sharpening of the upscaled picture: FSR's own (RCAS) under FSR, NVIDIA Image Scaling's under DLSS, none with the title's own upscaler. The title's own sharpening never runs with an upscaler.
- **Texture detail (`texture_detail`):** streamed textures one or two levels coarser than the title asks for, at every distance. Each level down takes about three quarters off the nearest textures' memory on the card. It is for a card whose memory fills (the VRAM row of the `F2` panel).
- **Menu transparency (`[overlay] menu_transparency`, `0`–`70`, default `50`):** adjusts the backdrop translucency of the in-game `F1` Settings Menu and `F5` Cheat & Director Menu (`0%` opaque to `70%` translucent) live with zero restart.
- **Stats overlay transparency (`[overlay] hud_transparency`, `0`–`70`, default `50`):** adjusts the backdrop translucency of the in-game `F2` Performance HUD (`0%` opaque to `70%` translucent) live across `Simple`, `Medium` (`FT/50ms` frametime graph), and `Extended` styles in both SDR and HDR10. Configurable in `F1 → Overlay`, Launcher **Play**, or `settings.ini`.

---

## Upscaler & Frame Generation Libraries

Official portable Core releases bundle verified signed **NVIDIA DLSS `v310.9.16`** (`bin\dlss\`) out of the box, while optional vendor packs supply **AMD FidelityFX SDK `v2.4.0`**, **Intel XeSS SDK `v3.0.2`**, and **NVIDIA DLSS 5 Neural Rendering `v310.8.0.0`** — all installable with 1-click SHA-256 verification from `pegasus-launcher.exe` (**Easy Setup**, **PC Health**, or **Updates**; source checkouts contain no `.dll` binaries):

- **NVIDIA DLSS (`bin\dlss\` or `PEGASUS_DLSS_PATH`):**
  - `nvngx_dlss.dll` (Super Resolution — bundled in Core & `optional-dlss-sr-fg`)
  - `nvngx_dlssg.dll` (Frame Generation — bundled in Core & `optional-dlss-sr-fg`)
  - `nvngx_dlssd.dll` (Ray Reconstruction — bundled in Core & `optional-dlss-rr`)
  - `nvngx_dlssnr.dll` (DLSS 5 Neural Rendering — optional `optional-dlss-nr`)
- **AMD FSR (`bin\fsr\` or `PEGASUS_FSR_PATH` — `optional-amd-fsr` pack):**
  - `amd_fidelityfx_loader_dx12.dll`
  - `amd_fidelityfx_upscaler_dx12.dll`
  - `amd_fidelityfx_framegeneration_dx12.dll`
- **Intel XeSS (`bin\xess\` or `PEGASUS_XESS_PATH` — `optional-intel-xess` pack):**
  - `libxell.dll` (XeLL Low Latency)
  - `libxess.dll` (XeSS Super Resolution)
  - `libxess_fg.dll` (XeSS Frame Generation)

Once present, select **Upscaler**, **Upscaler mode**, **Frame generation**, and **Frame generator** live from the `F1` Settings Menu (`Display` tab).

---

## Environment Variables (`PEGASUS_*`)

### Core Paths & Launch

| Variable | Description |
|---|---|
| `PEGASUS_GAME_DIR` | Path to your unpacked title directory |
| `PEGASUS_DATA_DIR` | Persistent storage root (saves, `settings.ini`, crash logs) |
| `PEGASUS_CACHE_DIR` | Derived cache root (translated shaders, DirectStorage cache, prepared images) |
| `PEGASUS_CONSOLE` | Default console profile when `--console` is omitted (`series-x` or `series-s`) |
| `PEGASUS_SHADER_REPLACE` | Custom directory containing compiled `*.dxil` replacement shaders |
| `PEGASUS_LANGUAGE` | UI language (`auto`, `en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`) |
| `PEGASUS_LOG` | Tracing filter (e.g. `info`, `pegasus_gpu=debug`); falls back to `RUST_LOG` |

### Display, Upscaling & Overlay

| Variable | Values | Description |
|---|---|---|
| `PEGASUS_RESOLUTION` | `3840x2160`, `2560x1440`, `1920x1080`, `1664x936`, `1280x720` | Output resolution (applied at launch) |
| `PEGASUS_FRAME_RATE` | `30`, `40`, `60`, `120`, `0` / `uncapped` | Frame-rate cap |
| `PEGASUS_UPSCALER` | `off`, `dlss`, `fsr` | Upscaler backend |
| `PEGASUS_UPSCALER_SCALE` | `0.33`..`1.0` | Internal render scale ratio |
| `PEGASUS_SHARPENING` | `off` or `0.0`..`1.0` | Post-upscale sharpening strength |
| `PEGASUS_EXPOSURE` | `-2.0`..`+2.0` | Live exposure brightness offset (EV) |
| `PEGASUS_FRAME_GENERATION` | `off`, `2x`, `3x`, `4x` | Frame generation multiplier |
| `PEGASUS_FRAME_GENERATOR` | `dlss`, `fsr` | Frame generation backend |
| `PEGASUS_REFLEX` | `off`, `on`, `boost` | NVIDIA Reflex low-latency mode |
| `PEGASUS_TEXTURE_DETAIL` | `full`, `1 level down`, `2 levels down` | Streamed texture mip-drop offset |
| `PEGASUS_CAPTURE_NATIVE` | `0` / `1` | Save every output pixel when capturing PNGs with `PEGASUS_CAPTURE`. The default samples every second pixel in both directions. |
| `PEGASUS_PERF_OVERLAY` | `0` / `1` | Start with the `F2` Performance HUD shown |
| `PEGASUS_OVERLAY_STYLE` | `simple`, `medium`, `extended` | Initial `F2` Performance HUD style |
| `PEGASUS_DLSS_PATH` | Directory path | Alternate search path for DLSS DLLs |
| `PEGASUS_FSR_PATH` | Directory path | Alternate search path for FSR DLLs |
| `PEGASUS_DISPLAY_MODE` | `windowed`, `borderless` | Initial presentation window mode |
| `PEGASUS_HDR` | `0` / `1` | Experimental HDR swap-chain output |

### Input & Performance Tuning

| Variable | Values | Description |
|---|---|---|
| `PEGASUS_CONTROLS` | `auto`, `mnk`, `pad` | Input mode preference |
| `PEGASUS_CONTROLS_INI` | File path | Explicit path to custom `controls.ini` |
| `PEGASUS_MOUSE_SENS` | Float (default `1.0`) | Mouse look sensitivity multiplier |
| `PEGASUS_MOUSE_INVERT_Y` | `0` / `1` | Invert vertical mouse look |
| `PEGASUS_WHEEL_SCROLL_INVERT` | `0` / `1` | Invert mouse wheel direction |
| `PEGASUS_PROMPTS` | `auto`, `xbox`, `playstation`, `keys` | In-game button prompt icon style |
| `PEGASUS_DS_TRIGGERS` | `0` / `1` | Enable DualSense adaptive triggers |
| `PEGASUS_DS_LIGHTBAR` | `RRGGBB` or `off` | DualSense / DualShock 4 lightbar color |
| `PEGASUS_PIPELINE_WAIT_MS` | Milliseconds (e.g. `8`) | Cap per-frame wait when compiling new pipelines mid-play |
| `PEGASUS_FAST_INDIRECT` | `1` / `0` (default `1`) | Fast-path `ExecuteIndirect` CPU recording diet (lock-free keep cache, inline `CmdSigCache`, precomputed PSO hook flags) |
| `PEGASUS_PRUNE_REDUNDANT_BARRIERS` | `1` / `0` (default `1`) | D3D12-legal zero-work consecutive global barrier unioning and subsumption |
| `PEGASUS_EARLY_KICK` | `0` / `1` (default `0`) | Opt-in progressive early `ExecuteCommandLists` kickoff (defaults off for lowest p99 jitter) |
| `PEGASUS_NO_ADVISOR` | `0` / `1` | Silence startup hardware/driver checks |

---

## CLI Subcommands

```powershell
# Launch the title
.\bin\pegasus.exe run --execute --console series-x "<game_dir>\game_scarlett_master.exe"

# Print active paths and language
.\bin\pegasus.exe config

# Configure NVIDIA driver shader heap (run as Administrator)
.\bin\pegasus.exe nv-profile --mb 2048
.\bin\pegasus.exe nv-profile --remove

# Package sanitized logs for bug reports
.\bin\pegasus.exe zip-logs
```

## Whole-file texture overrides

For read-only requests under `G:\data\ttdb\`, mirror the requested path below the runtime's `mods\vfs\` directory. For example, `mods\vfs\data\ttdb\example.ttpf` supplies the complete `example.ttpf` file. Only ordinary files with simple ASCII names are eligible. Missing files, failed opens and paths containing reparse points fall back to the original. Writes never select an override. DirectStorage skips the original decoded-block cache when reading an override.

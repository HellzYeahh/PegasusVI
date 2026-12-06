# Configuration Reference

PegasusVI can be configured through:
1. **In-game `F1` Settings Menu** (recommended — mouse-driven tabs and dropdowns; writes immediately to `settings.ini`).
2. **`data\<TitleID>\settings.ini`** (plain INI file; see [`settings.example.ini`](../settings.example.ini)).
3. **`PEGASUS_*` Environment Variables** (override `settings.ini` when set).

---

## Recommended GPU Guidelines

- **Global Illumination (`global_illumination_quality`):** On NVIDIA GPUs, **`high`** is the recommended maximum ceiling over `ultra` for optimal stability and visual consistency.
- **8–12 GB VRAM GPUs:** Use `PEGASUS_CONSOLE=series-s`, set `texture_detail = 1 level down` (or `full` with `--stream-budget 2500`), and monitor VRAM usage with the `F2` Performance HUD.
- **High-Refresh Displays:** Set `frame_rate = 0 (Uncapped)` (or `120`) in `Display` and pair with DLSS/FSR upscaling and optional Frame Generation.

---

## Optional Upscaler & Frame Generation Libraries

PegasusVI does not bundle proprietary third-party upscaler binaries. To enable hardware upscaling or frame generation, drop the official DLLs into the corresponding folders under `bin\`:

- **NVIDIA DLSS (`bin\dlss\` or `PEGASUS_DLSS_PATH`):**
  - `nvngx_dlss.dll` (Super Resolution)
  - `nvngx_dlssg.dll` (Frame Generation)
- **AMD FSR (`bin\fsr\` or `PEGASUS_FSR_PATH`):**
  - `amd_fidelityfx_loader_dx12.dll`
  - `amd_fidelityfx_upscaler_dx12.dll`
  - `amd_fidelityfx_framegeneration_dx12.dll`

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
| `PEGASUS_ASYNC_COMPUTE` | `0` / `1` | Enable the title's asynchronous compute schedule on the hardware `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (also configurable in `F1` -> `Advanced`) |
| `PEGASUS_ASYNC_COMPUTE_DIRECT` | `0` / `1` | Fallback toggle (`1`) to back the async compute queue with a second `D3D12_COMMAND_LIST_TYPE_DIRECT` queue instead of hardware `COMPUTE` |
| `PEGASUS_PIPELINE_WAIT_MS` | Milliseconds (e.g. `8`) | Cap per-frame wait when compiling new pipelines mid-play |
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

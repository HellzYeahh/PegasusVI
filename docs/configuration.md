# Configuration Reference

PegasusVI can be configured through:
1. **In-game `F1` Settings Menu** (recommended — mouse-driven tabs and dropdowns; writes immediately to `settings.ini`).
2. **`data\<TitleID>\settings.ini`** (plain INI file; see [`settings.example.ini`](../settings.example.ini)).
3. **`PEGASUS_*` Environment Variables** (override `settings.ini` when set).

---

## Recommended GPU Guidelines

- **Global Illumination (`global_illumination_quality`):** **`high`** keeps the traced lighting at half resolution; **`ultra`** keeps it at full resolution. The title's own passes were not finished for `ultra`, on any GPU: PegasusVI corrects the two filters that drew stripes every 8 pixels and coloured speckles on glass, and the water's resolve, which was never dispatched at that level and addressed its output at twice each pixel's place (water had no traced reflections there). **In motion `ultra` still leaves trails**: under a moving camera, blocks of a surface's colour on what is beside it and dark bands behind edges (the title's temporal filters at a trace as large as the output; measured in a pan across a glass door, with the title's own settings as with Full ray tracing). **`high` is the clean maximum**, and Full ray tracing does not raise this dial.
- **Disable local exposure (`disable_local_exposure`, F1 > Graphics)** defaults to off. Turn it on and restart to skip local brightness adjustments in the color-grading pass. Global exposure, bloom and color lookup tables remain active. This requires the matching replacement shader for your descriptor heap.
- **Full ray tracing (`full_rt`, `F1` > Graphics, off by default):** runs the title's ray tracing without its console build's economies and with its ray tracing dials at the top. Every ray-traced sun-shadow tile takes the title's densest trace rate (one ray in two pixels) instead of one in four or eight where the title's cost balance thins it; every traced local light's shadow gets a ray a pixel instead of one in two, four or eight by the light's share of its tile's lighting; the reflections' ray budget takes no ray away (the title leaves out wanted reflection rays where a frame wants more than the console's budget: at `high`, an eighth to a third of the glass's indoors; at `ultra`, three of four of every kind); and the ray tracing dials (`rt_directional_shadows`, `rt_local_shadows`, `rt_lod_light_shadows`, `rt_dynamic_shadows`, `reflection_quality`, `mirror_quality`, `bvh_quality`) run at their top values whatever `settings.ini` holds (the file's values are kept and return when it is off). `global_illumination_quality` is not among them and stays as set: its top value smears in motion (above). It takes effect at the next start (`Save & Restart`), needs hardware ray tracing, and costs frame rate (measured outdoors at sunset at a 2560x1440 scene: 32.5 frames a second against 35.5 with it off, the card's time a frame 22.0 ms against 21.7; the difference is the CPU's, more passes to record); pair it with DLSS Ray Reconstruction. Off leaves the title's rendering, its translated programs and its pipelines exactly as they are.
- **8–12 GB VRAM GPUs:** Use `PEGASUS_CONSOLE=series-s`, set `texture_detail = 1 level down` (or `full` with `--stream-budget 2500`), and monitor VRAM usage with the `F2` Performance HUD.
- **High-Refresh Displays:** Set `frame_rate = 0 (Uncapped)` (or `120`) in `Display` and pair with DLSS/FSR upscaling and optional Frame Generation.

---

## Menu Rows in Full

The `F1` menu's footer has two lines for a row's description, so the menu states these rows briefly. In full:

- **DLSS Ray Reconstruction (`ray_reconstruction`):** replaces DLSS Super Resolution with DLSS Ray Reconstruction, NVIDIA's AI denoiser and upscaler in one, guided by the game's own surface data (albedo, normals, roughness). It needs DLSS as the upscaler, an NVIDIA RTX GPU, a current driver and `nvngx_dlssd.dll` beside the DLSS model, and applies live. Off leaves DLSS exactly as before. When a requirement is not met, the row's status line says which.
- **NVIDIA Reflex (`reflex`):** the driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. `boost` also holds the card at its highest clock. NVIDIA cards only.
- **Upscaler sharpening (`upscaler_sharpening`):** sharpening of the upscaled picture: FSR's own (RCAS) under FSR, NVIDIA Image Scaling's under DLSS, none with the title's own upscaler. The title's own sharpening never runs with an upscaler.
- **Texture detail (`texture_detail`):** streamed textures one or two levels coarser than the title asks for, at every distance. Each level down takes about three quarters off the nearest textures' memory on the card. It is for a card whose memory fills (the VRAM row of the `F2` panel).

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
| `PEGASUS_FULL_RT` | `0` / `1` | Full ray tracing for this run (overrides `full_rt` of `settings.ini`) |
| `PEGASUS_CAPTURE_NATIVE` | `0` / `1` | Save every output pixel when capturing PNGs with `PEGASUS_CAPTURE`. The default samples every second pixel in both directions. |
| `PEGASUS_FULL_RT_PARTS` | Comma list of `shadows`, `dials`, `local`, `budget` | The parts of Full ray tracing for this run, in place of its own four (unset: `shadows,dials,local,budget`: the sun's shadow rate, the dials, the local lights' shadow rate, the reflections' ray budget lifted). The list is the whole set: `shadows,dials,local` is Full ray tracing with the title's reflection ray budget left as it is; a shorter list runs a part alone, for measuring |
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

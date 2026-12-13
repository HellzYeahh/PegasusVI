# Configuration Reference

PegasusVI can be configured through:
1. **In-game `F1` Settings Menu** (recommended — mouse-driven tabs and dropdowns; writes immediately to `settings.ini` with zero `[LOCKED]` options, and offers **Save & Restart** via footer button or `F5`/`Y` for startup-only changes).
2. **`data\<TitleID>\settings.ini`** (plain INI file; see [`settings.example.ini`](../settings.example.ini)).
3. **`PEGASUS_*` Environment Variables** (override `settings.ini` at launch; changing the option in `F1` persists your new choice to `settings.ini`, and **Save & Restart** applies it cleanly without env overrides).

---

## Recommended GPU Guidelines

- **Global Illumination (`global_illumination_quality`):** **`high`** keeps the traced lighting at half resolution; **`ultra`** keeps it at full resolution. The title's own passes were not finished for `ultra`, on any GPU: PegasusVI corrects the two filters that drew stripes every 8 pixels and coloured speckles on glass, and the water's resolve, which was never dispatched at that level and addressed its output at twice each pixel's place (water had no traced reflections there). **In motion `ultra` still leaves trails**: under a moving camera, blocks of a surface's colour on what is beside it and dark bands behind edges (the title's temporal filters at a trace as large as the output). **`high` is the clean maximum**, and Full ray tracing does not raise this dial.
- **Full ray tracing (`full_rt`, `F1` > Graphics, off by default):** runs the title's ray tracing without its console build's economies and with its ray tracing dials at the top. Every ray-traced sun-shadow tile takes the title's densest trace rate (one ray in two pixels) instead of one in four or eight where the title's cost balance thins it; every traced local light's shadow gets a ray a pixel instead of one in two, four or eight by the light's share of its tile's lighting; the reflections' ray budget takes no ray away (the title leaves out wanted reflection rays where a frame wants more than the console's budget: at `high`, an eighth to a third of the glass's indoors; at `ultra`, three of four of every kind); and the ray tracing dials (`rt_directional_shadows`, `rt_local_shadows`, `rt_lod_light_shadows`, `rt_dynamic_shadows`, `reflection_quality`, `mirror_quality`, `bvh_quality`) run at their top values whatever `settings.ini` holds (the file's values are kept and return when it is off). `global_illumination_quality` is not among them and stays as set: its top value smears in motion (above). It takes effect at the next start (`Save & Restart`), needs hardware ray tracing, and costs frame rate; pair it with DLSS Ray Reconstruction. Off leaves the title's rendering, its translated programs and its pipelines exactly as they are.
- **High-VRAM Resident Mode (`high_vram_resident`, `F1` → `Graphics`, off by default):** Opt-in toggle for **`24 GB+` VRAM GPUs** (automatically refused below `20 GiB` dedicated/budget VRAM). Keeps streamed mips, shadows, and ReBAR `GPU_UPLOAD` staging hot in VRAM (`-100%` kept-mip evictions, `-500–600 MB` lower game RAM) with automatic dynamic pressure ceilings (`Budget - 2.5 / 2.0 / 1.5 GiB`) so VRAM never oversubscribes.
- **8–12 GB VRAM GPUs:** Cards with `< 10 GiB` VRAM automatically activate the **8 GB VRAM Survival Kit** (`PEGASUS_LOW_VRAM_SURVIVAL=auto`, tighter mip cache and safe staging). You can also select `Xbox Series S` under `F1` → `Graphics` → `Profile Type` (and click **Save & Restart** / `F5`), set `texture_detail = 1 level down`, and monitor VRAM usage with the `F2` Performance HUD.
- **Honest `1.0.2.1` Graphics Dials:** `F1` → `Graphics` exposes **6 unlocked real `1.0.2.1` dials** (`ambient_lighting_quality`, `volumetrics_raymarch_quality`, `particle_lighting_quality`, `hair_display_quality`, `terrain_virtual_texture_quality`, `internal_sharpen`), the 5th **`bvh_quality = extreme`** tier, live **`sharpen_intensity`**, and fixed `Sun Shadow` (`1280 / 1536 / 2048 / 4096`) and `See-Through Shadows` (`1/4 / 1/2 / Full`) tiers while hiding 15 proven zero-backing console stubs (legacy INIs containing removed keys are silently ignored).
- **High-Refresh Displays:** Set `FPS Cap` (`frame_rate`) to `unlocked` (or `120`) and `FPS Target` (`desired_fps`) to `unlocked` in `Display`, and pair with DLSS/FSR upscaling and optional Frame Generation (`2x`–`6x` on supported GPUs).

---

## Menu Rows in Full

The `F1` menu's footer has two lines for a row's description, so the menu states these rows briefly. In full:

- **DLSS Ray Reconstruction (`ray_reconstruction`):** replaces DLSS Super Resolution with DLSS Ray Reconstruction, NVIDIA's AI denoiser and upscaler in one, guided by the game's own surface data (albedo, normals, roughness). It needs DLSS as the upscaler, an NVIDIA RTX GPU, a current driver and `nvngx_dlssd.dll` beside the DLSS model, and applies live. Off leaves DLSS exactly as before. When a requirement is not met, the row's status line says which.
- **NVIDIA Reflex (`reflex`):** the driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. `boost` also holds the card at its highest clock. NVIDIA cards only.
- **Upscaler sharpening (`upscaler_sharpening`):** sharpening of the upscaled picture: FSR's own (RCAS) under FSR, NVIDIA Image Scaling's under DLSS, none with the title's own upscaler. The title's own sharpening never runs with an upscaler.
- **Texture detail (`texture_detail`):** streamed textures one or two levels coarser than the title asks for, at every distance. Each level down takes about three quarters off the nearest textures' memory on the card. It is for a card whose memory fills (the VRAM row of the `F2` panel).

---

## Upscaler & Frame Generation Libraries

The git source repository contains no third-party `.dll` binaries. Official signed NVIDIA DLSS / Ray Reconstruction / Frame Generation libraries are provided as separate optional release archives (`PegasusVI-v2.5.0-nvidia-dlss-sr-fg.zip` and `PegasusVI-v2.5.0-nvidia-dlss-rr.zip`, extracted into `bin\dlss\`), while AMD FSR 3.1 libraries can optionally be dropped into `bin\fsr\`:

- **NVIDIA DLSS (`bin\dlss\` or `PEGASUS_DLSS_PATH`):** *(optional NVIDIA RTX release packs)*
  - `nvngx_dlss.dll` (DLSS Super Resolution)
  - `nvngx_dlssg.dll` (DLSS Frame Generation)
  - `nvngx_dlssd.dll` (DLSS Ray Reconstruction)
- **AMD FSR 3.1 (`bin\fsr\` or `PEGASUS_FSR_PATH`):** *(optional user-supplied DLLs)*
  - `amd_fidelityfx_loader_dx12.dll`
  - `amd_fidelityfx_upscaler_dx12.dll`
  - `amd_fidelityfx_framegeneration_dx12.dll`

Once present, configure **Render resolution** (`auto` or live fixed size), **Upscaler**, **Upscaler type** (`Auto`, `CNN`, `Transformer`), **Upscaler quality** (`Native (DLAA)` through `Ultra Performance`), **Frame generation** toggle, **Frame gen multiplier** (`2x`–`6x`), and **Frame generator** live from the `F1` Settings Menu (`Display` tab).

---

## Environment Variables (`PEGASUS_*`)

### Core Paths & Launch

| Variable | Description |
|---|---|
| `PEGASUS_GAME_DIR` | Path to your unpacked title directory |
| `PEGASUS_DATA_DIR` | Persistent storage root (saves, `settings.ini`, crash logs) |
| `PEGASUS_CACHE_DIR` | Derived cache root (translated shaders, DirectStorage cache, prepared images) |
| `PEGASUS_CONSOLE` / `PEGASUS_CONSOLE_PROFILE` | Override saved `console_profile` (`series-x` or `series-s`) at launch |
| `PEGASUS_SHADER_REPLACE` | Custom directory containing compiled `*.dxil` replacement shaders |
| `PEGASUS_LANGUAGE` | UI language (`auto`, `en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`) |
| `PEGASUS_LOG` | Tracing filter (e.g. `info`, `pegasus_gpu=debug`); falls back to `RUST_LOG` |

### Display, Upscaling & Overlay

| Variable | Values | Description |
|---|---|---|
| `PEGASUS_RENDER_RESOLUTION` | `auto`, `3840x2160`, `2560x1440`, `1920x1080`, `1712x960`, `1664x936`, `1488x832`, `1280x720`, `960x544` | Internal render resolution before upscaling (applied live via frame reset) |
| `PEGASUS_RESOLUTION` | `3840x2160`, `2560x1440`, `1920x1080`, `1664x936`, `1280x720` | Output resolution (applied at launch) |
| `PEGASUS_FRAME_RATE` | `30`, `60`, `90`, `120`, `unlocked` / `0` | Frame-rate cap (`FPS Cap`) |
| `PEGASUS_DESIRED_FPS` | `30`, `60`, `unlocked` / `0` | Auxiliary desired frame-rate target (`FPS Target`) |
| `PEGASUS_UPSCALER` | `off`, `dlss`, `fsr` | Upscaler backend |
| `PEGASUS_UPSCALER_MODEL` | `auto`, `cnn`, `transformer` | DLSS render preset (`Auto`, `CNN` Preset E, or `Transformer` Preset M) |
| `PEGASUS_UPSCALER_SCALE` | `native`, `quality`, `balanced`, `performance`, `ultra performance`, or `0.33`..`1.0` | Internal render scale ratio |
| `PEGASUS_RAY_RECONSTRUCTION` | `0` / `1` | Enable DLSS Ray Reconstruction (`nvngx_dlssd.dll`) driven by the title's G-buffer (falls back to Super Resolution when unavailable) |
| `PEGASUS_SHARPENING` | `off` or `0.0`..`1.0` | Post-upscale sharpening strength |
| `PEGASUS_EXPOSURE` | `-2.0`..`+2.0` | Live exposure brightness offset (EV) |
| `PEGASUS_FRAME_GENERATION` | `off`, `2x`, `3x`, `4x`, `5x`, `6x` | Frame generation multiplier |
| `PEGASUS_FRAME_GENERATOR` | `dlss`, `fsr` | Frame generation backend |
| `PEGASUS_FG_HUDLESS` | `0` / `1` | Enable (`1`, default) or disable (`0`) HUD-less UI exclusion capture for Frame Generation |
| `PEGASUS_REFLEX` | `off`, `on`, `boost` | NVIDIA Reflex low-latency mode |
| `PEGASUS_TEXTURE_DETAIL` | `full`, `1 level down`, `2 levels down` | Streamed texture mip-drop offset |
| `PEGASUS_FULL_RT` | `0` / `1` | Full ray tracing for this run (overrides `full_rt` of `settings.ini`) |
| `PEGASUS_FULL_RT_PARTS` | Comma list of `shadows`, `dials`, `local`, `budget` | The parts of Full ray tracing for this run, in place of its own four (unset: `shadows,dials,local,budget`: the sun's shadow rate, the dials, the local lights' shadow rate, the reflections' ray budget lifted). `shadows,dials,local` leaves the title's reflection ray budget untouched; a shorter list runs a part alone for measuring |
| `PEGASUS_PERF_OVERLAY` | `0` / `1` | Start with the `F2` Performance HUD shown |
| `PEGASUS_OVERLAY_STYLE` | `simple`, `medium`, `extended` | Initial `F2` Performance HUD style |
| `PEGASUS_DLSS_PATH` | Directory path | Alternate search path for DLSS DLLs |
| `PEGASUS_FSR_PATH` | Directory path | Alternate search path for FSR DLLs |
| `PEGASUS_DISPLAY_MODE` | `windowed`, `borderless` | Initial presentation window mode |
| `PEGASUS_HDR` | `0` / `1` | Experimental HDR swap-chain output |

### Input & Performance Tuning

| Variable | Values | Description |
|---|---|---|
| `PEGASUS_CONTROLS` | `auto`, `mnk`, `pad` | Input mode preference (also editable live in `F1 → Controls`) |
| `PEGASUS_CONTROLS_INI` | File path | Explicit path to custom `controls.ini` |
| `PEGASUS_MOUSE_CAMERA` | `direct`, `stick` | Mouse camera mode: Direct 1:1 raw look (`direct`, default) or velocity-filtered right-stick (`stick`) |
| `PEGASUS_MAP_MOUSE` | `0` / `1` | Enable (`1`, default) or disable (`0`) native world map mouse cursor, click waypoint, drag pan, and wheel zoom |
| `PEGASUS_MOUSE_SENS` | Float (default `1.0`) | Base mouse look sensitivity multiplier (unscaled from ADS sensitivity) |
| `PEGASUS_ADS_SENS` | Float (default `1.0`) | Aiming-down-sights sensitivity multiplier on foot |
| `PEGASUS_MOUSE_INVERT_Y` | `0` / `1` | Invert vertical mouse look |
| `PEGASUS_WHEEL_SCROLL_INVERT` | `0` / `1` | Invert mouse wheel direction on radial wheels |
| `PEGASUS_KEYBOARD_DRIVING` | `0` / `1` | Enable keyboard driving (`W`/`S` gas/brake, `Space` handbrake, free mouse look) |
| `PEGASUS_VEHICLE_AUTO_CENTER` | `1` / `auto` / `0` | Vehicle camera auto-center (`1` on, `auto` 1.5s free-look delay, `0` off; `F8` cycles live) |
| `PEGASUS_LMB_MELEE` | `0` / `1` | On foot and unarmed, pressing LMB also triggers melee (`X`) |
| `PEGASUS_WALK_KEY` | Key name or `none` | Opt-in hold-to-walk key (`PEGASUS_WALK_SCALE` sets stick scale, default `0.4`) |
| `PEGASUS_PROMPTS` | `auto`, `pc`, `xbox`, `playstation` | In-game button prompt icon style (`auto` swaps dynamically between live `controls.ini` PC key caps and Xbox/PlayStation icons) |
| `PEGASUS_DS_TRIGGERS` | `0` / `1` | Enable DualSense adaptive triggers |
| `PEGASUS_DS_LIGHTBAR` | `RRGGBB` or `off` | DualSense / DualShock 4 lightbar color |
| `PEGASUS_ASYNC_COMPUTE` | `0` / `1` | Enable the title's asynchronous compute schedule on the hardware `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (also configurable in `F1` -> `Advanced`) |
| `PEGASUS_ASYNC_COMPUTE_DIRECT` | `0` / `1` | Fallback toggle (`1`) to back the async compute queue with a second `D3D12_COMMAND_LIST_TYPE_DIRECT` queue instead of hardware `COMPUTE` |
| `PEGASUS_CL12_ASYNC` | `0` / `1` (default `1`) | Use Agility SDK `1.621.0` `ID3D12GraphicsCommandList12` native batched async copies (`CopyBufferRegions`, `CopyTextureRegions`, `CopyResources`) when supported by the GPU driver |
| `PEGASUS_WIDE_DISPATCH_1D` | `0` / `1` (default `1`) | Use Agility SDK `OPTIONS22` `Max1DDispatchSize` single-pass wide 1D dispatches instead of splitting dispatches above 65,535 groups |
| `PEGASUS_UAV_DEPTH` | `0` / `1` (default `1`) | Use Agility SDK `1.621.0` native UAVs of single-plane depth buffers (`D3D12_FEATURE_UAV_OF_DEPTH_STENCIL`), eliminating colour-twin copies |
| `PEGASUS_HOST_FLOAT` | `0`, `off`, `1`, `on`, or bitmask | Control NVIDIA fast-float / dynamic SM 6.2 native `half` / FP32 FTZ / hardware BFE / vectorized scalar buffer load / exact 2-op FMA Unorm/Snorm shader lowering (defaults to NaN-safe `0x3F7` on NVIDIA GPUs, `0` on non-NVIDIA AMD/Intel GPUs; set `0` for strict software-emulated lowering) |
| `PEGASUS_HIGH_VRAM_RESIDENT` | `0` / `1` (default `0`) | Opt-in High-VRAM Resident Mode for `24 GB+` VRAM GPUs (also live in `F1 → Graphics`; automatically refused `< 20 GiB`) |
| `PEGASUS_OPT_COALESCE_LISTS` | `0` / `1` (default `1`) | Coalesce barrier-only command lists and skip zero-GPU write-only lists (`-51%` submitted lists/frame) |
| `PEGASUS_OPT_ASYNC_RT` | `0` / `1` (default `0`) | Opt-in hardware async-compute ray-tracing build queue (primarily beneficial on AMD RDNA/RADV ACE) |
| `PEGASUS_DXCACHE_TRIM` | `0` / `1` (default `1`) | Trim cold GPU driver shader-cache working sets after warm pipeline load (reclaims up to `6+ GiB` RAM) |
| `PEGASUS_PATCH_CLZERO` | `auto` / `force` / `off` (default `auto`) | Automatically patch Xbox `CLZERO` instructions at load time on Intel / non-`CLZERO` CPUs (`0` VEH `#UD` trap overhead) |
| `PEGASUS_PSO_SEH_GUARD` | `auto` / `1` / `0` (default `auto`) | Isolate AMD/non-NVIDIA driver `CreatePipelineState` access violations via MSVC SEH so bad driver PSO compiles never crash the process |
| `PEGASUS_LOW_VRAM_SURVIVAL` | `auto` / `1` / `0` (default `auto`) | Automatically tighten mip residency and staging budgets on `< 10 GiB` (8 GB) VRAM GPUs |
| `PEGASUS_RAW_MOUSE_THREAD` | `0` / `1` (default `1`) | Dedicated `HWND_MESSAGE` Win32 Raw Input mouse thread (`0` drops at 8 kHz polling) |
| `PEGASUS_AUDIO_RT` | `0` / `1` (default `1`) | Real-time audio thread hardening (`TIME_CRITICAL` + MMCSS `"Pro Audio"` + MXCSR `0x8040` FTZ/DAZ) |
| `PEGASUS_D3D_BG_OPT` | `1` (NVIDIA default), `0` (non-NVIDIA default), `nocache` | Disable D3D12 dynamic background shader recompilation threads while keeping the implicit driver shader cache active (enabled by default on NVIDIA GPUs only, off by default on AMD/Intel; set `1`/`on` to enable, `0`/`off` to restore stock D3D12 behavior, or `2`/`nocache` to also disable the implicit driver cache for diagnostics) |
| `PEGASUS_OPT_COALESCE_ECL` | `0` / `1` (default `1`) | Coalesce pre-submission layer command lists into the submission's `ExecuteCommandLists` call |
| `PEGASUS_OPT_RT_BARRIERS` | `0` / `1` (default `1`) | Coalesce ray-tracing acceleration structure build barriers and skip redundant post-build readback slots on in-place BLAS refits |
| `PEGASUS_OPT_BARRIER_DIET` | `0` / `1` (default `1`) | Deduplicate and merge redundant global D3D12 barriers emitted by title barrier batches |
| `PEGASUS_RAGE_HOOKS` | `0` / `1` (default `1`) | Enable console `clwb` cache-writeback bypass and runtime-detected AVX-512 sphere culling (`0` or `off` falls back to stock console routines) |
| `PEGASUS_ASYNC_APU` | `0` / `1` (default `0`) | Opt-in 3-worker asynchronous Opus/APU audio decode pool (off by default to avoid preempting command-list recording workers on 8-core CPUs; enable on high-core-count CPUs if desired) |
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

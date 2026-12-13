# Troubleshooting

## Common Exit Codes & Symptoms

### `exit -2005270523` (`0x887A0005` — DXGI Device Removed)
- **NVIDIA GPUs:** The default 512 MiB NVIDIA driver shader heap can overflow during heavy pipeline creation. Raise it once from an **Administrator PowerShell** prompt:
  ```powershell
  .\bin\pegasus.exe nv-profile --mb 2048
  ```
  *(Use `--mb 1024` on 8 GB GPUs.)*
- **Global Illumination and Full ray tracing:** `global_illumination_quality = ultra` and `full_rt = on` are the heaviest settings; if the device is removed with them, turn `full_rt` off and lower `global_illumination_quality` to **`high`**.
- **Smeared reflections, dark trails behind moving edges or square blocks beside glass while the camera moves:** that is `global_illumination_quality = ultra` (the title's filters at a size its console build never selects). Set it to **`high`**; Full ray tracing can stay on.
- **8–12 GB VRAM GPUs:** Switch **Profile Type** to `Xbox Series S` in `F1` → `Graphics` and click **Save & Restart (`F5`)** (or set `console = series-s` in `options.ini`), and lower `texture_detail` to `1 level down` in the `F1` menu (`Graphics` tab).

### `exit -1073740791` (Out of VRAM or Wrong GPU Selected)
- On laptops or desktops with integrated graphics, open **Windows Settings → System → Display → Graphics**, add `bin\pegasus.exe`, and set it to **High Performance** so Windows selects your discrete GPU.
- Lower `--stream-budget` (e.g. `2500` MB) or switch to `series-s`.

### `Error: no replacement shaders` / Black 3D World with Visible Minimap on AMD GPUs
- `pegasus.exe` expects the complete `bin\shader-replace\` tree next to `pegasus.exe` (or a folder pointed to by `PEGASUS_SHADER_REPLACE`), including the `heap-2097152\` subfolder compiled for AMD's `2,097,152`-view descriptor heap. Always run from the complete staged `pegasus-public\` directory built via `build.ps1` (or extracted intact from the release `.zip`).
- If a `heap-2097152\` variant is missing on an AMD GPU, `pegasus.exe` v2.0.2+ refuses that replacement and safely falls back to the dynamically translated shader (logged under `shader replacement refused`).

### D3D12 Device Creation Fails on Launch (`D3D12Core.dll` / Agility SDK `1.621.0`)
- `pegasus.exe` requires **DirectX 12 Agility SDK `1.621.0`** (`D3D12SDKVersion = 621`). Ensure `bin\D3D12\D3D12Core.dll` (version `1.621.0.*`, plus optional `d3d12SDKLayers.dll`) sits next to `bin\pegasus.exe`. Older `D3D12Core.dll` versions (such as `1.620.2` or earlier) will be rejected by the D3D12 loader.
- When diagnosing driver-specific regressions or artifacts, you can isolate individual runtime optimizations via environment variables: `PEGASUS_CL12_ASYNC=0`, `PEGASUS_UAV_DEPTH=0`, `PEGASUS_HOST_FLOAT=0`, `PEGASUS_OPT_COALESCE_LISTS=0`, `PEGASUS_OPT_COALESCE_ECL=0`, `PEGASUS_OPT_RT_BARRIERS=0`, `PEGASUS_D3D_BG_OPT=0`, `PEGASUS_DXCACHE_TRIM=0`, `PEGASUS_PATCH_CLZERO=off`, `PEGASUS_PSO_SEH_GUARD=0`, `PEGASUS_AUDIO_RT=0`, `PEGASUS_RAW_MOUSE_THREAD=0`, or `PEGASUS_RAGE_HOOKS=0`.

### No Input Response on the Title Screen
- Check the top-center pipeline compilation progress bar: input is held until the initial pipeline compilation batch completes.
- If using a DualSense or DualShock controller, close Steam or third-party controller wrappers that claim exclusive HID access.

### Stuttering When Driving Into New Areas
- Set `PEGASUS_PIPELINE_WAIT_MS=8` to bound how long the render thread waits per frame for newly encountered shaders to compile.

---

## Collecting Sanitized Logs (`pegasus zip-logs`)

Run the built-in log packager to collect recent logs, `options.ini`, `controls.ini`, `settings.ini`, and `crashes.log` into a single `.zip` with your local Windows user profile path automatically redacted:

```powershell
.\bin\pegasus.exe zip-logs
```

The resulting `pegasus-logs-<timestamp>.zip` is written to `logs\`. If a crash occurs inside a GPU driver shader compiler during pipeline creation, `crashes.log` includes a `context:` line naming the exact shader hash(es) being compiled.

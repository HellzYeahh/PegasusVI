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

### `Error: no replacement shaders`
- `pegasus.exe` expects `bin\shader-replace\` next to `pegasus.exe` (or a folder pointed to by `PEGASUS_SHADER_REPLACE`). Always run from the complete staged `pegasus-public\` directory built via `build.ps1`.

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

The resulting `pegasus-logs-<timestamp>.zip` is written to `logs\`.

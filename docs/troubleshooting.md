# Troubleshooting

## Common Exit Codes & Symptoms

### `exit -2005270523` (`0x887A0005` — DXGI Device Removed)
- **NVIDIA GPUs:** The default 512 MiB NVIDIA driver shader heap can overflow during heavy pipeline creation. Raise it once from an **Administrator PowerShell** prompt:
  ```powershell
  .\bin\pegasus.exe nv-profile --mb 2048
  ```
  *(Use `--mb 1024` on 8 GB GPUs.)*
- **Global Illumination:** `global_illumination_quality = ultra` is the heaviest setting (full-resolution traced lighting); if VRAM or GPU headroom is tight, lower `global_illumination_quality` to **`high`**.
- **Visual Anomaly Diagnostics (`Augur Sentinel`):** Enable `visual_sentinel = on` in the Launcher or `F1` menu to record zero-stall forensic telemetry and `CRASH_BLACKBOX.json` (press `Shift + F10` in-game to mark an anomaly). Leave off for normal play (`0` overhead).
- **8–12 GB VRAM GPUs:** Switch to `series-s` in `options.ini` (or `PEGASUS_CONSOLE=series-s`) and lower `texture_detail` to `1 level down` in the `F1` menu (`Graphics` tab).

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

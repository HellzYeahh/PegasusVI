# Quick Start Guide

## 1. Release Folder Layout

Extract or build the PegasusVI release directory (`pegasus-public\`) so it looks like this:

```text
pegasus-public\
├── pegasus-launcher.exe     Native Direct2D GUI launcher, PC Health Doctor, Pre-Warmer, Save/Mod Manager & Updater
├── configure.cmd            CLI first-time setup (alternative to the launcher)
├── play.cmd                 CLI main launcher (alternative to the launcher)
├── settings.example.ini     Example graphics & overlay settings
├── controls.example.ini     Optional custom Mouse & Keyboard bindings
├── LICENSE
├── NOTICE
├── README.md
└── bin\
    ├── pegasus.exe          PegasusVI runtime & CLI
    ├── SDL3.dll             Optional gamepad runtime (DualSense / DualShock / XInput)
    ├── D3D12\
    │   ├── D3D12Core.dll        DirectX 12 Agility SDK 1.621.0 runtime (D3D12SDKVersion = 621)
    │   └── d3d12SDKLayers.dll   DirectX 12 Agility SDK 1.621.0 debug layers (optional/redistributable)
    ├── shader-replace\      Pre-compiled replacement shaders (*.dxil, *.views, *.interface)
    ├── dlss\                (Optional) NVIDIA DLSS / FG / RR DLLs (from the optional DLSS release packs)
    └── fsr\                 (Optional) Drop amd_fidelityfx_*_dx12.dll here
```

> **Note:** Keep your game files, caches (`cache\`), and save data (`data\`) outside any source checkout containing `.pegasus-root`.
>
> **DirectX 12 Agility SDK `1.621.0` Requirement:** `pegasus.exe` exports `D3D12SDKVersion = 621` and `D3D12SDKPath = ".\D3D12\"`. Both `D3D12Core.dll` and `d3d12SDKLayers.dll` (`1.621.0`) are included in the portable release bundle under `bin\D3D12\`. If building from source into a fresh directory, copy the x64 redistributable binaries from the official `Microsoft.Direct3D.D3D12` `1.621.0` NuGet package (`build\native\bin\x64\`) into `bin\D3D12\`.

---

## 2. First-Time Setup

1. Launch **`pegasus-launcher.exe`** (or run **`configure.cmd`** if you prefer CLI setup) and select your unpacked title folder (the directory containing `game_scarlett_master.exe` and `.rpf` data files). This saves the path to `game-dir.txt`.
2. **NVIDIA GPUs:** Use the launcher's **PC Health → 1-Click Auto-Fix**, or open **PowerShell as Administrator** inside `pegasus-public\` and increase the NVIDIA driver shader heap once (prevents `0x887A0005` Device Removed crashes):
   ```powershell
   .\bin\pegasus.exe nv-profile --mb 2048
   ```
   *(For 8 GB VRAM cards, use `--mb 1024` instead.)*
3. **Laptops / Multi-GPU Systems:** Open **Windows Settings → System → Display → Graphics**, add `bin\pegasus.exe`, and assign it to **High Performance** (your dedicated GPU).

---

## 3. Choosing a Console Profile

Configure **Profile Type** (`Xbox Series X` or `Xbox Series S`) directly from **`F1` → `Graphics` → `Profile Type`** and click **Save & Restart (`F5`)** to persist it in `settings.ini`, or override it per-launch in `options.ini` (`console = ...`) or via `PEGASUS_CONSOLE`:

| Profile | Recommended VRAM | Behavior |
|---|---|---|
| `series-s` | 8–12 GB VRAM | Lower console streaming memory targets for tighter VRAM budgets |
| `series-x` | 16 GB+ VRAM | Full console streaming budgets and higher default fidelity |

---

## 4. Launching & First-Boot Shader Compilation

Run **`play.cmd`**.

On first launch (or after a GPU driver update), a progress pill appears at the top center of the window while Direct3D 12 pipelines compile and cache into `cache\`. **Input is intentionally paused until compilation completes** so the title loads smoothly into the world. Subsequent launches reuse the on-disk cache and boot much faster.

Once in-game:
- Press **`F1`** to open the interactive **PegasusVI Settings Menu** (mouse-clickable tabs and dropdowns).
- Press **`F2`** to toggle the **Performance HUD** (`Shift + F2` cycles `Simple`, `Medium`, and `Extended`).
- Press **`Alt + Enter`** to switch between windowed and borderless fullscreen mode.

---

## 5. Saves & Settings Location

Persistent title data lives inside `data\<TitleID>\` (relative to `PEGASUS_DATA_DIR`, defaulting to `pegasus-public\data\` when launched via `play.cmd`):

- `data\<TitleID>\saves\` — Title save slots
- `data\<TitleID>\storage\` — Title persistent storage
- `data\<TitleID>\settings.ini` — Live settings written by the `F1` menu
- `data\<TitleID>\crashes.log` — Crash & exception log (if any occur)

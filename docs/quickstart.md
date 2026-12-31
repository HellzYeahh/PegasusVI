# Quick Start Guide

## 1. Release Folder Layout

Extract or build the PegasusVI portable release directory so it looks like this:

```text
PegasusVI\
├── pegasus-launcher.exe     Pure-Rust Direct2D Golden Hour launcher (Easy Setup, Native Render Bake, Prepare game, Diagnostics, Updates)
├── settings.example.ini     Example graphics & overlay settings
├── LICENSE
├── NOTICE
├── README.md
├── docs\                    User documentation & controls.example.ini
├── mods\
│   └── pegasus_trainer.dll  Built-in F5 Cheat & Director Menu (toggleable ON/OFF in Launcher -> Mods & Saves)
└── bin\
    ├── pegasus.exe          PegasusVI runtime & CLI
    ├── pegasus_runtime.dll  Native PE64 runtime companion (automatic Native PE mode)
    ├── prepare.recipes      Portable offline shader & pipeline catalog for Prepare Game
    ├── SDL3.dll             Gamepad runtime (DualSense / DualShock / XInput)
    ├── D3D12\
    │   └── D3D12Core.dll    DirectX 12 Agility SDK 1.621.0 runtime
    ├── shader-replace\      21 clean-room dual-heap replacement shaders (46 compiled .dxil variants)
    ├── dlss\                NVIDIA DLSS v310.9.16 (SR/FG/RR bundled in Core; optional NR pack)
    ├── fsr\                 (Optional) Extract optional-amd-fsr pack (AMD FidelityFX SDK v2.4.0) here
    └── xess\                (Optional) Extract optional-intel-xess pack (Intel XeSS SDK v3.0.2) here
```

> **Note:** Keep your game files, caches (`cache\`), and save data (`data\`) outside any source checkout containing `.pegasus-root`.

---

## 2. First-Time Setup

1. Launch **`pegasus-launcher.exe`** and follow **Easy Setup** to point PegasusVI to your unpacked title folder (the directory containing `game_scarlett_master.exe` and `.rpf` data files), optionally import existing saves, optionally run **Prepare game** to pre-compile shaders and GPU pipelines offline, and optionally run **Native Render Bake** for pre-baked native PC DirectStorage texture/geometry packs (zero-bake instant play works out of the box with GPU-accelerated texture detiling).
2. **AMD / Intel Upscaling (Optional):** Extract `PegasusVI-v4.1.0-optional-amd-fsr.zip` (AMD FidelityFX SDK `v2.4.0`) or `PegasusVI-v4.1.0-optional-intel-xess.zip` (Intel XeSS SDK `v3.0.2`) into your PegasusVI root folder (or install with 1 click in **Easy Setup / PC check / Updates**). Official signed NVIDIA DLSS `v310.9.16` (SR/FG/RR) is already bundled in Core.
3. **NVIDIA GPUs:** Use **PC check → Auto-Fix** in the launcher (or run once from an **Administrator PowerShell** prompt) to raise the NVIDIA driver shader heap and prevent `0x887A0005` Device Removed crashes:
   ```powershell
   .\bin\pegasus.exe nv-profile --mb 2048
   ```
   *(For 8 GB VRAM cards, use `--mb 1024` instead.)*
4. **Laptops / Multi-GPU Systems:** Open **Windows Settings → System → Display → Graphics**, add `bin\pegasus.exe`, and assign it to **High Performance** (your dedicated GPU).

---

## 3. Choosing a Console Profile

Select your 1:1 console preset directly in `pegasus-launcher.exe` (**Play** tab) or the in-game `F1` Settings Menu (or pass `PEGASUS_CONSOLE`):

| Profile | Recommended VRAM | Behavior |
|---|---|---|
| `series-s` | 8–12 GB VRAM | Lower console streaming memory targets (`720p` exact `2/3` default render scale) for tighter VRAM budgets |
| `series-x` | 16 GB+ VRAM | Pure Xbox Series X defaults (`1440p` exact `2/3` default render scale; default profile) |
| `ps5-pro` | 16 GB+ VRAM | Enhanced console quality targets |

---

## 4. Launching & In-Game Controls

Click **Play** in **`pegasus-launcher.exe`** (or launch `bin\pegasus.exe run --execute "<game_dir>\game_scarlett_master.exe"` from CLI).

On first launch without **Prepare Game** (or after a GPU driver update), a progress pill appears at the top center of the window while Direct3D 12 pipelines compile and cache into `cache\`. **Input is intentionally paused until compilation completes** so the title loads smoothly into the world. Subsequent launches reuse the on-disk cache and boot much faster.

Once in-game:
- Press **`F1`** to open the frosted translucent left-panel **PegasusVI Settings Menu** (`50%` default translucency, adjustable `0%–70%` live; press **`F3`** or **`Y`** inside `F1` to Save & Restart).
- Press **`F2`** to toggle the **Performance HUD** (`50%` default translucency; `Shift + F2` cycles `Mini`, `Simple`, `Medium` with live `FT/50ms` sparkline, and `Extended`).
- Press **`F5`** to open the built-in **Cheat & Director Menu** (toggle ON/OFF anytime in **Launcher → Saves & mods**).
- Press **`Alt + Enter`** to switch between windowed and borderless fullscreen mode.

---

## 5. Saves & Settings Location

Persistent title data lives inside `data\<TitleID>\` (relative to `PEGASUS_DATA_DIR`, defaulting to `<PegasusVI>\data\`):

- `data\<TitleID>\saves\` — Title save slots
- `data\<TitleID>\storage\` — Title persistent storage
- `data\<TitleID>\settings.ini` — Live settings written by the launcher and `F1` menu
- `logs\crashes.log` — Crash, exception, and `[SILENT_EXIT]` Crash Doctor log

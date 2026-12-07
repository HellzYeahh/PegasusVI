# Controls & Input Guide

## PegasusVI Hotkeys

| Input | Action |
|---|---|
| **`F1`** | Toggle **PegasusVI Settings Menu** (releases & displays mouse cursor automatically) |
| **`F2`** | Toggle **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD style (`Simple` → `Medium` → `Extended`) |
| **`F5`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** cleanly after changing startup-only options |
| **`F6`** *(in-game)* | Toggle Mouse Y-axis inversion live |
| **`F8`** *(in-game)* | Cycle Vehicle Camera Auto-Center (`Auto (1.5s)` → `Off` → `On`) |
| **`[`** / **`]`** *(in-game)* | Decrease / increase base look sensitivity by 10% live |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Toggle **PegasusVI Settings Menu** (`LB + RB + View` also supported) |

---

## Navigating the `F1` Settings Menu (`Display | Overlay | Graphics | Advanced | Controls`)

- **Mouse (Primary):**
  - Click category pill tabs (`Display`, `Overlay`, `Graphics`, `Advanced`, `Controls`) to switch sections.
  - Click any multi-option control box (`[ Value ▾ ]`) to open its floating dropdown list; hover and click an item to apply and save immediately.
  - Click any boolean toggle pill (`ON` / `OFF`) to flip it in one click.
  - Scroll the mouse wheel over long option lists or long dropdowns (such as `Gamma 0..30` or the 41-row `Controls` tab).
  - On **`F1 → Controls`**, click any **`BIND`** row (or press `Enter` / `A`) to enter live key/mouse capture mode (`Press any key or mouse button...`), press any keyboard key or mouse button (`Mouse1..Mouse5`) to bind it immediately to `controls.ini`, press **`Delete`** to unbind it, or press **`Esc`** to cancel.
  - Click **`Reset Tab`** to reset the current tab (`Controls` resets to `Modern PC` defaults), **`Save & Restart`** (`F5` / `Y`) to relaunch cleanly, or **`[ × ]`** / **`Close (F1)`** to return to the game (mouse capture restores automatically if previously active).
- **Keyboard & Gamepad:**
  - `Up` / `Down` or D-Pad / Left Stick: move selection
  - `Enter` / `A`: open dropdown, confirm choice, toggle switch, or start key rebind capture
  - `Esc` / `B`: cancel active rebind, dismiss open dropdown, or close menu
  - `Tab` / `PageUp` / `PageDown` / `LB` / `RB`: switch tabs
  - `F5` / `Y`: save and restart cleanly

---

## Full PC Mouse & Keyboard Gameplay (`F1 → Controls` & `controls.ini`)

Click inside the game window to capture the mouse (centre-locked 1×1 clip so relative Raw Input never hits window edges); press `F1`, open the world map, or `Alt + Tab` to release the cursor automatically.

### Key Capabilities (All Live-Editable in `F1 → Controls`)

- **Input Mode (`Auto` / `KB+M` / `Gamepad`):** `Auto` seamlessly switches between KB+M and any connected controller; idle or disconnected pads hand mapped KB+M input back automatically after 300 ms.
- **Direct 1:1 Raw Mouse Camera (`PEGASUS_MOUSE_CAMERA=direct|stick`):** Enabled by default (`Direct 1:1`), injecting raw mouse counts straight into the title's camera angle without analog stick deadzones or velocity curves, while preserving radial wheel navigation (`Tab`) and pause/map screens. Switch live to `Stick` at any time if desired.
- **Native World Map Mouse (`PEGASUS_MAP_MOUSE=1|0`):** Automatically reveals the OS cursor on the world map — point to move the map cursor, left-click to place/clear waypoints, hold & drag to pan 1:1, scroll the wheel to zoom around the cursor, and right-click to go back.
- **Controls Profiles (`Modern PC (default)` / `Classic PC` / `Custom`):** Switch binding presets live in `F1 → Controls`, or rebind any key/mouse button (`Mouse1..Mouse5`) to enter `Custom` automatically.
- **Separate ADS Aiming Sensitivity (`ads_sensitivity` / `PEGASUS_ADS_SENS`):** Scales camera sensitivity only while aiming a weapon on foot, keeping your saved base `sensitivity` unscaled.
- **Button Prompts (`PEGASUS_PROMPTS=auto|pc|xbox|playstation`):** `Auto` starts with PC key caps on KB+M/Auto mode (ignoring idle connected controllers) and renders all 38/38 button icons from your exact `controls.ini` bindings (including `Mouse` / `M↑↓` / `M←→` for right-stick look). Because the title's UI caches already-loaded HUD icon sheets for the session, changing **Button prompts** marks **`RESTART`** — click **Save & Restart** (`F5` / `Y`) to refresh already-loaded HUD icons cleanly.
- **Vehicle Controls (`keyboard_driving`, `vehicle_auto_center`):**
  - Enable **Keyboard Driving** to accelerate/brake with `W`/`S` and handbrake with `Space` (cinematic-camera aware, yielding to Auto Drive) while leaving mouse look free, plus optional in-vehicle `horn`, `radio_wheel`, and `headlights` binds.
  - Set **Vehicle Auto-Center** to `On` (stock), `Auto (1.5s)` (keeps camera free for 1.5 s after mouse movement before re-centering), or `Off`, or cycle live in-game with **`F8`**.
- **Extras:** Opt-in **Walk (hold)** key (`walk`), **Unarmed LMB Melee** (`lmb_melee`), **1-button Focus (`LS+RS`)** (`focus`, default `CapsLock`), **Mouse → Right Stick** (`Alt`, hold in Direct 1:1 mode for 360° right-stick minigames), and non-UTF-8 safe `controls.ini` loading (UTF-8, UTF-16 LE/BE, ANSI).

### Default Bindings (`Modern PC` Profile)

| Action | Default Key / Button |
|---|---|
| Move / Gas & Brake *(Keyboard Driving)* | `W` `A` `S` `D` |
| Camera Look | Mouse movement (Direct 1:1 Raw Input) |
| Shoot / Trigger (`RT`) | Left Mouse Button / `X` *(binding a mouse button frees LMB)* |
| Aim / Trigger (`LT`) | Right Mouse Button / `Z` *(binding a mouse button frees RMB)* |
| Walk *(hold, opt-in)* | *(unbound — bind in `F1 → Controls` or `PEGASUS_WALK_KEY`)* |
| Sprint / Confirm (`A`) | `Shift` / `Enter` |
| Jump / Melee (`X`) | `Space` |
| Reload / Cancel (`B`) | `R` / `Backspace` |
| Enter / Hijack Vehicle (`Y`) | `F` |
| Interact (`D-pad Right`) | `E` |
| Weapon Wheel (`LB`) | `Tab` / `Mouse4` (`XButton1`) |
| Cover / Car Fire (`RB`) | `Q` / `Mouse5` (`XButton2`) |
| Crouch / Horn (`LS`) | `Ctrl` |
| Look Behind (`RS`) | `C` / `Mouse3` (Middle Mouse Button) |
| Focus / Special (`LS+RS`) | `CapsLock` |
| Driving Handbrake (`A`) | `Space` *(when Keyboard Driving is On)* |
| Mouse → Right Stick *(minigames)* | `Alt` *(hold in Direct 1:1 mode)* |
| Pause / Menu (`Start`) | `Esc` / `P` *(tap for Pause Menu; hold to open Map)* |
| Open Map *(hold `Start`)* | `M` *(dedicated toggle: holds `Start` ~550 ms to open World Map, taps `B` to close; rebindable via `F1 → Controls`, `map = ...`, or `PEGASUS_MAP_KEY`)* |
| Camera View (`View`) | `V` |
| D-Pad (`Up`/`Down`/`Left`/`Right`) | Arrow keys or `1` `2` `3` `4` / Mouse Wheel (`Left`/`Right`) |

Copy [`controls.example.ini`](controls.example.ini) to `data\<TitleID>\controls.ini` (or `controls.ini` in your PegasusVI root folder), or edit everything directly in-game via **`F1 → Controls`**.

---

## Controllers

- **Xbox / XInput:** Plug-and-play over USB or wireless.
- **PlayStation (DualSense, DualSense Edge, DualShock 4):** Supported natively over USB and Bluetooth via HID + `SDL3.dll`, including rumble, customizable lightbar (`PEGASUS_DS_LIGHTBAR`), optional adaptive triggers (`PEGASUS_DS_TRIGGERS=1`), and PlayStation button prompts (`PEGASUS_PROMPTS=playstation` or `auto`).
- **Tip:** Close external controller remappers (such as Steam Input or DS4Windows) if your controller sends double inputs or fails to respond.

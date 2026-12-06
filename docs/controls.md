# Controls & Input Guide

## PegasusVI Hotkeys

| Input | Action |
|---|---|
| **`F1`** | Toggle **PegasusVI Settings Menu** (releases & displays mouse cursor automatically) |
| **`F2`** | Toggle **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD style (`Simple` → `Medium` → `Extended`) |
| **`Alt + Enter`** | Toggle borderless fullscreen / windowed mode |
| **`View + Menu`** *(Gamepad)* | Toggle **PegasusVI Settings Menu** (`LB + RB + View` also supported) |

---

## Navigating the `F1` Settings Menu

- **Mouse (Primary):**
  - Click category pill tabs (`Display`, `Overlay`, `Graphics`, `Advanced`) to switch sections.
  - Click any multi-option control box (`[ Value ▾ ]`) to open its floating dropdown list; hover and click an item to apply and save immediately.
  - Scroll the mouse wheel over long option lists or long dropdowns (such as `Gamma 0..30`).
  - Click any boolean toggle pill (`ON` / `OFF`) to flip it in one click.
  - Click outside an open dropdown (or right-click / press `Esc`) to dismiss the dropdown without closing the menu.
  - Click **`Reset Tab`** to reset options in the current tab to `default`, **`Save & Restart`** (or press `F5` / `Y`) to cleanly relaunch after changing startup-only options, or click **`[ × ]`** / **`Close (F1)`** to return to the game (mouse capture restores automatically if previously active).
- **Keyboard & Gamepad:**
  - `Up` / `Down` or D-Pad / Left Stick: move selection
  - `Enter` / `A`: open dropdown, confirm choice, or toggle switch
  - `Esc` / `B`: dismiss open dropdown or close menu
  - `Tab` / `PageUp` / `PageDown` / `LB` / `RB`: switch tabs
  - `F5` / `Y`: save and restart cleanly

---

## Mouse & Keyboard Gameplay (`PEGASUS_CONTROLS=auto|mnk|pad`)

Click inside the game window to capture the mouse for Raw Input camera look; press `F1` or `Alt + Tab` to release the cursor at any time.

### Default Bindings

| Action | Default Key / Button |
|---|---|
| Move | `W` `A` `S` `D` |
| Camera Look | Mouse movement (Raw Input) |
| Shoot / Accelerate (`RT`) | Left Mouse Button / `X` |
| Aim / Brake (`LT`) | Right Mouse Button / `Z` |
| Sprint / Confirm (`A`) | `Shift` / `Enter` |
| Jump (`X`) | `Space` |
| Reload / Cancel (`B`) | `R` / `Backspace` |
| Enter Vehicle (`Y`) | `F` |
| Weapon Wheel (`LB`) | `Tab` / Mouse XButton1 |
| Cover (`RB`) | `Q` / Mouse XButton2 |
| Crouch (`LS`) | `Ctrl` |
| Look Behind (`RS`) | `C` / Middle Mouse Button |
| Pause / Map (`Menu`) | `Esc` / `P` / `M` |
| Camera View (`View`) | `V` |
| D-Pad (`Up`/`Down`/`Left`/`Right`) | Arrow keys or `1` `2` `3` `4` / Mouse Wheel (`Left`/`Right`) |

Copy [`controls.example.ini`](controls.example.ini) to `controls.ini` in your PegasusVI root folder to customize sensitivity, Y-axis inversion, or any keybinding.

---

## Controllers

- **Xbox / XInput:** Plug-and-play over USB or wireless.
- **PlayStation (DualSense, DualSense Edge, DualShock 4):** Supported natively over USB and Bluetooth via HID + `SDL3.dll`, including rumble, customizable lightbar (`PEGASUS_DS_LIGHTBAR`), optional adaptive triggers (`PEGASUS_DS_TRIGGERS=1`), and PlayStation button prompts (`PEGASUS_PROMPTS=playstation` or `auto`).
- **Tip:** Close external controller remappers (such as Steam Input or DS4Windows) if your controller sends double inputs or fails to respond.

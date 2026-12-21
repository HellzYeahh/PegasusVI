# Controls & Input Guide

## PegasusVI Hotkeys

| Input | Action |
|---|---|
| **`F1`** | Toggle **PegasusVI Settings Menu** (frosted translucent left panel; releases & displays mouse cursor automatically) |
| **`F2`** | Toggle **Performance HUD** |
| **`Shift + F2`** | Cycle Performance HUD style (`Simple` → `Medium` → `Extended`) |
| **`F3`** / **`Y`** *(in `F1` Menu)* | **Save & Restart** — flush `settings.ini` and cleanly relaunch with updated startup settings |
| **`F5`** | Toggle the built-in **Cheat & Director Menu** (`mods\pegasus_trainer.dll`; toggleable ON/OFF in Launcher → **Mods & Saves**) |
| **`F6`** / **`F8`** *(in-game)* | Toggle Mouse Y-invert / cycle Vehicle Camera Auto-Center (`Auto 1.5s` → `Off` → `On`) |
| **`F10`** | Capture **1-Key Black-Box Forensic Snapshot** (`captures/diag_<timestamp>_f<frame>/`: native lossless PNG, 1-frame GPU pass X-Ray, intermediate render targets, telemetry state, frametime history & log tail) |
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
  - Click **`Reset Tab`** to reset unlocked options in the current tab to `default`, or click **`[ × ]`** / **`Close (F1)`** to return to the game (mouse capture restores automatically if previously active).
- **Keyboard & Gamepad:**
  - `Up` / `Down` or D-Pad / Left Stick: move selection
  - `Enter` / `A`: open dropdown, confirm choice, or toggle switch
  - `Esc` / `B`: dismiss open dropdown or close menu
  - `Tab` / `PageUp` / `PageDown` / `LB` / `RB`: switch tabs

---

## Mouse & Keyboard Gameplay (`PEGASUS_CONTROLS=auto|mnk|pad`)

Click inside the game window to capture the mouse for Direct 1:1 Raw Input camera look; press `F1` or `Alt + Tab` to release the cursor at any time.

### Default PC Native Bindings (RDR2 PC + GTA V PC)

| Context | Action | Default Key / Button |
|---|---|---|
| **On Foot** | Move | `W` `A` `S` `D` |
| | Camera Look | Mouse movement (Direct 1:1 Raw Input) |
| | Shoot / Unarmed Melee | Left Mouse Button (`lmb_melee = 1` default) |
| | Aim / Lock-On (`LT`) | Right Mouse Button |
| | Sprint (`A`) / Jump (`X`) / Crouch (`LS`) | `Shift` / `Space` / `Ctrl` |
| | Reload / Melee (`B`) / Interact (`Y`) / Cover (`RB`) | `R` / `F` / `Q` |
| | Weapon & Item Wheel (`LB`) | Hold `Tab` (shows centered radial mouse cursor) |
| | Focus / Eagle Eye (`LS + RS`) | `CapsLock` / Middle Mouse Button |
| | World Map (1-tap toggle) / Pause Menu | `M` / `Esc` or `P` |
| | Look Behind (`RS`) / D-Pad (Phone, Minimap, Radio, Partner) | `C` / Arrow keys or `1` `2` `3` `4` |
| **`RMB` Lock-On** *(unarmed)* | Positive / Greet (`X`) · Negative / Threaten (`B`) · Rob / Interact (`Y`) · Extra / Defuse (`A`) · Bonus (`RB` / `D-Right`) | `E` · `F` · `R` · `Q` · `G` · `H` |
| **`Tab` Wheel** | Select Wedge · Switch `WEAPONS`/`ITEMS` (`RB`) · Prev/Next Item · Equip / Toggle Mask & Hat (`A`) | Mouse Cursor · `R` · `Q`/`E` or Scroll · `LMB`/`F`/`Space` |
| **Vehicles** | Gas / Brake / Steer / Handbrake | `W` / `S` / `A` `D` / `Space` (`keyboard_driving = 1` default) |
| | Enter/Exit (`Y`) · Horn (`LS`) · Headlights (`D-Right`) · Radio (`D-Left`) · Duck (`A`) | `F` · `E` · `H` · `Q` · `X` |
| | Drive-By Fire (`RB`) · Switch Weapon (`X`) · Look Behind (`RS`) · Cinematic Cam (`B`) | `LMB` · `Tab` · `C` · `R` / `V` |
| **Aircraft** *(pilot)* | Throttle (`RT`/`LT`) · Yaw (`X`/`B`) · Pitch · Roll · Gear (`LS`) · Fire (`RB`) | `W`/`S` · `A`/`D` · `Num8/5` or `↑`/`↓` · `Num4/6` or `←`/`→` · `G` · `Space`/`LMB` |
| **Menus & Map** | Accept (`A`) · Back (`B`) · Prev/Next Tab (`LB`/`RB`) · Navigate · Secondary (`X`/`Y`) | `Enter`/`Space` · `Esc`/`Backspace`/`RMB` · `Q`/`E` · `WASD`/Arrows · `F`/`R` |

Copy [`controls.example.ini`](controls.example.ini) to `controls.ini` in your PegasusVI root folder (or edit live in **`F1 → Controls`**) to customize sensitivity, Y-axis inversion, switch to `Classic PC`, or rebind any key.

### Live Zero-Restart Context-Aware Button Prompts (`PEGASUS_PROMPTS=auto|pc|xbox|playstation`)

- **Instant Live Hot-Swap:** Switching between Keyboard/Mouse, Xbox, and PlayStation controllers in `Auto` mode, changing `Button prompts` in **`F1 → Controls`**, or rebinding any key updates already-loaded HUD, menu, and radial wheel prompts immediately with zero restart required.
- **6 Context-Aware PC Key-Cap Profiles:** PC key prompts dynamically reflect the active input layer:
  - **On Foot:** active `controls.ini` binds (`Tab`, `Q`, `Shift`, `Space`, `R`, `F`, `M`, `Ctrl`, `C`, `E`, `LMB`, `RMB`).
  - **Menus & World Map:** `Q`/`E` Prev/Next Tab, `↵` Accept, `Esc` Back, `F`/`R` Secondary.
  - **`Tab` Radial Wheel:** `R` Switch `WEAPONS`/`ITEMS`, `Q`/`E` Prev/Next item, `LMB` Equip / Toggle Mask & Hat, `X`/`G` Quick Health & Adrenaline.
  - **`RMB` Unarmed Lock-On:** `E` Greet, `F` Threaten, `R` Rob/Grapple, `Q` Defuse, `G`/`H` Extra actions.
  - **Vehicles & Aircraft:** live driving (`W`/`S`, `Space` Handbrake, `E` Horn, `H` Headlights, `Q` Radio, `LMB` Drive-by Fire, `Tab` Switch Weapon, `V` Cinematic Cam) and pilot-seat flight (`W`/`S` Throttle, `A`/`D` Yaw, `G` Gear, `LMB` Weapons) glyphs when enabled.

---

## Controllers

- **Xbox / XInput:** Plug-and-play over USB or wireless.
- **PlayStation (DualSense, DualSense Edge, DualShock 4):** Supported natively over USB and Bluetooth via HID + `SDL3.dll`, including rumble, customizable lightbar (`PEGASUS_DS_LIGHTBAR`), optional adaptive triggers (`PEGASUS_DS_TRIGGERS=1`), and PlayStation button prompts (`PEGASUS_PROMPTS=playstation` or `auto`).
- **Tip:** Close external controller remappers (such as Steam Input or DS4Windows) if your controller sends double inputs or fails to respond.

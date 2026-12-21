//! INI persistence for user preferences (`pegasus_trainer.ini`) and saved
//! custom teleport coordinates (`pegasus_trainer_waypoints.ini`) inside the runtime `mods\` directory.

use std::fs;
use std::path::PathBuf;

use crate::host_bridge;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeKind {
    ObsidianGold = 0,
    MidnightNeon = 1,
    ViceSunset = 2,
}

impl ThemeKind {
    pub const ALL: &'static [ThemeKind] = &[
        ThemeKind::ObsidianGold,
        ThemeKind::MidnightNeon,
        ThemeKind::ViceSunset,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ObsidianGold => "Obsidian & Gold",
            Self::MidnightNeon => "Midnight Neon",
            Self::ViceSunset => "Vice Sunset",
        }
    }

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % Self::ALL.len()]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionMode {
    Center = 0,
    TopLeft = 1,
    TopRight = 2,
}

impl PositionMode {
    pub const ALL: &'static [PositionMode] = &[
        PositionMode::Center,
        PositionMode::TopLeft,
        PositionMode::TopRight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Center => "Center",
            Self::TopLeft => "Top-Left",
            Self::TopRight => "Top-Right",
        }
    }

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % Self::ALL.len()]
    }
}

pub const HOTKEY_CHOICES: &[(u8, &str)] = &[
    (0x74, "F5"),
    (0x72, "F3"),
    (0x73, "F4"),
    (0x75, "F6"),
    (0x77, "F8"),
    (0x78, "F9"),
    (0x79, "F10"),
    (0x2D, "Insert"),
];

pub const SCALE_CHOICES: &[(f32, &str)] = &[
    (0.0, "Auto"),
    (0.85, "0.85x"),
    (1.0, "1.00x"),
    (1.25, "1.25x"),
    (1.5, "1.50x"),
];

#[derive(Debug, Clone)]
pub struct TrainerPrefs {
    pub hotkey_idx: usize,
    pub controller_chord: bool,
    pub theme: ThemeKind,
    pub position: PositionMode,
    pub scale_idx: usize,
    pub spawn_inside_vehicle: bool,
    pub despawn_prev_vehicle: bool,
    pub noclip_speed: f32,
    pub freecam_speed: f32,
}

impl Default for TrainerPrefs {
    fn default() -> Self {
        Self {
            hotkey_idx: 0, // F5
            controller_chord: true,
            theme: ThemeKind::ObsidianGold,
            position: PositionMode::TopLeft,
            scale_idx: 0, // Auto
            spawn_inside_vehicle: true,
            despawn_prev_vehicle: true,
            noclip_speed: 2.0,
            freecam_speed: 1.5,
        }
    }
}

impl TrainerPrefs {
    pub fn hotkey_vk(&self) -> u8 {
        HOTKEY_CHOICES[self.hotkey_idx % HOTKEY_CHOICES.len()].0
    }

    pub fn hotkey_name(&self) -> &'static str {
        HOTKEY_CHOICES[self.hotkey_idx % HOTKEY_CHOICES.len()].1
    }

    pub fn scale_override(&self) -> f32 {
        SCALE_CHOICES[self.scale_idx % SCALE_CHOICES.len()].0
    }

    pub fn scale_label(&self) -> &'static str {
        SCALE_CHOICES[self.scale_idx % SCALE_CHOICES.len()].1
    }
}

#[derive(Debug, Clone)]
pub struct SavedWaypoint {
    pub name: String,
    pub pos: [f32; 3],
}

pub fn prefs_path() -> PathBuf {
    host_bridge::mods_dir().join("pegasus_trainer.ini")
}

pub fn waypoints_path() -> PathBuf {
    host_bridge::mods_dir().join("pegasus_trainer_waypoints.ini")
}

pub fn collected_path() -> PathBuf {
    host_bridge::mods_dir().join("pegasus_trainer_collected.ini")
}

pub fn load_collected() -> std::collections::HashSet<String> {
    let mut set = std::collections::HashSet::new();
    let Ok(text) = fs::read_to_string(collected_path()) else {
        return set;
    };
    for line in text.lines() {
        let s = line.trim();
        if !s.is_empty() && !s.starts_with('#') {
            set.insert(s.to_owned());
        }
    }
    set
}

pub fn save_collected(set: &std::collections::HashSet<String>) -> bool {
    let mut ids: Vec<&str> = set.iter().map(String::as_str).collect();
    ids.sort_unstable();
    let mut body = String::from("# PegasusVI Collectibles Progress Tracker\n");
    for id in ids {
        body.push_str(id);
        body.push('\n');
    }
    fs::write(collected_path(), body).is_ok()
}

pub fn load_prefs() -> TrainerPrefs {
    let mut p = TrainerPrefs::default();
    let Ok(text) = fs::read_to_string(prefs_path()) else {
        return p;
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        match k {
            "hotkey_idx" => {
                if let Ok(n) = v.parse::<usize>() {
                    p.hotkey_idx = n % HOTKEY_CHOICES.len();
                }
            }
            "controller_chord" => p.controller_chord = v == "1" || v.eq_ignore_ascii_case("true"),
            "theme" => {
                if let Ok(n) = v.parse::<usize>() {
                    p.theme = ThemeKind::from_index(n);
                }
            }
            "position" => {
                if let Ok(n) = v.parse::<usize>() {
                    p.position = PositionMode::from_index(n);
                }
            }
            "scale_idx" => {
                if let Ok(n) = v.parse::<usize>() {
                    p.scale_idx = n % SCALE_CHOICES.len();
                }
            }
            "spawn_inside_vehicle" => {
                p.spawn_inside_vehicle = v == "1" || v.eq_ignore_ascii_case("true")
            }
            "despawn_prev_vehicle" => {
                p.despawn_prev_vehicle = v == "1" || v.eq_ignore_ascii_case("true")
            }
            "noclip_speed" => {
                if let Ok(f) = v.parse::<f32>() {
                    p.noclip_speed = f.clamp(0.5, 10.0);
                }
            }
            "freecam_speed" => {
                if let Ok(f) = v.parse::<f32>() {
                    p.freecam_speed = f.clamp(0.5, 10.0);
                }
            }
            _ => {}
        }
    }
    p
}

pub fn save_prefs(p: &TrainerPrefs) -> bool {
    let body = format!(
        "# PegasusVI Cheat & Director Menu Preferences\n\
         [trainer]\n\
         hotkey_idx={}\n\
         controller_chord={}\n\
         theme={}\n\
         position={}\n\
         scale_idx={}\n\
         spawn_inside_vehicle={}\n\
         despawn_prev_vehicle={}\n\
         noclip_speed={:.2}\n\
         freecam_speed={:.2}\n",
        p.hotkey_idx,
        u8::from(p.controller_chord),
        p.theme as usize,
        p.position as usize,
        p.scale_idx,
        u8::from(p.spawn_inside_vehicle),
        u8::from(p.despawn_prev_vehicle),
        p.noclip_speed,
        p.freecam_speed
    );
    fs::write(prefs_path(), body).is_ok()
}

pub fn load_waypoints() -> Vec<SavedWaypoint> {
    let mut out = Vec::new();
    let Ok(text) = fs::read_to_string(waypoints_path()) else {
        return out;
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() < 4 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (
            parts[1].trim().parse::<f32>(),
            parts[2].trim().parse::<f32>(),
            parts[3].trim().parse::<f32>(),
        ) else {
            continue;
        };
        if x.is_finite() && y.is_finite() && z.is_finite() {
            out.push(SavedWaypoint {
                name: parts[0].trim().to_owned(),
                pos: [x, y, z],
            });
        }
    }
    out
}

pub fn save_waypoints(list: &[SavedWaypoint]) -> bool {
    let mut body = String::from("# PegasusVI Saved Trainer Waypoints (Name|X|Y|Z)\n");
    for wp in list {
        let safe_name = wp.name.replace('|', "/");
        body.push_str(&format!(
            "{safe_name}|{:.2}|{:.2}|{:.2}\n",
            wp.pos[0], wp.pos[1], wp.pos[2]
        ));
    }
    fs::write(waypoints_path(), body).is_ok()
}

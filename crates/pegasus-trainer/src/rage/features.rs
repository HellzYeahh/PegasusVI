//! Unified per-frame RAGE 1.0.2.1 feature runtime running strictly on the
//! elected game script thread. Processes queued UI commands and maintains
//! toggled cheats, async entity/weapon spawns, safe ground-Z teleports,
//! NoClip, Detached Freecam, Bodyguards, and Nearest NPC Inspector.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use super::memory_ops::{self, BUCKET_BANK, BUCKET_WALLET, WalletBalances};
use super::natives::{self, EntityRef, NativeCaller, Vec3, f32_cell, ret_bool, ret_f32, ret_i32};
use super::script_hook::ScriptContext;
use crate::catalog::WEATHER_PRESETS;
use crate::hash;
use crate::host_bridge;

/// Live snapshot of game state mirrored to the UI thread (read-only).
#[derive(Clone, Debug, Default)]
pub struct TelemetrySnapshot {
    pub in_world: bool,
    pub player_pos: [f32; 3],
    pub player_heading: f32,
    pub health: i32,
    pub max_health: i32,
    pub wanted_level: i32,
    pub in_vehicle: bool,
    pub clock_hour: i32,
    pub clock_min: i32,
    pub balances: WalletBalances,
    pub wallet_supported: bool,
    pub relationship: i32,
    pub bodyguard_count: usize,
    pub nearest_npc_dist: f32,
    pub nearest_npc_hp: i32,
    pub nearest_npc_model: u64,
    pub status_toast: String,
    pub status_seq: u64,
    pub valid_weapons: Vec<(u32, &'static str)>,
}

/// Toggleable runtime cheat state (mirrored both to UI and script tick).
#[derive(Clone, Debug)]
pub struct CheatToggles {
    // Player
    pub god_mode: bool,
    pub fast_regen: bool,
    pub never_wanted: bool,
    pub wanted_target: i32,
    pub unlimited_stamina: bool,
    pub unlimited_focus: bool,
    pub invisible: bool,
    pub see_through: bool,
    pub no_ragdoll: bool,
    pub freeze_player: bool,
    pub first_person: bool,
    pub noclip: bool,
    pub noclip_speed: f32,
    pub super_run_mult: f32,
    pub super_jump_mult: f32,
    pub criminal_mode: usize,
    pub jason_stats: [i32; 4],
    pub lucia_stats: [i32; 4],
    pub relationship_target: i32,
    // Vehicles
    pub spawn_inside_vehicle: bool,
    pub despawn_prev_vehicle: bool,
    pub vehicle_god: bool,
    pub vehicle_auto_repair: bool,
    pub vehicle_speed_mult: f32,
    pub vehicle_grip: f32,
    pub vehicle_brake_mode: usize,
    pub vehicle_jump_height: f32,
    pub vehicle_inf_fuel: bool,
    pub horn_boost: bool,
    pub seatbelt: bool,
    pub auto_drive_active: bool,
    // Weapons
    pub infinite_ammo: bool,
    pub no_reload: bool,
    pub impact_mode: usize, // 0=Off, 1=Explosive, 2=Incendiary, 3=TeleportGun, 4=DeleteGun, 5=ForceGun
    pub explosive_melee: bool,
    pub one_hit_kill: bool,
    // World & Director
    pub weather_idx: usize,
    pub freeze_weather: bool,
    pub snow_level: f32,
    pub clock_hour: i32,
    pub clock_min: i32,
    pub freeze_time: bool,
    pub time_scale: f32,
    pub moon_gravity: bool,
    pub freeze_world: bool,
    pub freecam: bool,
    pub freecam_speed: f32,
    pub freecam_fov: f32,
    pub ghost_observer: bool,
    pub clear_radius: f32,
    pub traffic_density: f32,
    pub ped_density: f32,
}

impl Default for CheatToggles {
    fn default() -> Self {
        Self {
            god_mode: false,
            fast_regen: false,
            never_wanted: false,
            wanted_target: 0,
            unlimited_stamina: false,
            unlimited_focus: false,
            invisible: false,
            see_through: false,
            no_ragdoll: false,
            freeze_player: false,
            first_person: false,
            noclip: false,
            noclip_speed: 2.0,
            super_run_mult: 1.0,
            super_jump_mult: 1.0,
            criminal_mode: 0,
            jason_stats: [100, 100, 100, 100],
            lucia_stats: [100, 100, 100, 100],
            relationship_target: 100,
            spawn_inside_vehicle: true,
            despawn_prev_vehicle: true,
            vehicle_god: false,
            vehicle_auto_repair: false,
            vehicle_speed_mult: 1.0,
            vehicle_grip: 1.0,
            vehicle_brake_mode: 0,
            vehicle_jump_height: 4.0,
            vehicle_inf_fuel: false,
            horn_boost: false,
            seatbelt: false,
            auto_drive_active: false,
            infinite_ammo: false,
            no_reload: false,
            impact_mode: 0,
            explosive_melee: false,
            one_hit_kill: false,
            weather_idx: 0,
            freeze_weather: false,
            snow_level: -0.01,
            clock_hour: 12,
            clock_min: 0,
            freeze_time: false,
            time_scale: 1.0,
            moon_gravity: false,
            freeze_world: false,
            freecam: false,
            freecam_speed: 1.5,
            freecam_fov: 65.0,
            ghost_observer: false,
            clear_radius: 100.0,
            traffic_density: 1.0,
            ped_density: 1.0,
        }
    }
}

/// One-shot actions queued by UI and executed on the elected script thread.
#[derive(Clone, Debug)]
pub enum TrainerCommand {
    // Player
    HealAndArmor,
    ClearWanted,
    SetWanted(i32),
    AdjustCash { bank: bool, delta: i64 },
    SetCash { bank: bool, amount: i64 },
    ApplyRelationship(i32),
    ApplyCriminalMode(usize),
    ApplyCharStats { is_lucia: bool, ranks: [i32; 4] },
    MorphModel { model_key: u64, label: String },
    RestoreStoryCharacter,
    EquipBodyArmorVest,
    // Teleports
    TeleportExact { pos: [f32; 3], label: String },
    TeleportGround { pos: [f32; 3], label: String },
    TeleportWaypoint,
    UndoTeleport,
    NudgeForward(f32),
    NudgeUp(f32),
    // Vehicles
    SpawnVehicle { model_key: u64, label: String },
    RepairAndWashVehicle,
    FlipVehicleUpright,
    VehicleHop,
    ToggleVehicleDoors,
    AutoDriveWaypoint,
    AutoDriveWander,
    AutoDriveStop,
    DeleteCurrentVehicle,
    BringNearestVehicle,
    // Weapons
    GiveWeapon { hash: u32, name: String },
    GiveTacticalLoadout,
    RefillAmmo,
    // World / Peds / Director
    ApplyWeather { idx: usize },
    ReleaseWeather,
    ApplySnow(f32),
    ApplyClock { hour: i32, min: i32 },
    MovePlayerToCamera,
    SpawnBodyguard { model_key: u64, label: String },
    DismissBodyguards,
    SpawnAmbientPed { model_key: u64, label: String },
    NearestNpcHeal,
    NearestNpcFreezeToggle,
    NearestNpcPlayAs,
    NearestNpcDelete,
    ClearArea { mode: u8 }, // 0=All, 1=Peds, 2=Vehicles, 3=Police
    NukeWaypoint,
    RevealMapFow,
}

static COMMAND_QUEUE: Mutex<VecDeque<TrainerCommand>> = Mutex::new(VecDeque::new());
static TOGGLES: Mutex<CheatToggles> = Mutex::new(CheatToggles {
    god_mode: false,
    fast_regen: false,
    never_wanted: false,
    wanted_target: 0,
    unlimited_stamina: false,
    unlimited_focus: false,
    invisible: false,
    see_through: false,
    no_ragdoll: false,
    freeze_player: false,
    first_person: false,
    noclip: false,
    noclip_speed: 2.0,
    super_run_mult: 1.0,
    super_jump_mult: 1.0,
    criminal_mode: 0,
    jason_stats: [100, 100, 100, 100],
    lucia_stats: [100, 100, 100, 100],
    relationship_target: 100,
    spawn_inside_vehicle: true,
    despawn_prev_vehicle: true,
    vehicle_god: false,
    vehicle_auto_repair: false,
    vehicle_speed_mult: 1.0,
    vehicle_grip: 1.0,
    vehicle_brake_mode: 0,
    vehicle_jump_height: 4.0,
    vehicle_inf_fuel: false,
    horn_boost: false,
    seatbelt: false,
    auto_drive_active: false,
    infinite_ammo: false,
    no_reload: false,
    impact_mode: 0,
    explosive_melee: false,
    one_hit_kill: false,
    weather_idx: 0,
    freeze_weather: false,
    snow_level: -0.01,
    clock_hour: 12,
    clock_min: 0,
    freeze_time: false,
    time_scale: 1.0,
    moon_gravity: false,
    freeze_world: false,
    freecam: false,
    freecam_speed: 1.5,
    freecam_fov: 65.0,
    ghost_observer: false,
    clear_radius: 100.0,
    traffic_density: 1.0,
    ped_density: 1.0,
});
static TELEMETRY: Mutex<TelemetrySnapshot> = Mutex::new(TelemetrySnapshot {
    in_world: false,
    player_pos: [0.0; 3],
    player_heading: 0.0,
    health: 0,
    max_health: 0,
    wanted_level: 0,
    in_vehicle: false,
    clock_hour: 12,
    clock_min: 0,
    balances: WalletBalances {
        cash: 0,
        bank: 0,
        stash: 0,
    },
    wallet_supported: false,
    relationship: -1,
    bodyguard_count: 0,
    nearest_npc_dist: -1.0,
    nearest_npc_hp: 0,
    nearest_npc_model: 0,
    status_toast: String::new(),
    status_seq: 0,
    valid_weapons: Vec::new(),
});

pub fn enqueue(cmd: TrainerCommand) {
    COMMAND_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(cmd);
}

pub fn with_toggles<R>(f: impl FnOnce(&mut CheatToggles) -> R) -> R {
    let mut g = TOGGLES.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g)
}

pub fn toggles_snapshot() -> CheatToggles {
    TOGGLES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn telemetry_snapshot() -> TelemetrySnapshot {
    TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn push_toast(msg: impl Into<String>) {
    let s = msg.into();
    host_bridge::log_line(&format!("toast: {s}"));
    let mut t = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    t.status_toast = s;
    t.status_seq = t.status_seq.wrapping_add(1);
}

// ============================================================================
// Script-thread-local runtime state (accessed solely from elected script tick)
// ============================================================================

enum AsyncJobKind {
    SpawnVehicle {
        model_key: u64,
        label: String,
        enter: bool,
        despawn_prev: bool,
    },
    SpawnPed {
        model_key: u64,
        label: String,
        role: PedSpawnRole,
    },
    GiveWeapon {
        hash: u32,
        name: String,
        equip: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PedSpawnRole {
    Bodyguard,
    Ambient,
    MorphPlayer,
}

enum AsyncStage {
    LoadingModel { model_key: u64, frames: u32 },
    WaitingTask { holder: [u64; 4], frames: u32 },
}

struct PendingAsyncJob {
    kind: AsyncJobKind,
    stage: AsyncStage,
}

struct GroundTeleportState {
    entity: EntityRef,
    target_xy: [f32; 2],
    hint_z: f32,
    label: String,
    step_idx: usize,
    step_frames: u32,
    found_z: Option<f32>,
    settle_frames: u32,
    exact_mode: bool,
    home: Vec3,
}

struct RescueWatch {
    entity: EntityRef,
    pos: Vec3,
    floor_z: f32,
    home: Vec3,
    frames_left: u32,
    rescues: u32,
}

struct FowRevealState {
    x: f32,
    y: f32,
    active: bool,
}

struct ScriptState {
    prev_toggles: CheatToggles,
    last_tick: Option<Instant>,
    slow_counter: u32,
    weapons_validated: bool,
    // Teleport history & active landing
    last_pos_before_tp: Option<Vec3>,
    active_tp: Option<GroundTeleportState>,
    rescue_watch: Option<RescueWatch>,
    // NoClip
    noclip_on: bool,
    noclip_ent: EntityRef,
    noclip_pos: Vec3,
    noclip_land_frames: u32,
    // Freecam
    freecam_on: bool,
    freecam_handle: i32,
    freecam_using_noclip: bool,
    freecam_pos: Vec3,
    freecam_start: Vec3,
    freecam_yaw: f32,
    freecam_pitch: f32,
    freecam_last_gp_rot: Option<Vec3>,
    // Vehicles & Morph & Bodyguards
    last_spawned_vehicle: EntityRef,
    original_story_ped: EntityRef,
    morphed_ped: EntityRef,
    bodyguards: Vec<EntityRef>,
    nearest_npc: EntityRef,
    nearest_npc_frozen: bool,
    // Async queue
    pending_jobs: VecDeque<PendingAsyncJob>,
    // Incremental FoW reveal
    fow: FowRevealState,
    // Super jump state
    was_in_air: bool,
    jump_protect_frames: u32,
    doors_opened: bool,
    // Automated benchmark highway driving harness (`PEGASUS_BENCH_DRIVE=highway|highway_day`)
    bench_drive: BenchDriveState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchDrivePhase {
    Off,
    WaitWorld,
    WaitTeleport,
    SpawnVehicle,
    WaitSeated,
    Driving,
}

struct BenchDriveState {
    phase: BenchDrivePhase,
    night: bool,
    ticks_in_phase: u32,
    leg: usize,
    spawn_retries: u32,
    last_pos: Option<Vec3>,
    dist_total_m: f32,
    stuck_ticks: u32,
    last_log_tick: u32,
}

impl Default for BenchDriveState {
    fn default() -> Self {
        let mode = std::env::var("PEGASUS_BENCH_DRIVE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let (phase, night) = match mode.as_deref() {
            Some("1" | "on" | "true" | "highway" | "highway_night" | "night") => {
                (BenchDrivePhase::WaitWorld, true)
            }
            Some("highway_day" | "day") => (BenchDrivePhase::WaitWorld, false),
            _ => (BenchDrivePhase::Off, true),
        };
        Self {
            phase,
            night,
            ticks_in_phase: 0,
            leg: 0,
            spawn_retries: 0,
            last_pos: None,
            dist_total_m: 0.0,
            stuck_ticks: 0,
            last_log_tick: 0,
        }
    }
}

impl Default for ScriptState {
    fn default() -> Self {
        Self {
            prev_toggles: CheatToggles::default(),
            last_tick: None,
            slow_counter: 0,
            weapons_validated: false,
            last_pos_before_tp: None,
            active_tp: None,
            rescue_watch: None,
            noclip_on: false,
            noclip_ent: EntityRef::default(),
            noclip_pos: Vec3::default(),
            noclip_land_frames: 0,
            freecam_on: false,
            freecam_handle: -1,
            freecam_using_noclip: false,
            freecam_pos: Vec3::default(),
            freecam_start: Vec3::default(),
            freecam_yaw: 0.0,
            freecam_pitch: 0.0,
            freecam_last_gp_rot: None,
            last_spawned_vehicle: EntityRef::default(),
            original_story_ped: EntityRef::default(),
            morphed_ped: EntityRef::default(),
            bodyguards: Vec::new(),
            nearest_npc: EntityRef::default(),
            nearest_npc_frozen: false,
            pending_jobs: VecDeque::new(),
            fow: FowRevealState {
                x: -10500.0,
                y: -8700.0,
                active: false,
            },
            was_in_air: false,
            jump_protect_frames: 0,
            doors_opened: false,
            bench_drive: BenchDriveState::default(),
        }
    }
}

static SCRIPT_STATE: Mutex<Option<ScriptState>> = Mutex::new(None);

/// Entry point called once per game frame from `script_hook::script_tick_inner`.
pub fn on_script_tick(ctx: &ScriptContext<'_>) {
    let mut guard = SCRIPT_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(ScriptState::default);

    let now = Instant::now();
    let dt = st
        .last_tick
        .map(|prev| now.duration_since(prev).as_secs_f32().clamp(0.001, 0.1))
        .unwrap_or(0.016);
    st.last_tick = Some(now);
    st.slow_counter = st.slow_counter.wrapping_add(1);

    let ped = ctx.natives.player_ped();
    if !ctx.natives.exists(ped) {
        return;
    }

    // One-time runtime weapon validation against `IS_WEAPON_VALID`.
    if !st.weapons_validated {
        st.weapons_validated = true;
        let mut valid = Vec::new();
        for w in crate::catalog::WEAPONS_RAW {
            if w.hash == 0x5595_784F {
                continue;
            }
            if ctx
                .natives
                .call(natives::IS_WEAPON_VALID, &[u64::from(w.hash)])
                .is_some_and(ret_bool)
            {
                valid.push((w.hash, w.name));
            }
        }
        host_bridge::log_line(&format!(
            "features: validated {} live weapons on 1.0.2.1",
            valid.len()
        ));
        TELEMETRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .valid_weapons = valid;
    }

    let toggles = toggles_snapshot();

    // 1. Drain queued one-shot UI commands (up to 4 per frame to stay zero-hitch).
    for _ in 0..4 {
        let cmd = COMMAND_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        let Some(cmd) = cmd else { break };
        handle_command(ctx, st, &toggles, ped, cmd);
    }

    // 2. Step continuous toggles & per-frame mechanics.
    tick_toggles(ctx, st, &toggles, ped, dt);
    tick_noclip(ctx, st, &toggles, ped, dt);
    tick_freecam(ctx, st, &toggles, ped, dt);
    tick_teleport_landing(ctx, st);
    tick_async_jobs(ctx, st, ped);
    tick_fow_reveal(ctx, st);
    tick_bench_drive(ctx, st, ped);

    // 3. Periodic (~4 Hz) telemetry + bodyguard maintenance + nearest NPC refresh.
    if st.slow_counter.is_multiple_of(15) {
        refresh_telemetry_and_npcs(ctx, st, ped);
        maintain_bodyguards(ctx, st, ped);
    }

    st.prev_toggles = toggles;
}

fn handle_command(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    toggles: &CheatToggles,
    ped: EntityRef,
    cmd: TrainerCommand,
) {
    let n = &ctx.natives;
    match cmd {
        TrainerCommand::HealAndArmor => {
            let max_hp = n
                .call(natives::GET_ENTITY_MAX_HEALTH, &[ped.lo, ped.hi, 0])
                .map(ret_i32)
                .unwrap_or(200)
                .max(100);
            let _ = n.call(
                natives::SET_ENTITY_HEALTH,
                &[ped.lo, ped.hi, max_hp as u64, 0, 0, 0, 0],
            );
            let _ = n.call(
                natives::SET_PED_ARMOUR_PROFILE,
                &[
                    ped.lo,
                    ped.hi,
                    u64::from(hash::joaat("standard_player_armour")),
                ],
            );
            for vital in 0..6u64 {
                if let Some(r) = n.call(natives::VI_GET_PED_VITAL_MAX, &[ped.lo, ped.hi, vital]) {
                    let mx = ret_f32(r);
                    if mx > 0.0 {
                        let _ = n.call(
                            natives::VI_SET_PED_VITAL,
                            &[ped.lo, ped.hi, f32_cell(mx), vital],
                        );
                    }
                }
            }
            push_toast(format!("Healed to {max_hp} HP & refilled vitals/armor"));
        }
        TrainerCommand::ClearWanted => {
            let _ = n.call(natives::CLEAR_PLAYER_WANTED_LEVEL, &[ped.lo, ped.hi]);
            push_toast("Wanted level cleared");
        }
        TrainerCommand::SetWanted(level) => {
            let lv = level.clamp(0, 6);
            let _ = n.call(natives::CLEAR_PLAYER_WANTED_LEVEL, &[ped.lo, ped.hi]);
            let _ = n.call(natives::SET_MAX_WANTED_LEVEL, &[lv.max(5) as u64]);
            if lv > 0 {
                let _ = n.call(
                    natives::VI_RAISE_PLAYER_WANTED_LEVEL,
                    &[ped.lo, ped.hi, lv as u64],
                );
            }
            push_toast(format!("Wanted level set to {lv} star(s)"));
        }
        TrainerCommand::AdjustCash { bank, delta } => {
            let bucket = if bank { BUCKET_BANK } else { BUCKET_WALLET };
            match memory_ops::adjust_bucket_cash(ctx.info, bucket, delta, None) {
                Ok(new_val) => push_toast(format!(
                    "{} balance -> ${}",
                    if bank { "Bank" } else { "Wallet" },
                    new_val
                )),
                Err(why) => push_toast(format!("Cash edit failed: {why}")),
            }
        }
        TrainerCommand::SetCash { bank, amount } => {
            let bucket = if bank { BUCKET_BANK } else { BUCKET_WALLET };
            match memory_ops::adjust_bucket_cash(ctx.info, bucket, 0, Some(amount)) {
                Ok(new_val) => push_toast(format!(
                    "{} set to ${}",
                    if bank { "Bank" } else { "Wallet" },
                    new_val
                )),
                Err(why) => push_toast(format!("Cash edit failed: {why}")),
            }
        }
        TrainerCommand::ApplyRelationship(points) => {
            match memory_ops::set_relationship(ctx.info, n, points) {
                Ok(v) => push_toast(format!("Jason-Lucia relationship set to {v}/100")),
                Err(why) => push_toast(format!("Relationship failed: {why}")),
            }
        }
        TrainerCommand::ApplyCriminalMode(mode) => {
            const PROTAGS: [u64; 4] = [0x072B_3FF4, 0x257E_5BAC, 0xD058_819F, 0x2FE5_AF54];
            let lv = (mode.min(4)) as u64;
            for p in PROTAGS {
                let _ = n.call(natives::CRIMINAL_LEVEL, &[p, lv]);
                let _ = n.call(natives::CRIMINAL_STATE, &[p, lv]);
            }
            let name = crate::catalog::CRIMINAL_TEMPERAMENTS
                .get(mode)
                .copied()
                .unwrap_or("Updated");
            push_toast(format!("Criminal temperament -> {name}"));
        }
        TrainerCommand::ApplyCharStats { is_lucia, ranks } => {
            const CHARS: [u64; 2] = [0x2FE5_AF54, 0x257E_5BAC]; // Lucia, Jason
            const SCOPES: [u32; 2] = [0xB363_4B85, 0x2535_0E5C];
            const ATTRS: [u32; 4] = [0x9DCA_FF51, 0xBCE5_4899, 0x5370_CE85, 0x3FCF_821A];
            let ci = usize::from(!is_lucia);
            for (attr, &rank) in ranks.iter().enumerate() {
                let val = rank.clamp(0, 100) as u64;
                let _ = n.call(natives::RANK_SET, &[CHARS[ci], attr as u64, val]);
                let _ = n.call(natives::RANK_SET, &[CHARS[ci], (attr + 30) as u64, val]);
                for kind in [0xE118_B47Eu32, 0x87F4_1B44u32] {
                    let stat_id = [
                        u64::from(kind) | (u64::from(ATTRS[attr]) << 32),
                        u64::from(SCOPES[ci]) | 0xFFFF_FFFF_0000_0000,
                    ];
                    let ptr = stat_id.as_ptr() as usize as u64;
                    let _ = n.call(natives::STAT_SET, &[ptr, val]);
                }
            }
            push_toast(format!(
                "Updated {} attributes",
                if is_lucia { "Lucia" } else { "Jason" }
            ));
        }
        TrainerCommand::MorphModel { model_key, label } => {
            if !st.original_story_ped.valid() {
                st.original_story_ped = ped;
            }
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::SpawnPed {
                    model_key,
                    label: label.clone(),
                    role: PedSpawnRole::MorphPlayer,
                },
                stage: AsyncStage::LoadingModel {
                    model_key,
                    frames: 0,
                },
            });
            push_toast(format!("Morphing into {label}..."));
        }
        TrainerCommand::RestoreStoryCharacter => {
            if n.exists(st.original_story_ped) && st.original_story_ped != ped {
                let here = n.coords(ped);
                let orig = st.original_story_ped;
                n.set_coords(orig, here);
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[orig.lo, orig.hi, 0]);
                let _ = n.call(natives::SET_ENTITY_COLLISION, &[orig.lo, orig.hi, 1, 1, 0]);
                let _ = n.call(natives::SET_ENTITY_VISIBLE, &[orig.lo, orig.hi, 1]);
                let pidx = n.player_index() as u64;
                let _ = n.call(
                    natives::CHANGE_PLAYER_PED,
                    &[pidx, orig.lo, orig.hi, 1, 1, 0],
                );
                if n.exists(st.morphed_ped) && st.morphed_ped != orig {
                    n.delete_entity(st.morphed_ped);
                }
                st.morphed_ped = EntityRef::default();
                push_toast("Restored story protagonist");
            } else {
                push_toast("Already playing your story character");
            }
        }
        TrainerCommand::EquipBodyArmorVest => {
            let _ = n.call(
                natives::SET_PED_ARMOUR_PROFILE,
                &[
                    ped.lo,
                    ped.hi,
                    u64::from(hash::joaat("standard_player_armour")),
                ],
            );
            let vest_hash = 0x63EE_BFA8u32; // Black Body Armor
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::GiveWeapon {
                    hash: vest_hash,
                    name: "Body Armor Vest".into(),
                    equip: false,
                },
                stage: AsyncStage::LoadingModel {
                    model_key: 0,
                    frames: 0,
                },
            });
            push_toast("Applying Body Armor Vest...");
        }
        TrainerCommand::TeleportExact { pos, label } => {
            start_teleport(ctx, st, Vec3::new(pos[0], pos[1], pos[2]), true, label);
        }
        TrainerCommand::TeleportGround { pos, label } => {
            start_teleport(ctx, st, Vec3::new(pos[0], pos[1], pos[2]), false, label);
        }
        TrainerCommand::TeleportWaypoint => {
            let active = n
                .call(natives::IS_WAYPOINT_ACTIVE, &[])
                .is_some_and(ret_bool);
            if !active {
                push_toast("No map waypoint set");
                return;
            }
            if let Some(r) = n.call(natives::GET_ACTIVE_WAYPOINT_COORDS, &[]) {
                let wp = Vec3::from_ret(r);
                start_teleport(ctx, st, wp, false, "Map Waypoint".into());
            } else {
                push_toast("Waypoint coords unavailable");
            }
        }
        TrainerCommand::UndoTeleport => {
            if let Some(prev) = st.last_pos_before_tp {
                start_teleport(ctx, st, prev, true, "Previous Position".into());
            } else {
                push_toast("No previous teleport recorded");
            }
        }
        TrainerCommand::NudgeForward(dist) => {
            let mover = n.mover();
            let cur = n.coords(mover);
            let fwd = n.forward_vec(mover);
            st.last_pos_before_tp = Some(cur);
            n.set_coords(
                mover,
                Vec3::new(cur.x + fwd.x * dist, cur.y + fwd.y * dist, cur.z + 0.5),
            );
            push_toast(format!("Nudged forward {dist:.0}m"));
        }
        TrainerCommand::NudgeUp(dz) => {
            let mover = n.mover();
            let cur = n.coords(mover);
            st.last_pos_before_tp = Some(cur);
            n.set_coords(mover, Vec3::new(cur.x, cur.y, cur.z + dz));
            push_toast(format!("Nudged up {dz:.0}m"));
        }
        TrainerCommand::SpawnVehicle { model_key, label } => {
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::SpawnVehicle {
                    model_key,
                    label: label.clone(),
                    enter: toggles.spawn_inside_vehicle,
                    despawn_prev: toggles.despawn_prev_vehicle,
                },
                stage: AsyncStage::LoadingModel {
                    model_key,
                    frames: 0,
                },
            });
            push_toast(format!("Spawning {label}..."));
        }
        TrainerCommand::RepairAndWashVehicle => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                let _ = n.call(natives::SET_VEHICLE_FIXED, &[veh.lo, veh.hi]);
                let _ = n.call(
                    natives::SET_VEHICLE_DIRT_LEVEL,
                    &[veh.lo, veh.hi, f32_cell(0.0)],
                );
                let _ = n.call(natives::RESET_ALL_VEHICLE_DIRT, &[veh.lo, veh.hi]);
                push_toast("Vehicle repaired & washed");
            } else {
                push_toast("Enter a vehicle first");
            }
        }
        TrainerCommand::FlipVehicleUpright => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                let _ = n.call(
                    natives::SET_VEHICLE_ON_GROUND_PROPERLY,
                    &[veh.lo, veh.hi, 1, 0, 1],
                );
                push_toast("Vehicle flipped upright");
            } else {
                push_toast("Enter a vehicle first");
            }
        }
        TrainerCommand::VehicleHop => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                let kick = (2.0 * 9.81 * toggles.vehicle_jump_height.clamp(1.0, 12.0)).sqrt();
                let fv = Vec3::new(0.0, 0.0, kick).to_cells();
                let _ = n.call(
                    natives::APPLY_FORCE_TO_ENTITY_COM,
                    &[veh.lo, veh.hi, 1, fv[0], fv[1], 0, 0, 1, 0],
                );
                push_toast(format!("Vehicle hop ({:.1}m)", toggles.vehicle_jump_height));
            } else {
                push_toast("Enter a vehicle first");
            }
        }
        TrainerCommand::ToggleVehicleDoors => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                st.doors_opened = !st.doors_opened;
                if st.doors_opened {
                    for door in 0..6u64 {
                        let _ = n.call(
                            natives::SET_VEHICLE_DOOR_OPEN,
                            &[veh.lo, veh.hi, door, 0, 0],
                        );
                    }
                    push_toast("Opened all vehicle doors");
                } else {
                    let _ = n.call(natives::SET_VEHICLE_DOORS_SHUT, &[veh.lo, veh.hi, 0]);
                    push_toast("Closed all vehicle doors");
                }
            } else {
                push_toast("Enter a vehicle first");
            }
        }
        TrainerCommand::AutoDriveWaypoint => {
            let veh = n.current_vehicle(ped);
            if !n.exists(veh) {
                push_toast("Enter a vehicle first");
            } else if !n
                .call(natives::IS_WAYPOINT_ACTIVE, &[])
                .is_some_and(ret_bool)
            {
                push_toast("Set a map waypoint first");
            } else if let Some(r) = n.call(natives::GET_ACTIVE_WAYPOINT_COORDS, &[]) {
                let wp = Vec3::from_ret(r).to_cells();
                let _ = n.call(
                    natives::TASK_VEHICLE_DRIVE_TO_COORD,
                    &[
                        ped.lo,
                        ped.hi,
                        veh.lo,
                        veh.hi,
                        wp[0],
                        wp[1],
                        f32_cell(28.0),
                        0,
                        0,
                        786603,
                        f32_cell(12.0),
                        f32_cell(1.0),
                    ],
                );
                with_toggles(|tg| tg.auto_drive_active = true);
                push_toast("Auto-Drive engaged -> Map Waypoint");
            }
        }
        TrainerCommand::AutoDriveWander => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                let _ = n.call(
                    natives::TASK_VEHICLE_DRIVE_WANDER,
                    &[ped.lo, ped.hi, veh.lo, veh.hi, f32_cell(22.0), 786603, 0],
                );
                with_toggles(|tg| tg.auto_drive_active = true);
                push_toast("Auto-Drive engaged -> Cruise Leonida");
            } else {
                push_toast("Enter a vehicle first");
            }
        }
        TrainerCommand::AutoDriveStop => {
            let _ = n.call(natives::CLEAR_PED_TASKS, &[ped.lo, ped.hi, 1, 1]);
            with_toggles(|tg| tg.auto_drive_active = false);
            push_toast("Auto-Drive stopped");
        }
        TrainerCommand::DeleteCurrentVehicle => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                n.delete_entity(veh);
                push_toast("Vehicle deleted");
            } else {
                push_toast("Not in a vehicle");
            }
        }
        TrainerCommand::BringNearestVehicle => {
            let mut buf = [0u64; 66];
            buf[0] = 32;
            let ptr = buf.as_mut_ptr() as usize as u64;
            let _ = n.call(natives::GET_PED_NEARBY_VEHICLES, &[ped.lo, ped.hi, ptr]);
            let me_pos = n.coords(ped);
            let fwd = n.forward_vec(ped);
            let mut best: Option<(f32, EntityRef)> = None;
            let cur_veh = n.current_vehicle(ped);
            for i in 0..32 {
                let e = EntityRef {
                    lo: buf[1 + i * 2],
                    hi: buf[2 + i * 2],
                };
                if e.valid() && e != cur_veh && n.exists(e) {
                    let d = n.coords(e).dist(me_pos);
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, e));
                    }
                }
            }
            if let Some((_, veh)) = best {
                n.set_coords(
                    veh,
                    Vec3::new(
                        me_pos.x + fwd.x * 5.0,
                        me_pos.y + fwd.y * 5.0,
                        me_pos.z + 0.5,
                    ),
                );
                let _ = n.call(
                    natives::SET_VEHICLE_ON_GROUND_PROPERLY,
                    &[veh.lo, veh.hi, 1, 0, 1],
                );
                push_toast("Brought nearest vehicle");
            } else {
                push_toast("No nearby vehicle found");
            }
        }
        TrainerCommand::GiveWeapon { hash, name } => {
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::GiveWeapon {
                    hash,
                    name: name.clone(),
                    equip: true,
                },
                stage: AsyncStage::LoadingModel {
                    model_key: 0,
                    frames: 0,
                },
            });
            push_toast(format!("Granting {name}..."));
        }
        TrainerCommand::GiveTacticalLoadout => {
            let valid = TELEMETRY
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .valid_weapons
                .clone();
            let mut queued = 0usize;
            for want in crate::catalog::TACTICAL_LOADOUT_NAMES {
                if let Some(&(h, nm)) = valid
                    .iter()
                    .find(|(_, name)| name.eq_ignore_ascii_case(want))
                {
                    st.pending_jobs.push_back(PendingAsyncJob {
                        kind: AsyncJobKind::GiveWeapon {
                            hash: h,
                            name: nm.to_owned(),
                            equip: queued == 0,
                        },
                        stage: AsyncStage::LoadingModel {
                            model_key: 0,
                            frames: 0,
                        },
                    });
                    queued += 1;
                }
            }
            push_toast(format!("Queuing tactical arsenal ({queued} weapons)"));
        }
        TrainerCommand::RefillAmmo => {
            let mut out = [0u64; 2];
            let ptr = out.as_mut_ptr() as usize as u64;
            let _ = n.call(
                natives::GET_CURRENT_PED_WEAPON,
                &[ped.lo, ped.hi, ptr, 0, 0],
            );
            let wpn = out[0] as u32;
            if wpn != 0 {
                fill_weapon_ammo(n, ped, wpn);
                push_toast("Current weapon ammo refilled");
            } else {
                push_toast("Equip a firearm first");
            }
        }
        TrainerCommand::ApplyWeather { idx } => {
            let (id, label) = WEATHER_PRESETS[idx % WEATHER_PRESETS.len()];
            let wh = hash::joaat(id);
            let _ = n.call(
                natives::SET_WEATHER_TYPE,
                &[u64::from(wh), 1, 1, 0, f32_cell(0.0), 2, 0],
            );
            push_toast(format!("Weather -> {label}"));
        }
        TrainerCommand::ReleaseWeather => {
            let _ = n.call(natives::SET_WEATHER_FROZEN, &[0]);
            let _ = n.call(natives::CLEAR_WEATHER_TYPE_PERSIST, &[]);
            push_toast("Weather cycle resumed");
        }
        TrainerCommand::ApplySnow(level) => {
            if memory_ops::set_snow_override(ctx.info, level) {
                push_toast(if level >= 0.0 {
                    format!("Snow coverage {:.0}%", level * 100.0)
                } else {
                    "Snow override disabled".into()
                });
            } else {
                push_toast("Snow override unavailable on this build");
            }
        }
        TrainerCommand::ApplyClock { hour, min } => {
            let h = hour.rem_euclid(24);
            let m = min.rem_euclid(60);
            let _ = n.call(natives::SET_CLOCK_TIME, &[h as u64, m as u64, 0, 0]);
            push_toast(format!("Clock set to {h:02}:{m:02}"));
        }
        TrainerCommand::MovePlayerToCamera => {
            if st.freecam_on {
                let p = st.freecam_pos;
                st.freecam_start = p;
                n.set_coords(ped, p);
                push_toast("Moved player to Freecam position");
            } else {
                push_toast("Enable Freecam first");
            }
        }
        TrainerCommand::SpawnBodyguard { model_key, label } => {
            if st.bodyguards.len() >= 7 {
                push_toast("Squad full (max 7 bodyguards)");
                return;
            }
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::SpawnPed {
                    model_key,
                    label: label.clone(),
                    role: PedSpawnRole::Bodyguard,
                },
                stage: AsyncStage::LoadingModel {
                    model_key,
                    frames: 0,
                },
            });
            push_toast(format!("Spawning bodyguard ({label})..."));
        }
        TrainerCommand::DismissBodyguards => {
            let count = st.bodyguards.len();
            for bg in st.bodyguards.drain(..) {
                n.delete_entity(bg);
            }
            push_toast(format!("Dismissed {count} bodyguard(s)"));
        }
        TrainerCommand::SpawnAmbientPed { model_key, label } => {
            st.pending_jobs.push_back(PendingAsyncJob {
                kind: AsyncJobKind::SpawnPed {
                    model_key,
                    label: label.clone(),
                    role: PedSpawnRole::Ambient,
                },
                stage: AsyncStage::LoadingModel {
                    model_key,
                    frames: 0,
                },
            });
            push_toast(format!("Spawning ped ({label})..."));
        }
        TrainerCommand::NearestNpcHeal => {
            if n.exists(st.nearest_npc) {
                let npc = st.nearest_npc;
                let max_hp = n
                    .call(natives::GET_ENTITY_MAX_HEALTH, &[npc.lo, npc.hi, 0])
                    .map(ret_i32)
                    .unwrap_or(200)
                    .max(100);
                let _ = n.call(
                    natives::SET_ENTITY_HEALTH,
                    &[npc.lo, npc.hi, max_hp as u64, 0, 0, 0, 0],
                );
                push_toast("Healed nearest NPC");
            } else {
                push_toast("No nearby NPC found");
            }
        }
        TrainerCommand::NearestNpcFreezeToggle => {
            if n.exists(st.nearest_npc) {
                st.nearest_npc_frozen = !st.nearest_npc_frozen;
                let npc = st.nearest_npc;
                let _ = n.call(
                    natives::FREEZE_ENTITY_POSITION,
                    &[npc.lo, npc.hi, u64::from(st.nearest_npc_frozen)],
                );
                push_toast(if st.nearest_npc_frozen {
                    "Froze nearest NPC"
                } else {
                    "Unfroze nearest NPC"
                });
            } else {
                push_toast("No nearby NPC found");
            }
        }
        TrainerCommand::NearestNpcPlayAs => {
            if n.exists(st.nearest_npc) {
                if !st.original_story_ped.valid() {
                    st.original_story_ped = ped;
                }
                let npc = st.nearest_npc;
                let pidx = n.player_index() as u64;
                let _ = n.call(natives::CHANGE_PLAYER_PED, &[pidx, npc.lo, npc.hi, 1, 1, 0]);
                push_toast("Took control of nearest NPC");
            } else {
                push_toast("No nearby NPC found");
            }
        }
        TrainerCommand::NearestNpcDelete => {
            if n.exists(st.nearest_npc) {
                n.delete_entity(st.nearest_npc);
                st.nearest_npc = EntityRef::default();
                push_toast("Deleted nearest NPC");
            } else {
                push_toast("No nearby NPC found");
            }
        }
        TrainerCommand::ClearArea { mode } => {
            let pos = n.coords(ped);
            let r = toggles.clear_radius;
            let mut removed = 0usize;
            if mode == 0 || mode == 3 {
                let c = pos.to_cells();
                let _ = n.call(natives::CLEAR_AREA, &[c[0], c[1], f32_cell(r), 0x0B5C_0583]);
            }
            if mode == 0 || mode == 1 || mode == 3 {
                let mut buf = [0u64; 66];
                buf[0] = 32;
                let ptr = buf.as_mut_ptr() as usize as u64;
                let _ = n.call(natives::GET_PED_NEARBY_PEDS, &[ped.lo, ped.hi, ptr, 0]);
                for i in 0..32 {
                    let p = EntityRef {
                        lo: buf[1 + i * 2],
                        hi: buf[2 + i * 2],
                    };
                    if p.valid()
                        && p != ped
                        && p != st.original_story_ped
                        && !st.bodyguards.contains(&p)
                        && n.exists(p)
                        && n.coords(p).dist(pos) <= r
                    {
                        n.delete_entity(p);
                        removed += 1;
                    }
                }
            }
            if mode == 0 || mode == 2 {
                let cur_veh = n.current_vehicle(ped);
                let mut buf = [0u64; 66];
                buf[0] = 32;
                let ptr = buf.as_mut_ptr() as usize as u64;
                let _ = n.call(natives::GET_PED_NEARBY_VEHICLES, &[ped.lo, ped.hi, ptr]);
                for i in 0..32 {
                    let v = EntityRef {
                        lo: buf[1 + i * 2],
                        hi: buf[2 + i * 2],
                    };
                    if v.valid() && v != cur_veh && n.exists(v) && n.coords(v).dist(pos) <= r {
                        n.delete_entity(v);
                        removed += 1;
                    }
                }
            }
            if mode == 3 {
                let _ = n.call(natives::CLEAR_PLAYER_WANTED_LEVEL, &[ped.lo, ped.hi]);
            }
            push_toast(format!("Cleared area ({r:.0}m): {removed} entities"));
        }
        TrainerCommand::NukeWaypoint => {
            if !n
                .call(natives::IS_WAYPOINT_ACTIVE, &[])
                .is_some_and(ret_bool)
            {
                push_toast("Set a map waypoint first");
            } else if let Some(r) = n.call(natives::GET_ACTIVE_WAYPOINT_COORDS, &[]) {
                let wp = Vec3::from_ret(r);
                let gz = probe_ground_z(n, wp.x, wp.y).unwrap_or(wp.z.max(5.0));
                for dx in [-6.0f32, 0.0, 6.0] {
                    for dy in [-6.0f32, 0.0, 6.0] {
                        let c = Vec3::new(wp.x + dx, wp.y + dy, gz + 0.5).to_cells();
                        let _ = n.call(
                            natives::ADD_EXPLOSION,
                            &[c[0], c[1], 2, f32_cell(1.8), 1, 0, f32_cell(0.8)],
                        );
                    }
                }
                push_toast("Nuked active map waypoint (9x blast)");
            }
        }
        TrainerCommand::RevealMapFow => {
            st.fow = FowRevealState {
                x: -10500.0,
                y: -8700.0,
                active: true,
            };
            push_toast("Revealing entire Leonida map...");
        }
    }
}

fn fill_weapon_ammo(n: &NativeCaller<'_>, ped: EntityRef, wpn_hash: u32) {
    let ammo_type = n
        .call(
            natives::GET_PED_AMMO_TYPE_FROM_WEAPON,
            &[ped.lo, ped.hi, u64::from(wpn_hash)],
        )
        .map(|r| r[0] as u32)
        .unwrap_or(0);
    if ammo_type == 0 {
        return;
    }
    let mut max_ammo = 0i32;
    let ptr = &mut max_ammo as *mut i32 as usize as u64;
    let _ = n.call(
        natives::GET_MAX_AMMO,
        &[ped.lo, ped.hi, ptr, u64::from(wpn_hash)],
    );
    if max_ammo <= 0 {
        max_ammo = 9999;
    }
    let _ = n.call(
        natives::SET_PED_AMMO_BY_TYPE,
        &[ped.lo, ped.hi, u64::from(ammo_type), max_ammo as u64, 0],
    );
}

fn tick_toggles(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    t: &CheatToggles,
    ped: EntityRef,
    dt: f32,
) {
    let n = &ctx.natives;
    let prev = &st.prev_toggles;
    let pidx = n.player_index() as u64;
    let slow = st.slow_counter.is_multiple_of(20);

    // God mode
    if t.god_mode {
        if slow || !prev.god_mode {
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[ped.lo, ped.hi, 1]);
            let _ = n.call(natives::SET_ENTITY_PROOFS, &[ped.lo, ped.hi, 0xFF, 0]);
            let _ = n.call(
                natives::SET_PED_FALL_DAMAGE_SCALE,
                &[ped.lo, ped.hi, f32_cell(-1.0)],
            );
        }
    } else if prev.god_mode && !st.noclip_on && st.jump_protect_frames == 0 {
        let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[ped.lo, ped.hi, 0]);
        let _ = n.call(natives::SET_ENTITY_PROOFS, &[ped.lo, ped.hi, 0, 0]);
        let _ = n.call(
            natives::SET_PED_FALL_DAMAGE_SCALE,
            &[ped.lo, ped.hi, f32_cell(1.0)],
        );
    }

    // Fast Health Regen (4% max HP every ~0.5s while alive)
    if t.fast_regen && st.slow_counter.is_multiple_of(30) {
        let hp = n
            .call(natives::GET_ENTITY_HEALTH, &[ped.lo, ped.hi])
            .map(ret_i32)
            .unwrap_or(0);
        let max_hp = n
            .call(natives::GET_ENTITY_MAX_HEALTH, &[ped.lo, ped.hi, 0])
            .map(ret_i32)
            .unwrap_or(200);
        if hp > 0 && hp < max_hp {
            let next = (hp + (max_hp / 20).max(5)).min(max_hp);
            let _ = n.call(
                natives::SET_ENTITY_HEALTH,
                &[ped.lo, ped.hi, next as u64, 0, 0, 0, 0],
            );
        }
    }

    // See-Through Alpha, Freeze Player, First-Person Camera
    if t.see_through != prev.see_through && !st.noclip_on {
        if t.see_through {
            let _ = n.call(natives::SET_ENTITY_ALPHA, &[ped.lo, ped.hi, 110, 0]);
        } else {
            let _ = n.call(natives::RESET_ENTITY_ALPHA, &[ped.lo, ped.hi]);
        }
    }
    if t.freeze_player != prev.freeze_player && !st.noclip_on && !st.freecam_on {
        let _ = n.call(
            natives::FREEZE_ENTITY_POSITION,
            &[ped.lo, ped.hi, u64::from(t.freeze_player)],
        );
    }
    if t.first_person != prev.first_person {
        let _ = n.call(natives::SET_FIRST_PERSON, &[u64::from(t.first_person)]);
    }

    // Never Wanted
    if t.never_wanted {
        let _ = n.call(
            natives::SUPPRESS_CRIME_THIS_FRAME,
            &[ped.lo, ped.hi, 0xFFFF_FFFF, 0, 0, 0],
        );
        if slow || !prev.never_wanted {
            let _ = n.call(natives::SET_MAX_WANTED_LEVEL, &[0]);
            let _ = n.call(natives::CLEAR_PLAYER_WANTED_LEVEL, &[ped.lo, ped.hi]);
            let _ = n.call(natives::SET_POLICE_IGNORE_PLAYER, &[ped.lo, ped.hi, 1]);
        }
    } else if prev.never_wanted {
        let _ = n.call(natives::SET_MAX_WANTED_LEVEL, &[5]);
        let _ = n.call(natives::SET_POLICE_IGNORE_PLAYER, &[ped.lo, ped.hi, 0]);
    }

    // Unlimited Stamina & Focus
    if t.unlimited_stamina && (slow || !prev.unlimited_stamina) {
        let _ = n.call(
            natives::SET_STAMINA_DEPLETION_MULTIPLIER,
            &[ped.lo, ped.hi, f32_cell(0.0)],
        );
    } else if !t.unlimited_stamina && prev.unlimited_stamina {
        let _ = n.call(
            natives::SET_STAMINA_DEPLETION_MULTIPLIER,
            &[ped.lo, ped.hi, f32_cell(1.0)],
        );
    }
    if t.unlimited_focus && (slow || !prev.unlimited_focus) {
        let _ = n.call(
            natives::SET_PLAYER_SPECIAL_ABILITY_METER,
            &[ped.lo, ped.hi, 0, f32_cell(1.0)],
        );
    }

    // Invisibility (also engaged during Ghost Observer)
    let want_invis = t.invisible || t.ghost_observer;
    let prev_invis = prev.invisible || prev.ghost_observer;
    if want_invis && (slow || !prev_invis) {
        let _ = n.call(natives::SET_ENTITY_VISIBLE, &[ped.lo, ped.hi, 0]);
    } else if !want_invis && prev_invis {
        let _ = n.call(natives::SET_ENTITY_VISIBLE, &[ped.lo, ped.hi, 1]);
    }

    // Ghost observer ignore flags
    if t.ghost_observer && (slow || !prev.ghost_observer) {
        let _ = n.call(natives::SET_EVERYONE_IGNORE_PLAYER, &[ped.lo, ped.hi, 1]);
        let _ = n.call(natives::SET_POLICE_IGNORE_PLAYER, &[ped.lo, ped.hi, 1]);
    } else if !t.ghost_observer && prev.ghost_observer {
        let _ = n.call(natives::SET_EVERYONE_IGNORE_PLAYER, &[ped.lo, ped.hi, 0]);
        if !t.never_wanted {
            let _ = n.call(natives::SET_POLICE_IGNORE_PLAYER, &[ped.lo, ped.hi, 0]);
        }
    }

    // No Ragdoll
    if t.no_ragdoll {
        let _ = n.call(natives::SET_PED_CAN_RAGDOLL, &[ped.lo, ped.hi, 0]);
        if slow || !prev.no_ragdoll {
            let _ = n.call(
                natives::SET_RAGDOLL_BLOCKING_FLAGS,
                &[ped.lo, ped.hi, 0x0007_FFFF],
            );
        }
    } else if prev.no_ragdoll {
        let _ = n.call(natives::SET_PED_CAN_RAGDOLL, &[ped.lo, ped.hi, 1]);
        let _ = n.call(
            natives::CLEAR_RAGDOLL_BLOCKING_FLAGS,
            &[ped.lo, ped.hi, 0x0007_FFFF],
        );
    }

    // Super Run (root-motion velocity boost on foot on ground)
    if t.super_run_mult > 1.05 && !st.noclip_on && !st.freecam_on {
        let on_foot = n
            .call(natives::IS_PED_ON_FOOT, &[ped.lo, ped.hi])
            .is_some_and(ret_bool);
        let in_air = n
            .call(natives::IS_ENTITY_IN_AIR, &[ped.lo, ped.hi])
            .is_some_and(ret_bool);
        if on_foot && !in_air {
            let _ = n.call(
                natives::SET_PED_MOVE_RATE_OVERRIDE,
                &[ped.lo, ped.hi, f32_cell(t.super_run_mult.min(1.15))],
            );
            let spd = n
                .call(natives::GET_ENTITY_SPEED, &[ped.lo, ped.hi])
                .map(ret_f32)
                .unwrap_or(0.0);
            if spd > 2.2 {
                let fwd = n.forward_vec(ped);
                let boost = ((t.super_run_mult - 1.0) * 6.0).min(28.0) * dt * 60.0;
                let fv = Vec3::new(fwd.x * boost * 0.15, fwd.y * boost * 0.15, 0.0).to_cells();
                let z = Vec3::default().to_cells();
                let _ = n.call(
                    natives::APPLY_FORCE_TO_ENTITY,
                    &[
                        ped.lo, ped.hi, 1, fv[0], fv[1], z[0], z[1], 0, 0, 1, 1, 0, 1,
                    ],
                );
            }
        }
    }

    // Super Jump
    if st.jump_protect_frames > 0 {
        st.jump_protect_frames -= 1;
        if st.jump_protect_frames == 0 && !t.god_mode && !st.noclip_on {
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[ped.lo, ped.hi, 0]);
        }
    }
    if t.super_jump_mult > 1.05 && !st.noclip_on && !st.freecam_on {
        let on_foot = n
            .call(natives::IS_PED_ON_FOOT, &[ped.lo, ped.hi])
            .is_some_and(ret_bool);
        let in_air = n
            .call(natives::IS_ENTITY_IN_AIR, &[ped.lo, ped.hi])
            .is_some_and(ret_bool);
        if on_foot && in_air && !st.was_in_air {
            let up = (t.super_jump_mult - 1.0) * 6.5;
            let cur_v = n
                .call(natives::GET_ENTITY_SPEED_VECTOR, &[ped.lo, ped.hi, 0])
                .map(Vec3::from_ret)
                .unwrap_or_default();
            let nv = Vec3::new(cur_v.x * 1.15, cur_v.y * 1.15, cur_v.z + up).to_cells();
            let _ = n.call(
                natives::SET_ENTITY_VELOCITY,
                &[ped.lo, ped.hi, nv[0], nv[1]],
            );
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[ped.lo, ped.hi, 1]);
            st.jump_protect_frames = 240;
        }
        st.was_in_air = in_air;
    } else {
        st.was_in_air = false;
    }

    // Seatbelt
    if t.seatbelt && (slow || !prev.seatbelt) {
        let _ = n.call(
            natives::SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE,
            &[ped.lo, ped.hi, 0],
        );
    } else if !t.seatbelt && prev.seatbelt {
        let _ = n.call(
            natives::SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE,
            &[ped.lo, ped.hi, 1],
        );
    }

    // Vehicle toggles
    let veh = n.current_vehicle(ped);
    if n.exists(veh) {
        if t.vehicle_god && (slow || !prev.vehicle_god) {
            let _ = n.call(natives::SET_VEHICLE_DAMAGE_ENABLED, &[veh.lo, veh.hi, 0]);
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[veh.lo, veh.hi, 1]);
        } else if !t.vehicle_god && prev.vehicle_god {
            let _ = n.call(natives::SET_VEHICLE_DAMAGE_ENABLED, &[veh.lo, veh.hi, 1]);
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[veh.lo, veh.hi, 0]);
        }
        if t.vehicle_auto_repair && slow {
            let _ = n.call(natives::SET_VEHICLE_FIXED, &[veh.lo, veh.hi]);
        }
        if (t.vehicle_speed_mult - 1.0).abs() > 0.05 && slow {
            let bonus = (t.vehicle_speed_mult - 1.0) * 100.0;
            let _ = n.call(
                natives::MODIFY_VEHICLE_TOP_SPEED,
                &[veh.lo, veh.hi, f32_cell(bonus)],
            );
        }
        // Downforce Grip (1.0x - 5.0x)
        if t.vehicle_grip > 1.05 {
            let in_air = n
                .call(natives::IS_ENTITY_IN_AIR, &[veh.lo, veh.hi])
                .is_some_and(ret_bool);
            let spd = n
                .call(natives::GET_ENTITY_SPEED, &[veh.lo, veh.hi])
                .map(ret_f32)
                .unwrap_or(0.0);
            if !in_air && spd > 2.0 {
                let k = (spd / 20.0).min(1.0);
                let dv = (t.vehicle_grip - 1.0) * 9.81 * k * k * dt;
                let fv = Vec3::new(0.0, 0.0, -dv).to_cells();
                let _ = n.call(
                    natives::APPLY_FORCE_TO_ENTITY_COM,
                    &[veh.lo, veh.hi, 1, fv[0], fv[1], 0, 1, 1, 0],
                );
            }
        }
        // Enhanced Braking (`1=2x`, `2=5x`, `3=Instant`)
        if t.vehicle_brake_mode > 0 && host_bridge::async_key_down(b'S' as i32) {
            let vel = n
                .call(natives::GET_ENTITY_SPEED_VECTOR, &[veh.lo, veh.hi, 0])
                .map(Vec3::from_ret)
                .unwrap_or_default();
            let fwd = n.forward_vec(veh);
            let ahead = vel.x * fwd.x + vel.y * fwd.y;
            let ground = (vel.x * vel.x + vel.y * vel.y).sqrt();
            if ahead > 1.0 && ground > 1.0 {
                let keep = match t.vehicle_brake_mode {
                    1 => ((ground - 8.0 * dt).max(0.0)) / ground,
                    2 => ((ground - 32.0 * dt).max(0.0)) / ground,
                    _ => 0.0,
                };
                let nv = Vec3::new(vel.x * keep, vel.y * keep, vel.z).to_cells();
                let _ = n.call(
                    natives::SET_ENTITY_VELOCITY,
                    &[veh.lo, veh.hi, nv[0], nv[1]],
                );
            }
        }
        // Infinite Fuel
        if t.vehicle_inf_fuel && (slow || !prev.vehicle_inf_fuel) {
            let _ = n.call(
                natives::SET_VEHICLE_FUEL_MIN,
                &[veh.lo, veh.hi, f32_cell(1.0)],
            );
            let _ = n.call(
                natives::SET_VEHICLE_FUEL_LEVEL,
                &[veh.lo, veh.hi, f32_cell(100.0)],
            );
        } else if !t.vehicle_inf_fuel && prev.vehicle_inf_fuel {
            let _ = n.call(
                natives::SET_VEHICLE_FUEL_MIN,
                &[veh.lo, veh.hi, f32_cell(0.0)],
            );
        }
        // Horn Boost: hold H or E (or pad LS click) while driving
        if t.horn_boost
            && (host_bridge::async_key_down(b'H' as i32) || host_bridge::async_key_down(0x10))
        {
            let cur_spd = n
                .call(natives::GET_ENTITY_SPEED, &[veh.lo, veh.hi])
                .map(ret_f32)
                .unwrap_or(0.0);
            let next_spd = (cur_spd + 45.0 * dt).min(115.0);
            let _ = n.call(
                natives::SET_VEHICLE_FORWARD_SPEED,
                &[veh.lo, veh.hi, f32_cell(next_spd), 0],
            );
        }
    }

    // Weapons
    if t.infinite_ammo && (slow || !prev.infinite_ammo) {
        let _ = n.call(
            natives::SET_PED_INFINITE_AMMO_ALL_WEAPONS,
            &[ped.lo, ped.hi, 1],
        );
    } else if !t.infinite_ammo && prev.infinite_ammo {
        let _ = n.call(
            natives::SET_PED_INFINITE_AMMO_ALL_WEAPONS,
            &[ped.lo, ped.hi, 0],
        );
    }
    if t.no_reload && (slow || !prev.no_reload) {
        let _ = n.call(natives::SET_PED_INFINITE_AMMO_CLIP, &[ped.lo, ped.hi, 1]);
    } else if !t.no_reload && prev.no_reload {
        let _ = n.call(natives::SET_PED_INFINITE_AMMO_CLIP, &[ped.lo, ped.hi, 0]);
    }
    // Unified Weapon Impact Mode: 0=Off, 1=Explosive, 2=Incendiary, 3=TeleportGun, 4=DeleteGun, 5=ForceGun
    let want_exp = t.impact_mode == 1;
    let prev_exp = prev.impact_mode == 1;
    if want_exp && (slow || !prev_exp) {
        let _ = n.call(natives::SET_EXPLOSIVE_AMMO, &[pidx, 1]);
    } else if !want_exp && prev_exp {
        let _ = n.call(natives::SET_EXPLOSIVE_AMMO, &[pidx, 0]);
    }
    let want_fire = t.impact_mode == 2;
    let prev_fire = prev.impact_mode == 2;
    if want_fire && (slow || !prev_fire) {
        let _ = n.call(natives::SET_FIRE_AMMO, &[pidx, 1]);
    } else if !want_fire && prev_fire {
        let _ = n.call(natives::SET_FIRE_AMMO, &[pidx, 0]);
    }
    if t.impact_mode != 0
        && n.call(natives::IS_PED_SHOOTING, &[ped.lo, ped.hi])
            .is_some_and(ret_bool)
    {
        apply_weapon_impact(n, ped, t.impact_mode);
    }
    if t.explosive_melee
        && let Some(r) = n.call(natives::GET_MELEE_TARGET_FOR_PED, &[ped.lo, ped.hi])
    {
        let target = EntityRef::from_ret(r);
        if n.exists(target)
            && n.coords(target).dist(n.coords(ped)) < 2.4
            && st.slow_counter.is_multiple_of(8)
        {
            let tc = n.coords(target).to_cells();
            let _ = n.call(
                natives::ADD_EXPLOSION,
                &[tc[0], tc[1], 2, f32_cell(1.0), 1, 0, f32_cell(0.3)],
            );
        }
    }
    if t.one_hit_kill && (slow || !prev.one_hit_kill) {
        let _ = n.call(
            natives::SET_PED_TO_PLAYER_WEAPON_DAMAGE_MODIFIER,
            &[ped.lo, ped.hi, f32_cell(100.0)],
        );
        let mut out = [0u64; 2];
        let ptr = out.as_mut_ptr() as usize as u64;
        let _ = n.call(
            natives::GET_CURRENT_PED_WEAPON,
            &[ped.lo, ped.hi, ptr, 0, 0],
        );
        if out[0] as u32 != 0 {
            let _ = n.call(
                natives::SET_WEAPON_DAMAGE_MODIFIER,
                &[ped.lo, ped.hi, out[0] & 0xFFFF_FFFF, f32_cell(100.0)],
            );
        }
    } else if !t.one_hit_kill && prev.one_hit_kill {
        let _ = n.call(
            natives::SET_PED_TO_PLAYER_WEAPON_DAMAGE_MODIFIER,
            &[ped.lo, ped.hi, f32_cell(1.0)],
        );
    }

    // World: Freeze Weather, Freeze Time, Time Scale, Moon Gravity, Density
    if t.freeze_weather != prev.freeze_weather {
        let _ = n.call(natives::SET_WEATHER_FROZEN, &[u64::from(t.freeze_weather)]);
    }
    if t.freeze_time != prev.freeze_time {
        let _ = n.call(natives::PAUSE_CLOCK, &[u64::from(t.freeze_time), 0]);
    }
    if (t.time_scale - prev.time_scale).abs() > 0.01 || (t.time_scale < 0.99 && slow) {
        let _ = n.call(natives::SET_TIME_SCALE, &[f32_cell(t.time_scale)]);
    }
    if t.moon_gravity != prev.moon_gravity || (t.moon_gravity && slow) {
        let _ = n.call(
            natives::SET_GRAVITY_LEVEL,
            &[if t.moon_gravity { 2 } else { 0 }],
        );
        let _ = n.call(
            natives::SET_PED_GRAVITY,
            &[ped.lo, ped.hi, u64::from(!t.moon_gravity)],
        );
    }
    if (t.traffic_density - 1.0).abs() > 0.01 {
        let _ = n.call(natives::SET_VEHICLE_DENSITY, &[f32_cell(t.traffic_density)]);
    }
    if (t.ped_density - 1.0).abs() > 0.01 {
        let _ = n.call(natives::SET_PED_DENSITY, &[f32_cell(t.ped_density)]);
    }
    // Freeze Nearby World (Director freeze-frame)
    if t.freeze_world && slow {
        let mut buf = [0u64; 66];
        buf[0] = 32;
        let ptr = buf.as_mut_ptr() as usize as u64;
        let _ = n.call(natives::GET_PED_NEARBY_PEDS, &[ped.lo, ped.hi, ptr, 0]);
        for i in 0..32 {
            let p = EntityRef {
                lo: buf[1 + i * 2],
                hi: buf[2 + i * 2],
            };
            if p.valid() && p != ped && !st.bodyguards.contains(&p) && n.exists(p) {
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[p.lo, p.hi, 1]);
            }
        }
        buf[0] = 32;
        let cur_veh = n.current_vehicle(ped);
        let _ = n.call(natives::GET_PED_NEARBY_VEHICLES, &[ped.lo, ped.hi, ptr]);
        for i in 0..32 {
            let v = EntityRef {
                lo: buf[1 + i * 2],
                hi: buf[2 + i * 2],
            };
            if v.valid() && v != cur_veh && n.exists(v) {
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[v.lo, v.hi, 1]);
            }
        }
    } else if !t.freeze_world && prev.freeze_world {
        let mut buf = [0u64; 66];
        buf[0] = 32;
        let ptr = buf.as_mut_ptr() as usize as u64;
        let _ = n.call(natives::GET_PED_NEARBY_PEDS, &[ped.lo, ped.hi, ptr, 0]);
        for i in 0..32 {
            let p = EntityRef {
                lo: buf[1 + i * 2],
                hi: buf[2 + i * 2],
            };
            if p.valid() && p != ped && n.exists(p) {
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[p.lo, p.hi, 0]);
            }
        }
        buf[0] = 32;
        let _ = n.call(natives::GET_PED_NEARBY_VEHICLES, &[ped.lo, ped.hi, ptr]);
        for i in 0..32 {
            let v = EntityRef {
                lo: buf[1 + i * 2],
                hi: buf[2 + i * 2],
            };
            if v.valid() && n.exists(v) {
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[v.lo, v.hi, 0]);
            }
        }
    }
}

fn apply_weapon_impact(n: &NativeCaller<'_>, ped: EntityRef, mode: usize) {
    let cam_pos = n
        .call(natives::GET_GAMEPLAY_CAM_COORD, &[])
        .map(Vec3::from_ret)
        .unwrap_or_default();
    let cam_rot = n
        .call(natives::GET_GAMEPLAY_CAM_ROT, &[2])
        .map(Vec3::from_ret)
        .unwrap_or_default();
    let (pitch, yaw) = if cam_rot.z.abs() > 6.5 {
        (cam_rot.x.to_radians(), cam_rot.z.to_radians())
    } else {
        (cam_rot.x, cam_rot.z)
    };
    let dir = Vec3::new(
        -yaw.sin() * pitch.cos(),
        yaw.cos() * pitch.cos(),
        pitch.sin(),
    );
    let to = Vec3::new(
        cam_pos.x + dir.x * 160.0,
        cam_pos.y + dir.y * 160.0,
        cam_pos.z + dir.z * 160.0,
    );
    let p0 = cam_pos.to_cells();
    let p1 = to.to_cells();
    let Some(r) = n.call(
        natives::START_LOS_PROBE,
        &[p0[0], p0[1], p1[0], p1[1], 0x1FF, ped.lo, ped.hi, 7],
    ) else {
        return;
    };
    let handle = ret_i32(r);
    if handle <= 0 {
        return;
    }
    let mut hit = 0i32;
    let mut end_pos = [0f32; 4];
    let mut normal = [0f32; 4];
    let mut ent_raw = [0u64; 2];
    let _ = n.call(
        natives::GET_SHAPE_TEST_RESULT,
        &[
            handle as u64,
            &mut hit as *mut i32 as usize as u64,
            end_pos.as_mut_ptr() as usize as u64,
            normal.as_mut_ptr() as usize as u64,
            ent_raw.as_mut_ptr() as usize as u64,
            0,
        ],
    );
    if hit == 0 {
        return;
    }
    let hit_pos = Vec3::new(end_pos[0], end_pos[1], end_pos[2]);
    let target = EntityRef {
        lo: ent_raw[0],
        hi: ent_raw[1],
    };
    match mode {
        1 => {
            let ep = hit_pos.to_cells();
            let _ = n.call(
                natives::ADD_EXPLOSION,
                &[ep[0], ep[1], 2, f32_cell(1.2), 1, 0, f32_cell(0.4)],
            );
        }
        3 => {
            n.set_coords(ped, Vec3::new(hit_pos.x, hit_pos.y, hit_pos.z + 1.0));
        }
        4 => {
            if target.valid() && target != ped && n.exists(target) {
                n.delete_entity(target);
            }
        }
        5 => {
            if target.valid() && target != ped && n.exists(target) {
                let fv = Vec3::new(dir.x * 45.0, dir.y * 45.0, 12.0).to_cells();
                let _ = n.call(
                    natives::APPLY_FORCE_TO_ENTITY_COM,
                    &[target.lo, target.hi, 1, fv[0], fv[1], 0, 0, 1, 0],
                );
            }
        }
        _ => {}
    }
}

fn tick_noclip(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    t: &CheatToggles,
    ped: EntityRef,
    dt: f32,
) {
    let n = &ctx.natives;
    if st.noclip_land_frames > 0 {
        st.noclip_land_frames -= 1;
        if st.noclip_land_frames == 0 && !t.god_mode {
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[ped.lo, ped.hi, 0]);
        }
    }
    if t.noclip && !st.freecam_on {
        let mover = n.mover();
        if !st.noclip_on || st.noclip_ent != mover {
            st.noclip_on = true;
            st.noclip_ent = mover;
            st.noclip_pos = n.coords(mover);
            let _ = n.call(
                natives::SET_ENTITY_COLLISION,
                &[mover.lo, mover.hi, 0, 0, 0],
            );
            let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[mover.lo, mover.hi, 1]);
            let _ = n.call(natives::SET_ENTITY_INVINCIBLE, &[mover.lo, mover.hi, 1]);
            let _ = n.call(natives::SET_ENTITY_ALPHA, &[mover.lo, mover.hi, 140, 0]);
        }
        let rot = n
            .call(natives::GET_GAMEPLAY_CAM_ROT, &[2])
            .map(Vec3::from_ret)
            .unwrap_or_default();
        let (pitch, yaw) = if rot.z.abs() > 6.5 || rot.x.abs() > 6.5 {
            (rot.x.to_radians(), rot.z.to_radians())
        } else {
            (rot.x, rot.z)
        };
        let mut fwd = 0.0f32;
        let mut side = 0.0f32;
        let mut up = 0.0f32;
        if host_bridge::async_key_down(b'W' as i32) {
            fwd += 1.0;
        }
        if host_bridge::async_key_down(b'S' as i32) {
            fwd -= 1.0;
        }
        if host_bridge::async_key_down(b'D' as i32) {
            side += 1.0;
        }
        if host_bridge::async_key_down(b'A' as i32) {
            side -= 1.0;
        }
        if host_bridge::async_key_down(0x20) || host_bridge::async_key_down(b'E' as i32) {
            up += 1.0;
        }
        if host_bridge::async_key_down(0x11) || host_bridge::async_key_down(b'Q' as i32) {
            up -= 1.0;
        }
        let mult = if host_bridge::async_key_down(0x10) {
            4.0
        } else if host_bridge::async_key_down(0x12) {
            0.25
        } else {
            1.0
        };
        let speed = 14.0 * t.noclip_speed * mult * dt;
        let fx = -yaw.sin() * pitch.cos();
        let fy = yaw.cos() * pitch.cos();
        let fz = pitch.sin();
        let rx = yaw.cos();
        let ry = yaw.sin();
        st.noclip_pos.x += (fx * fwd + rx * side) * speed;
        st.noclip_pos.y += (fy * fwd + ry * side) * speed;
        st.noclip_pos.z += (fz * fwd + up) * speed;
        n.set_coords(mover, st.noclip_pos);
        let _ = n.call(
            natives::SET_ENTITY_HEADING,
            &[mover.lo, mover.hi, f32_cell(yaw)],
        );
    } else if st.noclip_on {
        st.noclip_on = false;
        if n.exists(st.noclip_ent) {
            let e = st.noclip_ent;
            let _ = n.call(natives::RESET_ENTITY_ALPHA, &[e.lo, e.hi]);
            let _ = n.call(natives::SET_ENTITY_COLLISION, &[e.lo, e.hi, 1, 1, 0]);
            let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[e.lo, e.hi, 0]);
            let z = Vec3::default().to_cells();
            let _ = n.call(natives::SET_ENTITY_VELOCITY, &[e.lo, e.hi, z[0], z[1]]);
        }
        st.noclip_land_frames = 240;
    }
}

fn tick_freecam(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    t: &CheatToggles,
    ped: EntityRef,
    dt: f32,
) {
    let n = &ctx.natives;
    let want = t.freecam || t.ghost_observer;
    if want && !st.freecam_on {
        st.freecam_on = true;
        st.freecam_start = n.coords(ped);
        let gp = n
            .call(natives::GET_GAMEPLAY_CAM_COORD, &[])
            .map(Vec3::from_ret)
            .unwrap_or(st.freecam_start);
        let gr = n
            .call(natives::GET_GAMEPLAY_CAM_ROT, &[2])
            .map(Vec3::from_ret)
            .unwrap_or_default();
        st.freecam_pos = gp;
        st.freecam_yaw = if gr.z.abs() > 6.5 {
            gr.z
        } else {
            gr.z.to_degrees()
        };
        st.freecam_pitch = if gr.x.abs() > 6.5 {
            gr.x
        } else {
            gr.x.to_degrees()
        };
        st.freecam_last_gp_rot = Some(gr);

        // Try native scripted camera; fall back cleanly to invisible flying observer if unsupported.
        let cam_hash = hash::joaat("DEFAULT_SCRIPTED_CAMERA");
        let cam = n
            .call(natives::CREATE_CAMERA, &[u64::from(cam_hash), 0])
            .map(ret_i32)
            .unwrap_or(-1);
        if cam >= 0 {
            st.freecam_handle = cam;
            st.freecam_using_noclip = false;
            let _ = n.call(natives::SET_CAM_ACTIVE, &[cam as u64, 1]);
            let c = st.freecam_pos.to_cells();
            let _ = n.call(natives::SET_CAM_COORD, &[cam as u64, c[0], c[1], 0]);
            let _ = n.call(natives::SET_CAM_FOV, &[cam as u64, f32_cell(t.freecam_fov)]);
            let _ = n.call(natives::RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0]);
            let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[ped.lo, ped.hi, 1]);
        } else {
            st.freecam_handle = -1;
            st.freecam_using_noclip = true;
            let _ = n.call(natives::SET_ENTITY_COLLISION, &[ped.lo, ped.hi, 0, 0, 0]);
            let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[ped.lo, ped.hi, 1]);
            let _ = n.call(natives::SET_ENTITY_VISIBLE, &[ped.lo, ped.hi, 0]);
        }
    } else if !want && st.freecam_on {
        st.freecam_on = false;
        if st.freecam_handle >= 0 {
            let cam = st.freecam_handle as u64;
            let _ = n.call(natives::SET_CAM_ACTIVE, &[cam, 0]);
            let _ = n.call(natives::DESTROY_CAM, &[cam, 0]);
            let _ = n.call(natives::RENDER_SCRIPT_CAMS, &[0, 0, 0, 1, 0, 0]);
            let _ = n.call(natives::CLEAR_FOCUS, &[]);
            st.freecam_handle = -1;
        }
        if st.freecam_using_noclip {
            let _ = n.call(natives::SET_ENTITY_COLLISION, &[ped.lo, ped.hi, 1, 1, 0]);
            n.set_coords(ped, st.freecam_start);
        }
        let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[ped.lo, ped.hi, 0]);
        if !t.invisible {
            let _ = n.call(natives::SET_ENTITY_VISIBLE, &[ped.lo, ped.hi, 1]);
        }
        return;
    }

    if !st.freecam_on {
        return;
    }
    let gr = n
        .call(natives::GET_GAMEPLAY_CAM_ROT, &[2])
        .map(Vec3::from_ret)
        .unwrap_or_default();
    if let Some(prev) = st.freecam_last_gp_rot {
        let to_deg = |v: f32| if gr.z.abs() > 6.5 { v } else { v.to_degrees() };
        let mut dy = to_deg(gr.z) - to_deg(prev.z);
        while dy > 180.0 {
            dy -= 360.0;
        }
        while dy < -180.0 {
            dy += 360.0;
        }
        st.freecam_yaw += dy;
        st.freecam_pitch = (st.freecam_pitch + to_deg(gr.x) - to_deg(prev.x)).clamp(-89.0, 89.0);
    }
    st.freecam_last_gp_rot = Some(gr);

    let mut fwd = 0.0f32;
    let mut side = 0.0f32;
    let mut up = 0.0f32;
    if host_bridge::async_key_down(b'W' as i32) {
        fwd += 1.0;
    }
    if host_bridge::async_key_down(b'S' as i32) {
        fwd -= 1.0;
    }
    if host_bridge::async_key_down(b'D' as i32) {
        side += 1.0;
    }
    if host_bridge::async_key_down(b'A' as i32) {
        side -= 1.0;
    }
    if host_bridge::async_key_down(0x20) || host_bridge::async_key_down(b'E' as i32) {
        up += 1.0;
    }
    if host_bridge::async_key_down(0x11) || host_bridge::async_key_down(b'Q' as i32) {
        up -= 1.0;
    }
    let mult = if host_bridge::async_key_down(0x10) {
        4.0
    } else {
        1.0
    };
    let spd = 12.0 * t.freecam_speed * mult * dt;
    let (yr, pr) = (st.freecam_yaw.to_radians(), st.freecam_pitch.to_radians());
    let fx = -yr.sin() * pr.cos();
    let fy = yr.cos() * pr.cos();
    let fz = pr.sin();
    let rx = yr.cos();
    let ry = yr.sin();
    st.freecam_pos.x += (fx * fwd + rx * side) * spd;
    st.freecam_pos.y += (fy * fwd + ry * side) * spd;
    st.freecam_pos.z += (fz * fwd + up) * spd;

    if st.freecam_handle >= 0 {
        let cam = st.freecam_handle as u64;
        let c = st.freecam_pos.to_cells();
        let rot = Vec3::new(st.freecam_pitch, 0.0, st.freecam_yaw).to_cells();
        let z = Vec3::default().to_cells();
        let _ = n.call(natives::SET_CAM_COORD, &[cam, c[0], c[1], 0]);
        let _ = n.call(natives::SET_CAM_ROT, &[cam, rot[0], rot[1], 2, 0]);
        let _ = n.call(natives::SET_CAM_FOV, &[cam, f32_cell(t.freecam_fov)]);
        let _ = n.call(natives::SET_FOCUS_POS_AND_VEL, &[c[0], c[1], z[0], z[1]]);
    } else {
        n.set_coords(ped, st.freecam_pos);
    }
}

fn start_teleport(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    pos: Vec3,
    exact_mode: bool,
    label: String,
) {
    let n = &ctx.natives;
    let mover = n.mover();
    if !n.exists(mover) {
        return;
    }
    let home = n.coords(mover);
    st.last_pos_before_tp = Some(home);
    st.rescue_watch = None;
    let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[mover.lo, mover.hi, 1]);
    let start_pos = if exact_mode {
        pos
    } else {
        Vec3::new(pos.x, pos.y, if pos.z > 2.0 { pos.z + 25.0 } else { 40.0 })
    };
    n.set_coords(mover, start_pos);
    let c = start_pos.to_cells();
    let _ = n.call(natives::REQUEST_COLLISION_AT_COORD, &[c[0], c[1]]);
    st.active_tp = Some(GroundTeleportState {
        entity: mover,
        target_xy: [pos.x, pos.y],
        hint_z: pos.z,
        label: label.clone(),
        step_idx: 0,
        step_frames: 0,
        found_z: exact_mode.then_some(pos.z),
        settle_frames: 0,
        exact_mode,
        home,
    });
    push_toast(format!("Teleporting -> {label}..."));
}

fn probe_ground_z(n: &NativeCaller<'_>, x: f32, y: f32) -> Option<f32> {
    let p = Vec3::new(x, y, 1000.0).to_cells();
    let mut gz = 0.0f32;
    let mut normal = [0.0f32; 4];
    let ok = n
        .call(
            natives::GET_GROUND_Z_AND_NORMAL,
            &[
                p[0],
                p[1],
                &mut gz as *mut f32 as usize as u64,
                normal.as_mut_ptr() as usize as u64,
            ],
        )
        .is_some_and(ret_bool);
    if ok && gz.is_finite() && gz > -200.0 && gz < 2000.0 {
        Some(gz)
    } else {
        None
    }
}

fn tick_teleport_landing(ctx: &ScriptContext<'_>, st: &mut ScriptState) {
    let n = &ctx.natives;
    const PROBE_HEIGHTS: &[f32] = &[40.0, 140.0, 10.0, 280.0, 480.0, 720.0];

    if let Some(mut tp) = st.active_tp.take() {
        if !n.exists(tp.entity) {
            return;
        }
        let e = tp.entity;
        let [x, y] = tp.target_xy;
        if let Some(gz) = tp.found_z {
            let final_z = if tp.exact_mode { gz } else { gz + 1.0 };
            let target = Vec3::new(x, y, final_z);
            n.set_coords(e, target);
            let c = target.to_cells();
            let _ = n.call(natives::REQUEST_COLLISION_AT_COORD, &[c[0], c[1]]);
            tp.settle_frames += 1;
            let loaded = n
                .call(natives::HAS_COLLISION_LOADED_AROUND_ENTITY, &[e.lo, e.hi])
                .is_some_and(ret_bool);
            if tp.settle_frames >= 12 && (loaded || tp.settle_frames >= 60) {
                let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[e.lo, e.hi, 0]);
                let z = Vec3::default().to_cells();
                let _ = n.call(natives::SET_ENTITY_VELOCITY, &[e.lo, e.hi, z[0], z[1]]);
                st.rescue_watch = Some(RescueWatch {
                    entity: e,
                    pos: target,
                    floor_z: final_z - 5.0,
                    home: tp.home,
                    frames_left: 150,
                    rescues: 0,
                });
                push_toast(format!(
                    "Arrived: {} ({x:.0}, {y:.0}, {final_z:.1})",
                    tp.label
                ));
            } else {
                st.active_tp = Some(tp);
            }
            return;
        }

        let hold_z = PROBE_HEIGHTS[tp.step_idx % PROBE_HEIGHTS.len()];
        let hold_pos = Vec3::new(x, y, hold_z);
        n.set_coords(e, hold_pos);
        let c = hold_pos.to_cells();
        let _ = n.call(natives::REQUEST_COLLISION_AT_COORD, &[c[0], c[1]]);
        if let Some(gz) = probe_ground_z(n, x, y) {
            tp.found_z = Some(gz.max(0.5));
            tp.settle_frames = 0;
            st.active_tp = Some(tp);
            return;
        }
        tp.step_frames += 1;
        if tp.step_frames >= 25 {
            tp.step_frames = 0;
            tp.step_idx += 1;
        }
        if tp.step_idx >= PROBE_HEIGHTS.len() * 2 {
            // Water fallback or return safely
            let mut wz = [0.0f32; 4];
            let wp = Vec3::new(x, y, 40.0).to_cells();
            let has_water = n
                .call(
                    natives::GET_WATER_HEIGHT_NO_WAVES,
                    &[wp[0], wp[1], wz.as_mut_ptr() as usize as u64],
                )
                .is_some_and(ret_bool);
            let land_z = if has_water && wz[0].is_finite() {
                wz[0] + 1.0
            } else if tp.hint_z.abs() > 0.1 {
                tp.hint_z + 1.0
            } else {
                15.0
            };
            n.set_coords(e, Vec3::new(x, y, land_z));
            let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[e.lo, e.hi, 0]);
            push_toast(format!("Arrived: {} (z={land_z:.1})", tp.label));
        } else {
            st.active_tp = Some(tp);
        }
        return;
    }

    // 2.5s post-landing anti-fall-through rescue watch
    if let Some(mut watch) = st.rescue_watch.take()
        && watch.frames_left > 0
        && n.exists(watch.entity)
    {
        watch.frames_left -= 1;
        let cur = n.coords(watch.entity);
        if cur.z < watch.floor_z {
            watch.rescues += 1;
            if watch.rescues <= 2 {
                n.set_coords(
                    watch.entity,
                    Vec3::new(watch.pos.x, watch.pos.y, watch.pos.z + 1.5),
                );
                let z = Vec3::default().to_cells();
                let _ = n.call(
                    natives::SET_ENTITY_VELOCITY,
                    &[watch.entity.lo, watch.entity.hi, z[0], z[1]],
                );
            } else {
                n.set_coords(watch.entity, watch.home);
                push_toast("Ground missing: safely returned to origin");
                return;
            }
        }
        st.rescue_watch = Some(watch);
    }
}

fn tick_async_jobs(ctx: &ScriptContext<'_>, st: &mut ScriptState, ped: EntityRef) {
    let Some(mut job) = st.pending_jobs.pop_front() else {
        return;
    };
    let n = &ctx.natives;

    match &mut job.stage {
        AsyncStage::LoadingModel { model_key, frames } => {
            if *model_key != 0 {
                if *frames == 0 {
                    let _ = n.call(natives::REQUEST_MODEL, &[*model_key, 0]);
                }
                let loaded = n
                    .call(natives::HAS_MODEL_LOADED, &[*model_key])
                    .is_some_and(ret_bool);
                if !loaded {
                    *frames += 1;
                    if *frames < 180 {
                        if *frames % 15 == 0 {
                            let _ = n.call(natives::REQUEST_MODEL, &[*model_key, 0]);
                        }
                        st.pending_jobs.push_front(job);
                    } else {
                        push_toast("Model stream timed out");
                    }
                    return;
                }
            }

            // Dispatch async creation native on the script thread with task token!
            let me_pos = n.coords(ped);
            let fwd = n.forward_vec(ped);
            let hdg = n.heading(ped);
            let spawn_pos = Vec3::new(
                me_pos.x + fwd.x * 4.5,
                me_pos.y + fwd.y * 4.5,
                me_pos.z + 0.5,
            );

            let task_obj = match &job.kind {
                AsyncJobKind::SpawnVehicle { model_key, .. } => {
                    let Some(tok) = ctx.task_token_for(natives::TASK_HASH_VEHICLE) else {
                        push_toast("No vehicle task token in active script");
                        return;
                    };
                    let mut cells = [0u64; 14];
                    cells[0] = *model_key;
                    cells[3] = 0xFFFF_FFFF_0000_0000;
                    let p = spawn_pos.to_cells();
                    cells[4] = p[0];
                    cells[5] = p[1];
                    cells[6] = f32_cell(hdg);
                    cells[7] = 0x10100;
                    cells[10] = 0xBF80_0000_0000_0000;
                    cells[13] = u64::from(tok);
                    n.call(natives::CREATE_VEHICLE_ASYNC, &cells)
                        .map(|r| r[0])
                        .unwrap_or(0)
                }
                AsyncJobKind::SpawnPed { model_key, .. } => {
                    let Some(tok) = ctx.task_token_for(natives::TASK_HASH_PED) else {
                        push_toast("No ped task token in active script");
                        return;
                    };
                    let p = spawn_pos.to_cells();
                    let cells = [
                        *model_key,
                        p[0],
                        p[1],
                        f32_cell(hdg),
                        1,
                        0,
                        1,
                        0,
                        0,
                        u64::from((-15793149i32) as u32),
                        1,
                        0,
                        0,
                        u64::from(tok),
                    ];
                    n.call(natives::CREATE_PED_ASYNC, &cells)
                        .map(|r| r[0])
                        .unwrap_or(0)
                }
                AsyncJobKind::GiveWeapon { hash, .. } => {
                    let Some(tok) = ctx.task_token_for(natives::TASK_HASH_GIVE_ITEM) else {
                        push_toast("No item-give task token in active script");
                        return;
                    };
                    let mut req = [0u32; 12];
                    req[4] = *hash;
                    req[6] = 2;
                    req[7] = 0xFFFF_FFFF;
                    req[9] = 0xE4DF_46D5; // joaat("default")
                    let mut cells = [0u64; 10];
                    cells[0] = ped.lo;
                    cells[1] = ped.hi;
                    for i in 0..6 {
                        cells[2 + i] = u64::from(req[i * 2]) | (u64::from(req[i * 2 + 1]) << 32);
                    }
                    cells[9] = u64::from(tok);
                    n.call(natives::GIVE_ITEM_TO_PED_ASYNC, &cells)
                        .map(|r| r[0])
                        .unwrap_or(0)
                }
            };

            let Some(holder) = ctx.pin_task(task_obj) else {
                push_toast("Async creation task refused by engine");
                return;
            };
            job.stage = AsyncStage::WaitingTask { holder, frames: 0 };
            st.pending_jobs.push_front(job);
        }
        AsyncStage::WaitingTask { holder, frames } => {
            *frames += 1;
            match ctx.poll_pinned_task(holder) {
                Ok(Some(entity)) => {
                    ctx.unpin_task(holder);
                    finish_async_job(ctx, st, ped, job.kind, entity);
                }
                Ok(None) => {
                    if *frames < 240 {
                        st.pending_jobs.push_front(job);
                    } else {
                        ctx.unpin_task(holder);
                        push_toast("Async creation timed out");
                    }
                }
                Err(()) => {
                    ctx.unpin_task(holder);
                    push_toast("Game refused entity/item creation");
                }
            }
        }
    }
}

fn finish_async_job(
    ctx: &ScriptContext<'_>,
    st: &mut ScriptState,
    ped: EntityRef,
    kind: AsyncJobKind,
    entity: EntityRef,
) {
    let n = &ctx.natives;
    match kind {
        AsyncJobKind::SpawnVehicle {
            model_key,
            label,
            enter,
            despawn_prev,
        } => {
            let _ = n.call(natives::SET_MODEL_AS_NO_LONGER_NEEDED, &[model_key]);
            if entity.valid() && n.exists(entity) {
                let _ = n.call(natives::SET_ENTITY_VISIBLE, &[entity.lo, entity.hi, 1]);
                let _ = n.call(
                    natives::SET_VEHICLE_ON_GROUND_PROPERLY,
                    &[entity.lo, entity.hi, 1, 0, 1],
                );
                if despawn_prev
                    && n.exists(st.last_spawned_vehicle)
                    && st.last_spawned_vehicle != entity
                {
                    n.delete_entity(st.last_spawned_vehicle);
                }
                st.last_spawned_vehicle = entity;
                if enter {
                    let _ = n.call(
                        natives::SET_PED_INTO_VEHICLE,
                        &[ped.lo, ped.hi, entity.lo, entity.hi, (-1i32) as u32 as u64],
                    );
                }
                push_toast(format!("Spawned {label}"));
            }
        }
        AsyncJobKind::SpawnPed {
            model_key,
            label,
            role,
        } => {
            let _ = n.call(natives::SET_MODEL_AS_NO_LONGER_NEEDED, &[model_key]);
            if !entity.valid() || !n.exists(entity) {
                return;
            }
            let _ = n.call(natives::SET_ENTITY_VISIBLE, &[entity.lo, entity.hi, 1]);
            match role {
                PedSpawnRole::Ambient => {
                    push_toast(format!("Spawned {label}"));
                }
                PedSpawnRole::Bodyguard => {
                    let _ = n.call(natives::SET_PED_COMBAT_ABILITY, &[entity.lo, entity.hi, 2]);
                    let _ = n.call(natives::SET_PED_COMBAT_MOVEMENT, &[entity.lo, entity.hi, 2]);
                    let _ = n.call(natives::SET_PED_COMBAT_RANGE, &[entity.lo, entity.hi, 2]);
                    let _ = n.call(
                        natives::SET_PED_COMBAT_ATTRIBUTES,
                        &[entity.lo, entity.hi, 7, 1],
                    ); // AlwaysFight
                    let _ = n.call(
                        natives::SET_PED_COMBAT_ATTRIBUTES,
                        &[entity.lo, entity.hi, 43, 1],
                    ); // DisableFlee
                    st.bodyguards.push(entity);
                    push_toast(format!(
                        "Bodyguard {label} joined squad ({})",
                        st.bodyguards.len()
                    ));
                }
                PedSpawnRole::MorphPlayer => {
                    let pos = n.coords(ped);
                    n.set_coords(entity, pos);
                    let pidx = n.player_index() as u64;
                    let _ = n.call(
                        natives::CHANGE_PLAYER_PED,
                        &[pidx, entity.lo, entity.hi, 1, 1, 0],
                    );
                    if st.original_story_ped.valid() && st.original_story_ped != entity {
                        let orig = st.original_story_ped;
                        let _ = n.call(natives::SET_ENTITY_VISIBLE, &[orig.lo, orig.hi, 0]);
                        let _ = n.call(natives::SET_ENTITY_COLLISION, &[orig.lo, orig.hi, 0, 0, 0]);
                        let _ = n.call(natives::FREEZE_ENTITY_POSITION, &[orig.lo, orig.hi, 1]);
                    }
                    if n.exists(st.morphed_ped) && st.morphed_ped != st.original_story_ped {
                        n.delete_entity(st.morphed_ped);
                    }
                    st.morphed_ped = entity;
                    push_toast(format!("Morphed into {label}"));
                }
            }
        }
        AsyncJobKind::GiveWeapon { hash, name, equip } => {
            fill_weapon_ammo(n, ped, hash);
            if equip {
                let _ = n.call(
                    natives::SET_CURRENT_PED_WEAPON,
                    &[ped.lo, ped.hi, u64::from(hash), 1, 0, 0, 0, 0],
                );
            }
            push_toast(format!("Received {name}"));
        }
    }
}

fn tick_fow_reveal(ctx: &ScriptContext<'_>, st: &mut ScriptState) {
    if !st.fow.active {
        return;
    }
    const FOG_MAP: u64 = 0x3654_8962;
    for _ in 0..350 {
        let p = Vec3::new(st.fow.x, st.fow.y, 0.0).to_cells();
        let _ = ctx.natives.call(
            natives::SET_MINIMAP_FOW_REVEAL_COORD,
            &[p[0], p[1], FOG_MAP],
        );
        st.fow.x += 60.0;
        if st.fow.x > 3800.0 {
            st.fow.x = -10500.0;
            st.fow.y += 60.0;
            if st.fow.y > 9600.0 {
                st.fow.active = false;
                push_toast("Leonida map fog-of-war revealed!");
                break;
            }
        }
    }
}

fn maintain_bodyguards(ctx: &ScriptContext<'_>, st: &mut ScriptState, ped: EntityRef) {
    let n = &ctx.natives;
    let me_pos = n.coords(ped);
    st.bodyguards.retain(|&bg| n.exists(bg) && !n.is_dead(bg));
    for (idx, &bg) in st.bodyguards.iter().enumerate() {
        let d = n.coords(bg).dist(me_pos);
        if d > 40.0 {
            let angle = idx as f32 * 0.9;
            n.set_coords(
                bg,
                Vec3::new(
                    me_pos.x + angle.cos() * 3.0,
                    me_pos.y + angle.sin() * 3.0,
                    me_pos.z + 0.5,
                ),
            );
        } else if d > 6.0 {
            let off = Vec3::new((idx as f32 - 1.5) * 1.6, -2.5, 0.0).to_cells();
            let _ = n.call(
                natives::TASK_FOLLOW_TO_OFFSET_OF_ENTITY,
                &[
                    bg.lo,
                    bg.hi,
                    ped.lo,
                    ped.hi,
                    off[0],
                    off[1],
                    f32_cell(2.5),
                    (-1i32) as u32 as u64,
                    f32_cell(2.0),
                    1,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }
    }
}

fn refresh_telemetry_and_npcs(ctx: &ScriptContext<'_>, st: &mut ScriptState, ped: EntityRef) {
    let n = &ctx.natives;
    let pos = n.coords(ped);
    let hdg = n.heading(ped);
    let hp = n
        .call(natives::GET_ENTITY_HEALTH, &[ped.lo, ped.hi])
        .map(ret_i32)
        .unwrap_or(0);
    let max_hp = n
        .call(natives::GET_ENTITY_MAX_HEALTH, &[ped.lo, ped.hi, 0])
        .map(ret_i32)
        .unwrap_or(0);
    let wanted = n
        .call(natives::GET_PLAYER_WANTED_LEVEL, &[ped.lo, ped.hi])
        .map(ret_i32)
        .unwrap_or(0);
    let in_veh = n.exists(n.current_vehicle(ped));
    let hour = n
        .call(natives::GET_CLOCK_HOURS, &[])
        .map(ret_i32)
        .unwrap_or(12);
    let min = n
        .call(natives::GET_CLOCK_MINUTES, &[])
        .map(ret_i32)
        .unwrap_or(0);
    let rel = n
        .call(natives::RELATION_GET, &[])
        .map(|r| ret_f32(r).round() as i32)
        .unwrap_or(-1);
    let balances = memory_ops::read_balances(ctx.info).unwrap_or_default();
    let wallet_ok = memory_ops::wallet_supported(ctx.info);

    // Find nearest ambient NPC for the Director NPC Inspector
    let mut buf = [0u64; 66];
    buf[0] = 32;
    let ptr = buf.as_mut_ptr() as usize as u64;
    let _ = n.call(natives::GET_PED_NEARBY_PEDS, &[ped.lo, ped.hi, ptr, 0]);
    let mut best_npc: Option<(f32, EntityRef)> = None;
    for i in 0..32 {
        let p = EntityRef {
            lo: buf[1 + i * 2],
            hi: buf[2 + i * 2],
        };
        if p.valid() && p != ped && p != st.original_story_ped && n.exists(p) {
            let d = n.coords(p).dist(pos);
            if best_npc.is_none_or(|(bd, _)| d < bd) {
                best_npc = Some((d, p));
            }
        }
    }
    let (npc_dist, npc_hp, npc_model) = if let Some((d, npc)) = best_npc {
        st.nearest_npc = npc;
        let nhp = n
            .call(natives::GET_ENTITY_HEALTH, &[npc.lo, npc.hi])
            .map(ret_i32)
            .unwrap_or(0);
        let nmod = n
            .call(natives::GET_ENTITY_MODEL, &[npc.lo, npc.hi])
            .map(|r| r[0])
            .unwrap_or(0);
        (d, nhp, nmod)
    } else {
        st.nearest_npc = EntityRef::default();
        (-1.0, 0, 0)
    };

    let mut tel = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    tel.in_world = true;
    tel.player_pos = [pos.x, pos.y, pos.z];
    tel.player_heading = hdg;
    tel.health = hp;
    tel.max_health = max_hp;
    tel.wanted_level = wanted;
    tel.in_vehicle = in_veh;
    tel.clock_hour = hour;
    tel.clock_min = min;
    tel.balances = balances;
    tel.wallet_supported = wallet_ok;
    tel.relationship = rel;
    tel.bodyguard_count = st.bodyguards.len();
    tel.nearest_npc_dist = npc_dist;
    tel.nearest_npc_hp = npc_hp;
    tel.nearest_npc_model = npc_model;
}

/// Deterministic high-speed Highway & Downtown Vice City driving harness gated
/// strictly on `PEGASUS_BENCH_DRIVE=highway|highway_day` (default OFF).
///
/// Teleports to US-1 Key Lento Highway, spawns an Emerus supercar, drives north
/// at highway speed across streaming zones, then runs Star Island Bridge ->
/// Downtown Vice City so automated benchmarks reproduce live driving stutters,
/// PSO demand waits, texture/geometry streaming, and fade-mesh (`quad`) loads.
fn tick_bench_drive(ctx: &ScriptContext<'_>, st: &mut ScriptState, ped: EntityRef) {
    if st.bench_drive.phase == BenchDrivePhase::Off {
        return;
    }

    // Verified live dry US-1 Key Lento Highway asphalt coordinate (from live Emerus drive
    // where `stuck=0` heading northeast across Keys Causeway -> Hamlet -> Vice City).
    const LEGS: [([f32; 3], [f32; 3], &str); 1] = [(
        [-2385.8, -5817.8, 3.8],
        [-173.1, 3108.8, 5.0],
        "US-1 Key Lento Highway -> Hamlet -> Vice City",
    )];
    // Rush/highway AI driving style: stay on roads, overtake traffic, ignore red lights.
    const HIGHWAY_DRIVE_STYLE: u64 = 787_004;
    const CRUISE_SPEED_MPS: f32 = 45.0;

    let n = &ctx.natives;
    st.bench_drive.ticks_in_phase = st.bench_drive.ticks_in_phase.saturating_add(1);

    let log_drive = |msg: String| {
        host_bridge::log_line(&msg);
        eprintln!("{msg}");
    };

    match st.bench_drive.phase {
        BenchDrivePhase::Off => {}
        BenchDrivePhase::WaitWorld => {
            // Wait ~10 s after script init so RAGE's save-load placement finishes before
            // moving the player onto US-1 (otherwise load-fade snaps back to Jason's patio).
            if st.bench_drive.ticks_in_phase < 540 {
                return;
            }
            with_toggles(|tg| {
                tg.god_mode = true;
                tg.never_wanted = true;
                tg.vehicle_god = true;
                tg.vehicle_auto_repair = true;
                tg.spawn_inside_vehicle = true;
                tg.despawn_prev_vehicle = true;
            });
            let hour = if st.bench_drive.night { 22u64 } else { 14u64 };
            let _ = n.call(natives::SET_CLOCK_TIME, &[hour, 0, 0, 0]);
            let (start, _, label) = LEGS[st.bench_drive.leg % LEGS.len()];
            // Exact verified asphalt placement avoids sky-probe reverts back to Jason's patio.
            start_teleport(
                ctx,
                st,
                Vec3::new(start[0], start[1], start[2]),
                true,
                label.to_owned(),
            );
            log_drive(format!(
                "[bench_drive] starting leg={} night={} target='{label}'",
                st.bench_drive.leg, st.bench_drive.night
            ));
            st.bench_drive.phase = BenchDrivePhase::WaitTeleport;
            st.bench_drive.ticks_in_phase = 0;
        }
        BenchDrivePhase::WaitTeleport => {
            if st.active_tp.is_some() {
                return;
            }
            if st.bench_drive.ticks_in_phase < 45 {
                return;
            }
            let (start, _, label) = LEGS[st.bench_drive.leg % LEGS.len()];
            let target = Vec3::new(start[0], start[1], start[2]);
            let cur = n.coords(ped);
            if cur.dist(target) > 40.0 && st.bench_drive.spawn_retries < 4 {
                st.bench_drive.spawn_retries = st.bench_drive.spawn_retries.saturating_add(1);
                start_teleport(ctx, st, target, true, label.to_owned());
                st.bench_drive.ticks_in_phase = 0;
                log_drive(format!(
                    "[bench_drive] re-issuing US-1 teleport (was at {:.1},{:.1},{:.1})",
                    cur.x, cur.y, cur.z
                ));
                return;
            }
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                st.bench_drive.phase = BenchDrivePhase::WaitSeated;
                st.bench_drive.ticks_in_phase = 0;
            } else {
                st.bench_drive.phase = BenchDrivePhase::SpawnVehicle;
                st.bench_drive.ticks_in_phase = 0;
            }
        }
        BenchDrivePhase::SpawnVehicle => {
            if !st.pending_jobs.is_empty() {
                return;
            }
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                st.bench_drive.phase = BenchDrivePhase::WaitSeated;
                st.bench_drive.ticks_in_phase = 0;
                return;
            }
            if let Some(entry) = crate::catalog::VEHICLES.first() {
                let model_key = crate::catalog::vehicle_key(entry);
                st.pending_jobs.push_back(PendingAsyncJob {
                    kind: AsyncJobKind::SpawnVehicle {
                        model_key,
                        label: format!("{} (Bench)", entry.label),
                        enter: true,
                        despawn_prev: true,
                    },
                    stage: AsyncStage::LoadingModel {
                        model_key,
                        frames: 0,
                    },
                });
                st.bench_drive.spawn_retries = st.bench_drive.spawn_retries.saturating_add(1);
                log_drive(format!(
                    "[bench_drive] spawning vehicle={} attempt={}",
                    entry.model, st.bench_drive.spawn_retries
                ));
            }
            st.bench_drive.phase = BenchDrivePhase::WaitSeated;
            st.bench_drive.ticks_in_phase = 0;
        }
        BenchDrivePhase::WaitSeated => {
            let veh = n.current_vehicle(ped);
            if n.exists(veh) {
                let (start, _, label) = LEGS[st.bench_drive.leg % LEGS.len()];
                let target = Vec3::new(start[0], start[1], start[2]);
                if n.coords(veh).dist(target) > 35.0 {
                    n.set_coords(veh, target);
                    let _ = n.call(
                        natives::SET_ENTITY_HEADING,
                        &[veh.lo, veh.hi, f32_cell(15.0)],
                    );
                }
                let _ = n.call(
                    natives::TASK_VEHICLE_DRIVE_WANDER,
                    &[
                        ped.lo,
                        ped.hi,
                        veh.lo,
                        veh.hi,
                        f32_cell(CRUISE_SPEED_MPS),
                        HIGHWAY_DRIVE_STYLE,
                        0,
                    ],
                );
                let pos = n.coords(veh);
                st.bench_drive.last_pos = Some(pos);
                st.bench_drive.stuck_ticks = 0;
                st.bench_drive.last_log_tick = 0;
                st.bench_drive.phase = BenchDrivePhase::Driving;
                st.bench_drive.ticks_in_phase = 0;
                log_drive(format!(
                    "[bench_drive] driving engaged leg={} ({label}) pos=({:.1},{:.1},{:.1})",
                    st.bench_drive.leg, pos.x, pos.y, pos.z
                ));
            } else if st.pending_jobs.is_empty()
                && st.bench_drive.ticks_in_phase >= 45
                && st.bench_drive.spawn_retries < 8
            {
                st.bench_drive.phase = BenchDrivePhase::SpawnVehicle;
                st.bench_drive.ticks_in_phase = 0;
            }
        }
        BenchDrivePhase::Driving => {
            let veh = n.current_vehicle(ped);
            if !n.exists(veh) {
                st.bench_drive.phase = BenchDrivePhase::SpawnVehicle;
                st.bench_drive.ticks_in_phase = 0;
                return;
            }
            let pos = n.coords(veh);
            if let Some(prev) = st.bench_drive.last_pos {
                let step = pos.dist(prev);
                if step < 250.0 {
                    st.bench_drive.dist_total_m += step;
                }
                if step < 0.08 {
                    st.bench_drive.stuck_ticks = st.bench_drive.stuck_ticks.saturating_add(1);
                } else {
                    st.bench_drive.stuck_ticks = 0;
                }
            }
            st.bench_drive.last_pos = Some(pos);

            // Periodic 3-second telemetry heartbeat (~150 ticks @ 50 FPS)
            if st
                .bench_drive
                .ticks_in_phase
                .saturating_sub(st.bench_drive.last_log_tick)
                >= 120
            {
                st.bench_drive.last_log_tick = st.bench_drive.ticks_in_phase;
                log_drive(format!(
                    "[bench_drive] leg={} tick={} pos=({:.1},{:.1},{:.1}) dist_total={:.0}m stuck={}",
                    st.bench_drive.leg,
                    st.bench_drive.ticks_in_phase,
                    pos.x,
                    pos.y,
                    pos.z,
                    st.bench_drive.dist_total_m,
                    st.bench_drive.stuck_ticks,
                ));
            }

            // Continuous uninterrupted highway cruise (re-kick wander every 200 stuck ticks
            // if traffic boxes the Emerus in, never doing artificial mid-run teleports).
            if st.bench_drive.stuck_ticks > 0 && st.bench_drive.stuck_ticks.is_multiple_of(150) {
                let _ = n.call(
                    natives::TASK_VEHICLE_DRIVE_WANDER,
                    &[
                        ped.lo,
                        ped.hi,
                        veh.lo,
                        veh.hi,
                        f32_cell(CRUISE_SPEED_MPS),
                        HIGHWAY_DRIVE_STYLE,
                        0,
                    ],
                );
                log_drive(format!(
                    "[bench_drive] unstuck -> TASK_VEHICLE_DRIVE_WANDER at pos=({:.1},{:.1},{:.1})",
                    pos.x, pos.y, pos.z
                ));
            }
        }
    }
}

#![allow(dead_code)]
//! Verified GTA VI 1.0.2.1 RAGE native hashes, 16-byte entity references,
//! `CallContext` ABI, and typed native invocation helpers.

use super::pe_scan::NativeMap;

/// 16-byte RAGE VI entity reference (`[0, 0]` = none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntityRef {
    pub lo: u64,
    pub hi: u64,
}

impl EntityRef {
    #[inline]
    pub const fn valid(self) -> bool {
        self.lo != 0 || self.hi != 0
    }

    #[inline]
    pub const fn from_ret(r: [u64; 4]) -> Self {
        Self { lo: r[0], hi: r[1] }
    }
}

/// 3D world vector packed into 2 x 64-bit native argument cells (`[x,y]`, `[z,0]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn to_cells(self) -> [u64; 2] {
        [
            u64::from(self.x.to_bits()) | (u64::from(self.y.to_bits()) << 32),
            u64::from(self.z.to_bits()),
        ]
    }

    #[inline]
    pub fn from_ret(r: [u64; 4]) -> Self {
        Self {
            x: f32::from_bits(r[0] as u32),
            y: f32::from_bits((r[0] >> 32) as u32),
            z: f32::from_bits(r[1] as u32),
        }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

#[inline]
pub fn f32_cell(v: f32) -> u64 {
    u64::from(v.to_bits())
}

#[inline]
pub fn ret_f32(r: [u64; 4]) -> f32 {
    f32::from_bits(r[0] as u32)
}

#[inline]
pub fn ret_bool(r: [u64; 4]) -> bool {
    (r[0] & 0xFF) != 0
}

#[inline]
pub fn ret_i32(r: [u64; 4]) -> i32 {
    r[0] as i32
}

/// Native call context matching RAGE 1.0.2.1 handler ABI.
#[repr(C, align(16))]
pub struct NativeContext {
    pub args: *mut u64,
    pub ret: *mut u64,
    pub argc: i32,
    pub retc: i32,
    pub _pad: [u64; 22],
}

#[repr(C, align(16))]
struct AlignedSlots([u64; 32]);

/// Invokes a resolved native handler on the active game script thread.
///
/// # Safety
/// Must be called on a valid game script thread with `entry` pointing to a verified native handler.
pub unsafe fn invoke_raw(entry: usize, args: &[u64]) -> [u64; 4] {
    let mut arg_slots = AlignedSlots([0u64; 32]);
    let mut ret_slots = AlignedSlots([0u64; 32]);
    let n = args.len().min(32);
    arg_slots.0[..n].copy_from_slice(&args[..n]);
    let mut ctx = NativeContext {
        args: arg_slots.0.as_mut_ptr(),
        ret: ret_slots.0.as_mut_ptr(),
        argc: n as i32,
        retc: 4,
        _pad: [0u64; 22],
    };
    let handler: unsafe extern "win64" fn(*mut NativeContext) =
        unsafe { std::mem::transmute(entry) };
    unsafe { handler(&mut ctx) };
    [
        ret_slots.0[0],
        ret_slots.0[1],
        ret_slots.0[2],
        ret_slots.0[3],
    ]
}

/// Convenience wrapper for invoking natives via a resolved `NativeMap`.
pub struct NativeCaller<'a> {
    pub map: &'a NativeMap,
}

impl<'a> NativeCaller<'a> {
    #[inline]
    pub fn has(&self, hash: u64) -> bool {
        self.map.get(hash).is_some()
    }

    #[inline]
    pub fn call(&self, hash: u64, args: &[u64]) -> Option<[u64; 4]> {
        let addr = self.map.get(hash)?;
        // SAFETY: Caller runs inside our hooked game script thread.
        Some(unsafe { invoke_raw(addr, args) })
    }

    pub fn player_ped(&self) -> EntityRef {
        self.call(PLAYER_PED_ID, &[])
            .map(EntityRef::from_ret)
            .unwrap_or_default()
    }

    pub fn player_index(&self) -> i32 {
        self.call(GET_PLAYER_INDEX, &[]).map(ret_i32).unwrap_or(0)
    }

    pub fn frame_count(&self) -> i32 {
        self.call(GET_FRAME_COUNT, &[]).map(ret_i32).unwrap_or(0)
    }

    pub fn thread_id(&self) -> i32 {
        self.call(GET_ID_OF_THIS_THREAD, &[])
            .map(ret_i32)
            .unwrap_or(0)
    }

    pub fn exists(&self, e: EntityRef) -> bool {
        e.valid()
            && self
                .call(DOES_ENTITY_EXIST, &[e.lo, e.hi])
                .is_some_and(ret_bool)
    }

    pub fn is_dead(&self, e: EntityRef) -> bool {
        !e.valid()
            || self
                .call(IS_ENTITY_DEAD, &[e.lo, e.hi])
                .is_some_and(ret_bool)
    }

    pub fn coords(&self, e: EntityRef) -> Vec3 {
        self.call(GET_ENTITY_COORDS, &[e.lo, e.hi, 0])
            .map(Vec3::from_ret)
            .unwrap_or_default()
    }

    pub fn heading(&self, e: EntityRef) -> f32 {
        self.call(GET_ENTITY_HEADING, &[e.lo, e.hi])
            .map(ret_f32)
            .unwrap_or(0.0)
    }

    pub fn forward_vec(&self, e: EntityRef) -> Vec3 {
        self.call(GET_ENTITY_FORWARD_VECTOR, &[e.lo, e.hi])
            .map(Vec3::from_ret)
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0))
    }

    pub fn set_coords(&self, e: EntityRef, p: Vec3) {
        let c = p.to_cells();
        let _ = self.call(
            SET_ENTITY_COORDS,
            &[e.lo, e.hi, c[0], c[1], 0, 0, 0, 0, f32_cell(-1.0)],
        );
    }

    pub fn current_vehicle(&self, ped: EntityRef) -> EntityRef {
        if !ped.valid() {
            return EntityRef::default();
        }
        self.call(GET_VEHICLE_PED_IS_USING, &[ped.lo, ped.hi, 0])
            .map(EntityRef::from_ret)
            .unwrap_or_default()
    }

    pub fn mover(&self) -> EntityRef {
        let ped = self.player_ped();
        let veh = self.current_vehicle(ped);
        if self.exists(veh) { veh } else { ped }
    }

    pub fn delete_entity(&self, e: EntityRef) {
        if !self.exists(e) {
            return;
        }
        let _ = self.call(SET_ENTITY_AS_MISSION_ENTITY, &[e.lo, e.hi, 1, 1]);
        let mut handle = [e.lo, e.hi];
        let ptr = handle.as_mut_ptr() as usize as u64;
        let _ = self.call(DELETE_ENTITY, &[ptr]);
    }
}

// ============================================================================
// Verified GTA VI Xbox Series 1.0.2.1 Native Hash Table
// ============================================================================

// Core / Threading
pub const PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
pub const GET_PLAYER_INDEX: u64 = 0x26A8_372B_B81C_7A4F;
pub const GET_FRAME_COUNT: u64 = 0x030E_FF3E_8820_56A7;
pub const GET_ID_OF_THIS_THREAD: u64 = 0x9410_969F_AAAD_A3CB;

// Entity
pub const DOES_ENTITY_EXIST: u64 = 0xD1F0_E988_2BD4_2914;
pub const IS_ENTITY_DEAD: u64 = 0x18AF_B445_82A4_E077;
pub const IS_ENTITY_IN_AIR: u64 = 0xB68D_FF49_7791_C813;
pub const GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9;
pub const SET_ENTITY_COORDS: u64 = 0xF9F5_FD94_F97B_C258;
pub const GET_ENTITY_HEADING: u64 = 0x91D0_AAF8_3DCF_226A;
pub const SET_ENTITY_HEADING: u64 = 0xBA3B_9AE4_30D4_63F9;
pub const GET_ENTITY_FORWARD_VECTOR: u64 = 0xA44F_6468_DBED_263F;
pub const GET_ENTITY_SPEED: u64 = 0x5ACC_207E_0494_5AEF;
pub const GET_ENTITY_SPEED_VECTOR: u64 = 0x95BE_623A_0D24_F67E;
pub const SET_ENTITY_VELOCITY: u64 = 0x9169_2E90_E366_4484;
pub const GET_ENTITY_HEALTH: u64 = 0x158C_3F08_7DC9_7878;
pub const GET_ENTITY_MAX_HEALTH: u64 = 0x92E8_F3C3_EA28_A89F;
pub const SET_ENTITY_HEALTH: u64 = 0x7420_54EA_53D8_9812;
pub const SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
pub const SET_ENTITY_PROOFS: u64 = 0x9076_F447_0511_F663;
pub const SET_ENTITY_VISIBLE: u64 = 0x37B2_7ED0_E86B_4B03;
pub const SET_ENTITY_COLLISION: u64 = 0xF6BA_C473_0990_7DF6;
pub const FREEZE_ENTITY_POSITION: u64 = 0x294E_68AB_8261_0485;
pub const SET_ENTITY_ALPHA: u64 = 0xE261_8458_F208_96D4;
pub const RESET_ENTITY_ALPHA: u64 = 0xB886_2654_8BB4_610B;
pub const SET_ENTITY_AS_MISSION_ENTITY: u64 = 0xF7D1_A791_23E6_3D77;
pub const DELETE_ENTITY: u64 = 0x42E6_5B68_B32C_7387;
pub const HAS_COLLISION_LOADED_AROUND_ENTITY: u64 = 0xAD46_30A3_414E_9FF6;
pub const APPLY_FORCE_TO_ENTITY: u64 = 0xCCC0_F63B_0EA1_70A2;
pub const APPLY_FORCE_TO_ENTITY_COM: u64 = 0xACCB_24C8_CE25_8313;
pub const GET_ENTITY_MODEL: u64 = 0x6DEF_2C9A_2589_560C;
pub const SET_FIRST_PERSON: u64 = 0xF800_DCFF_50A3_EC2B;
pub const CRIMINAL_LEVEL: u64 = 0x6FD0_83FF_CF8D_1155;
pub const CRIMINAL_STATE: u64 = 0x8E7E_5529_D775_CC9F;
pub const SET_VEHICLE_DOORS_SHUT: u64 = 0xA4EE_0DA5_5B00_329B;
pub const SET_VEHICLE_DOOR_OPEN: u64 = 0x5B98_DBED_AAF3_1C6D;
pub const SET_VEHICLE_FUEL_LEVEL: u64 = 0x27AF_2B2C_B362_AC7B;
pub const SET_VEHICLE_FUEL_MIN: u64 = 0x6B5A_E56C_DDA2_D72A;
pub const TASK_VEHICLE_DRIVE_TO_COORD: u64 = 0x9A62_8858_1D5D_55D0;
pub const TASK_VEHICLE_DRIVE_WANDER: u64 = 0x62CC_82FF_B7FE_BD6A;

// Player / Ped / Wanted / Vitals / Stats / Relationship
pub const CLEAR_PLAYER_WANTED_LEVEL: u64 = 0x6D73_8559_B1B4_6693;
pub const SET_MAX_WANTED_LEVEL: u64 = 0x11DC_91E6_D75B_42D3;
pub const GET_PLAYER_WANTED_LEVEL: u64 = 0xF674_0262_543A_CD06;
pub const VI_RAISE_PLAYER_WANTED_LEVEL: u64 = 0x88C9_7E5E_37D8_2C5F;
pub const SUPPRESS_CRIME_THIS_FRAME: u64 = 0x2A82_8C76_87AE_881B;
pub const SET_EVERYONE_IGNORE_PLAYER: u64 = 0x76DA_47AD_CB9C_F589;
pub const SET_POLICE_IGNORE_PLAYER: u64 = 0x3CDC_5451_252F_7504;
pub const VI_GET_PED_VITAL: u64 = 0x8A0D_0444_46E8_FB87;
pub const VI_SET_PED_VITAL: u64 = 0xC335_7AF4_A6E5_DEC9;
pub const VI_GET_PED_VITAL_MAX: u64 = 0x9B2B_5774_6024_69A3;
pub const SET_PED_ARMOUR_PROFILE: u64 = 0x3A50_3835_85BB_93AA;
pub const SET_STAMINA_DEPLETION_MULTIPLIER: u64 = 0x7A27_6DB4_10A5_C2DD;
pub const SET_PLAYER_SPECIAL_ABILITY_METER: u64 = 0x74C5_D2DA_F356_C98E;
pub const SET_PED_MOVE_RATE_OVERRIDE: u64 = 0x5AF5_C62E_F7A4_07F0;
pub const SET_PED_CAN_RAGDOLL: u64 = 0xA95A_B1D5_4ED7_C88F;
pub const SET_RAGDOLL_BLOCKING_FLAGS: u64 = 0x988D_727B_D996_A138;
pub const CLEAR_RAGDOLL_BLOCKING_FLAGS: u64 = 0x302F_F5B4_2792_EFE0;
pub const SET_PED_FALL_DAMAGE_SCALE: u64 = 0x904A_2993_EA9F_3327;
pub const SET_PED_GRAVITY: u64 = 0x4952_69F5_600B_B849;
pub const SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE: u64 = 0xE4B8_83B7_859A_CA96;
pub const IS_PED_ON_FOOT: u64 = 0x4C80_A64D_FE01_1982;
pub const IS_PED_IN_ANY_VEHICLE: u64 = 0xE2DA_35F4_6685_4298;
pub const CHANGE_PLAYER_PED: u64 = 0x0AB7_68C9_0340_657C;
pub const GET_PED_NEARBY_PEDS: u64 = 0x8173_B594_DC07_0A03;
pub const GET_PED_NEARBY_VEHICLES: u64 = 0x05DE_F27D_3007_9634;
pub const CLEAR_PED_TASKS: u64 = 0xE950_0D32_1E10_C3ED;
pub const TASK_FOLLOW_TO_OFFSET_OF_ENTITY: u64 = 0xCA84_7381_CFB5_1BD1;
pub const SET_PED_COMBAT_ABILITY: u64 = 0xC94D_0257_389D_D3F2;
pub const SET_PED_COMBAT_ATTRIBUTES: u64 = 0xF86A_1FE6_6088_6B8C;
pub const SET_PED_COMBAT_MOVEMENT: u64 = 0x6504_2FA8_B263_5EFF;
pub const SET_PED_COMBAT_RANGE: u64 = 0x4DC1_B684_C39F_98B8;
pub const RANK_SET: u64 = 0xC944_1974_E6FA_0BD7;
pub const STAT_SET: u64 = 0x6A19_A111_5B22_0A20;
pub const RELATION_GET: u64 = 0x90E7_41FD_01D3_9097;
pub const RELATION_SET: u64 = 0xE511_D254_B392_363D;
pub const RELATION_GRADE: u64 = 0x3F29_BC09_7139_E9E0;

// Vehicles
pub const GET_VEHICLE_PED_IS_USING: u64 = 0xE5D1_5782_9F6B_52FE;
pub const GET_PED_IN_VEHICLE_SEAT: u64 = 0x8F49_AC99_44BF_22DD;
pub const SET_PED_INTO_VEHICLE: u64 = 0x61E3_F9C2_08A4_F29D;
pub const SET_VEHICLE_DAMAGE_ENABLED: u64 = 0x09BC_1070_B32D_8BD9;
pub const SET_VEHICLE_FIXED: u64 = 0x562E_51A9_867E_ED7D;
pub const SET_VEHICLE_DIRT_LEVEL: u64 = 0x116E_A2F5_8A73_CB9F;
pub const RESET_ALL_VEHICLE_DIRT: u64 = 0x64F3_F111_0638_A77E;
pub const SET_VEHICLE_ON_GROUND_PROPERLY: u64 = 0xFE1F_80AD_8D9C_CCDA;
pub const MODIFY_VEHICLE_TOP_SPEED: u64 = 0x8B35_3295_CA52_6C73;
pub const SET_VEHICLE_FORWARD_SPEED: u64 = 0x60ED_0918_0606_D50B;

// Weapons & Combat
pub const IS_WEAPON_VALID: u64 = 0xA30C_CB4C_6C83_8EE9;
pub const GET_WEAPONTYPE_GROUP: u64 = 0xAE66_00DA_1235_EB35;
pub const GET_CURRENT_PED_WEAPON: u64 = 0x465F_E2AB_C578_1BB4;
pub const SET_CURRENT_PED_WEAPON: u64 = 0xAB68_83F3_5209_6D4D;
pub const GET_PED_AMMO_TYPE_FROM_WEAPON: u64 = 0xCD94_608B_8015_2C74;
pub const GET_MAX_AMMO: u64 = 0x85DF_36CC_23E9_EDD3;
pub const SET_PED_AMMO_BY_TYPE: u64 = 0xEE18_9281_A02E_1E0F;
pub const SET_PED_INFINITE_AMMO_ALL_WEAPONS: u64 = 0xB974_9640_0434_A90C;
pub const SET_PED_INFINITE_AMMO_CLIP: u64 = 0x4943_58BE_0455_E1F9;
pub const SET_EXPLOSIVE_AMMO: u64 = 0xFC2F_B742_A0E6_A6F3;
pub const SET_FIRE_AMMO: u64 = 0x080F_FE81_EDA3_499E;
pub const SET_WEAPON_DAMAGE_MODIFIER: u64 = 0x8260_8733_2247_0EBB;
pub const SET_PED_TO_PLAYER_WEAPON_DAMAGE_MODIFIER: u64 = 0xEE48_4EF5_2895_1B79;
pub const GET_MELEE_TARGET_FOR_PED: u64 = 0xED68_02C6_E75C_1611;
pub const IS_PED_SHOOTING: u64 = 0x32F8_0E5E_CB9E_97D7;
pub const ADD_EXPLOSION: u64 = 0x6256_DACF_8290_A709;
pub const START_LOS_PROBE: u64 = 0x5CE1_AA79_C886_F927;
pub const GET_SHAPE_TEST_RESULT: u64 = 0xAEF7_04E2_1217_5383;

// Streaming / Models / Async Creation Tasks
pub const REQUEST_MODEL: u64 = 0x9DB9_03CF_05D7_01C5;
pub const HAS_MODEL_LOADED: u64 = 0x622A_2E49_ED7C_4747;
pub const SET_MODEL_AS_NO_LONGER_NEEDED: u64 = 0xD742_B065_B526_9106;
pub const REQUEST_COLLISION_AT_COORD: u64 = 0x9D5F_CC36_F5C8_DF0E;
pub const CLEAR_FOCUS: u64 = 0x1B6C_1041_7933_5083;
pub const SET_FOCUS_POS_AND_VEL: u64 = 0x99BA_BF1D_DA09_1077;
pub const CREATE_VEHICLE_ASYNC: u64 = 0xE964_9529_58DE_F7B3;
pub const CREATE_PED_ASYNC: u64 = 0x84FA_C91E_D5FE_7B56;
pub const GIVE_ITEM_TO_PED_ASYNC: u64 = 0xF6B9_0B9A_3B4F_8493;

// Task type record hashes (program +0x148 -> module +0x30 -> +0x10)
pub const TASK_HASH_VEHICLE: u64 = 0xB160_382E_3F59_FF92;
pub const TASK_HASH_PED: u64 = 0x50C4_00F3_3D4A_0D55;
pub const TASK_HASH_GIVE_ITEM: u64 = 0x8DD8_5191_8FCD_CCA4;

// World / Time / Weather / Waypoint / Camera / Map
pub const IS_WAYPOINT_ACTIVE: u64 = 0x3954_A11B_DFD4_E440;
pub const GET_ACTIVE_WAYPOINT_COORDS: u64 = 0x3C08_78C4_D64C_F2F8;
pub const GET_GROUND_Z_AND_NORMAL: u64 = 0x9CE6_1954_D5D6_3565;
pub const GET_WATER_HEIGHT_NO_WAVES: u64 = 0x5D9D_3FC0_230C_96F5;
pub const SET_CLOCK_TIME: u64 = 0x04D2_1127_C5AD_3A60;
pub const PAUSE_CLOCK: u64 = 0x6D40_C881_B2E5_A6F3;
pub const GET_CLOCK_HOURS: u64 = 0x3D4E_6E66_37D3_0DF7;
pub const GET_CLOCK_MINUTES: u64 = 0x47DC_2440_B1E9_DDCE;
pub const SET_WEATHER_TYPE: u64 = 0x01F6_A4A5_A6E8_B0E5;
pub const CLEAR_WEATHER_TYPE_PERSIST: u64 = 0xECE1_B516_27A2_01A3;
pub const SET_WEATHER_FROZEN: u64 = 0x247E_EB50_28B5_3208;
pub const SET_TIME_SCALE: u64 = 0xAF7A_B7A9_697D_509F;
pub const SET_GRAVITY_LEVEL: u64 = 0x469B_4D71_49A5_CD26;
pub const CLEAR_AREA: u64 = 0x1588_2A4E_C477_D569;
pub const SET_VEHICLE_DENSITY: u64 = 0x03D8_4ECC_9F9C_8B14;
pub const SET_PED_DENSITY: u64 = 0x20E1_0293_D13A_DD21;
pub const SET_MINIMAP_FOW_REVEAL_COORD: u64 = 0xA991_3491_8CCB_7BFD;
pub const GET_GAMEPLAY_CAM_COORD: u64 = 0xF467_A691_A6AC_DFDF;
pub const GET_GAMEPLAY_CAM_ROT: u64 = 0xA7D6_A859_FDAD_2D4A;
pub const CREATE_CAMERA: u64 = 0x15B9_93B9_A832_0786;
pub const SET_CAM_ACTIVE: u64 = 0x9EC7_FF37_78D6_A435;
pub const SET_CAM_COORD: u64 = 0x611B_6219_0611_82BE;
pub const SET_CAM_ROT: u64 = 0xF528_78E6_9C20_597E;
pub const SET_CAM_FOV: u64 = 0x7726_2BD6_D899_91A6;
pub const RENDER_SCRIPT_CAMS: u64 = 0x1B6B_D1B0_CCD7_EE98;
pub const DESTROY_CAM: u64 = 0x2802_AEBA_B198_1F49;

// Wardrobe / Inventory
pub const GET_INVENTORY_ID_FROM_PED: u64 = 0x5C09_919C_EC2D_CB5D;
pub const INVENTORY_EQUIP_ITEM_WITH_GUID: u64 = 0x7AD8_9F2F_8CBC_EE1D;

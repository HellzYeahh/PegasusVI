//! Curated + complete 1.0.2.1 catalogs merging landmarks, interiors, vehicles,
//! weapons, wardrobe pieces, peds/animals, and weather presets.

pub use crate::catalog_data::{
    LEONIDA_LANDMARKS, LandmarkEntry, PED_MODELS, VEHICLES, VehicleEntry, WEAPONS_RAW,
};
pub use crate::collectibles_data::COLLECTIBLES;

/// Unified Teleport & Collectible browser categories for GTA VI 1.0.2.1.
pub const TELEPORT_CATEGORIES: &[&str] = &[
    "Featured & Clubs",
    "Interiors",
    "Collectible Cards",
    "Keypad Safes",
    "Meteorites",
    "Stunt Jumps",
    "Under Bridges",
    "Doubloons",
    "Flamingos",
    "WAiNK Spots",
    "Underwater",
    "Knife Flights",
    "Base Jumps",
    "Top Fun Drones",
    "Magazines",
    "All Leonida (1,414)",
];

/// Verified 1.0.2.1 Keypad & Safe Codes quick reference.
pub const KEYPAD_CODES: &[(&str, &str)] = &[
    ("Blanc & Giroux", "1632"),
    ("Brian's Lockup", "7700"),
    ("Brian's Rent Keypad", "0420"),
    ("Burg Facility #1", "80085"),
    ("Casa de Empeno", "1680"),
    ("Covgari", "0502"),
    ("Crosstown PD Lot", "5270"),
    ("Donovan Banks & Co.", "0104"),
    ("Fleeca Ocean Beach", "9283"),
    ("ICEGEM Jewelry", "2532"),
    ("Kowalski", "1282"),
    ("La Perle Laptop Clue", "92665"),
    ("Nancy's House Garage", "6156"),
    ("Richardson Jewelry", "6815"),
    ("Rococo Rich", "5853"),
    ("Roval Jewelry", "7256"),
    ("ShoreFront Ambrosia", "7468"),
    ("ShoreFront Downtown", "3101"),
    ("ShoreFront Ocean Beach", "0161"),
    ("Skala", "2407"),
    ("Tyson Kowalski Safe", "7869"),
];

pub const CRIMINAL_TEMPERAMENTS: &[&str] =
    &["Natural", "Psycho", "Violent", "Hardened", "Professional"];

pub const WEAPON_IMPACT_MODES: &[&str] = &[
    "Off",
    "Explosive",
    "Incendiary",
    "Teleport Gun",
    "Delete Gun",
    "Force Gun",
];

pub const BRAKE_MODES: &[&str] = &["Stock", "2x", "5x", "Instant"];

/// Featured 1-click Teleports & Iconic Interiors (starting with *The Vault Nightclub*).
pub const FEATURED_TELEPORTS: &[LandmarkEntry] = &[
    LandmarkEntry {
        category: "Featured",
        name: "The Vault Nightclub (Interior Floor)",
        area: "Downtown, Vice City",
        pos: [-775.55, 471.25, 7.78],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "The Vault Nightclub (VIP Bar)",
        area: "Downtown, Vice City",
        pos: [-772.37, 473.16, 4.34],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Jack of Hearts Club",
        area: "Vice City",
        pos: [-676.84, 1231.53, 2.93],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "NINE1NINE Nightclub",
        area: "Downtown, Vice City",
        pos: [-671.08, 472.62, 4.50],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Downtown Vice City",
        area: "Central Skyline",
        pos: [-873.30, -408.65, 12.20],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Vice City North Plaza",
        area: "Midtown Vice City",
        pos: [-701.00, 1130.70, 3.20],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Ocean Beach Strip",
        area: "Vice Beach",
        pos: [1711.30, 1502.90, 5.10],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Ocean Beach Hotels (Atlantis)",
        area: "Shore Dr, Vice Beach",
        pos: [1910.50, 395.60, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Jason's House",
        area: "Key Lento, Leonida Keys",
        pos: [-2351.50, -5530.00, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Leonida Keys Highway",
        area: "Key Lento",
        pos: [-2888.60, -6388.40, 4.80],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "The Rusty Anchor Bar",
        area: "Leonida Keys",
        pos: [-2246.50, -5273.79, 4.22],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Vice City International Airport (Runway)",
        area: "VCIA",
        pos: [-2860.30, -273.30, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "VCIA Control Tower",
        area: "Vice City Airport",
        pos: [-2382.90, -775.30, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Leonida State Prison (Lucia Start)",
        area: "Kelly County",
        pos: [-5045.40, 1822.20, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Port Gellhorn Downtown",
        area: "Port Gellhorn",
        pos: [-6348.00, 3608.40, 8.10],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Delights Cabaret",
        area: "Port Gellhorn",
        pos: [-6361.54, 3588.88, 8.00],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Ambrosia Industrial",
        area: "Ambrosia",
        pos: [-2878.40, 4182.50, 23.70],
        exact_z: true,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Starfish Island",
        area: "Vice Bay",
        pos: [906.30, 661.10, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Leaf Links Golf Club",
        area: "Vice-Dale County",
        pos: [577.80, 2486.70, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Mount Kalaga Peak",
        area: "Lummox County",
        pos: [-3430.50, 6370.60, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Grassrivers Visitor Center",
        area: "Mariana County",
        pos: [-2670.70, -4756.10, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Kowaachobee Hotel & Casino",
        area: "Buckskin",
        pos: [-4061.60, 683.20, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Thrillbilly Mud Club",
        area: "Kelly County",
        pos: [-4006.60, 4756.30, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Henry J Edwards Airport",
        area: "Watson Bay",
        pos: [-5905.50, -2468.10, 0.0],
        exact_z: false,
    },
    LandmarkEntry {
        category: "Featured",
        name: "Leonida Point Champagne Bar",
        area: "Vice City",
        pos: [-481.50, -246.68, 26.17],
        exact_z: true,
    },
];

pub const WEATHER_PRESETS: &[(&str, &str)] = &[
    ("am_clear", "Clear"),
    ("am_sunny", "Sunny"),
    ("am_highpressure", "High Pressure"),
    ("am_scattered_clouds", "Scattered Clouds"),
    ("am_clouds", "Cloudy"),
    ("am_overcast", "Overcast"),
    ("am_haze", "Haze"),
    ("am_misty", "Misty"),
    ("am_fog", "Fog"),
    ("am_veryfoggy", "Thick Fog"),
    ("am_drizzle", "Drizzle"),
    ("am_rain", "Rain"),
    ("am_heavyrain", "Heavy Rain"),
    ("am_thunder", "Thunder"),
    ("am_thunder_storm", "Thunderstorm"),
    ("am_tropical_storm", "Tropical Storm"),
    ("am_hurricane", "Hurricane"),
    ("sandstorm", "Sandstorm"),
];

pub const VEHICLE_CATEGORIES: &[&str] = &[
    "All",
    "Super",
    "Sports",
    "Sports Classics",
    "Muscle",
    "Coupes & Sedans",
    "SUVs & Pickups",
    "Off-Road",
    "Motorcycles & Bicycles",
    "Emergency & Military",
    "Police & Service",
    "Helicopters",
    "Planes",
    "Boats",
    "Vans & Buses",
    "Industrial & Utility",
    "Trailers & Trains",
];

/// Curated quick-morph list combining protagonists, iconic story characters, and wildlife.
pub const QUICK_MORPH_MODELS: &[(&str, &str)] = &[
    ("Alligator", "a_c_alligator_01"),
    ("Florida Panther", "a_c_panther"),
    ("White-Tail Deer", "a_c_deer"),
    ("Wild Boar", "a_c_boar"),
    ("Coyote", "a_c_coyote"),
    ("Raccoon", "a_c_raccoon"),
    ("Shark", "a_c_sharktiger"),
    ("Golden Retriever", "a_c_retriever"),
    ("Rottweiler", "a_c_rottweiler"),
    ("House Cat", "a_c_cat_01"),
    ("Bald Eagle / Hawk", "a_c_chickenhawk"),
    ("Seagull", "a_c_seagull"),
    ("SWAT Officer", "s_m_y_swat_01"),
    ("Vice City Cop", "s_m_y_cop_01"),
];

/// Curated tactical weapon hashes verified in 1.0.2.1 (`IS_WEAPON_VALID` verified at runtime).
pub const TACTICAL_LOADOUT_NAMES: &[&str] = &[
    "Klose K17",
    "Assault Rifle",
    "Auto Shotgun",
    "Advanced Sniper Rifle",
    "Baseball Bat",
];

pub fn vehicle_key(v: &VehicleEntry) -> u64 {
    if v.key_override != 0 {
        v.key_override
    } else {
        crate::hash::model_key(v.model)
    }
}

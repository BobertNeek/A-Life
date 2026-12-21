//! Extensible modular part catalog (pure data, engine-agnostic).
//!
//! Ships with a procedural library organized into 11 categories
//! (at least six per category) including Mouths, Noses, Eyes, Ears, Hands, Legs, Feet, Horns, Shells,
//! Tails/Wings, and Slime/Organic. Games can register additional `.glb` or custom parts.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::blueprint::{EndEffectorKind, LimbChain, LimbSegment, PartRole, SymmetryMode};

/// Canonical category display order for Studio palette tabs.
pub const STARTER_PART_CATEGORIES: [&str; 12] = [
    "Head",
    "Mouths",
    "Noses",
    "Eyes",
    "Ears",
    "Hands",
    "Legs",
    "Feet",
    "Horns",
    "Shells",
    "Tails & Wings",
    "Slime & Extra",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartDescriptor {
    pub id: String,
    pub display_name: String,
    pub category: String,
    pub default_role: PartRole,
    pub default_symmetry: SymmetryMode,
    pub default_scale: [f32; 3],
    pub default_embed_depth: f32,
    pub default_limb_chain: Option<LimbChain>,
    /// Approximate unit volume contribution (m^3) at scale `[1, 1, 1]`.
    pub unit_volume: f32,
    /// Sensory acuity weight (for vision/hearing/chemical organs).
    pub sensory_weight: f32,
    /// Armor/defense weight (for horns, crests, shells).
    pub armor_weight: f32,
    /// Aerodynamic/aquatic lift surface weight (for wings/fins).
    pub lift_weight: f32,
    /// Optional game asset path (e.g. `.glb` scene path); `None` uses built-in procedural mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_asset: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct PartCatalog {
    parts: BTreeMap<String, PartDescriptor>,
}

impl PartCatalog {
    pub fn empty() -> Self {
        Self { parts: BTreeMap::new() }
    }

    pub fn register(&mut self, part: PartDescriptor) {
        self.parts.insert(part.id.clone(), part);
    }

    pub fn get(&self, id: &str) -> Option<&PartDescriptor> {
        self.parts.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PartDescriptor> {
        self.parts.values()
    }

    pub fn iter_category<'a>(&'a self, category: &'a str) -> impl Iterator<Item = &'a PartDescriptor> {
        self.parts.values().filter(move |p| p.category == category)
    }

    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Built-in starter library.
    pub fn starter_library() -> Self {
        let mut catalog = Self::empty();
        let mut add = |id: &str,
                       name: &str,
                       cat: &str,
                       role: PartRole,
                       sym: SymmetryMode,
                       scale: [f32; 3],
                       embed: f32,
                       limb: Option<LimbChain>,
                       vol: f32,
                       sense: f32,
                       armor: f32,
                       lift: f32| {
            catalog.register(PartDescriptor {
                id: id.into(),
                display_name: name.into(),
                category: cat.into(),
                default_role: role,
                default_symmetry: sym,
                default_scale: scale,
                default_embed_depth: embed,
                default_limb_chain: limb,
                unit_volume: vol,
                sensory_weight: sense,
                armor_weight: armor,
                lift_weight: lift,
                external_asset: None,
            });
        };

        // ------------------------------------------------------------------
        // 0. HEADS (8)
        // ------------------------------------------------------------------
        for (id, name, embed, vol) in [
            ("head-round", "Round Head", 0.05, 0.019),
            ("head-long", "Elongated Head", 0.05, 0.020),
            ("head-fox", "Fox Head", 0.055, 0.018),
            ("head-feline", "Feline Head", 0.055, 0.019),
            ("head-dragon", "Dragon Head", 0.050, 0.020),
            ("head-owl", "Avian Head", 0.055, 0.018),
            ("head-axolotl", "Amphibian Head", 0.050, 0.019),
            ("head-beast", "Horned Beast Head", 0.055, 0.022),
        ] {
            add(
                id,
                name,
                "Head",
                PartRole::ArmorOrOrnament,
                SymmetryMode::Centerline,
                [1.0; 3],
                embed,
                None,
                vol,
                0.4,
                0.15,
                0.0,
            );
        }

        // ------------------------------------------------------------------
        // 1. MOUTHS (6)
        // ------------------------------------------------------------------
        add(
            "mouth-snout",
            "Friendly Snout",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.036,
            None,
            0.0030,
            0.95,
            0.05,
            0.0,
        );
        add(
            "mouth-beak",
            "Hooked Beak",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.032,
            None,
            0.0018,
            0.45,
            0.32,
            0.0,
        );
        add(
            "mouth-fangs",
            "Fanged Jaw",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.034,
            None,
            0.0036,
            0.85,
            0.58,
            0.0,
        );
        add(
            "mouth-grazer",
            "Grazer Muzzle",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.036,
            None,
            0.0034,
            1.05,
            0.05,
            0.0,
        );
        add(
            "mouth-mandibles",
            "Insect Mandibles",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.028,
            None,
            0.0022,
            0.70,
            0.52,
            0.0,
        );
        add(
            "mouth-proboscis",
            "Nectar Proboscis",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.025,
            None,
            0.0016,
            1.20,
            0.0,
            0.0,
        );

        // ------------------------------------------------------------------
        // 2. NOSES & SENSES (6)
        // ------------------------------------------------------------------
        add(
            "nose-button",
            "Button Nose",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.014,
            None,
            0.0005,
            0.90,
            0.0,
            0.0,
        );
        add(
            "nose-pig",
            "Rooting Snout",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.022,
            None,
            0.0016,
            1.25,
            0.08,
            0.0,
        );
        add(
            "nose-trunk",
            "Tapir Trunk",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.026,
            None,
            0.0024,
            1.40,
            0.0,
            0.0,
        );
        add(
            "nose-ridge",
            "Scent Ridge",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.018,
            None,
            0.0010,
            1.15,
            0.12,
            0.0,
        );
        add(
            "antennae-feeler",
            "Feeler Antennae",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.018,
            None,
            0.0005,
            1.35,
            0.0,
            0.0,
        );
        add(
            "whisker-tuft",
            "Whisker Tuft",
            "Noses",
            PartRole::ChemicalSensor,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.012,
            None,
            0.0003,
            1.05,
            0.0,
            0.0,
        );

        // ------------------------------------------------------------------
        // 3. EYES (6)
        // ------------------------------------------------------------------
        add(
            "eye-round",
            "Round Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::BilateralX,
            [0.82; 3],
            0.022,
            None,
            0.0004,
            1.00,
            0.0,
            0.0,
        );
        add(
            "eye-wide",
            "Nocturnal Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::BilateralX,
            [0.85; 3],
            0.020,
            None,
            0.0006,
            1.30,
            0.0,
            0.0,
        );
        add(
            "eye-slit",
            "Predator Slit Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::BilateralX,
            [0.84; 3],
            0.020,
            None,
            0.0004,
            1.22,
            0.0,
            0.0,
        );
        add(
            "eye-stalk",
            "Stalked Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.022,
            None,
            0.0008,
            1.35,
            0.0,
            0.0,
        );
        add(
            "eye-compound",
            "Compound Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::BilateralX,
            [1.02; 3],
            0.018,
            None,
            0.0007,
            1.40,
            0.05,
            0.0,
        );
        add(
            "eye-cyclops",
            "Cyclops Eye",
            "Eyes",
            PartRole::VisionOrgan,
            SymmetryMode::Centerline,
            [1.00; 3],
            0.024,
            None,
            0.0009,
            1.45,
            0.0,
            0.0,
        );

        // ------------------------------------------------------------------
        // 4. EARS (6)
        // ------------------------------------------------------------------
        add(
            "ear-pointed",
            "Pointed Fox Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.032,
            None,
            0.0012,
            1.05,
            0.0,
            0.0,
        );
        add(
            "ear-floppy",
            "Floppy Hound Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.028,
            None,
            0.0016,
            0.92,
            0.0,
            0.0,
        );
        add(
            "ear-round",
            "Round Bear Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.024,
            None,
            0.0011,
            0.95,
            0.0,
            0.0,
        );
        add(
            "ear-fennec",
            "Tall Fennec Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.030,
            None,
            0.0015,
            1.45,
            0.0,
            0.0,
        );
        add(
            "ear-frill",
            "Gill Ear Frill",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.022,
            None,
            0.0014,
            1.15,
            0.08,
            0.20,
        );
        add(
            "ear-tuft",
            "Lynx Tufted Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.030,
            None,
            0.0013,
            1.20,
            0.0,
            0.0,
        );

        // ------------------------------------------------------------------
        // 5. HANDS & ARMS (6)
        // ------------------------------------------------------------------
        add(
            "arm-grabber",
            "Grabber Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.22, 0.070, 0.052), LimbSegment::new(0.20, 0.050, 0.040)],
                pole_dir: [0.25, -0.15, 0.95],
                end_effector: EndEffectorKind::Hand,
            }),
            0.0052,
            0.25,
            0.0,
            0.0,
        );
        add(
            "arm-clawed",
            "Raptor Claw Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.20, 0.064, 0.046), LimbSegment::new(0.18, 0.045, 0.034)],
                pole_dir: [0.20, -0.20, 0.96],
                end_effector: EndEffectorKind::Claw,
            }),
            0.0046,
            0.15,
            0.42,
            0.0,
        );
        add(
            "arm-pincer",
            "Crab Pincer Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.19, 0.062, 0.054), LimbSegment::new(0.21, 0.058, 0.068)],
                pole_dir: [0.65, 0.10, 0.75],
                end_effector: EndEffectorKind::Pincer,
            }),
            0.0064,
            0.10,
            0.78,
            0.0,
        );
        add(
            "arm-long",
            "Gibbon Reach Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.32, 0.058, 0.044), LimbSegment::new(0.30, 0.042, 0.034)],
                pole_dir: [0.25, -0.10, 0.96],
                end_effector: EndEffectorKind::Hand,
            }),
            0.0060,
            0.35,
            0.0,
            0.0,
        );
        add(
            "arm-tentacle",
            "Tentacle Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.18, 0.062, 0.048),
                    LimbSegment::new(0.17, 0.048, 0.034),
                    LimbSegment::new(0.16, 0.034, 0.018),
                ],
                pole_dir: [0.40, 0.25, 0.88],
                end_effector: EndEffectorKind::Tip,
            }),
            0.0044,
            0.40,
            0.0,
            0.25,
        );
        add(
            "arm-flipper",
            "Swim Flipper Arm",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.18, 0.068, 0.056), LimbSegment::new(0.18, 0.054, 0.042)],
                pole_dir: [0.85, -0.15, 0.50],
                end_effector: EndEffectorKind::Flipper,
            }),
            0.0056,
            0.05,
            0.05,
            0.65,
        );

        // ------------------------------------------------------------------
        // 6. LEGS (6)
        // ------------------------------------------------------------------
        add(
            "leg-plantigrade",
            "Plantigrade Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.05,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.24, 0.095, 0.070), LimbSegment::new(0.22, 0.068, 0.050)],
                pole_dir: [0.0, 0.15, -1.0],
                end_effector: EndEffectorKind::Paw,
            }),
            0.0085,
            0.0,
            0.05,
            0.0,
        );
        add(
            "leg-digitigrade",
            "Digitigrade Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.05,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.27, 0.088, 0.062), LimbSegment::new(0.26, 0.056, 0.042)],
                pole_dir: [0.0, 0.0, 1.0],
                end_effector: EndEffectorKind::Paw,
            }),
            0.0082,
            0.0,
            0.05,
            0.0,
        );
        add(
            "leg-hoofed",
            "Hoofed Runner Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.05,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.28, 0.082, 0.052), LimbSegment::new(0.28, 0.044, 0.036)],
                pole_dir: [0.0, 0.05, 1.0],
                end_effector: EndEffectorKind::Hoof,
            }),
            0.0074,
            0.0,
            0.12,
            0.0,
        );
        add(
            "leg-hopper",
            "Spring Hopper Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.05,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.22, 0.105, 0.072),
                    LimbSegment::new(0.24, 0.060, 0.042),
                    LimbSegment::new(0.18, 0.042, 0.036),
                ],
                pole_dir: [0.0, 0.25, -0.96],
                end_effector: EndEffectorKind::Paw,
            }),
            0.0096,
            0.0,
            0.05,
            0.0,
        );
        add(
            "leg-insect",
            "Arthropod Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.18, 0.044, 0.034),
                    LimbSegment::new(0.22, 0.034, 0.024),
                    LimbSegment::new(0.20, 0.024, 0.015),
                ],
                pole_dir: [0.78, 0.58, -0.24],
                end_effector: EndEffectorKind::Claw,
            }),
            0.0036,
            0.15,
            0.22,
            0.0,
        );
        add(
            "leg-stout",
            "Stout Pillar Leg",
            "Legs",
            PartRole::LocomotionLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.05,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.22, 0.125, 0.105), LimbSegment::new(0.20, 0.102, 0.095)],
                pole_dir: [0.0, 0.0, -1.0],
                end_effector: EndEffectorKind::Hoof,
            }),
            0.0145,
            0.0,
            0.35,
            0.0,
        );

        // ------------------------------------------------------------------
        // 7. FEET & HOOVES (7 — snap onto limb tips or body!)
        // ------------------------------------------------------------------
        add(
            "foot-paw",
            "Cushioned Paw",
            "Feet",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.018,
            None,
            0.0018,
            0.10,
            0.08,
            0.0,
        );
        add(
            "foot-hoof",
            "Cloven Hoof",
            "Feet",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.016,
            None,
            0.0016,
            0.0,
            0.32,
            0.0,
        );
        add(
            "foot-talon",
            "Raptor Talon",
            "Feet",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.016,
            None,
            0.0015,
            0.05,
            0.45,
            0.0,
        );
        add(
            "foot-webbed",
            "Webbed Foot",
            "Feet",
            PartRole::WingOrFin,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.014,
            None,
            0.0014,
            0.05,
            0.0,
            0.55,
        );
        add(
            "foot-pad",
            "Gecko Toe Pad",
            "Feet",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.014,
            None,
            0.0012,
            0.25,
            0.05,
            0.0,
        );
        add(
            "foot-boot",
            "Pilot Boot",
            "Feet",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.014,
            None,
            0.0016,
            0.,
            0.18,
            0.,
        );
        add(
            "foot-flipper",
            "Broad Flipper",
            "Feet",
            PartRole::WingOrFin,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.016,
            None,
            0.0022,
            0.0,
            0.05,
            0.78,
        );

        // ------------------------------------------------------------------
        // 8. HORNS & ANTLERS (6)
        // ------------------------------------------------------------------
        add(
            "horn-curved",
            "Curved Ram Horn",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.028,
            None,
            0.0014,
            0.0,
            0.65,
            0.0,
        );
        add(
            "horn-straight",
            "Oryx Spike Horn",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.026,
            None,
            0.0012,
            0.0,
            0.72,
            0.0,
        );
        add(
            "horn-antler",
            "Branched Antler",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.028,
            None,
            0.0022,
            0.0,
            0.78,
            0.0,
        );
        add(
            "horn-rhino",
            "Rhino Nose Horn",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.026,
            None,
            0.0018,
            0.0,
            0.85,
            0.0,
        );
        add(
            "horn-tusk",
            "Boar Tusk",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.024,
            None,
            0.0011,
            0.0,
            0.68,
            0.0,
        );
        add(
            "horn-crown",
            "Spiked Crown",
            "Horns",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.026,
            None,
            0.0019,
            0.0,
            0.70,
            0.0,
        );

        // ------------------------------------------------------------------
        // 9. SHELLS & ARMOR (6)
        // ------------------------------------------------------------------
        add(
            "shell-plate",
            "Tortoise Shell",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.025,
            None,
            0.0072,
            0.0,
            1.45,
            0.0,
        );
        add(
            "shell-spiral",
            "Spiral Snail Shell",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.028,
            None,
            0.0068,
            0.0,
            1.38,
            0.0,
        );
        add(
            "shell-spiked",
            "Ankylosaur Plate",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.025,
            None,
            0.0064,
            0.0,
            1.60,
            0.0,
        );
        add(
            "crest-dorsal",
            "Dorsal Spine Crest",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.028,
            None,
            0.0018,
            0.0,
            0.42,
            0.15,
        );
        add(
            "armor-shoulder",
            "Shoulder Pauldron",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.022,
            None,
            0.0024,
            0.0,
            0.85,
            0.0,
        );
        add(
            "armor-scute",
            "Armadillo Scutes",
            "Shells",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.024,
            None,
            0.0052,
            0.0,
            1.25,
            0.0,
        );

        // ------------------------------------------------------------------
        // 10. TAILS & WINGS (6)
        // ------------------------------------------------------------------
        add(
            "tail-plume",
            "Plume Tail",
            "Tails & Wings",
            PartRole::Tail,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.18, 0.070, 0.058),
                    LimbSegment::new(0.18, 0.058, 0.040),
                    LimbSegment::new(0.14, 0.040, 0.020),
                ],
                pole_dir: [0.0, 1.0, 0.25],
                end_effector: EndEffectorKind::Tip,
            }),
            0.0045,
            0.0,
            0.0,
            0.10,
        );
        add(
            "tail-whip",
            "Whip Tail",
            "Tails & Wings",
            PartRole::Tail,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.22, 0.055, 0.042),
                    LimbSegment::new(0.22, 0.042, 0.028),
                    LimbSegment::new(0.18, 0.028, 0.014),
                ],
                pole_dir: [0.0, 1.0, 0.2],
                end_effector: EndEffectorKind::Tip,
            }),
            0.0028,
            0.0,
            0.12,
            0.05,
        );
        add(
            "tail-club",
            "Armored Club Tail",
            "Tails & Wings",
            PartRole::Tail,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.20, 0.072, 0.054),
                    LimbSegment::new(0.22, 0.050, 0.044),
                    LimbSegment::new(0.14, 0.055, 0.095),
                ],
                pole_dir: [0.0, 0.4, 0.9],
                end_effector: EndEffectorKind::Club,
            }),
            0.0068,
            0.0,
            0.95,
            0.0,
        );
        add(
            "tail-fin",
            "Aquatic Fluke Tail",
            "Tails & Wings",
            PartRole::Tail,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.20, 0.076, 0.054), LimbSegment::new(0.20, 0.052, 0.032)],
                pole_dir: [0.0, 0.2, 0.98],
                end_effector: EndEffectorKind::Flipper,
            }),
            0.0048,
            0.0,
            0.0,
            0.78,
        );
        add(
            "wing-feathered",
            "Feathered Wing",
            "Tails & Wings",
            PartRole::WingOrFin,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.032,
            None,
            0.0038,
            0.0,
            0.05,
            1.15,
        );
        add(
            "wing-bat",
            "Bat Membrane Wing",
            "Tails & Wings",
            PartRole::WingOrFin,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.032,
            None,
            0.0032,
            0.0,
            0.08,
            1.20,
        );

        // ------------------------------------------------------------------
        // 11. SLIME & ORGANIC EXTRAS (6)
        // ------------------------------------------------------------------
        add(
            "slime-drip",
            "Slime Drip Tendril",
            "Slime & Extra",
            PartRole::ArmorOrOrnament,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.018,
            None,
            0.0014,
            0.15,
            0.12,
            0.10,
        );
        add(
            "slime-blob",
            "Slime Bubble Cluster",
            "Slime & Extra",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.020,
            None,
            0.0028,
            0.10,
            0.22,
            0.15,
        );
        add(
            "slime-mantle",
            "Goo Mantle Crest",
            "Slime & Extra",
            PartRole::ArmorOrOrnament,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.022,
            None,
            0.0036,
            0.15,
            0.28,
            0.18,
        );
        add(
            "slime-pseudopod",
            "Slime Pseudopod",
            "Slime & Extra",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.0; 3],
            0.04,
            Some(LimbChain {
                segments: vec![
                    LimbSegment::new(0.18, 0.072, 0.056),
                    LimbSegment::new(0.18, 0.054, 0.038),
                    LimbSegment::new(0.14, 0.036, 0.026),
                ],
                pole_dir: [0.45, -0.25, 0.85],
                end_effector: EndEffectorKind::Tip,
            }),
            0.0048,
            0.35,
            0.12,
            0.25,
        );
        add(
            "fin-dorsal",
            "Aquatic Dorsal Fin",
            "Slime & Extra",
            PartRole::WingOrFin,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.028,
            None,
            0.0016,
            0.0,
            0.10,
            0.65,
        );
        add(
            "glow-bulb",
            "Lantern Glow Bulb",
            "Slime & Extra",
            PartRole::ChemicalSensor,
            SymmetryMode::Centerline,
            [1.0; 3],
            0.022,
            None,
            0.0012,
            0.85,
            0.0,
            0.0,
        );

        // Cosmetic details deliberately contribute no extra eyes or mouths.
        for (id, name, category, symmetry, embed, volume) in [
            ("brow-arch", "Arched Eyebrow", "Eyes", SymmetryMode::BilateralX, 0.005, 0.00005),
            ("lash-fan", "Fan Eyelashes", "Eyes", SymmetryMode::BilateralX, 0.003, 0.00002),
            ("tongue-round", "Round Tongue", "Mouths", SymmetryMode::Centerline, 0.012, 0.00018),
            ("tongue-forked", "Forked Tongue", "Mouths", SymmetryMode::Centerline, 0.012, 0.00012),
            ("tooth-incisor", "Incisor", "Mouths", SymmetryMode::BilateralX, 0.008, 0.00006),
            ("tooth-fang", "Curved Fang", "Mouths", SymmetryMode::BilateralX, 0.009, 0.00007),
            ("gill-external", "Feathery External Gill", "Ears", SymmetryMode::BilateralX, 0.017, 0.0007),
        ] {
            add(id, name, category, PartRole::ArmorOrOrnament, symmetry, [1.; 3], embed, None, volume, 0., 0., 0.);
        }
        add(
            "mouth-lips",
            "Simple Lips",
            "Mouths",
            PartRole::Mouth,
            SymmetryMode::Centerline,
            [1.; 3],
            0.009,
            None,
            0.0004,
            0.,
            0.,
            0.,
        );
        add(
            "ear-bear",
            "Cupped Teddy Ear",
            "Ears",
            PartRole::HearingOrgan,
            SymmetryMode::BilateralX,
            [1.; 3],
            0.025,
            None,
            0.0013,
            0.95,
            0.,
            0.,
        );
        for (id, name, lift) in [("wing-dragonfly", "Dragonfly Wing", 0.82), ("wing-butterfly", "Butterfly Wing", 1.05)]
        {
            add(
                id,
                name,
                "Tails & Wings",
                PartRole::WingOrFin,
                SymmetryMode::BilateralX,
                [1.; 3],
                0.018,
                None,
                0.0015,
                0.,
                0.,
                lift,
            );
        }
        add(
            "arm-fivefinger",
            "Five-Finger Hand",
            "Hands",
            PartRole::ManipulatorLimb,
            SymmetryMode::BilateralX,
            [1.; 3],
            0.04,
            Some(LimbChain {
                segments: vec![LimbSegment::new(0.22, 0.070, 0.052), LimbSegment::new(0.20, 0.050, 0.040)],
                pole_dir: [0.25, -0.15, 0.95],
                end_effector: EndEffectorKind::Hand,
            }),
            0.0052,
            0.25,
            0.,
            0.,
        );

        for part in crate::starters::kiln_parts().into_iter().chain(crate::starters::companion_parts()) {
            catalog.register(part);
        }
        catalog
    }
}

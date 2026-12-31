//! Extensible modular part catalog (pure data, engine-agnostic).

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
    /// Optional game asset path (e.g. `.glb` scene path); `None` uses built-in procedural mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_asset: Option<String>,
}

pub(crate) fn descriptor(
    id: &str,
    name: &str,
    cat: &str,
    meta: (PartRole, SymmetryMode, f32, f32),
    limb: Option<LimbChain>,
) -> PartDescriptor {
    PartDescriptor {
        id: id.into(),
        display_name: name.into(),
        category: cat.into(),
        default_role: meta.0,
        default_symmetry: meta.1,
        default_scale: [meta.2; 3],
        default_embed_depth: meta.3,
        default_limb_chain: limb,
        external_asset: None,
    }
}

pub(crate) fn limb_chain(segs: &[[f32; 3]], pole_dir: [f32; 3], end_effector: EndEffectorKind) -> Option<LimbChain> {
    let segments = segs.iter().map(|&[l, a, b]| LimbSegment::new(l, a, b)).collect();
    Some(LimbChain { segments, pole_dir, end_effector })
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
        use PartRole as R;
        use SymmetryMode as S;
        let mut catalog = Self::empty();
        let mut add = |id, name, cat, meta, limb| catalog.register(descriptor(id, name, cat, meta, limb));

        for &(id, name, cat, role, sym, scale, embed) in &[
            // Heads (8)
            ("head-round", "Round Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.05),
            ("head-long", "Elongated Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.05),
            ("head-fox", "Fox Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.055),
            ("head-feline", "Feline Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.055),
            ("head-dragon", "Dragon Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.050),
            ("head-owl", "Avian Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.055),
            ("head-axolotl", "Amphibian Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.050),
            ("head-beast", "Horned Beast Head", "Head", R::ArmorOrOrnament, S::Centerline, 1.0, 0.055),
            // Mouths (7)
            ("mouth-snout", "Friendly Snout", "Mouths", R::Mouth, S::Centerline, 1.0, 0.036),
            ("mouth-beak", "Hooked Beak", "Mouths", R::Mouth, S::Centerline, 1.0, 0.032),
            ("mouth-fangs", "Fanged Jaw", "Mouths", R::Mouth, S::Centerline, 1.0, 0.034),
            ("mouth-grazer", "Grazer Muzzle", "Mouths", R::Mouth, S::Centerline, 1.0, 0.036),
            ("mouth-mandibles", "Insect Mandibles", "Mouths", R::Mouth, S::Centerline, 1.0, 0.028),
            ("mouth-proboscis", "Nectar Proboscis", "Mouths", R::Mouth, S::Centerline, 1.0, 0.025),
            ("mouth-lips", "Simple Lips", "Mouths", R::Mouth, S::Centerline, 1.0, 0.009),
            // Noses & senses (6)
            ("nose-button", "Button Nose", "Noses", R::ChemicalSensor, S::Centerline, 1.0, 0.014),
            ("nose-pig", "Rooting Snout", "Noses", R::ChemicalSensor, S::Centerline, 1.0, 0.022),
            ("nose-trunk", "Tapir Trunk", "Noses", R::ChemicalSensor, S::Centerline, 1.0, 0.026),
            ("nose-ridge", "Scent Ridge", "Noses", R::ChemicalSensor, S::Centerline, 1.0, 0.018),
            ("antennae-feeler", "Feeler Antennae", "Noses", R::ChemicalSensor, S::BilateralX, 1.0, 0.018),
            ("whisker-tuft", "Whisker Tuft", "Noses", R::ChemicalSensor, S::BilateralX, 1.0, 0.012),
            // Eyes (6)
            ("eye-round", "Round Eye", "Eyes", R::VisionOrgan, S::BilateralX, 0.82, 0.022),
            ("eye-wide", "Nocturnal Eye", "Eyes", R::VisionOrgan, S::BilateralX, 0.85, 0.020),
            ("eye-slit", "Predator Slit Eye", "Eyes", R::VisionOrgan, S::BilateralX, 0.84, 0.020),
            ("eye-stalk", "Stalked Eye", "Eyes", R::VisionOrgan, S::BilateralX, 1.0, 0.022),
            ("eye-compound", "Compound Eye", "Eyes", R::VisionOrgan, S::BilateralX, 1.02, 0.018),
            ("eye-cyclops", "Cyclops Eye", "Eyes", R::VisionOrgan, S::Centerline, 1.00, 0.024),
            // Ears (7)
            ("ear-pointed", "Pointed Fox Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.032),
            ("ear-floppy", "Floppy Hound Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.028),
            ("ear-round", "Round Bear Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.024),
            ("ear-fennec", "Tall Fennec Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.030),
            ("ear-frill", "Gill Ear Frill", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.022),
            ("ear-tuft", "Lynx Tufted Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.030),
            ("ear-bear", "Cupped Teddy Ear", "Ears", R::HearingOrgan, S::BilateralX, 1.0, 0.025),
            // Feet & hooves (7)
            ("foot-paw", "Cushioned Paw", "Feet", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.018),
            ("foot-hoof", "Cloven Hoof", "Feet", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.016),
            ("foot-talon", "Raptor Talon", "Feet", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.016),
            ("foot-webbed", "Webbed Foot", "Feet", R::WingOrFin, S::BilateralX, 1.0, 0.014),
            ("foot-pad", "Gecko Toe Pad", "Feet", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.014),
            ("foot-boot", "Pilot Boot", "Feet", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.014),
            ("foot-flipper", "Broad Flipper", "Feet", R::WingOrFin, S::BilateralX, 1.0, 0.016),
            // Horns & antlers (6)
            ("horn-curved", "Curved Ram Horn", "Horns", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.028),
            ("horn-straight", "Oryx Spike Horn", "Horns", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.026),
            ("horn-antler", "Branched Antler", "Horns", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.028),
            ("horn-rhino", "Rhino Nose Horn", "Horns", R::ArmorOrOrnament, S::Centerline, 1.0, 0.026),
            ("horn-tusk", "Boar Tusk", "Horns", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.024),
            ("horn-crown", "Spiked Crown", "Horns", R::ArmorOrOrnament, S::Centerline, 1.0, 0.026),
            // Shells & armor (6)
            ("shell-plate", "Tortoise Shell", "Shells", R::ArmorOrOrnament, S::Centerline, 1.0, 0.025),
            ("shell-spiral", "Spiral Snail Shell", "Shells", R::ArmorOrOrnament, S::Centerline, 1.0, 0.028),
            ("shell-spiked", "Ankylosaur Plate", "Shells", R::ArmorOrOrnament, S::Centerline, 1.0, 0.025),
            ("crest-dorsal", "Dorsal Spine Crest", "Shells", R::ArmorOrOrnament, S::Centerline, 1.0, 0.028),
            ("armor-shoulder", "Shoulder Pauldron", "Shells", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.022),
            ("armor-scute", "Armadillo Scutes", "Shells", R::ArmorOrOrnament, S::Centerline, 1.0, 0.024),
            // Wings (4)
            ("wing-feathered", "Feathered Wing", "Tails & Wings", R::WingOrFin, S::BilateralX, 1.0, 0.032),
            ("wing-bat", "Bat Membrane Wing", "Tails & Wings", R::WingOrFin, S::BilateralX, 1.0, 0.032),
            ("wing-dragonfly", "Dragonfly Wing", "Tails & Wings", R::WingOrFin, S::BilateralX, 1.0, 0.018),
            ("wing-butterfly", "Butterfly Wing", "Tails & Wings", R::WingOrFin, S::BilateralX, 1.0, 0.018),
            // Slime & organic extras (5)
            ("slime-drip", "Slime Drip Tendril", "Slime & Extra", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.018),
            ("slime-blob", "Slime Bubble Cluster", "Slime & Extra", R::ArmorOrOrnament, S::Centerline, 1.0, 0.020),
            ("slime-mantle", "Goo Mantle Crest", "Slime & Extra", R::ArmorOrOrnament, S::Centerline, 1.0, 0.022),
            ("fin-dorsal", "Aquatic Dorsal Fin", "Slime & Extra", R::WingOrFin, S::Centerline, 1.0, 0.028),
            ("glow-bulb", "Lantern Glow Bulb", "Slime & Extra", R::ChemicalSensor, S::Centerline, 1.0, 0.022),
            // Cosmetic details (7)
            ("brow-arch", "Arched Eyebrow", "Eyes", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.005),
            ("lash-fan", "Fan Eyelashes", "Eyes", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.003),
            ("tongue-round", "Round Tongue", "Mouths", R::ArmorOrOrnament, S::Centerline, 1.0, 0.012),
            ("tongue-forked", "Forked Tongue", "Mouths", R::ArmorOrOrnament, S::Centerline, 1.0, 0.012),
            ("tooth-incisor", "Incisor", "Mouths", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.008),
            ("tooth-fang", "Curved Fang", "Mouths", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.009),
            ("gill-external", "Feathery External Gill", "Ears", R::ArmorOrOrnament, S::BilateralX, 1.0, 0.017),
        ] {
            add(id, name, cat, (role, sym, scale, embed), None);
        }

        register_limbs(&mut catalog);
        for part in crate::starters::kiln_parts().into_iter().chain(crate::starters::companion_parts()) {
            catalog.register(part);
        }
        catalog
    }
}

fn register_limbs(catalog: &mut PartCatalog) {
    use EndEffectorKind::*;
    use PartRole as R;
    use SymmetryMode as S;
    type Row<'a> = (&'a str, &'a str, &'a [[f32; 3]], [f32; 3], EndEffectorKind);
    let mut add = |id, name, cat, meta, segs, pole, eff| {
        catalog.register(descriptor(id, name, cat, meta, limb_chain(segs, pole, eff)));
    };
    let hands: [Row<'_>; 7] = [
        ("arm-grabber", "Grabber Arm", &[[0.22, 0.070, 0.052], [0.20, 0.050, 0.040]], [0.25, -0.15, 0.95], Hand),
        ("arm-clawed", "Raptor Claw Arm", &[[0.20, 0.064, 0.046], [0.18, 0.045, 0.034]], [0.20, -0.20, 0.96], Claw),
        ("arm-pincer", "Crab Pincer Arm", &[[0.19, 0.062, 0.054], [0.21, 0.058, 0.068]], [0.65, 0.10, 0.75], Pincer),
        ("arm-long", "Gibbon Reach Arm", &[[0.32, 0.058, 0.044], [0.30, 0.042, 0.034]], [0.25, -0.10, 0.96], Hand),
        (
            "arm-tentacle",
            "Tentacle Arm",
            &[[0.18, 0.062, 0.048], [0.17, 0.048, 0.034], [0.16, 0.034, 0.018]],
            [0.4, 0.25, 0.88],
            Tip,
        ),
        (
            "arm-flipper",
            "Swim Flipper Arm",
            &[[0.18, 0.068, 0.056], [0.18, 0.054, 0.042]],
            [0.85, -0.15, 0.50],
            Flipper,
        ),
        (
            "arm-fivefinger",
            "Five-Finger Hand",
            &[[0.22, 0.070, 0.052], [0.20, 0.050, 0.040]],
            [0.25, -0.15, 0.95],
            Hand,
        ),
    ];
    for (id, name, segs, pole, eff) in hands {
        add(id, name, "Hands", (R::ManipulatorLimb, S::BilateralX, 1.0, 0.04), segs, pole, eff);
    }
    type Leg<'a> = (&'a str, &'a str, f32, &'a [[f32; 3]], [f32; 3], EndEffectorKind);
    let legs: [Leg<'_>; 6] = [
        (
            "leg-plantigrade",
            "Plantigrade Leg",
            0.05,
            &[[0.24, 0.095, 0.070], [0.22, 0.068, 0.050]],
            [0., 0.15, -1.],
            Paw,
        ),
        ("leg-digitigrade", "Digitigrade Leg", 0.05, &[[0.27, 0.088, 0.062], [0.26, 0.056, 0.042]], [0., 0., 1.], Paw),
        ("leg-hoofed", "Hoofed Runner Leg", 0.05, &[[0.28, 0.082, 0.052], [0.28, 0.044, 0.036]], [0., 0.05, 1.], Hoof),
        (
            "leg-hopper",
            "Spring Hopper Leg",
            0.05,
            &[[0.22, 0.105, 0.072], [0.24, 0.060, 0.042], [0.18, 0.042, 0.036]],
            [0., 0.25, -0.96],
            Paw,
        ),
        (
            "leg-insect",
            "Arthropod Leg",
            0.04,
            &[[0.18, 0.044, 0.034], [0.22, 0.034, 0.024], [0.20, 0.024, 0.015]],
            [0.78, 0.58, -0.24],
            Claw,
        ),
        ("leg-stout", "Stout Pillar Leg", 0.05, &[[0.22, 0.125, 0.105], [0.20, 0.102, 0.095]], [0., 0., -1.], Hoof),
    ];
    for (id, name, embed, segs, pole, eff) in legs {
        add(id, name, "Legs", (R::LocomotionLimb, S::BilateralX, 1.0, embed), segs, pole, eff);
    }
    let tails: [Row<'_>; 4] = [
        (
            "tail-plume",
            "Plume Tail",
            &[[0.18, 0.070, 0.058], [0.18, 0.058, 0.040], [0.14, 0.040, 0.020]],
            [0., 1., 0.25],
            Tip,
        ),
        (
            "tail-whip",
            "Whip Tail",
            &[[0.22, 0.055, 0.042], [0.22, 0.042, 0.028], [0.18, 0.028, 0.014]],
            [0., 1., 0.2],
            Tip,
        ),
        (
            "tail-club",
            "Armored Club Tail",
            &[[0.20, 0.072, 0.054], [0.22, 0.050, 0.044], [0.14, 0.055, 0.095]],
            [0., 0.4, 0.9],
            Club,
        ),
        ("tail-fin", "Aquatic Fluke Tail", &[[0.20, 0.076, 0.054], [0.20, 0.052, 0.032]], [0., 0.2, 0.98], Flipper),
    ];
    for (id, name, segs, pole, eff) in tails {
        add(id, name, "Tails & Wings", (R::Tail, S::Centerline, 1.0, 0.04), segs, pole, eff);
    }
    add(
        "slime-pseudopod",
        "Slime Pseudopod",
        "Slime & Extra",
        (R::ManipulatorLimb, S::BilateralX, 1.0, 0.04),
        &[[0.18, 0.072, 0.056], [0.18, 0.054, 0.038], [0.14, 0.036, 0.026]],
        [0.45, -0.25, 0.85],
        Tip,
    );
}

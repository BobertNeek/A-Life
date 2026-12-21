//! Optional, illustrative estimates for experiments with procedural shapes.
//!
//! The default library, editor and renderer never request this feature.
//! These heuristics do not measure survival or predict gameplay capabilities.

use serde::{Deserialize, Serialize};

use crate::blueprint::{BodyCore, CreatureBlueprint, EndEffectorKind, PartRole, SurfaceTexture, SymmetryMode};
use crate::catalog::PartCatalog;
use crate::math::{len, sub};
use crate::sdf::SpineSdf;

/// Ecological diet inferred directly from the creature's mouth anatomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DietKind {
    Herbivore,
    Carnivore,
    Omnivore,
    Nectarivore,
}

impl DietKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Herbivore => "Herbivore",
            Self::Carnivore => "Carnivore",
            Self::Omnivore => "Omnivore",
            Self::Nectarivore => "Forager/Beak",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MorphologyMetrics {
    /// Enclosed torso volume plus estimated attachment volume (m^3).
    pub total_volume_m3: f32,
    /// Core torso SDF volume alone (m^3).
    pub torso_volume_m3: f32,
    /// Approximate spherical bounding radius around the creature's center of mass (m).
    pub bounding_radius_m: f32,
    /// Standing height estimate from lowest foot/belly to crown (m).
    pub height_m: f32,
    /// Total spine arc length (m).
    pub spine_length_m: f32,
    /// Estimated center of mass in local creature coordinates.
    pub center_of_mass: [f32; 3],
    /// Total locomotion limb count (counting bilateral pairs as 2).
    pub leg_count: u8,
    /// Total manipulator arm count.
    pub manipulator_count: u8,
    /// Mean length of locomotion limbs (m), or `0.0` for legless creatures.
    pub avg_leg_length_m: f32,
    /// Maximum reach of manipulator limbs (m).
    pub max_arm_reach_m: f32,
    /// `[0.0, 1.0]` bilateral symmetry balance of locomotion limbs (`1.0` = symmetric).
    pub limb_symmetry: f32,
    /// Total vision organs (eyes).
    pub eye_count: u8,
    /// Normalized `[0.0, 1.0]` visual sensory capability index.
    pub vision_score: f32,
    /// Normalized `[0.0, 1.0]` auditory sensory capability index.
    pub hearing_score: f32,
    /// Normalized `[0.0, 1.0]` chemical/olfactory sensory capability index.
    pub chemical_score: f32,
    /// Normalized `[0.0, 1.0]` armor/defense coverage index.
    pub armor_score: f32,
    /// Normalized `[0.0, 1.0]` thermal insulation from coat fur fluff + mass.
    pub insulation_score: f32,
    /// Normalized `[0.0, 1.0]` wing/fin lift surface index.
    pub lift_score: f32,
    /// Normalized `[0.0, 1.0]` overall metabolic cost index derived from mass + organ upkeep.
    pub metabolic_cost_index: f32,
    /// Example complexity points for spine nodes, parts and limb segments.
    pub complexity_points: u16,
    /// Complexity meter budget (default `100`).
    pub complexity_budget: u16,
    /// Ecological diet inferred from mouth anatomy.
    pub diet: DietKind,
    /// `[0.0, 1.0]` aquatic swim aptitude (flippers, fins, smooth skin, tail).
    pub swim_score: f32,
    /// `[0.0, 1.0]` glide/flight lift-to-mass ratio.
    pub glide_score: f32,
    /// `[0.0, 1.0]` cold-biome tolerance (fur fluff + body mass).
    pub cold_tolerance: f32,
    /// `[0.0, 1.0]` warm-biome tolerance (low fluff + scales/skin).
    pub heat_tolerance: f32,
    /// `[0.0, 1.0]` visual/social display strength (crests, plumes, ears, markings).
    pub social_display_score: f32,
    /// Fundamental vocal pitch estimate (Hz) inversely scaled with body mass (babies high, giants low).
    pub vocal_pitch_hz: f32,
}

/// Analyze a `CreatureBlueprint` into deterministic, game-agnostic physical metrics.
pub fn analyze_morphology(blueprint: &CreatureBlueprint, catalog: &PartCatalog) -> MorphologyMetrics {
    let sdf = SpineSdf::from_blueprint(blueprint);
    let (torso_vol, com) = sdf.estimate_volume_and_centroid(20);
    let (bmin, bmax) = sdf.bounds();
    let spine_length_m = sdf.spine_length();

    // Base rigged creatures inherently bring a bipedal body plan
    // even before extra snap-on attachments are added.
    let is_rigged_biped = matches!(blueprint.core, BodyCore::RiggedBase { .. });

    let mut attachment_vol = 0.0f32;
    let mut leg_count = if is_rigged_biped { 2u32 } else { 0u32 };
    let mut symmetric_legs = if is_rigged_biped { 2u32 } else { 0u32 };
    let mut leg_len_sum = if is_rigged_biped { 0.44 * 2.0 } else { 0.0f32 };
    let mut manipulator_count = if is_rigged_biped { 2u32 } else { 0u32 };
    let mut max_arm_reach_m = if is_rigged_biped { 0.42 } else { 0.0f32 };
    let mut eye_count = if is_rigged_biped { 2u32 } else { 0u32 };
    let mut vision_raw = if is_rigged_biped { 2.0 } else { 0.0f32 };
    let mut hearing_raw = if is_rigged_biped { 2.0 } else { 0.0f32 };
    let mut chemical_raw = if is_rigged_biped { 1.0 } else { 0.0f32 };
    let mut armor_raw = 0.0f32;
    let mut lift_raw = 0.0f32;
    let mut lowest_y = bmin[1];
    let mut highest_y = bmax[1];
    let mut min_x = bmin[0];
    let mut max_x = bmax[0];
    let mut min_z = bmin[2];
    let mut max_z = bmax[2];

    for att in &blueprint.attachments {
        let copies = blueprint.resolved_instance_count(att) as u32;
        if copies == 0 {
            continue;
        }
        let mean_scale = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
        let vol_scale = att.scale[0] * att.scale[1] * att.scale[2];
        let desc = catalog.get(&att.part_id);

        let chain_vol = att.limb_chain.as_ref().map_or(0.0, |chain| {
            chain
                .segments
                .iter()
                .map(|s| {
                    let r = 0.5 * (s.start_radius + s.end_radius);
                    std::f32::consts::PI * r * r * s.length
                })
                .sum::<f32>()
        });
        let unit_vol = desc.map_or(0.002, |d| d.unit_volume);
        attachment_vol += (unit_vol.max(chain_vol)) * vol_scale * copies as f32;

        let is_aquatic_fin = att.part_id.starts_with("fin-")
            || att.design.tag.as_ref().is_some_and(|t| {
                let k = t.kind.to_ascii_lowercase();
                k.contains("fin") || k.contains("flipper")
            });
        let (fb_sense, fb_armor, fb_lift) = match att.role {
            PartRole::VisionOrgan | PartRole::HearingOrgan | PartRole::ChemicalSensor | PartRole::Mouth => {
                (0.75, 0.0, 0.0)
            }
            PartRole::ArmorOrOrnament => (0.0, 0.25, 0.0),
            PartRole::WingOrFin => (0.0, 0.0, if is_aquatic_fin { 0.0 } else { 0.5 }),
            _ => (0.0, 0.0, 0.0),
        };
        let sensory_w = desc.map_or(fb_sense, |d| d.sensory_weight) * mean_scale;
        let armor_w = desc.map_or(fb_armor, |d| d.armor_weight) * mean_scale;
        let lift_w = desc.map_or(fb_lift, |d| d.lift_weight) * mean_scale;

        armor_raw += armor_w * copies as f32;
        // Only true aerodynamic wings grant airborne lift/glide (keep aquatic fins/flippers/slime separate).
        let is_aerial_wing = att.part_id.starts_with("wing-") || (att.role == PartRole::WingOrFin && !is_aquatic_fin);
        if is_aerial_wing {
            lift_raw += lift_w * copies as f32;
        }

        let resolved = sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale);
        for pt in &resolved {
            highest_y = highest_y.max(pt.position[1] + 0.08 * mean_scale);
            lowest_y = lowest_y.min(pt.position[1] - 0.05 * mean_scale);
        }

        match att.role {
            PartRole::LocomotionLimb => {
                let limb_len = att.limb_chain.as_ref().map_or(0.35, |c| c.total_length()) * mean_scale;
                leg_count += copies;
                if att.symmetry == SymmetryMode::BilateralX {
                    symmetric_legs += copies;
                }
                leg_len_sum += limb_len * copies as f32;
                for pt in &resolved {
                    lowest_y = lowest_y.min(pt.position[1] - limb_len * 0.92);
                }
            }
            PartRole::ManipulatorLimb => {
                let reach = att.limb_chain.as_ref().map_or(0.32, |c| c.total_length()) * mean_scale;
                manipulator_count += copies;
                max_arm_reach_m = max_arm_reach_m.max(reach);
                for pt in &resolved {
                    let ext = reach * 0.65;
                    min_x = min_x.min(pt.position[0] - ext);
                    max_x = max_x.max(pt.position[0] + ext);
                    min_z = min_z.min(pt.position[2] - ext);
                    highest_y = highest_y.max(pt.position[1] + reach * 0.35);
                    lowest_y = lowest_y.min(pt.position[1] - reach * 0.45);
                }
            }
            PartRole::VisionOrgan => {
                eye_count += copies;
                vision_raw += sensory_w * copies as f32;
            }
            PartRole::HearingOrgan => {
                hearing_raw += sensory_w * copies as f32;
            }
            PartRole::Mouth | PartRole::ChemicalSensor => {
                chemical_raw += sensory_w * copies as f32;
            }
            PartRole::Tail => {
                let tail_len = att.limb_chain.as_ref().map_or(0.45, |c| c.total_length()) * mean_scale;
                for pt in &resolved {
                    max_z = max_z.max(pt.position[2] + tail_len * 0.75);
                    highest_y = highest_y.max(pt.position[1] + tail_len * 0.30);
                }
            }
            PartRole::WingOrFin | PartRole::ArmorOrOrnament => {}
        }
    }

    let total_volume_m3 = (torso_vol + attachment_vol).max(0.002);
    let half_ext = [0.5 * (max_x - min_x), 0.5 * (highest_y - lowest_y), 0.5 * (max_z - min_z)];
    let bounding_radius_m = len(half_ext).clamp(0.12, 3.5);
    let height_m = (highest_y - lowest_y).clamp(0.12, 4.0);

    let avg_leg_length_m = if leg_count > 0 { leg_len_sum / leg_count as f32 } else { 0.0 };
    let limb_symmetry = if leg_count == 0 { 1.0 } else { (symmetric_legs as f32 / leg_count as f32).clamp(0.0, 1.0) };

    // Smooth saturating normalization curves (diminishing returns prevent part-spam exploits).
    let saturate = |raw: f32, half_point: f32| -> f32 {
        if raw <= 0.0 {
            0.0
        } else {
            (raw / (raw + half_point)).clamp(0.0, 1.0)
        }
    };

    let vision_score = saturate(vision_raw, 1.6);
    let hearing_score = saturate(hearing_raw, 1.6);
    let chemical_score = saturate(chemical_raw, 1.2);
    let armor_score = saturate(armor_raw, 2.2);
    let lift_score = saturate(lift_raw, 2.4);
    let mass_insulation = saturate(total_volume_m3, 0.25);
    // Only insulating coat surfaces (Fur / Woolly / Feathery) derive thermal insulation from fur_fluff.
    let effective_fluff = match blueprint.coat.surface {
        SurfaceTexture::Fur => blueprint.coat.fur_fluff,
        SurfaceTexture::Woolly => (blueprint.coat.fur_fluff * 1.18).clamp(0.0, 1.0),
        SurfaceTexture::Feathery => blueprint.coat.fur_fluff * 0.88,
        _ => 0.0,
    };
    let insulation_score = (effective_fluff * 0.72 + mass_insulation * 0.28).clamp(0.0, 1.0);

    // Kleiber-like allometric scaling (volume^0.75) + organ upkeep cost.
    let allometric = (total_volume_m3 / 0.14).max(0.05).powf(0.75);
    let organ_upkeep = (leg_count as f32 * 0.05)
        + (manipulator_count as f32 * 0.04)
        + (armor_score * 0.22)
        + ((vision_score + hearing_score + chemical_score) * 0.08);
    let metabolic_cost_index = saturate(allometric * 0.55 + organ_upkeep, 1.2);

    // Guard center_of_mass to remain finite.
    let com_safe = if sub(com, [0.0; 3]).iter().all(|v| v.is_finite()) { com } else { [0.0, height_m * 0.5, 0.0] };

    // Example complexity points (budget = 100).
    let spine_cost: u32 = match &blueprint.core {
        BodyCore::SdfSpine { nodes, .. } => nodes.len() as u32 * 3,
        BodyCore::RiggedBase { .. } => 14,
    };
    let parts_cost: u32 = blueprint
        .attachments
        .iter()
        .map(|att| {
            let mult = blueprint.resolved_instance_count(att) as u32;
            let segs = att.limb_chain.as_ref().map_or(0, |c| c.segments.len() as u32);
            (2 + segs * 2) * mult
        })
        .sum();
    let complexity_points = (spine_cost + parts_cost).min(u16::MAX as u32) as u16;
    let complexity_budget = 100u16;

    // Ecological niche & gameplay capabilities derived objectively from anatomy!
    let mut has_fangs = false;
    let mut has_grazer = false;
    let mut has_proboscis = false;
    let mut aquatic_propulsion_raw = 0.0f32;
    let mut display_raw = blueprint.coat.marking_density * 0.6;
    for att in &blueprint.attachments {
        let copies = blueprint.resolved_instance_count(att) as f32;
        if copies <= 0.0 {
            continue;
        }
        let mean_scale = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
        let scaled_copies = copies * mean_scale;
        match att.part_id.as_str() {
            "mouth-fangs" | "mouth-mandibles" => has_fangs = true,
            "mouth-grazer" => has_grazer = true,
            "mouth-proboscis" => has_proboscis = true,
            "fin-dorsal" | "fin-sunset" | "tail-tide" | "foot-webbed" | "foot-flipper" => {
                aquatic_propulsion_raw += 0.45 * scaled_copies;
            }
            "slime-drip" | "slime-blob" => {
                aquatic_propulsion_raw += 0.14 * scaled_copies;
            }
            "slime-mantle" => {
                aquatic_propulsion_raw += 0.20 * scaled_copies;
                display_raw += 0.40 * scaled_copies;
            }
            "slime-pseudopod" => {
                aquatic_propulsion_raw += 0.30 * scaled_copies;
            }
            "crest-dorsal" | "tail-plume" | "tail-brush" | "tail-scroll" | "wing-feathered" | "wing-bat"
            | "wing-dragonfly" | "wing-butterfly" | "horn-curved" | "horn-straight" | "horn-antler" | "horn-rhino"
            | "horn-tusk" | "horn-crown" | "horn-cinder" | "ear-pointed" | "ear-fennec" | "ear-frill" | "ear-tuft"
            | "ear-fan" | "ear-brush" | "ear-imp" | "shell-spiral" | "shell-spiked" | "shell-kiln"
            | "antennae-feeler" | "glow-bulb" | "tuft-forelock" | "tuft-bib" | "mark-pearls" => {
                display_raw += 0.45 * scaled_copies;
            }
            _ => {}
        }
        if let Some(chain) = &att.limb_chain {
            if chain.end_effector == EndEffectorKind::Flipper {
                aquatic_propulsion_raw += 0.55 * scaled_copies;
            }
        }
    }
    let diet = if has_fangs && !has_grazer {
        DietKind::Carnivore
    } else if has_grazer && !has_fangs {
        DietKind::Herbivore
    } else if has_proboscis && !has_fangs {
        DietKind::Nectarivore
    } else {
        DietKind::Omnivore
    };

    let skin_hydro = match blueprint.coat.surface {
        SurfaceTexture::SmoothSkin | SurfaceTexture::Slime => 0.50,
        SurfaceTexture::Scales => 0.34,
        SurfaceTexture::Chitin | SurfaceTexture::Crystal => 0.18,
        SurfaceTexture::Pebbled | SurfaceTexture::Bark | SurfaceTexture::Terracotta | SurfaceTexture::Metal => 0.14,
        SurfaceTexture::Fur | SurfaceTexture::Woolly | SurfaceTexture::Feathery => 0.08,
    };
    let swim_raw = skin_hydro + aquatic_propulsion_raw + if leg_count == 0 { 0.40 } else { 0.0 };
    let swim_score = saturate(swim_raw, 0.9);
    let glide_score = (lift_score / (0.55 + total_volume_m3 * 2.2)).clamp(0.0, 1.0);
    let cold_tolerance = (insulation_score
        + matches!(blueprint.coat.surface, SurfaceTexture::Woolly) as u8 as f32 * 0.14)
        .clamp(0.0, 1.0);
    let heat_tolerance = (1.0 - effective_fluff * 0.72
        + matches!(blueprint.coat.surface, SurfaceTexture::Scales | SurfaceTexture::Pebbled | SurfaceTexture::Crystal)
            as u8 as f32
            * 0.18)
        .clamp(0.10, 1.0);
    let social_display_score = saturate(display_raw, 1.8);
    // Allometric vocalization: tiny babies ~680 Hz, medium creatures ~320 Hz, large heavy creatures ~140 Hz.
    let vocal_pitch_hz = (230.0 / total_volume_m3.max(0.025).powf(0.32)).clamp(95.0, 860.0);

    MorphologyMetrics {
        total_volume_m3,
        torso_volume_m3: torso_vol.max(0.001),
        bounding_radius_m,
        height_m,
        spine_length_m,
        center_of_mass: com_safe,
        leg_count: leg_count.min(u8::MAX as u32) as u8,
        manipulator_count: manipulator_count.min(u8::MAX as u32) as u8,
        avg_leg_length_m,
        max_arm_reach_m,
        limb_symmetry,
        eye_count: eye_count.min(u8::MAX as u32) as u8,
        vision_score,
        hearing_score,
        chemical_score,
        armor_score,
        insulation_score,
        lift_score,
        metabolic_cost_index,
        complexity_points,
        complexity_budget,
        diet,
        swim_score,
        glide_score,
        cold_tolerance,
        heat_tolerance,
        social_display_score,
        vocal_pitch_hz,
    }
}

//! One list drives the editor, CLI, and host integrations.
use crate::*;

mod companions;
pub(crate) use companions::companion_parts;

/// A reproducible starting point. The ID is stable across display-name changes.
#[derive(Clone, Copy, Debug)]
pub struct Starter {
    pub id: &'static str,
    pub label: &'static str,
    build: fn() -> CreatureBlueprint,
}

impl Starter {
    pub fn build(self) -> CreatureBlueprint {
        (self.build)()
    }
}

pub const STARTERS: [Starter; 7] = [
    Starter { id: "kilnivore", label: "Kilnivore", build: CreatureBlueprint::preset_kilnivore },
    Starter { id: "biped", label: "Meadow Strider • Fox", build: CreatureBlueprint::preset_biped },
    Starter { id: "quadruped", label: "Four legs", build: CreatureBlueprint::preset_quadruped },
    Starter { id: "serpent", label: "Serpent", build: CreatureBlueprint::preset_serpent },
    Starter { id: "glider", label: "Winged glider", build: CreatureBlueprint::preset_glider },
    Starter { id: "blank", label: "Start with a bare spine", build: CreatureBlueprint::preset_blank },
    Starter { id: "ripple", label: "Ripple • Tidepool dragon", build: CreatureBlueprint::preset_ripple },
];

impl Default for CreatureBlueprint {
    fn default() -> Self {
        Self::preset_kilnivore()
    }
}

impl CreatureBlueprint {
    pub fn starter(id: &str) -> Option<Self> {
        STARTERS.iter().find(|s| s.id == id).map(|s| s.build())
    }

    /// Ferracotta's clay-eating studio gremlin. All parts can be moved,
    /// painted, swapped and reused on other bodies through the catalog.
    pub fn preset_kilnivore() -> Self {
        let parts = kiln_parts();
        let place = |id: u32, name: &str, spine_segment, t, radial_dir, rotation_xyz| {
            let part = parts.iter().find(|p| p.id == name).expect("registered kiln part");
            let embed_depth = match name {
                "ear-imp" => 0.099,
                "mouth-underbite" => 0.089,
                _ => part.default_embed_depth,
            };
            ModularAttachment {
                design: PartDesign::default(),
                id,
                part_id: part.id.clone(),
                role: part.default_role,
                anchor: AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth },
                symmetry: part.default_symmetry,
                scale: [1.; 3],
                rotation_xyz,
                limb_chain: part.default_limb_chain.clone(),
            }
        };
        let nodes = vec![
            SpineNode::new([0., 0.414, 0.022], 0.244).with_stretch([1.16, 1.08, 1.03]),
            SpineNode::new([0., 0.543, -0.015], 0.316).with_stretch([1.05, 1.02, 1.01]),
            SpineNode::new([0., 0.736, -0.006], 0.228).with_stretch([1.09, 1.05, 0.99]),
            SpineNode::new([0., 0.921, -0.060], 0.158).with_stretch([1.08, 1.04, 1.05]),
            SpineNode::new([0., 1.084, -0.085], 0.256).with_stretch([1.348, 0.9, 1.025]),
        ];
        Self {
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Kilnivore".into(),
            core: BodyCore::SdfSpine { nodes, smooth_k: 0.072 },
            attachments: vec![
                place(1, "eye-ember", 3, 1., [0.54, 0.302, -0.90], [0.296, 0.102, -0.041]),
                place(2, "ear-imp", 3, 1., [0.99, 0.11, 0.080], [-0.186, -0.18, 0.]),
                place(3, "mouth-underbite", 3, 1., [0., -0.365, -1.], [-0.329, 0., 0.]),
                place(4, "arm-stubclaw", 2, 0.37, [0.99, 0., -0.17], [0.087, 0., 0.349]),
                place(5, "leg-stubclaw", 0, 0.20, [0.91, -0.31, -0.07], [0.; 3]),
                place(6, "tail-scroll", 0, 0.24, [0., -0.10, 1.], [0.; 3]),
                place(7, "horn-cinder", 3, 1., [0.545, 1., -0.204], [-0.01, -0.23, 0.]),
                place(8, "shell-kiln", 1, 0.03, [0., -0.043, -1.], [-0.089, 0., 0.]),
            ],
            coat: CoatAppearance {
                primary_rgb: [171, 73, 38],
                secondary_rgb: [54, 35, 38],
                accent_rgb: [255, 207, 138],
                iris_rgb: [255, 167, 37],
                surface: SurfaceTexture::Terracotta,
                pattern: CoatPattern::Solid,
                marking_density: 0.38,
                fur_fluff: 0.,
                belly_patch: 0.,
            },
            design: BodyDesign::default(),
            variants: None,
        }
    }
}

/// Keep the palette and the mascot on exactly the same authored profiles.
pub(crate) fn kiln_parts() -> [PartDescriptor; 8] {
    use PartRole::*;
    use SymmetryMode::*;
    let part =
        |id: &str, label: &str, category: &str, role, symmetry, embed, chain, vol, sense, armor, lift| PartDescriptor {
            id: id.into(),
            display_name: label.into(),
            category: category.into(),
            default_role: role,
            default_symmetry: symmetry,
            default_scale: [1.; 3],
            default_embed_depth: embed,
            default_limb_chain: chain,
            unit_volume: vol,
            sensory_weight: sense,
            armor_weight: armor,
            lift_weight: lift,
            external_asset: None,
        };
    let chain = |segments, pole_dir, end_effector| Some(LimbChain { segments, pole_dir, end_effector });
    let seg = LimbSegment::new;
    [
        PartDescriptor {
            default_scale: [0.62; 3],
            ..part("eye-ember", "Ember eye", "Eyes", VisionOrgan, BilateralX, 0.024, None, 0.0012, 1.05, 0.0, 0.0)
        },
        PartDescriptor {
            default_scale: [0.72; 3],
            ..part("ear-imp", "Imp ear", "Ears", HearingOrgan, BilateralX, 0.065, None, 0.0028, 1.05, 0.0, 0.0)
        },
        PartDescriptor {
            default_scale: [0.68; 3],
            ..part(
                "mouth-underbite",
                "Grinning underbite",
                "Mouths",
                Mouth,
                Centerline,
                0.065,
                None,
                0.0036,
                0.85,
                0.14,
                0.0,
            )
        },
        part("horn-cinder", "Cinder horn", "Horns", ArmorOrOrnament, BilateralX, 0.026, None, 0.0018, 0.0, 0.35, 0.0),
        part(
            "shell-kiln",
            "Kiln • Fired brick and embers",
            "Shells",
            ArmorOrOrnament,
            Centerline,
            0.033,
            None,
            0.0120,
            0.0,
            0.95,
            0.0,
        ),
        part(
            "arm-stubclaw",
            "Clay claws",
            "Hands",
            ManipulatorLimb,
            BilateralX,
            0.027,
            chain(
                vec![seg(0.205, 0.088, 0.077), seg(0.182, 0.091, 0.080)],
                [1.17, -0.115, 0.84],
                EndEffectorKind::Hand,
            ),
            0.0085,
            0.0,
            0.12,
            0.0,
        ),
        part(
            "leg-stubclaw",
            "Stout three-toed leg",
            "Legs",
            LocomotionLimb,
            BilateralX,
            0.073,
            chain(vec![seg(0.184, 0.149, 0.116), seg(0.173, 0.125, 0.088)], [0.49, 0., -1.], EndEffectorKind::Paw),
            0.0140,
            0.0,
            0.10,
            0.0,
        ),
        part(
            "tail-scroll",
            "Coiled tail",
            "Tails & Wings",
            Tail,
            Centerline,
            0.078,
            chain(
                vec![
                    seg(0.393, 0.151, 0.132),
                    seg(0.290, 0.132, 0.087),
                    seg(0.228, 0.087, 0.051),
                    seg(0.164, 0.051, 0.013),
                ],
                [0.72, 1., 0.59],
                EndEffectorKind::Tip,
            ),
            0.0160,
            0.0,
            0.08,
            0.0,
        ),
    ]
}

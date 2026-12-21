//! The kit and tidepool dragon use the same sockets, part recipes and poses
//! as a player creation. No render-time code depends on a creature's name.
use super::*;

type V = [f32; 3];
const FRONT: V = [0., 0., -1.];
const SIDE: V = [1., 0., 0.];

pub(crate) fn companion_parts() -> [PartDescriptor; 16] {
    use PartRole::*;
    use SymmetryMode::*;
    let piece =
        |id: &str, label: &str, group: &str, role, symmetry, depth, chain, vol, sense, armor, lift| PartDescriptor {
            id: id.into(),
            display_name: label.into(),
            category: group.into(),
            default_role: role,
            default_symmetry: symmetry,
            default_scale: [1.; 3],
            default_embed_depth: depth,
            default_limb_chain: chain,
            unit_volume: vol,
            sensory_weight: sense,
            armor_weight: armor,
            lift_weight: lift,
            external_asset: None,
        };
    let chain = |segments, pole_dir, end_effector| Some(LimbChain { segments, pole_dir, end_effector });
    let s = LimbSegment::new;
    [
        PartDescriptor {
            default_scale: [0.68; 3],
            ..piece("eye-dewdrop", "Dewdrop eye", "Eyes", VisionOrgan, BilateralX, 0.024, None, 0.0011, 1.0, 0.0, 0.0)
        },
        piece("ear-brush", "Brush ear", "Ears", HearingOrgan, BilateralX, 0.045, None, 0.0022, 1.05, 0.0, 0.0),
        piece("ear-fan", "Sunset frill", "Ears", HearingOrgan, BilateralX, 0.044, None, 0.0024, 0.90, 0.05, 0.0),
        piece("mouth-kit", "Kit smile", "Mouths", Mouth, Centerline, 0.056, None, 0.0028, 0.90, 0.0, 0.0),
        piece("mouth-whisker", "Whisker smile", "Mouths", Mouth, Centerline, 0.056, None, 0.0030, 0.95, 0.0, 0.0),
        piece("mouth-skipper", "Skipper smile", "Mouths", Mouth, Centerline, 0.056, None, 0.0028, 0.85, 0.05, 0.0),
        piece(
            "tuft-forelock",
            "Windswept forelock",
            "Slime & Extra",
            ArmorOrOrnament,
            Centerline,
            0.024,
            None,
            0.0014,
            0.0,
            0.04,
            0.0,
        ),
        piece(
            "tuft-bib",
            "Chest ruff",
            "Slime & Extra",
            ArmorOrOrnament,
            Centerline,
            0.032,
            None,
            0.0022,
            0.0,
            0.06,
            0.0,
        ),
        piece(
            "mark-pearls",
            "Sea sparkle",
            "Slime & Extra",
            ArmorOrOrnament,
            BilateralX,
            0.005,
            None,
            0.0005,
            0.0,
            0.04,
            0.0,
        ),
        piece("fin-sunset", "Sunset sail", "Tails & Wings", WingOrFin, Centerline, 0.031, None, 0.0038, 0.0, 0.06, 0.0),
        piece(
            "arm-mitten",
            "Mitten paws",
            "Hands",
            ManipulatorLimb,
            BilateralX,
            0.026,
            chain(vec![s(0.157, 0.070, 0.057), s(0.133, 0.059, 0.046)], [0.81, -0.16, 0.94], EndEffectorKind::Hand),
            0.0050,
            0.0,
            0.0,
            0.0,
        ),
        piece(
            "arm-relaxed",
            "Relaxed paws",
            "Hands",
            ManipulatorLimb,
            BilateralX,
            0.026,
            chain(vec![s(0.161, 0.071, 0.059), s(0.144, 0.06, 0.048)], [0.81, -0.16, 0.94], EndEffectorKind::Hand),
            0.0052,
            0.0,
            0.0,
            0.0,
        ),
        piece(
            "leg-sock",
            "Sock paws",
            "Legs",
            LocomotionLimb,
            BilateralX,
            0.055,
            chain(vec![s(0.165, 0.103, 0.079), s(0.156, 0.079, 0.057)], [0.35, 0., -1.], EndEffectorKind::Paw),
            0.0080,
            0.0,
            0.0,
            0.0,
        ),
        piece(
            "leg-tide",
            "Sea glass toes",
            "Legs",
            LocomotionLimb,
            BilateralX,
            0.055,
            chain(vec![s(0.165, 0.112, 0.091), s(0.151, 0.090, 0.067)], [0.86, -0.05, 0.64], EndEffectorKind::Paw),
            0.0092,
            0.0,
            0.04,
            0.0,
        ),
        piece(
            "tail-brush",
            "Winter brush",
            "Tails & Wings",
            Tail,
            Centerline,
            0.052,
            chain(
                vec![s(0.302, 0.084, 0.165), s(0.325, 0.165, 0.215), s(0.283, 0.215, 0.181), s(0.336, 0.181, 0.014)],
                [0.88, 1., 0.90],
                EndEffectorKind::Tip,
            ),
            0.0220,
            0.0,
            0.0,
            0.0,
        ),
        piece(
            "tail-tide",
            "Lagoon fluke",
            "Tails & Wings",
            Tail,
            Centerline,
            0.083,
            chain(
                vec![s(0.209, 0.164, 0.13), s(0.22, 0.13, 0.092), s(0.194, 0.092, 0.053), s(0.19, 0.053, 0.04)],
                [0.88, 1., 0.78],
                EndEffectorKind::Tip,
            ),
            0.0180,
            0.0,
            0.04,
            0.0,
        ),
    ]
}

// A cage mount follows the proportions and roll of its vertebra. This keeps
// the nose, eyelids and tufts together when the head is re-sculpted.
fn mount(id: u32, key: &str, u: f32, offset: V, normal: V) -> ModularAttachment {
    let part = companion_parts().into_iter().find(|p| p.id == key).expect("registered companion part");
    ModularAttachment {
        design: Default::default(),
        id,
        part_id: part.id,
        role: part.default_role,
        anchor: AttachmentAnchor::Cage { u, offset, normal },
        symmetry: part.default_symmetry,
        scale: [1.; 3],
        rotation_xyz: [0.; 3],
        limb_chain: part.default_limb_chain,
    }
}

impl CreatureBlueprint {
    /// A fox kit. The six original biped attachment IDs retain their roles.
    pub fn preset_biped() -> Self {
        let nodes = vec![
            SpineNode::new([0., 0.385, 0.061], 0.176).with_stretch([1.10, 1.07, 1.01]),
            SpineNode::new([0., 0.514, 0.022], 0.158).with_stretch([1.06, 1.02, 1.04]),
            SpineNode::new([0., 0.673, -0.019], 0.144).with_stretch([1.13, 1.06, 1.]),
            SpineNode::new([0., 0.820, -0.059], 0.102),
            SpineNode::new([0., 1.018, -0.091], 0.251).with_stretch([1.16, 0.94, 0.938]),
        ];
        Self {
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Meadow Strider".into(),
            core: BodyCore::SdfSpine { nodes, smooth_k: 0.069 },
            attachments: vec![
                mount(1, "eye-dewdrop", 1., [0.397, 0.161, -0.769], [0.41, 0.038, -1.]),
                mount(2, "ear-brush", 1., [0.574, 0.51, 0.149], [0.5, 0.8660254, 0.]),
                mount(3, "mouth-kit", 1., [0., -0.298, -0.647], FRONT),
                mount(4, "arm-mitten", 0.506, [0.85, 0., -0.24], [1., 0., -0.18]),
                mount(5, "leg-sock", 0., [0.692, -0.157, 0.], SIDE),
                mount(6, "tail-brush", 0., [0., 0.01, 0.736], [0., 0., 1.]),
                mount(7, "tuft-forelock", 1., [0., 0.5736, -0.368], [0., 1., 0.]),
                mount(8, "tuft-bib", 0.52, [0., 0.108, -0.768], FRONT),
            ],
            coat: CoatAppearance {
                primary_rgb: [222, 86, 23],
                secondary_rgb: [57, 29, 26],
                accent_rgb: [255, 229, 191],
                iris_rgb: [242, 131, 26],
                surface: SurfaceTexture::Fur,
                pattern: CoatPattern::BellyFade,
                marking_density: 0.22,
                fur_fluff: 0.36,
                belly_patch: 0.94,
            },
            design: Default::default(),
            variants: None,
        }
    }

    /// A low, four-footed companion for the Tidepool example menu.
    pub fn preset_ripple() -> Self {
        let nodes = vec![
            SpineNode::new([0., 0.355, 0.32], 0.217).with_stretch([1.1, 1.01, 1.18]),
            SpineNode::new([0., 0.334, 0.058], 0.254).with_stretch([1.07, 0.94, 1.03]),
            SpineNode::new([0., 0.362, -0.207], 0.230).with_stretch([1.065, 1.025, 1.07]),
            SpineNode::new([0., 0.487, -0.359], 0.172),
            SpineNode::new([0., 0.657, -0.517], 0.255).with_stretch([1.18, 0.95, 0.985]),
        ];
        let mut rear = mount(5, "leg-tide", 0., [0.817, -0.025, -0.047], SIDE);
        rear.limb_chain.as_mut().unwrap().pole_dir = [0.735, 0., -0.93];
        let mut crest = mount(7, "fin-sunset", 1., [0., 0.952, -0.01], [0., 1., 0.]);
        crest.scale = [0.85, 0.89, 0.93];
        let mut back = mount(9, "fin-sunset", 0.076, [0., 1.022, 0.], [0., 1., 0.]);
        back.scale = [0.91; 3];
        let mut design = BodyDesign::default();
        // Ordinary paint strokes. The same brush that adds a marking in
        // Studio can cover it or remove the entire set of strokes.
        let mut dab = |center, radius, rgb, strength| {
            design.paint.push(Stamp {
                target: None,
                center,
                radius,
                rgb,
                strength,
                bilateral: true,
                angle: 0.,
                kind: BrushKind::Color,
            })
        };
        let deep = [4, 37, 92];
        let mint = [103, 255, 220];
        for center in [[0., 0.902, -0.5], [0., 0.651, -0.166], [0., 0.596, 0.126], [0., 0.57, 0.386]] {
            dab(center, 0.339, deep, 0.99);
        }
        for (x, y, z, r) in [
            (0.051, 0.883, -0.586, 0.038),
            (0.081, 0.892, -0.533, 0.031),
            (0.031, 0.863, -0.639, 0.025),
            (0.152, 0.839, -0.419, 0.039),
            (0.115, 0.577, -0.259, 0.058),
            (0.208, 0.494, -0.156, 0.046),
            (0.104, 0.563, -0.018, 0.041),
            (0.155, 0.526, 0.03, 0.057),
            (0.186, 0.523, 0.196, 0.051),
            (0.066, 0.571, 0.259, 0.051),
            (0.174, 0.479, 0.449, 0.044),
            (0.101, 0.488, 0.509, 0.049),
            (0.251, 0.412, -0.064, 0.054),
            (0.262, 0.35, 0.026, 0.037),
            (0.253, 0.418, 0.151, 0.044),
            (0.205, 0.489, 0.242, 0.047),
            (0.214, 0.51, -0.211, 0.055),
            (0.178, 0.778, -0.69, 0.036),
            (0.122, 0.811, -0.681, 0.032),
            (0.181, 0.808, -0.615, 0.031),
        ] {
            dab([x, y, z], r * 1.3, mint, 1.);
        }
        Self {
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Ripple".into(),
            core: BodyCore::SdfSpine { nodes, smooth_k: 0.086 },
            attachments: vec![
                mount(1, "eye-dewdrop", 1., [0.429, 0.167, -0.763], [0.501, 0.076, -1.]),
                mount(2, "ear-fan", 1., [0.793, 0.022, 0.087], SIDE),
                mount(3, "mouth-skipper", 1., [0., -0.196, -0.653], FRONT),
                mount(4, "leg-tide", 0.505, [0.835, -0.062, -0.029], SIDE),
                rear,
                mount(6, "tail-tide", 0., [0., 0.008, 0.636], [0., 0., 1.]),
                crest,
                mount(8, "fin-sunset", 0.294, [0., 0.989, 0.], [0., 1., 0.]),
                back,
                mount(10, "mark-pearls", 1., [0.732, -0.076, -0.678], [0.891, -0.088, -1.]),
            ],
            coat: CoatAppearance {
                primary_rgb: [9, 144, 156],
                secondary_rgb: [14, 42, 81],
                accent_rgb: [255, 221, 174],
                iris_rgb: [255, 151, 33],
                surface: SurfaceTexture::SmoothSkin,
                pattern: CoatPattern::BellyFade,
                marking_density: 0.99,
                fur_fluff: 0.,
                belly_patch: 0.99,
            },
            design,
            variants: None,
        }
    }
}

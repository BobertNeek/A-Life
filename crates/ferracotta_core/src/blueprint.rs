//! Versioned, engine-agnostic creature blueprint schema, validation, digests, and presets.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::math::{is_valid_dir, len};

fn all_in(v: [f32; 3], lo: f32, hi: f32) -> bool {
    v.iter().all(|c| (lo..=hi).contains(c))
}

/// Stable v1 digest namespace. Changing it would invalidate every existing card ID.
pub const CREATURE_BLUEPRINT_SCHEMA: &str = "creature_forge.blueprint.v1";
pub const CREATURE_BLUEPRINT_SCHEMA_VERSION: u16 = 1;

pub const MIN_SPINE_NODES: usize = 2;
pub const MAX_SPINE_NODES: usize = 12;
pub const MAX_ATTACHMENTS: usize = 32;
pub const MAX_LIMB_SEGMENTS: usize = 4;

pub const MIN_NODE_RADIUS: f32 = 0.04;
pub const MAX_NODE_RADIUS: f32 = 0.85;
pub const MIN_SMOOTH_K: f32 = 0.0;
pub const MAX_SMOOTH_K: f32 = 0.65;
pub const MIN_SCALE: f32 = 0.15;
pub const MAX_SCALE: f32 = 4.0;
pub const MAX_COORD_EXTENT: f32 = 4.0;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum BlueprintError {
    #[error("invalid or oversized imported mesh")]
    InvalidSource,
    #[error("unsupported creature blueprint schema version {0}")]
    UnsupportedSchemaVersion(u16),
    #[error("blueprint name must be non-empty and at most 64 bytes")]
    InvalidName,
    #[error("spine must contain between {MIN_SPINE_NODES} and {MAX_SPINE_NODES} nodes, got {0}")]
    InvalidSpineNodeCount(usize),
    #[error("spine node {index} has invalid {field}{}", field_hint(.field))]
    InvalidSpineNode { index: usize, field: &'static str },
    #[error("smooth blend factor {0} is out of bounds [{MIN_SMOOTH_K}, {MAX_SMOOTH_K}]")]
    InvalidSmoothK(f32),
    #[error("rigged base id must be non-empty and ASCII kebab/snake/alphanumeric")]
    InvalidRiggedBaseId,
    #[error("rigged base bone scale for '{bone}' must be between 0.35 and 2.5 on each axis")]
    InvalidBoneScale { bone: String },
    #[error("too many attachments: {0} exceeds maximum {MAX_ATTACHMENTS}")]
    TooManyAttachments(usize),
    #[error("duplicate attachment id {0}")]
    DuplicateAttachmentId(u32),
    #[error("attachment {id} has invalid {field}{}", field_hint(.field))]
    InvalidAttachment { id: u32, field: &'static str },
    #[error("coat parameter '{field}' must be between 0 and 1")]
    InvalidCoat { field: &'static str },
    #[error("attachment {id} ({part}) has invalid design.joint_directions, expected {expected} unit vectors in segment order, got {count}")]
    JointDirections { id: u32, part: String, expected: usize, count: usize },
    #[error("attachment {id} has invalid {field} {index}, expected a zero-based index below {count}")]
    SegmentIndex { id: u32, field: &'static str, index: usize, count: usize },
    #[error("nested creature variants are not supported")]
    NestedVariants,
    #[error("blueprint JSON error: {0}")]
    Json(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpineNode {
    pub position: [f32; 3],
    pub radius: f32,
    #[serde(default = "default_unit_scale")]
    pub stretch: [f32; 3],
    #[serde(default)]
    pub roll_rad: f32,
}

impl SpineNode {
    pub const fn new(position: [f32; 3], radius: f32) -> Self {
        Self { position, radius, stretch: [1.0, 1.0, 1.0], roll_rad: 0.0 }
    }

    pub const fn with_stretch(mut self, stretch: [f32; 3]) -> Self {
        self.stretch = stretch;
        self
    }

    pub fn validate(&self, index: usize) -> Result<(), BlueprintError> {
        let bad = |field| Err(BlueprintError::InvalidSpineNode { index, field });
        if !all_in(self.position, -MAX_COORD_EXTENT, MAX_COORD_EXTENT) {
            return bad("position");
        }
        if !(MIN_NODE_RADIUS..=MAX_NODE_RADIUS).contains(&self.radius) {
            return bad("radius");
        }
        if !all_in(self.stretch, 0.35, 2.75) {
            return bad("stretch");
        }
        if !(-std::f32::consts::TAU..=std::f32::consts::TAU).contains(&self.roll_rad) {
            return bad("roll_rad");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BodyCore {
    /// Smooth-blended capsule spine meshed via Surface Nets.
    SdfSpine {
        nodes: Vec<SpineNode>,
        #[serde(default = "default_smooth_k")]
        smooth_k: f32,
    },
    /// Slot and bone metadata for hosts with a custom rig. The built-in
    /// renderer uses a simple fallback body for these blueprints.
    RiggedBase {
        base_id: String,
        #[serde(default)]
        slots: BTreeMap<String, String>,
        #[serde(default)]
        bone_scales: BTreeMap<String, [f32; 3]>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartRole {
    LocomotionLimb,
    ManipulatorLimb,
    VisionOrgan,
    HearingOrgan,
    Mouth,
    ChemicalSensor,
    Tail,
    WingOrFin,
    ArmorOrOrnament,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryMode {
    /// Automatically mirrored across X = 0 (left/right pair).
    BilateralX,
    /// Clamped to the sagittal midline X = 0.
    Centerline,
    /// Placed once at its exact anchor.
    Single,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttachmentAnchor {
    /// Anchored to a spine segment and projected outward onto the SDF isosurface.
    SdfSurface {
        spine_segment: u8,
        /// Parameter along the segment `[0.0, 1.0]`.
        t: f32,
        /// Unit outward direction from the spine centerline.
        radial_dir: [f32; 3],
        /// Positive embeds slightly into the torso; negative floats outward.
        #[serde(default = "default_embed_depth")]
        embed_depth: f32,
    },
    /// Position relative to a section of the editable spine. Used for a
    /// precise surface hit on a converted mesh, even off the fitted SDF.
    Cage { u: f32, offset: [f32; 3], normal: [f32; 3] },
    /// Anchored to a named socket/bone on a `RiggedBase` (or canonical socket name).
    BoneSocket {
        socket: String,
        #[serde(default)]
        local_offset: [f32; 3],
    },
    /// Anchored directly onto an articulated parent limb segment (e.g. spikes, claws, eyes, or fins on arms/legs/tails).
    LimbJoint {
        parent_attachment_id: u32,
        segment_index: u8,
        /// Parameter along the limb segment `[0.0, 1.0]`.
        t: f32,
        /// Outward radial normal direction from the limb bone axis.
        radial_dir: [f32; 3],
        /// Which side of a bilateral parent limb was selected (preserved for `SymmetryMode::Single`).
        #[serde(default)]
        parent_mirrored: bool,
    },
    /// Anchored directly onto a rigid (non-limb) parent attachment's local mesh frame
    /// (e.g. eyes, ears, mouths, noses, horns, or hair mounted on a sculpted head).
    PartSurface {
        parent_attachment_id: u32,
        /// Surface point in the parent attachment's unscaled, un-mirrored local mesh space.
        local_offset: [f32; 3],
        /// Unit outward surface normal in the parent attachment's unscaled, un-mirrored local mesh space.
        local_normal: [f32; 3],
        /// Positive embeds slightly into the parent surface; negative floats outward.
        #[serde(default = "default_embed_depth")]
        embed_depth: f32,
        /// Which side of a bilateral parent part was selected (preserved for `SymmetryMode::Single`).
        #[serde(default)]
        parent_mirrored: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndEffectorKind {
    Paw,
    Hand,
    Hoof,
    Claw,
    Pincer,
    Club,
    Flipper,
    Tip,
    Talon,
    Webbed,
    Pad,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LimbSegment {
    pub length: f32,
    pub start_radius: f32,
    pub end_radius: f32,
}

impl LimbSegment {
    pub const fn new(length: f32, start_radius: f32, end_radius: f32) -> Self {
        Self { length, start_radius, end_radius }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimbChain {
    pub segments: Vec<LimbSegment>,
    /// Preferred knee/elbow bend direction in creature local space.
    #[serde(default = "default_limb_pole")]
    pub pole_dir: [f32; 3],
    #[serde(default = "default_end_effector")]
    pub end_effector: EndEffectorKind,
}

impl LimbChain {
    pub fn validate(&self, id: u32) -> Result<(), BlueprintError> {
        let bad = |field| Err(BlueprintError::InvalidAttachment { id, field });
        if self.segments.is_empty() || self.segments.len() > MAX_LIMB_SEGMENTS {
            return bad("limb_chain.segments");
        }
        if self.segments.iter().any(|s| {
            !(0.05..=1.5).contains(&s.length)
                || !(0.015..=0.40).contains(&s.start_radius)
                || !(0.012..=0.40).contains(&s.end_radius)
        }) {
            return bad(
                "limb_chain.segment_bounds (length 0.05–1.5 m, start radius 0.015–0.40 m, end radius 0.012–0.40 m)",
            );
        }
        if !is_valid_dir(self.pole_dir, 1.0e-4) {
            return bad("limb_chain.pole_dir");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModularAttachment {
    #[serde(default, skip_serializing_if = "crate::PartDesign::is_empty")]
    pub design: crate::PartDesign,
    pub id: u32,
    pub part_id: String,
    pub role: PartRole,
    pub anchor: AttachmentAnchor,
    pub symmetry: SymmetryMode,
    #[serde(default = "default_unit_scale")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub rotation_xyz: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limb_chain: Option<LimbChain>,
}

impl ModularAttachment {
    /// Resolve region overrides after the coat pattern. Masked coats carry
    /// the secondary pigment onto ears, eyelids, hands and walking limbs.
    pub fn coat(&self, base: &CoatAppearance) -> CoatAppearance {
        let mut coat = self.design.coat(base);
        if self.design.source.is_some() {
            // An accessory's local coordinates do not describe the torso's belly.
            coat.belly_patch = 0.;
            if self.design.pigment.is_some() {
                coat.pattern = CoatPattern::Solid;
            }
        }
        if coat.pattern == CoatPattern::Mask
            && self.design.pigment.is_none()
            && matches!(
                self.role,
                PartRole::VisionOrgan | PartRole::HearingOrgan | PartRole::ManipulatorLimb | PartRole::LocomotionLimb
            )
        {
            coat.primary_rgb = base.secondary_rgb;
            coat.secondary_rgb = base.secondary_rgb.map(|v| (v as f32 * 0.65).round() as u8);
        }
        coat
    }

    pub fn instance_count(&self) -> usize {
        match self.symmetry {
            SymmetryMode::BilateralX => 2,
            SymmetryMode::Centerline | SymmetryMode::Single => 1,
        }
    }

    pub fn uses_dorsal_frame(&self) -> bool {
        self.design.frame == crate::AttachmentFrame::Dorsal
            || matches!(
                self.part_id.as_str(),
                "fin-sunset"
                    | "gill-external"
                    | "fin-dorsal"
                    | "crest-dorsal"
                    | "shell-plate"
                    | "shell-spiked"
                    | "shell-spiral"
                    | "armor-scute"
                    | "slime-mantle"
                    | "slime-blob"
                    | "glow-bulb"
                    | "horn-crown"
                    | "tuft-forelock"
                    | "foot-paw"
                    | "foot-hoof"
                    | "foot-talon"
                    | "foot-webbed"
                    | "foot-pad"
                    | "foot-boot"
                    | "foot-flipper"
            )
    }

    pub fn frame_quat(&self, normal: [f32; 3]) -> [f32; 4] {
        if self.uses_dorsal_frame() {
            crate::math::dorsal_frame_quat(normal)
        } else {
            crate::math::attachment_frame_quat(normal)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceTexture {
    #[default]
    Fur,
    Woolly,
    Feathery,
    Scales,
    SmoothSkin,
    Slime,
    Chitin,
    Pebbled,
    Bark,
    Crystal,
    Terracotta,
    Metal,
}

impl SurfaceTexture {
    pub const ALL: [Self; 12] = [
        Self::Fur,
        Self::Woolly,
        Self::Feathery,
        Self::Scales,
        Self::SmoothSkin,
        Self::Slime,
        Self::Chitin,
        Self::Pebbled,
        Self::Bark,
        Self::Crystal,
        Self::Terracotta,
        Self::Metal,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fur => "Fur",
            Self::Woolly => "Woolly",
            Self::Feathery => "Feathers",
            Self::Scales => "Scales",
            Self::SmoothSkin => "Skin",
            Self::Slime => "Slime",
            Self::Chitin => "Chitin",
            Self::Pebbled => "Pebbled",
            Self::Bark => "Bark",
            Self::Crystal => "Crystal",
            Self::Terracotta => "Fired terracotta",
            Self::Metal => "Brushed metal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoatPattern {
    Solid,
    BellyFade,
    Striped,
    Spotted,
    Saddle,
    Banded,
    Dappled,
    Mask,
}

impl CoatPattern {
    pub const ALL: [Self; 8] = [
        Self::Solid,
        Self::BellyFade,
        Self::Striped,
        Self::Spotted,
        Self::Saddle,
        Self::Banded,
        Self::Dappled,
        Self::Mask,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Solid => "Solid",
            Self::BellyFade => "Belly Fade",
            Self::Striped => "Striped",
            Self::Spotted => "Spotted",
            Self::Saddle => "Saddle",
            Self::Banded => "Banded",
            Self::Dappled => "Dappled",
            Self::Mask => "Mask",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoatAppearance {
    pub primary_rgb: [u8; 3],
    pub secondary_rgb: [u8; 3],
    pub accent_rgb: [u8; 3],
    pub iris_rgb: [u8; 3],
    #[serde(default)]
    pub surface: SurfaceTexture,
    pub pattern: CoatPattern,
    /// `[0.0, 1.0]` density/intensity of secondary markings.
    pub marking_density: f32,
    /// `[0.0, 1.0]` fur thickness / insulation factor.
    pub fur_fluff: f32,
    /// `[0.0, 1.0]` ventral chest & belly countershading coverage (works on every texture & pattern).
    #[serde(default = "default_belly_patch")]
    pub belly_patch: f32,
}

impl Default for CoatAppearance {
    fn default() -> Self {
        Self {
            primary_rgb: [216, 134, 68],
            secondary_rgb: [78, 46, 36],
            accent_rgb: [248, 244, 236],
            iris_rgb: [46, 186, 196],
            surface: SurfaceTexture::Fur,
            pattern: CoatPattern::BellyFade,
            marking_density: 0.45,
            fur_fluff: 0.62,
            belly_patch: 0.85,
        }
    }
}

impl CoatAppearance {
    pub fn validate(&self) -> Result<(), BlueprintError> {
        for (field, val) in [
            ("marking_density", self.marking_density),
            ("fur_fluff", self.fur_fluff),
            ("belly_patch", self.belly_patch),
        ] {
            if !(0.0..=1.0).contains(&val) {
                return Err(BlueprintError::InvalidCoat { field });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CreatureFormId {
    Baby,
    AdultFemale,
    AdultMale,
    Pregnant,
    Elder,
}

impl CreatureFormId {
    pub const ALL: [Self; 5] = [Self::Baby, Self::AdultFemale, Self::AdultMale, Self::Pregnant, Self::Elder];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Baby => "Baby",
            Self::AdultFemale => "Female",
            Self::AdultMale => "Male",
            Self::Pregnant => "Pregnant",
            Self::Elder => "Elder",
        }
    }
}

/// Optional per-life-stage & sex/pregnancy editable blueprints stored alongside the canonical
/// base adult (`AdultFemale`) blueprint. Generated with one click (`auto_generate_variants`)
/// and freely editable in Sculpt & Paint mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureVariantSet {
    pub baby: Box<CreatureBlueprint>,
    pub male: Box<CreatureBlueprint>,
    pub pregnant: Box<CreatureBlueprint>,
    pub elder: Box<CreatureBlueprint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(into = "family::Document", try_from = "family::Document")]
pub struct CreatureBlueprint {
    #[serde(default, skip_serializing_if = "crate::BodyDesign::is_empty")]
    pub design: crate::BodyDesign,
    #[serde(default = "default_schema_version")]
    pub schema_version: u16,
    pub name: String,
    pub core: BodyCore,
    #[serde(default)]
    pub attachments: Vec<ModularAttachment>,
    #[serde(default)]
    pub coat: CoatAppearance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variants: Option<CreatureVariantSet>,
}

fn field_hint(field: &str) -> &'static str {
    match field {
        "position" | "anchor.local_offset" => ", expected −4 to 4 m per axis",
        "radius" => ", expected 0.04 to 0.85 m",
        "stretch" => ", expected 0.35 to 2.75 per axis",
        "scale" => ", expected 0.15 to 4 per axis",
        "roll_rad" => ", expected ±2π radians",
        "rotation_xyz" => ", expected ±4π radians per axis",
        "anchor.t" => ", expected 0 to 1",
        "anchor.embed_depth" => ", expected −0.25 to 0.25 m",
        "limb_chain.segments" => ", expected 1 to 4 segments",
        "limb_chain.pole_dir" | "anchor.radial_dir" | "anchor.local_normal" => {
            ", expected a finite direction of length at least 0.0001"
        }
        _ => "",
    }
}
mod family;
impl CreatureBlueprint {
    fn find_att(&self, id: u32) -> Option<&ModularAttachment> {
        self.attachments.iter().find(|p| p.id == id)
    }

    pub fn validate(&self) -> Result<(), BlueprintError> {
        if self.schema_version != CREATURE_BLUEPRINT_SCHEMA_VERSION {
            return Err(BlueprintError::UnsupportedSchemaVersion(self.schema_version));
        }
        if self.name.trim().is_empty() || self.name.len() > 64 {
            return Err(BlueprintError::InvalidName);
        }

        let max_segment_index = match &self.core {
            BodyCore::SdfSpine { nodes, smooth_k } => {
                if !(MIN_SPINE_NODES..=MAX_SPINE_NODES).contains(&nodes.len()) {
                    return Err(BlueprintError::InvalidSpineNodeCount(nodes.len()));
                }
                if !(MIN_SMOOTH_K..=MAX_SMOOTH_K).contains(smooth_k) {
                    return Err(BlueprintError::InvalidSmoothK(*smooth_k));
                }
                for (i, node) in nodes.iter().enumerate() {
                    node.validate(i)?;
                }
                Some((nodes.len() - 2) as u8)
            }
            BodyCore::RiggedBase { base_id, slots, bone_scales } => {
                if !is_valid_identifier(base_id)
                    || slots.iter().any(|(k, v)| !is_valid_identifier(k) || !is_valid_identifier(v))
                {
                    return Err(BlueprintError::InvalidRiggedBaseId);
                }
                for (bone, scale) in bone_scales {
                    if bone.is_empty() || bone.len() > 64 || !all_in(*scale, 0.35, 2.5) {
                        return Err(BlueprintError::InvalidBoneScale { bone: bone.clone() });
                    }
                }
                Some(2)
            }
        };

        if self.attachments.len() > MAX_ATTACHMENTS {
            return Err(BlueprintError::TooManyAttachments(self.attachments.len()));
        }

        let mut vertex_count = self.design.validate()?;
        let (mut fitted, mut seen_ids) = (BTreeSet::new(), BTreeSet::new());
        for att in &self.attachments {
            let bad = |field| Err(BlueprintError::InvalidAttachment { id: att.id, field });
            vertex_count += att.design.validate(att.id)?;
            let dirs = &att.design.joint_directions;
            if !dirs.is_empty()
                && (att.limb_chain.as_ref().is_none_or(|chain| chain.segments.len() != dirs.len())
                    || dirs.iter().any(|v| !(0.999..=1.001).contains(&len(*v))))
            {
                return Err(BlueprintError::JointDirections {
                    id: att.id,
                    part: att.part_id.clone(),
                    expected: att.limb_chain.as_ref().map_or(0, |v| v.segments.len()),
                    count: dirs.len(),
                });
            }
            if vertex_count > crate::design::MAX_SOURCE_VERTICES {
                return Err(BlueprintError::InvalidSource);
            }
            if !seen_ids.insert(att.id) {
                return Err(BlueprintError::DuplicateAttachmentId(att.id));
            }
            if self.design.region(att).is_some()
                && (!fitted.insert(&att.part_id)
                    || att.design.source.is_some()
                    || att.limb_chain.is_some()
                    || att.symmetry != SymmetryMode::Single
                    || matches!(att.anchor, AttachmentAnchor::LimbJoint { .. } | AttachmentAnchor::PartSurface { .. }))
            {
                return bad("welded region");
            }
            if att.design.tip_profile.as_ref().is_some_and(|id| att.limb_chain.is_none() || !is_valid_identifier(id)) {
                return bad("design.tip_profile");
            }
            if att.design.tip_transform.is_some_and(|tip| {
                att.limb_chain.is_none()
                    || !(MIN_SCALE..=MAX_SCALE).contains(&tip.scale)
                    || !tip.pitch.is_finite()
                    || !tip.yaw.is_finite()
            }) {
                return bad("design.tip_transform");
            }
            if !is_valid_identifier(&att.part_id) {
                return bad("part_id");
            }
            if !all_in(att.scale, MIN_SCALE, MAX_SCALE) {
                return bad("scale");
            }
            if !all_in(att.rotation_xyz, -std::f32::consts::TAU * 2.0, std::f32::consts::TAU * 2.0) {
                return bad("rotation_xyz");
            }
            match &att.anchor {
                AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth } => {
                    if let Some(max_seg) = max_segment_index.filter(|&m| *spine_segment > m) {
                        return Err(BlueprintError::SegmentIndex {
                            id: att.id,
                            field: "anchor.spine_segment",
                            index: usize::from(*spine_segment),
                            count: usize::from(max_seg) + 1,
                        });
                    }
                    if !(0.0..=1.0).contains(t) {
                        return bad("anchor.t");
                    }
                    if !is_valid_dir(*radial_dir, 1.0e-4) {
                        return bad("anchor.radial_dir");
                    }
                    if !(-0.25..=0.25).contains(embed_depth) {
                        return bad("anchor.embed_depth");
                    }
                }
                AttachmentAnchor::Cage { u, offset, normal } => {
                    if !(0.0..=1.).contains(u) || !all_in(*offset, -256., 256.) || !is_valid_dir(*normal, 1.0e-5) {
                        return bad("anchor.cage");
                    }
                }
                AttachmentAnchor::BoneSocket { socket, local_offset } => {
                    if !is_valid_identifier(socket) {
                        return bad("anchor.socket");
                    }
                    if !all_in(*local_offset, -MAX_COORD_EXTENT, MAX_COORD_EXTENT) {
                        return bad("anchor.local_offset");
                    }
                }
                AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, t, radial_dir, .. } => {
                    if att.limb_chain.is_some() {
                        return bad("anchor.limb_on_limb");
                    }
                    let Some(parent) = self.find_att(*parent_attachment_id).filter(|p| p.id != att.id) else {
                        return bad("anchor.parent_attachment_id");
                    };
                    let Some(chain) = &parent.limb_chain else {
                        return bad("anchor.parent_limb_chain");
                    };
                    if usize::from(*segment_index) >= chain.segments.len() {
                        return Err(BlueprintError::SegmentIndex {
                            id: att.id,
                            field: "anchor.segment_index",
                            index: usize::from(*segment_index),
                            count: chain.segments.len(),
                        });
                    }
                    if !(0.0..=1.0).contains(t) {
                        return bad("anchor.t");
                    }
                    if !is_valid_dir(*radial_dir, 1.0e-4) {
                        return bad("anchor.radial_dir");
                    }
                }
                AttachmentAnchor::PartSurface {
                    parent_attachment_id, local_offset, local_normal, embed_depth, ..
                } => {
                    if att.limb_chain.is_some() {
                        return bad("anchor.limb_on_part");
                    }
                    let Some(parent) = self.find_att(*parent_attachment_id).filter(|p| p.id != att.id) else {
                        return bad("anchor.parent_attachment_id");
                    };
                    if parent.limb_chain.is_some() {
                        return bad("anchor.parent_part_surface");
                    }
                    let mut seen = BTreeSet::from([att.id]);
                    let mut cur = parent;
                    for _ in 0..=self.attachments.len() {
                        if !seen.insert(cur.id) {
                            return bad("anchor.part_cycle");
                        }
                        let Some(next) = Self::attachment_parent_id(cur).and_then(|id| self.find_att(id)) else {
                            break;
                        };
                        cur = next;
                    }
                    if !all_in(*local_offset, -MAX_COORD_EXTENT, MAX_COORD_EXTENT) {
                        return bad("anchor.local_offset");
                    }
                    if !is_valid_dir(*local_normal, 1.0e-4) {
                        return bad("anchor.local_normal");
                    }
                    if !(-0.25..=0.25).contains(embed_depth) {
                        return bad("anchor.embed_depth");
                    }
                }
            }
            if let Some(chain) = &att.limb_chain {
                chain.validate(att.id)?;
            }
        }

        self.coat.validate()?;
        if let Some(variants) = &self.variants {
            for sub in [&variants.baby, &variants.male, &variants.pregnant, &variants.elder] {
                if sub.variants.is_some() {
                    return Err(BlueprintError::NestedVariants);
                }
                sub.validate()?;
            }
        }
        Ok(())
    }

    /// Canonical BLAKE3 content digest (independent of whitespace/key ordering).
    pub fn digest(&self) -> [u8; 32] {
        self.hash_form(true)
    }

    /// Visual identity of the current form. Library metadata and inactive forms
    /// do not invalidate a rendered creature.
    pub fn visual_digest(&self) -> [u8; 32] {
        self.hash_form(false)
    }

    fn hash_form(&self, complete: bool) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        let str_ = |h: &mut blake3::Hasher, s: &str| {
            crate::hash_len(h, s.len());
            h.update(s.as_bytes());
        };
        let f32s = |h: &mut blake3::Hasher, vs: &[f32]| {
            for &v in vs {
                hash_f32(h, v);
            }
        };
        h.update(CREATURE_BLUEPRINT_SCHEMA.as_bytes());
        h.update(&self.schema_version.to_le_bytes());
        if complete {
            str_(&mut h, &self.name);
        }
        match &self.core {
            BodyCore::SdfSpine { nodes, smooth_k } => {
                h.update(&[0u8]);
                hash_f32(&mut h, *smooth_k);
                crate::hash_len(&mut h, nodes.len());
                for n in nodes {
                    f32s(
                        &mut h,
                        &[
                            n.position[0],
                            n.position[1],
                            n.position[2],
                            n.radius,
                            n.stretch[0],
                            n.stretch[1],
                            n.stretch[2],
                            n.roll_rad,
                        ],
                    );
                }
            }
            BodyCore::RiggedBase { base_id, slots, bone_scales } => {
                h.update(&[1u8]);
                str_(&mut h, base_id);
                crate::hash_len(&mut h, slots.len());
                for (k, v) in slots {
                    str_(&mut h, k);
                    str_(&mut h, v);
                }
                crate::hash_len(&mut h, bone_scales.len());
                for (k, v) in bone_scales {
                    str_(&mut h, k);
                    f32s(&mut h, v);
                }
            }
        }
        if !self.design.is_empty() {
            h.update(b"body_design");
            if let Some(tag) = self.design.tag.as_ref().filter(|_| complete) {
                tag.hash(&mut h);
            }
            if let Some(src) = &self.design.source {
                src.hash_geometry(&mut h);
            }
            if let Some(rig) = &self.design.rig {
                rig.hash_design(&mut h);
            }
            for region in &self.design.regions {
                region.hash(&mut h);
            }
            self.design.hash_paint(&mut h);
        }
        let mut sorted: Vec<&ModularAttachment> = self.attachments.iter().collect();
        sorted.sort_by_key(|a| a.id);
        crate::hash_len(&mut h, sorted.len());
        for att in sorted {
            if let Some(tag) = att.design.tag.as_ref().filter(|_| complete) {
                tag.hash(&mut h);
            }
            if !att.design.is_empty() {
                let d = &att.design;
                if let Some(tip) = d.tip_transform {
                    h.update(b"tip_transform");
                    f32s(&mut h, &[tip.scale, tip.pitch, tip.yaw]);
                }
                if let Some(id) = &d.tip_profile {
                    h.update(b"tip_profile");
                    str_(&mut h, id);
                }
                if !d.joint_directions.is_empty() {
                    h.update(b"joint_directions");
                    f32s(&mut h, d.joint_directions.as_flattened());
                }
                if d.flipped {
                    h.update(b"reflect-x");
                }
                if !d.frame.is_standard() {
                    h.update(b"frame_dorsal");
                }
                h.update(b"part_design");
                h.update(&[d.surface.map_or(255, |s| s as u8), d.pigment.is_some() as u8]);
                if let Some(rgb) = d.pigment {
                    h.update(&rgb);
                }
                if let Some([base, accent]) = d.palette {
                    h.update(b"sculpt_palette");
                    h.update(&base);
                    h.update(&accent);
                }
                f32s(&mut h, &d.morph);
                if let Some(src) = &d.source {
                    src.hash_geometry(&mut h);
                }
            }
            h.update(&att.id.to_le_bytes());
            str_(&mut h, &att.part_id);
            h.update(&[att.role as u8, att.symmetry as u8]);
            f32s(&mut h, &att.scale);
            f32s(&mut h, &att.rotation_xyz);
            match &att.anchor {
                AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth } => {
                    h.update(&[0u8, *spine_segment]);
                    f32s(&mut h, &[*t, radial_dir[0], radial_dir[1], radial_dir[2], *embed_depth]);
                }
                AttachmentAnchor::Cage { u, offset, normal } => {
                    h.update(&[3]);
                    f32s(&mut h, &[*u, offset[0], offset[1], offset[2], normal[0], normal[1], normal[2]]);
                }
                AttachmentAnchor::BoneSocket { socket, local_offset } => {
                    h.update(&[1u8]);
                    str_(&mut h, socket);
                    f32s(&mut h, local_offset);
                }
                AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, t, radial_dir, parent_mirrored } => {
                    h.update(&[2u8, *segment_index, u8::from(*parent_mirrored)]);
                    h.update(&parent_attachment_id.to_le_bytes());
                    f32s(&mut h, &[*t, radial_dir[0], radial_dir[1], radial_dir[2]]);
                }
                AttachmentAnchor::PartSurface {
                    parent_attachment_id,
                    local_offset,
                    local_normal,
                    embed_depth,
                    parent_mirrored,
                } => {
                    h.update(&[4u8, u8::from(*parent_mirrored)]);
                    h.update(&parent_attachment_id.to_le_bytes());
                    f32s(&mut h, local_offset);
                    f32s(&mut h, local_normal);
                    hash_f32(&mut h, *embed_depth);
                }
            }
            match &att.limb_chain {
                None => h.update(&[0u8]),
                Some(chain) => {
                    h.update(&[1u8, chain.end_effector as u8]);
                    f32s(&mut h, &chain.pole_dir);
                    crate::hash_len(&mut h, chain.segments.len());
                    for seg in &chain.segments {
                        f32s(&mut h, &[seg.length, seg.start_radius, seg.end_radius]);
                    }
                    &mut h
                }
            };
        }
        for rgb in [self.coat.primary_rgb, self.coat.secondary_rgb, self.coat.accent_rgb, self.coat.iris_rgb] {
            h.update(&rgb);
        }
        h.update(&[self.coat.surface as u8, self.coat.pattern as u8]);
        f32s(&mut h, &[self.coat.marking_density, self.coat.fur_fluff, self.coat.belly_patch]);
        if !complete {
            return *h.finalize().as_bytes();
        }
        if let Some(v) = &self.variants {
            h.update(&[1u8]);
            for sub in [&v.baby, &v.male, &v.pregnant, &v.elder] {
                h.update(&sub.digest());
            }
        } else {
            h.update(&[0u8]);
        }
        *h.finalize().as_bytes()
    }

    pub fn digest_hex(&self) -> String {
        let bytes = self.digest();
        let mut out = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn next_attachment_id(&self) -> u32 {
        self.attachments.iter().map(|a| a.id).max().unwrap_or(0).checked_add(1).unwrap_or_else(|| {
            (1..=MAX_ATTACHMENTS as u32 + 1).find(|id| self.attachments.iter().all(|a| a.id != *id)).unwrap_or(1)
        })
    }

    /// Return the direct parent attachment ID for `LimbJoint` or `PartSurface` anchors.
    pub fn attachment_parent_id(att: &ModularAttachment) -> Option<u32> {
        match att.anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, .. }
            | AttachmentAnchor::PartSurface { parent_attachment_id, .. } => Some(parent_attachment_id),
            _ => None,
        }
    }

    /// Return the transitive set of all `LimbJoint` and `PartSurface` descendant IDs of `root_id`.
    pub fn attachment_descendants(&self, root_id: u32) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        let mut stack = vec![root_id];
        while let Some(pid) = stack.pop() {
            for att in &self.attachments {
                if Self::attachment_parent_id(att) == Some(pid) && out.insert(att.id) {
                    stack.push(att.id);
                }
            }
        }
        out
    }

    /// Return true if `att` is anchored directly on a limb or on a `PartSurface` chain rooted on a limb.
    pub fn is_limb_mounted(&self, att: &ModularAttachment) -> bool {
        let mut cur = att;
        for _ in 0..=self.attachments.len() {
            match cur.anchor {
                AttachmentAnchor::LimbJoint { .. } => return true,
                AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                    let Some(next) = self.attachments.iter().find(|p| p.id == parent_attachment_id) else {
                        return false;
                    };
                    cur = next;
                }
                _ => return false,
            }
        }
        false
    }

    /// Exact runtime instance count spawned for `att`, accounting for parent multiplicity
    /// when anchored via `AttachmentAnchor::LimbJoint` or `AttachmentAnchor::PartSurface`.
    pub fn resolved_instance_count(&self, att: &ModularAttachment) -> usize {
        self.resolved_instance_count_inner(att, 0)
    }

    fn resolved_instance_count_inner(&self, att: &ModularAttachment, depth: usize) -> usize {
        if depth > MAX_ATTACHMENTS {
            return 0;
        }
        let parent_count = match &att.anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, .. } => {
                match self.find_att(*parent_attachment_id).filter(|p| p.limb_chain.is_some()) {
                    Some(parent) => parent.instance_count(),
                    None => return 0,
                }
            }
            AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                let Some(parent) = self.find_att(*parent_attachment_id).filter(|p| p.id != att.id) else {
                    return 0;
                };
                match self.resolved_instance_count_inner(parent, depth + 1) {
                    0 => return 0,
                    n => n,
                }
            }
            _ => return att.instance_count(),
        };
        match att.symmetry {
            SymmetryMode::Single => 1,
            SymmetryMode::Centerline => parent_count,
            SymmetryMode::BilateralX => {
                if matches!(att.anchor, AttachmentAnchor::PartSurface { .. }) {
                    parent_count.max(2)
                } else {
                    2
                }
            }
        }
    }

    pub fn to_json_pretty(&self) -> Result<String, BlueprintError> {
        self.validate()?;
        (if self.design.rig.is_some() { serde_json::to_string(self) } else { serde_json::to_string_pretty(self) })
            .map_err(|e| BlueprintError::Json(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, BlueprintError> {
        let bp: Self = serde_json::from_str(text).map_err(|e| BlueprintError::Json(e.to_string()))?;
        bp.validate()?;
        Ok(bp)
    }

    // Welded parents grow with the fitted body. Their own scale only records
    // local edits, so scale the child socket with the cage exactly once.
    fn resize_fitted_sockets(&mut self, factor: f32) {
        let regions: BTreeSet<_> =
            self.attachments.iter().filter(|a| self.design.region(a).is_some()).map(|a| a.id).collect();
        for part in &mut self.attachments {
            if let AttachmentAnchor::PartSurface { parent_attachment_id, local_offset, .. } = &mut part.anchor {
                if regions.contains(parent_attachment_id) {
                    *local_offset = local_offset.map(|x| (x * factor).clamp(-MAX_COORD_EXTENT, MAX_COORD_EXTENT));
                }
            }
        }
    }

    fn transform_form(&self, form: CreatureFormId, invert: bool) -> Self {
        let mut out = self.clone();
        out.variants = None;
        if form == CreatureFormId::AdultFemale {
            return out;
        }
        let scale_op = |v: f32, f: f32| if invert { v / f } else { v * f };

        let clamp_pos = |v: f32| v.clamp(-MAX_COORD_EXTENT, MAX_COORD_EXTENT);
        let clamp_r = |v: f32| v.clamp(MIN_NODE_RADIUS, MAX_NODE_RADIUS);
        let clamp_st = |v: f32| v.clamp(0.35, 2.75);
        let clamp_k = |v: f32| v.clamp(MIN_SMOOTH_K, MAX_SMOOTH_K);
        let spine_u = |i: usize, len: usize| i as f32 / len.saturating_sub(1).max(1) as f32;

        // A fitted spine follows the mesh bounds; welded regions move with their vertices.
        if self.design.source.is_some() && !self.design.rig.as_ref().is_some_and(|r| r.procedural) {
            if let (BodyCore::SdfSpine { nodes: rest, .. }, BodyCore::SdfSpine { nodes, smooth_k }) =
                (&self.core, &mut out.core)
            {
                let size = match form {
                    CreatureFormId::Baby => 0.68,
                    CreatureFormId::AdultMale => 1.045,
                    CreatureFormId::Elder => 0.96,
                    _ => 1.,
                };
                let factor = if invert { 1. / size } else { size };
                let n = nodes.len();
                for (i, node) in nodes.iter_mut().enumerate() {
                    node.position = node.position.map(|x| clamp_pos(x * factor));
                    node.radius = clamp_r(node.radius * factor);
                    if form == CreatureFormId::Pregnant {
                        let belly = (1. - (spine_u(i, n) - 0.33).abs() * 4.).max(0.);
                        node.stretch[2] = clamp_st(scale_op(node.stretch[2], 1. + 0.14 * belly));
                    }
                }
                *smooth_k = clamp_k(*smooth_k * factor);
                for part in &mut out.attachments {
                    if out.design.region(part).is_none() {
                        part.scale = part.scale.map(|s| (s * factor).clamp(MIN_SCALE, MAX_SCALE));
                    }
                }
                out.design.refit_paint(rest, nodes);
                out.resize_fitted_sockets(factor);
                return out;
            }
        }

        let apply_bones = |scales: &mut BTreeMap<String, [f32; 3]>, entries: &[(&str, [f32; 3])]| {
            for &(bone, factor) in entries {
                if invert {
                    invert_bone_scale(scales, bone, factor);
                } else {
                    scales.insert(bone.into(), factor);
                }
            }
        };
        let scale_unfitted = |out: &mut CreatureBlueprint, f: fn(&ModularAttachment) -> f32| {
            for att in &mut out.attachments {
                if out.design.region(att).is_none() {
                    let mult = f(att);
                    att.scale = att.scale.map(|s| scale_op(s, mult).clamp(MIN_SCALE, MAX_SCALE));
                }
            }
        };

        match form {
            CreatureFormId::Baby => {
                if let BodyCore::SdfSpine { nodes, smooth_k } = &mut out.core {
                    if !nodes.is_empty() {
                        let (count, anchor) = (nodes.len(), nodes[0].position);
                        let base = std::array::from_fn::<_, 3, _>(|a| {
                            let f = if a == 1 { 0.66 } else { 0.65 };
                            if invert {
                                clamp_pos(anchor[a] / f)
                            } else {
                                anchor[a] * f
                            }
                        });
                        let y_min = if invert { -MAX_COORD_EXTENT } else { 0.08 };
                        for (i, n) in nodes.iter_mut().enumerate() {
                            let u = spine_u(i, count);
                            n.position = [
                                clamp_pos(base[0] + scale_op(n.position[0] - anchor[0], 0.62)),
                                (base[1] + scale_op(n.position[1] - anchor[1], 0.60)).clamp(y_min, MAX_COORD_EXTENT),
                                clamp_pos(base[2] + scale_op(n.position[2] - anchor[2], 0.60)),
                            ];
                            n.radius = clamp_r(scale_op(n.radius, 0.66 + u * 0.24));
                            for (s, f) in n.stretch.iter_mut().zip([1.06, 1.04, 1.02]) {
                                *s = clamp_st(scale_op(*s, f));
                            }
                        }
                    }
                    *smooth_k = clamp_k(scale_op(*smooth_k, 1.18));
                } else if let BodyCore::RiggedBase { bone_scales, .. } = &mut out.core {
                    apply_bones(
                        bone_scales,
                        &[
                            ("Head", [1.32, 1.32, 1.30]),
                            ("Ear.L", [1.18, 1.15, 1.0]),
                            ("Ear.R", [1.18, 1.15, 1.0]),
                            ("Spine", [0.76, 0.72, 0.80]),
                        ],
                    );
                }
                for att in &mut out.attachments {
                    if out.design.region(att).is_some() {
                        continue;
                    }
                    if let Some(chain) = &mut att.limb_chain {
                        let len_mult = if att.role == PartRole::Tail { 0.62 } else { 0.70 };
                        for seg in &mut chain.segments {
                            seg.length = scale_op(seg.length, len_mult).clamp(0.06, 1.45);
                            seg.start_radius = scale_op(seg.start_radius, 0.84).clamp(0.018, 0.38);
                            seg.end_radius = scale_op(seg.end_radius, 0.86).clamp(0.014, 0.38);
                        }
                    } else {
                        let mult = baby_part_scale_mult(att);
                        att.scale = att.scale.map(|s| scale_op(s, mult).clamp(MIN_SCALE, MAX_SCALE));
                    }
                }
                out.coat.primary_rgb = blend_rgb(out.coat.primary_rgb, [248.0, 242.0, 230.0], 0.14, invert);
                out.coat.accent_rgb = blend_rgb(out.coat.accent_rgb, [248.0, 242.0, 230.0], 0.12, invert);
                out.coat.fur_fluff = (out.coat.fur_fluff + if invert { -0.14 } else { 0.14 }).clamp(0.0, 1.0);
                out.coat.marking_density = scale_op(out.coat.marking_density, 0.82).clamp(0.0, 1.0);
            }
            CreatureFormId::AdultMale => {
                if let BodyCore::SdfSpine { nodes, .. } = &mut out.core {
                    let count = nodes.len();
                    for (i, n) in nodes.iter_mut().enumerate() {
                        let chest = (1.0 - (spine_u(i, count) - 0.55).abs() * 2.8).clamp(0.0, 1.0);
                        n.radius = clamp_r(scale_op(n.radius, 1.04 + chest * 0.08));
                        n.stretch[0] = clamp_st(scale_op(n.stretch[0], 1.04 + chest * 0.10));
                    }
                } else if let BodyCore::RiggedBase { bone_scales, .. } = &mut out.core {
                    apply_bones(bone_scales, &[("Spine", [1.10, 1.04, 1.08]), ("Head", [1.04, 1.04, 1.06])]);
                }
                scale_unfitted(&mut out, male_part_scale_mult);
                for att in &mut out.attachments {
                    if out.design.region(att).is_none() {
                        if let Some(chain) = &mut att.limb_chain {
                            for seg in &mut chain.segments {
                                seg.start_radius = scale_op(seg.start_radius, 1.08).clamp(0.018, 0.38);
                                seg.end_radius = scale_op(seg.end_radius, 1.06).clamp(0.014, 0.38);
                            }
                        }
                    }
                }
                out.coat.secondary_rgb = out.coat.secondary_rgb.map(|c| {
                    if invert {
                        invert_channel(c, 0.86, 0.0)
                    } else {
                        (f32::from(c) * 0.86) as u8
                    }
                });
                let sign = if invert { -1.0 } else { 1.0 };
                out.coat.marking_density = (out.coat.marking_density + 0.12 * sign).clamp(0.0, 1.0);
                out.coat.fur_fluff = (out.coat.fur_fluff + 0.06 * sign).clamp(0.0, 1.0);
            }
            CreatureFormId::Pregnant => {
                if let BodyCore::SdfSpine { nodes, smooth_k } = &mut out.core {
                    let (count, sign, y_min) =
                        (nodes.len(), if invert { 1.0 } else { -1.0 }, if invert { -MAX_COORD_EXTENT } else { 0.06 });
                    for (i, n) in nodes.iter_mut().enumerate() {
                        let belly = pregnant_belly_weight(spine_u(i, count));
                        n.radius = clamp_r(scale_op(n.radius, 1.0 + belly * 0.24));
                        n.stretch[0] = clamp_st(scale_op(n.stretch[0], 1.0 + belly * 0.14));
                        n.stretch[2] = clamp_st(scale_op(n.stretch[2], 1.0 + belly * 0.20));
                        n.position[2] = clamp_pos(n.position[2] + sign * belly * 0.048);
                        n.position[1] = (n.position[1] + sign * belly * 0.020).clamp(y_min, MAX_COORD_EXTENT);
                    }
                    *smooth_k = clamp_k(scale_op(*smooth_k, 1.25));
                } else if let BodyCore::RiggedBase { bone_scales, .. } = &mut out.core {
                    apply_bones(bone_scales, &[("Spine", [1.24, 1.02, 1.34]), ("Pelvis", [1.18, 1.06, 1.24])]);
                }
                let coef = [(0.9, 25.0), (0.92, 16.0), (0.92, 12.0)];
                out.coat.accent_rgb = std::array::from_fn(|i| {
                    let (m, a) = coef[i];
                    if invert {
                        invert_channel(out.coat.accent_rgb[i], m, a)
                    } else {
                        (f32::from(out.coat.accent_rgb[i]) * m + a).clamp(0.0, 255.0) as u8
                    }
                });
            }
            CreatureFormId::Elder => {
                if let BodyCore::SdfSpine { nodes, .. } = &mut out.core {
                    let (count, sign, y_min) =
                        (nodes.len(), if invert { 1.0 } else { -1.0 }, if invert { -MAX_COORD_EXTENT } else { 0.06 });
                    for (i, n) in nodes.iter_mut().enumerate() {
                        let u = spine_u(i, count);
                        n.position[1] = (n.position[1] + sign * 0.045 * u * u).clamp(y_min, MAX_COORD_EXTENT);
                        n.position[2] = clamp_pos(n.position[2] + sign * 0.055 * u);
                        n.radius = clamp_r(scale_op(n.radius, 0.95 - 0.03 * (1.0 - u)));
                    }
                } else if let BodyCore::RiggedBase { bone_scales, .. } = &mut out.core {
                    apply_bones(
                        bone_scales,
                        &[
                            ("Head", [0.98, 0.96, 1.0]),
                            ("Ear.L", [1.14, 1.12, 1.0]),
                            ("Ear.R", [1.14, 1.12, 1.0]),
                            ("Spine", [0.94, 0.92, 1.04]),
                        ],
                    );
                }
                scale_unfitted(&mut out, elder_part_scale_mult);
                let silver = [214.0, 216.0, 222.0];
                out.coat.primary_rgb = blend_rgb(out.coat.primary_rgb, silver, 0.28, invert);
                out.coat.secondary_rgb = blend_rgb(out.coat.secondary_rgb, silver, 0.18, invert);
                out.coat.accent_rgb = blend_rgb(out.coat.accent_rgb, silver, 0.42, invert);
            }
            CreatureFormId::AdultFemale => {}
        }

        if let (BodyCore::SdfSpine { nodes: rest, .. }, BodyCore::SdfSpine { nodes, .. }) = (&self.core, &out.core) {
            out.design.refit_paint(rest, nodes);
        }
        out
    }

    /// Generate an editable variant of the base adult.
    pub fn generate_form(&self, form: CreatureFormId) -> Self {
        self.transform_form(form, false)
    }

    /// Derive a canonical base (`AdultFemale`) blueprint by inverting the
    /// allometry and coat transform for `source`, so regenerating the other
    /// four forms works starting from whichever form the user edited.
    pub fn base_adult_from_form(&self, source: CreatureFormId) -> Self {
        self.transform_form(source, true)
    }

    /// Auto-generate editable `Baby`, `Male`, `Pregnant`, and `Elder` variants from this base adult.
    pub fn auto_generate_variants(&mut self) {
        self.variants = Some(CreatureVariantSet {
            baby: Box::new(self.generate_form(CreatureFormId::Baby)),
            male: Box::new(self.generate_form(CreatureFormId::AdultMale)),
            pregnant: Box::new(self.generate_form(CreatureFormId::Pregnant)),
            elder: Box::new(self.generate_form(CreatureFormId::Elder)),
        });
    }

    /// Four-legged quadruped with a long tail.
    pub fn preset_quadruped() -> Self {
        use crate::catalog::limb_chain as ch;
        use EndEffectorKind::*;
        use PartRole::*;
        use SymmetryMode::*;
        let rigid = |id, p, r, at, s, sc, rot| sdf_att(id, p, r, at, s, (sc, rot), None);
        let limb = |id, p, r, at, s, sc, c| sdf_att(id, p, r, at, s, (sc, [0.; 3]), c);
        Self {
            design: Default::default(),
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Amber Prowler".into(),
            core: BodyCore::SdfSpine {
                nodes: vec![
                    SpineNode::new([0.0, 0.50, 0.44], 0.181).with_stretch([1.0, 1.02, 1.13]),
                    SpineNode::new([0.0, 0.57, 0.08], 0.153).with_stretch([0.96, 1.04, 1.1]),
                    SpineNode::new([0.0, 0.58, -0.28], 0.201).with_stretch([0.97, 1.13, 1.0]),
                    SpineNode::new([0.0, 0.72, -0.52], 0.121),
                    SpineNode::new([0.0, 0.78, -0.72], 0.173).with_stretch([1.03, 0.94, 1.09]),
                ],
                smooth_k: 0.095,
            },
            attachments: vec![
                rigid(
                    1,
                    "eye-round",
                    VisionOrgan,
                    (3, 0.90, [0.49, 0.215, -0.85], 0.030),
                    BilateralX,
                    [0.94; 3],
                    [0.; 3],
                ),
                rigid(
                    2,
                    "ear-pointed",
                    HearingOrgan,
                    (3, 0.88, [0.58, 0.78, 0.20], 0.03),
                    BilateralX,
                    [0.95, 1.15, 0.95],
                    [0., 0., -0.2],
                ),
                rigid(
                    3,
                    "mouth-snout",
                    Mouth,
                    (3, 0.95, [0., -0.14, -0.99], 0.04),
                    Centerline,
                    [0.9, 0.91, 1.08],
                    [-0.10, 0., 0.],
                ),
                limb(
                    4,
                    "leg-digitigrade",
                    LocomotionLimb,
                    (2, 0.12, [0.76, -0.65, 0.], 0.05),
                    BilateralX,
                    [1.; 3],
                    ch(&[[0.28, 0.088, 0.064], [0.26, 0.058, 0.044]], [0., 0., 1.], Paw),
                ),
                limb(
                    5,
                    "leg-digitigrade",
                    LocomotionLimb,
                    (0, 0.15, [0.74, -0.67, 0.], 0.05),
                    BilateralX,
                    [1.05, 1.0, 1.05],
                    ch(&[[0.28, 0.095, 0.068], [0.26, 0.062, 0.045]], [0., 0., -1.], Paw),
                ),
                limb(
                    6,
                    "tail-whip",
                    Tail,
                    (0, 0.05, [0., 0.2, 0.98], 0.04),
                    Centerline,
                    [1.; 3],
                    ch(&[[0.22, 0.06, 0.045], [0.22, 0.045, 0.03], [0.18, 0.03, 0.016]], [0., 1., 0.2], Tip),
                ),
            ],
            coat: CoatAppearance {
                primary_rgb: [196, 118, 46],
                secondary_rgb: [52, 34, 24],
                accent_rgb: [248, 240, 224],
                iris_rgb: [228, 178, 36],
                surface: SurfaceTexture::Fur,
                pattern: CoatPattern::Striped,
                marking_density: 0.62,
                fur_fluff: 0.45,
                belly_patch: 0.78,
            },
            variants: None,
        }
    }

    /// Legless sinuous serpent preset demonstrating 0-leg slither locomotion.
    pub fn preset_serpent() -> Self {
        use PartRole::*;
        use SymmetryMode::*;
        let rigid = |id, p, r, at, s, sc, rot| sdf_att(id, p, r, at, s, (sc, rot), None);
        Self {
            design: Default::default(),
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Moss Adder".into(),
            core: BodyCore::SdfSpine {
                nodes: vec![
                    SpineNode::new([0.0, 0.105, 1.02], 0.046).with_stretch([1.0, 1.0, 1.6]),
                    SpineNode::new([0.0, 0.11, 0.68], 0.075),
                    SpineNode::new([0.0, 0.13, 0.36], 0.12),
                    SpineNode::new([0.0, 0.155, 0.00], 0.15),
                    SpineNode::new([0.0, 0.24, -0.34], 0.14),
                    SpineNode::new([0.0, 0.40, -0.60], 0.12),
                    SpineNode::new([0.0, 0.46, -0.82], 0.15).with_stretch([1.1, 0.85, 1.25]),
                ],
                smooth_k: 0.083,
            },
            attachments: vec![
                rigid(
                    1,
                    "eye-slit",
                    VisionOrgan,
                    (5, 0.90, [0.75, 0.44, -0.50], 0.02),
                    BilateralX,
                    [0.82, 0.83, 0.81],
                    [0.; 3],
                ),
                rigid(
                    2,
                    "crest-dorsal",
                    ArmorOrOrnament,
                    (3, 0.50, [0., 1., 0.], 0.03),
                    Centerline,
                    [0.9, 1.1, 1.4],
                    [0.; 3],
                ),
                rigid(
                    3,
                    "mouth-fangs",
                    Mouth,
                    (5, 0.96, [0., -0.19, -0.98], 0.066),
                    Centerline,
                    [1.02, 0.73, 0.91],
                    [-0.09, 0., 0.],
                ),
            ],
            coat: CoatAppearance {
                primary_rgb: [52, 158, 108],
                secondary_rgb: [24, 62, 58],
                accent_rgb: [236, 232, 164],
                iris_rgb: [238, 134, 28],
                surface: SurfaceTexture::Scales,
                pattern: CoatPattern::Spotted,
                marking_density: 0.55,
                fur_fluff: 0.10,
                belly_patch: 0.72,
            },
            variants: None,
        }
    }

    /// An empty, fully editable body for building a new silhouette.
    pub fn preset_blank() -> Self {
        Self {
            name: "Clay".into(),
            core: BodyCore::SdfSpine {
                nodes: vec![
                    SpineNode::new([0., 0.28, 0.30], 0.198),
                    SpineNode::new([0., 0.29, 0.045], 0.234),
                    SpineNode::new([0., 0.315, -0.185], 0.186),
                    SpineNode::new([0., 0.38, -0.33], 0.152),
                ],
                smooth_k: 0.09,
            },
            attachments: Vec::new(),
            coat: CoatAppearance {
                primary_rgb: [118, 188, 189],
                secondary_rgb: [58, 105, 141],
                accent_rgb: [244, 230, 175],
                pattern: CoatPattern::BellyFade,
                surface: SurfaceTexture::SmoothSkin,
                ..Default::default()
            },
            ..Self::preset_biped()
        }
    }

    /// A scaled glider with paired wings, ornamental horns and talons.
    pub fn preset_glider() -> Self {
        let mut bp = Self::preset_quadruped();
        bp.name = "Reef Glider".into();
        bp.coat = CoatAppearance {
            primary_rgb: [40, 154, 162],
            secondary_rgb: [33, 61, 112],
            accent_rgb: [255, 205, 99],
            iris_rgb: [247, 170, 59],
            pattern: CoatPattern::Dappled,
            surface: SurfaceTexture::Scales,
            belly_patch: 0.86,
            marking_density: 0.82,
            fur_fluff: 0.,
        };
        if let BodyCore::SdfSpine { nodes, .. } = &mut bp.core {
            nodes[4].position[1] += 0.095;
            nodes[3].position[1] += 0.035;
            nodes[4].stretch = [1.13, 1.06, 1.13];
        }
        for a in &mut bp.attachments {
            match a.role {
                PartRole::VisionOrgan => a.part_id = "eye-slit".into(),
                PartRole::Mouth => a.part_id = "mouth-beak".into(),
                PartRole::HearingOrgan => {
                    a.part_id = "ear-frill".into();
                    a.scale = [1.05, 1.3, 0.73];
                }
                PartRole::LocomotionLimb => {
                    if let Some(chain) = &mut a.limb_chain {
                        chain.end_effector = EndEffectorKind::Talon;
                    }
                }
                _ => {}
            }
        }
        for (part, role, seg, t, dir, scale) in [
            ("wing-bat", PartRole::WingOrFin, 1, 0.83, [0.84, 0.52, 0.19], [1.87, 1.41, 2.23]),
            ("horn-curved", PartRole::ArmorOrOrnament, 3, 0.83, [0.31, 0.92, 0.20], [0.65, 0.70, 0.68]),
        ] {
            let id = bp.next_attachment_id();
            bp.attachments.push(sdf_att(
                id,
                part,
                role,
                (seg, t, dir, 0.032),
                SymmetryMode::BilateralX,
                (scale, [0.; 3]),
                None,
            ));
        }
        bp
    }

    /// A legacy socket-based foundation for hosts with their own rig.
    pub fn preset_rigged_hybrid() -> Self {
        let slots =
            ["head", "torso", "arms", "legs", "tail"].into_iter().map(|s| (s.into(), "family-0".into())).collect();
        let bone_scales =
            [("Head", [1.05; 3]), ("Ear.L", [1.15, 1.25, 1.0]), ("Ear.R", [1.15, 1.25, 1.0]), ("Spine", [1.0; 3])]
                .into_iter()
                .map(|(k, v)| (k.into(), v))
                .collect();
        Self {
            design: Default::default(),
            schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
            name: "Rigged Kin".into(),
            core: BodyCore::RiggedBase { base_id: "rigged_biped".into(), slots, bone_scales },
            attachments: vec![ModularAttachment {
                design: Default::default(),
                id: 1,
                part_id: "horn-curved".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::BoneSocket { socket: "head".into(), local_offset: [0.11, 0.16, -0.02] },
                symmetry: SymmetryMode::BilateralX,
                scale: [0.85; 3],
                rotation_xyz: [-0.25, 0.15, -0.35],
                limb_chain: None,
            }],
            coat: CoatAppearance::default(),
            variants: None,
        }
    }
}

fn sdf_att(
    id: u32,
    part_id: &str,
    role: PartRole,
    at: (u8, f32, [f32; 3], f32),
    symmetry: SymmetryMode,
    xform: ([f32; 3], [f32; 3]),
    limb_chain: Option<LimbChain>,
) -> ModularAttachment {
    ModularAttachment {
        design: Default::default(),
        id,
        part_id: part_id.into(),
        role,
        anchor: AttachmentAnchor::SdfSurface { spine_segment: at.0, t: at.1, radial_dir: at.2, embed_depth: at.3 },
        symmetry,
        scale: xform.0,
        rotation_xyz: xform.1,
        limb_chain,
    }
}

fn blend_rgb(rgb: [u8; 3], target: [f32; 3], amount: f32, invert: bool) -> [u8; 3] {
    std::array::from_fn(|i| {
        if invert {
            invert_channel(rgb[i], 1.0 - amount, target[i] * amount)
        } else {
            (f32::from(rgb[i]) * (1.0 - amount) + target[i] * amount).clamp(0.0, 255.0) as u8
        }
    })
}

fn default_schema_version() -> u16 {
    CREATURE_BLUEPRINT_SCHEMA_VERSION
}

fn default_smooth_k() -> f32 {
    0.14
}

fn default_unit_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_embed_depth() -> f32 {
    0.03
}

fn default_limb_pole() -> [f32; 3] {
    [0.0, 0.0, -1.0]
}

fn default_end_effector() -> EndEffectorKind {
    EndEffectorKind::Paw
}

fn default_belly_patch() -> f32 {
    0.72
}

fn hash_f32(hasher: &mut blake3::Hasher, value: f32) {
    // Normalize -0.0 to +0.0 so digests are canonical.
    let canonical = if value == 0.0 { 0.0f32 } else { value };
    hasher.update(&canonical.to_le_bytes());
}

pub(crate) fn is_valid_identifier(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_' || b == b'.')
}

fn baby_part_scale_mult(att: &ModularAttachment) -> f32 {
    use PartRole::*;
    let id = att.part_id.as_str();
    match att.role {
        VisionOrgan if id == "eye-dewdrop" => 1.025,
        VisionOrgan if id == "eye-ember" => 1.04,
        VisionOrgan => 1.12,
        HearingOrgan if id == "ear-fan" => 0.785,
        HearingOrgan => 1.04,
        ArmorOrOrnament if matches!(id, "tuft-forelock" | "mark-pearls") => 0.855,
        ArmorOrOrnament if id.starts_with("head-") => 0.90,
        ArmorOrOrnament if att.design.source.is_some() => 0.79,
        ArmorOrOrnament if matches!(id, "shell-kiln" | "tuft-bib") => 0.74,
        ArmorOrOrnament if matches!(id, "lash-fan" | "brow-arch") => 1.12,
        ArmorOrOrnament
            if matches!(id, "tooth-incisor" | "tooth-fang" | "tongue-round" | "tongue-forked" | "gill-external") =>
        {
            0.78
        }
        ArmorOrOrnament => 0.42,
        Tail => 0.68,
        Mouth if matches!(id, "mouth-kit" | "mouth-whisker" | "mouth-skipper") => 0.90,
        Mouth => 0.78,
        _ => 0.72,
    }
}

fn male_part_scale_mult(att: &ModularAttachment) -> f32 {
    match att.role {
        PartRole::ArmorOrOrnament if att.part_id.starts_with("head-") => 1.0,
        PartRole::ArmorOrOrnament if att.part_id == "mark-pearls" || att.design.source.is_some() => 1.04,
        PartRole::ArmorOrOrnament => 1.26,
        PartRole::WingOrFin | PartRole::Tail => 1.12,
        PartRole::ManipulatorLimb | PartRole::LocomotionLimb => 1.06,
        _ => 1.0,
    }
}

fn elder_part_scale_mult(att: &ModularAttachment) -> f32 {
    match att.role {
        PartRole::ArmorOrOrnament if att.part_id == "shell-kiln" || att.part_id.starts_with("head-") => 1.,
        PartRole::ArmorOrOrnament if att.part_id == "mark-pearls" || att.design.source.is_some() => 0.95,
        PartRole::ArmorOrOrnament => 1.28,
        PartRole::HearingOrgan => 1.12,
        PartRole::VisionOrgan => 0.92,
        _ => 1.0,
    }
}

fn pregnant_belly_weight(u: f32) -> f32 {
    if u <= 0.22 {
        let t = (u / 0.22).clamp(0.0, 1.0);
        0.55 + 0.45 * (t * t * (3.0 - 2.0 * t))
    } else {
        let t = ((0.48 - u) / 0.26).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

fn invert_channel(out: u8, mul: f32, add: f32) -> u8 {
    ((f32::from(out) - add) / mul).round().clamp(0.0, 255.0) as u8
}

fn invert_bone_scale(scales: &mut BTreeMap<String, [f32; 3]>, bone: &str, factor: [f32; 3]) {
    if let Some(scale) = scales.get_mut(bone) {
        for (axis, f) in scale.iter_mut().zip(factor) {
            *axis = (*axis / f).clamp(0.35, 2.5);
        }
        if scale.iter().all(|s| (*s - 1.0).abs() <= 1e-3) {
            scales.remove(bone);
        }
    }
}

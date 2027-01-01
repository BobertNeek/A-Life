//! Minimal Bevy runtime plugin for spawning, caching, and procedurally animating creatures
//! from `ferracotta_core::CreatureBlueprint` with triplanar PBR surfaces and volumetric fur shells.

use std::{collections::HashMap, sync::Arc};
mod animation;
/// Sample an authored clip at a specific time. Remove to restore activity motion.
#[derive(Component, Clone, PartialEq, Debug)]
pub struct RigPlayback {
    pub name: String,
    pub seconds: f32,
}
mod ground;
pub use ground::{CreatureGround, GroundHit};
mod rebuild;
mod shells;
mod skin;
#[cfg(test)]
mod tests;

use bevy::{gltf::GltfAssetLabel, light::NotShadowCaster, mesh::MeshTag, prelude::*};
use ferracotta_core::{
    math, resolve_attachment_points, resolve_attachment_root_position, resolve_mounted_points, solve_creature_pose,
    AnimationActivity, CreatureBlueprint, MeshConfig, PartCatalog, PartRole, SolvedCreaturePose, SpineSdf,
};

use crate::{
    mesh_convert::CreatureMeshCache,
    textures::{
        create_fur_shell_material, install_surface_materials, CreatureFurShellMaterial, CreatureSurfaceMaterial,
        CreatureTextureLibrary, FUR_SHELL_LAYERS,
    },
};

/// Order frame projection systems before this set in `PostUpdate` to drive
/// creature animation on the same frame, before transform propagation.
#[derive(SystemSet, Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct FerracottaPresentation;

/// Bake, cache, spawn, and animate `CreatureBlueprint` entities.
#[derive(Debug, Clone, Default)]
pub struct FerracottaRuntimePlugin {
    pub mesh_config: MeshConfig,
}

impl Plugin for FerracottaRuntimePlugin {
    fn build(&self, app: &mut App) {
        install_surface_materials(app);
        shells::install(app);
        app.insert_resource(CreatureRuntimeConfig { mesh_config: self.mesh_config })
            .init_resource::<CreatureMeshCache>()
            .init_resource::<CreaturePartRegistry>()
            .init_resource::<skin::Bindings>()
            .init_resource::<rebuild::Materials>()
            .add_observer(release_visual)
            .add_systems(
                PostUpdate,
                (rebuild::sync_creature_blueprints, animation::animate_creatures, animate_eyes)
                    .chain()
                    .in_set(FerracottaPresentation)
                    .before(bevy::transform::TransformSystems::Propagate),
            );
    }
}

#[derive(Resource, Debug, Clone, Copy)]
pub struct CreatureRuntimeConfig {
    pub mesh_config: MeshConfig,
}

/// Extensible part catalog resource. Games can register custom `.glb` or procedural parts here.
#[derive(Resource, Debug, Clone)]
pub struct CreaturePartRegistry {
    pub catalog: PartCatalog,
}

impl CreaturePartRegistry {
    pub fn starter() -> Self {
        Self { catalog: PartCatalog::starter_library() }
    }
}

impl Default for CreaturePartRegistry {
    fn default() -> Self {
        Self::starter()
    }
}

/// A host supplied an invalid blueprint. Ferracotta holds the last valid pose and
/// removes this component automatically when the document has been repaired.
#[derive(Component, Debug, Clone, PartialEq)]
pub struct CreatureBuildError(pub ferracotta_core::BlueprintError);

/// Attach this component to an entity with a `Transform` to instantiate a creature.
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility, CreatureAnimationDriver)]
pub struct CreatureBlueprintComponent {
    pub blueprint: CreatureBlueprint,
    pub dirty: bool,
}

impl Default for CreatureBlueprintComponent {
    fn default() -> Self {
        Self::new(CreatureBlueprint::default())
    }
}

impl CreatureBlueprintComponent {
    pub fn new(blueprint: CreatureBlueprint) -> Self {
        Self { blueprint, dirty: true }
    }
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }
}

/// Drives real-time procedural IK, breathing, gait, and tail animation on a creature entity.
#[derive(Component, Debug, Clone, PartialEq)]
pub struct CreatureAnimationDriver {
    /// Optional visual inputs. None of them changes gameplay.
    pub expression: CreatureExpression,
    pub gaze: Vec2,
    /// Optional host turn in radians around a procedural spine node. Authored
    /// skeletons keep their clip palette. No blueprint or clip data is edited.
    pub head_turn: Option<(usize, f32)>,
    pub grip: f32,
    pub foot_rotation: Quat,
    pub target: Option<Vec3>,
    /// Gradual drowsiness `[0..1]` for eyelid droop and relaxed ear posture without forcing sleep.
    pub drowsiness: f32,
    /// Smooth yawn envelope `[0..1]` for eyelid squint, ear lift, and articulated jaw opening.
    pub yawn: f32,
    /// Host-space visual posture offset (e.g. shiver, recoil hop, carried sway).
    pub body_offset: Vec3,
    /// Host-space visual posture tilt/roll pivoted on the local ground plane so feet stay planted.
    pub body_rotation: Quat,

    pub activity: AnimationActivity,
    pub speed: f32,
    pub time_sec: f32,
    pub ground_y: f32,
    pub paused: bool,
    /// Visual life-stage scale multiplier (e.g. `0.58` baby, `1.0` adult, `0.94` elder).
    pub visual_scale: f32,
    /// Optional turntable yaw speed (radians/sec) for Test Drive showcase.
    pub turntable_spin_rad_per_sec: f32,
    pub turntable_yaw: f32,
}

impl Default for CreatureAnimationDriver {
    fn default() -> Self {
        Self {
            expression: CreatureExpression::Neutral,
            gaze: Vec2::ZERO,
            head_turn: None,
            grip: 0.0,
            foot_rotation: Quat::IDENTITY,
            target: None,
            drowsiness: 0.0,
            yawn: 0.0,
            body_offset: Vec3::ZERO,
            body_rotation: Quat::IDENTITY,
            activity: AnimationActivity::Idle,
            speed: 0.75,
            time_sec: 0.0,
            ground_y: 0.0,
            paused: false,
            visual_scale: 1.0,
            turntable_spin_rad_per_sec: 0.0,
            turntable_yaw: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CreatureExpression {
    #[default]
    Neutral,
    Hungry,
    Tired,
    Afraid,
    Pained,
    Curious,
    Energized,
    Happy,
}

/// Optional eyelid pose for a host animation. Zero is open, one is closed.
/// Remove to return to activity, mood and spontaneous blinking.
#[derive(Component, Clone, Copy, Debug)]
pub struct EyelidClosure(pub f32);

// Blink frames are shared immutable assets, including mirrored eyes.
#[derive(Component)]
struct Eyelids {
    owner: Entity,
    open: Handle<Mesh>,
    imported: bool,
    step: u8,
}

fn lid_step(activity: AnimationActivity, time: f32) -> u8 {
    let relaxed = match activity {
        AnimationActivity::Sleeping => return 10,
        AnimationActivity::Resting => 0.56,
        AnimationActivity::Hurt => 0.39,
        _ => 0.0,
    };
    // A quick downstroke, a brief seal, then a slower release.
    let phase = time.rem_euclid(7.4);
    let blink = [2.3, 6.9]
        .into_iter()
        .map(|start| {
            let t = phase - start;
            (t / 0.080).min((0.255 - t) / 0.145).clamp(0.0, 1.0)
        })
        .fold(0.0_f32, f32::max);
    ((relaxed + (1.0 - relaxed) * blink) * 10.0).round() as u8
}

fn drowsy_lid_step(driver: &CreatureAnimationDriver) -> u8 {
    if driver.activity == AnimationActivity::Sleeping
        || matches!(
            driver.expression,
            CreatureExpression::Afraid | CreatureExpression::Pained | CreatureExpression::Curious
        )
    {
        return 0;
    }
    let drowsiness = if driver.drowsiness.is_finite() { driver.drowsiness.clamp(0.0, 1.0) } else { 0.0 };
    let yawn = if driver.yawn.is_finite() { driver.yawn.clamp(0.0, 1.0) } else { 0.0 };
    let fatigue_step = if drowsiness > 0.05 { (1.5 + 3.0 * drowsiness).round() as u8 } else { 0 };
    let yawn_step = if yawn > 0.0 { (2.5 + 4.5 * yawn).round() as u8 } else { 0 };
    fatigue_step.max(yawn_step)
}

/// A tentative pose is visible to the renderer only. Readers of the public
/// component (saving, history, host integrations) see the committed form.
#[derive(Component)]
pub(crate) struct PlacementPreview(pub std::sync::Arc<CreatureBlueprint>);

type EyeAnimationRoot<'a> = (
    &'a CreatureBlueprintComponent,
    &'a CreatureAnimationDriver,
    &'a CreatureVisualRig,
    Option<&'a PlacementPreview>,
    Option<&'a EyelidClosure>,
);

// Bound lids and catalog eyes take the same expression cues. An imported
// pupil can only be replaced by a fully closed eye.
fn eye_step(driver: &CreatureAnimationDriver, tier: RenderTier, imported: bool, closure: Option<&EyelidClosure>) -> u8 {
    let mood = match driver.expression {
        CreatureExpression::Pained => 4,
        CreatureExpression::Tired => 3,
        CreatureExpression::Happy => 2,
        _ => 0,
    };
    if let Some(closure) = closure {
        let amount = closure.0.clamp(0., 1.);
        if imported {
            10 * u8::from(amount >= 0.5)
        } else {
            (10. * amount).round() as u8
        }
    } else if imported {
        10 * u8::from(driver.activity == AnimationActivity::Sleeping)
    } else if tier == RenderTier::Far && driver.activity != AnimationActivity::Sleeping {
        0
    } else {
        lid_step(driver.activity, driver.time_sec).max(mood).max(drowsy_lid_step(driver))
    }
}

fn animate_eyes(
    roots: Query<EyeAnimationRoot<'_>, Without<CreatureBuildError>>,
    mut cache: ResMut<CreatureMeshCache>,
    mut eyes: Query<(&CreatureAttachmentMesh, &mut Eyelids, &mut Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (part, mut lids, mut mesh) in &mut eyes {
        let Ok((bp, driver, rig, preview, closure)) = roots.get(lids.owner) else { continue };
        if bp.dirty {
            continue;
        }
        let step = eye_step(driver, rig.tier, lids.imported, closure);
        if step == lids.step {
            continue;
        }
        if step == 0 {
            lids.step = 0;
            mesh.0 = lids.open.clone();
            continue;
        }
        let bp = preview.map_or(&bp.blueprint, |p| p.0.as_ref());
        let Some(att) = bp.attachments.iter().find(|a| a.id == part.attachment_id) else { continue };
        if let Some(handle) = cache.lid(att, part.mirrored, &bp.coat, step, &mut meshes) {
            lids.step = step;
            mesh.0 = handle;
        }
    }
}

/// Pin a visual to a budget or use distance from the closest 3D camera.
/// Studio and Interactive keep full motion. Interactive uses a coarser
/// surface during sculpting and both editor tiers bake edits in the background.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RenderTier {
    #[default]
    Auto,
    Studio,
    Interactive,
    Near,
    Mid,
    Far,
}
impl RenderTier {
    fn choose(distance: f32, last: Option<Self>) -> Self {
        let adjust = |tier| if last == Some(tier) { 1.10 } else { 1.0 };
        if distance < 4.8 * adjust(Self::Near) {
            Self::Near
        } else if distance < 10.5 * adjust(Self::Mid) {
            Self::Mid
        } else {
            Self::Far
        }
    }
    pub fn mesh_config(self, base: MeshConfig) -> MeshConfig {
        match self {
            Self::Studio => MeshConfig::HIGH_QUALITY,
            Self::Interactive => MeshConfig::INTERACTIVE,
            Self::Mid => MeshConfig { resolution: base.resolution.min(25), ..base },
            Self::Far => MeshConfig { resolution: base.resolution.min(18), project_steps: 1, ..base },
            _ => base,
        }
    }
    fn config(self, base: MeshConfig) -> MeshConfig {
        self.mesh_config(base)
    }
    pub fn layers(self) -> u32 {
        match self {
            Self::Studio | Self::Interactive => FUR_SHELL_LAYERS,
            Self::Mid => 4,
            Self::Far => 0,
            _ => 8,
        }
    }
    fn period(self) -> f32 {
        match self {
            Self::Mid => 1. / 30.,
            Self::Far => 1. / 15.,
            _ => 0.,
        }
    }
}

/// Body and accessories have independent lifetimes. The Ferracotta root is the
/// only generated child owned by this plugin on a host entity.
#[derive(Component)]
pub struct CreatureVisualRig {
    pub last_digest: [u8; 32],
    pub root: Entity,
    pub body_entity: Entity,
    pub tier: RenderTier,
    pub last_pose: Option<SolvedCreaturePose>,
    parts: HashMap<PartKey, Piece>,
    config: MeshConfig,
    instanced: bool,
    previewing: bool,
    last_driver: Option<CreatureAnimationDriver>,
    last_eye_override: Option<f32>,
    had_ground: bool,
    stance: HashMap<PartKey, Vec3>,
    since_pose: f32,
    sleep: f32,
    spine: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PartKey {
    Body,
    Region(u32),
    Part(u32, bool),
    Jaw(u32, bool),
}

struct Piece {
    entity: Entity,
    mesh: Option<Handle<Mesh>>,
    skin: Option<skin::Skin>,
    shells: Vec<Entity>,
    rest: Transform,
    follow: Option<ferracotta_core::SdfSample>,
    style: Option<rebuild::Finish>,
    mounted: bool,
    scene: bool,
}

// A preview must not promote far-away game creatures to the nearest LOD.
#[derive(Component)]
pub(crate) struct StudioCamera;

#[derive(Component)]
pub struct CreatureBodyMesh;

/// This mesh shares the mouth's selection ID but moves in its own hinge frame.
#[derive(Component)]
pub(crate) struct CreatureJawMesh;

#[derive(Component)]
pub struct CreatureAttachmentMesh {
    pub attachment_id: u32,
    pub mirrored: bool,
}

pub(crate) fn visual_transform(
    driver: &CreatureAnimationDriver,
    pose: &ferracotta_core::SolvedCreaturePose,
) -> Transform {
    let s = driver.visual_scale.clamp(0.35, 1.6);
    let offset = if driver.body_offset.is_finite() { driver.body_offset } else { Vec3::ZERO };
    let body_rot = if driver.body_rotation.is_finite() && driver.body_rotation.length_squared() > 1e-8 {
        driver.body_rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    let [x, y, z] = pose.root_rotation_xyz;
    let pose_rot = Quat::from_rotation_y(driver.turntable_yaw) * Quat::from_euler(EulerRot::XYZ, x, y, z);
    let base_translation = Vec3::Y * (pose.root_y_offset * s);
    let translation = if body_rot == Quat::IDENTITY {
        base_translation + offset
    } else {
        // Align the lowest rotated locomotion foot tip (or spine contact on legless
        // creatures) back to its unrotated grounded height so body_rotation neither
        // pushes a foot below ground nor floats the whole creature off the ground.
        let mut rotated_base = body_rot * base_translation;
        let mut min_unrotated = f32::INFINITY;
        let mut min_rotated = f32::INFINITY;
        let mut has_locomotion = false;
        for limb in pose.limbs.iter().filter(|l| l.role == PartRole::LocomotionLimb) {
            if let Some(&foot) = limb.joints.last() {
                has_locomotion = true;
                let p_unrotated = pose_rot * (Vec3::from_array(foot) * s) + base_translation;
                let p_rotated = body_rot * p_unrotated;
                min_unrotated = min_unrotated.min(p_unrotated.y);
                min_rotated = min_rotated.min(p_rotated.y);
            }
        }
        if !has_locomotion {
            for &pt in &pose.spine_positions {
                let p_unrotated = pose_rot * (Vec3::from_array(pt) * s) + base_translation;
                let p_rotated = body_rot * p_unrotated;
                min_unrotated = min_unrotated.min(p_unrotated.y);
                min_rotated = min_rotated.min(p_rotated.y);
            }
        }
        if min_unrotated.is_finite() && min_rotated.is_finite() {
            rotated_base.y += min_unrotated - min_rotated;
        }
        rotated_base + offset
    };
    Transform { translation, rotation: body_rot * pose_rot, scale: Vec3::splat(s) }
}

pub(crate) fn attachment_transform(
    att: &ferracotta_core::ModularAttachment,
    pos: [f32; 3],
    normal: [f32; 3],
    mirrored: bool,
) -> Transform {
    let align = att.frame_quat(normal);
    let mut euler = att.rotation_xyz;
    if mirrored {
        euler[1] = -euler[1];
        euler[2] = -euler[2];
    }
    let extra = math::quat_from_euler_xyz(euler);
    let q = math::quat_mul(align, extra);
    let rot = Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    // Keep strictly positive scale so triangle winding is never inverted under back-face culling!
    let scale = Vec3::from_array(att.scale);
    Transform { translation: Vec3::from_array(pos), rotation: rot, scale }
}

fn release_visual(
    event: On<Remove<CreatureBlueprintComponent>>,
    rigs: Query<&CreatureVisualRig>,
    mut commands: Commands,
) {
    commands.entity(event.entity).try_remove::<CreatureBuildError>();
    if let Ok(rig) = rigs.get(event.entity) {
        commands.entity(rig.root).try_despawn();
        commands.entity(event.entity).try_remove::<CreatureVisualRig>();
    }
}

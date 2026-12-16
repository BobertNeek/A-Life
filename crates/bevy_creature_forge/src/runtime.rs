//! Minimal Bevy runtime plugin for spawning, caching, and procedurally animating creatures
//! from `creature_forge_core::CreatureBlueprint` with triplanar PBR surfaces and volumetric fur shells.

use std::{collections::HashMap, sync::Arc};
mod animation;
mod ground;
pub use ground::{CreatureGround, GroundHit};
mod rebuild;
mod shells;
mod skin;
#[cfg(test)]
mod tests;

use bevy::{gltf::GltfAssetLabel, light::NotShadowCaster, mesh::MeshTag, prelude::*};
use creature_forge_core::{
    math, resolve_limb_joint_points, solve_creature_pose, AnimationActivity, AttachmentAnchor, CreatureBlueprint,
    MeshConfig, MorphologyMetrics, PartCatalog, PartRole, SolvedCreaturePose, SpineSdf,
};

use crate::{
    mesh_convert::CreatureMeshCache,
    textures::{
        create_fur_shell_material, create_surface_material, install_surface_materials, CreatureFurShellMaterial,
        CreatureSurfaceMaterial, CreatureTextureLibrary, FUR_SHELL_LAYERS,
    },
};

/// Drop-in runtime plugin: bake, cache, spawn, and animate `CreatureBlueprint` entities.
#[derive(Debug, Clone, Default)]
pub struct CreatureForgeRuntimePlugin {
    pub mesh_config: MeshConfig,
}

impl Plugin for CreatureForgeRuntimePlugin {
    fn build(&self, app: &mut App) {
        install_surface_materials(app);
        shells::install(app);
        app.insert_resource(CreatureRuntimeConfig { mesh_config: self.mesh_config })
            .init_resource::<CreatureMeshCache>()
            .insert_resource(CreaturePartRegistry::starter())
            .init_resource::<CreatureStatsFormatter>()
            .init_resource::<skin::Bindings>()
            .init_resource::<rebuild::Materials>()
            .add_observer(release_visual)
            .add_systems(
                PostUpdate,
                (rebuild::sync_creature_blueprints, animation::animate_creatures, animate_eyes)
                    .chain()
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

type StatsCallback = dyn Fn(&CreatureBlueprint, &MorphologyMetrics) -> Vec<(String, String)> + Send + Sync;

/// Optional game hook to append custom derived stats (e.g. A-Life biology or RPG stats)
/// into the studio HUD without coupling `bevy_creature_forge` to any game crate.
#[derive(Resource, Clone, Default)]
pub struct CreatureStatsFormatter {
    formatter: Option<Arc<StatsCallback>>,
}

impl CreatureStatsFormatter {
    pub(crate) fn has_callback(&self) -> bool {
        self.formatter.is_some()
    }

    pub fn with_formatter<F>(f: F) -> Self
    where
        F: Fn(&CreatureBlueprint, &MorphologyMetrics) -> Vec<(String, String)> + Send + Sync + 'static,
    {
        Self { formatter: Some(Arc::new(f)) }
    }

    pub fn format(&self, bp: &CreatureBlueprint, metrics: &MorphologyMetrics) -> Vec<(String, String)> {
        match &self.formatter {
            Some(f) => f(bp, metrics),
            None => Vec::new(),
        }
    }
}

/// Attach this component to an entity with a `Transform` to instantiate a creature.
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility, CreatureAnimationDriver)]
pub struct CreatureBlueprintComponent {
    pub blueprint: CreatureBlueprint,
    pub dirty: bool,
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
    pub grip: f32,
    pub foot_rotation: Quat,
    pub target: Option<Vec3>,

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
            grip: 0.0,
            foot_rotation: Quat::IDENTITY,
            target: None,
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

// Blink frames are shared immutable assets, including mirrored eyes.
#[derive(Component)]
struct Eyelids {
    owner: Entity,
    open: Handle<Mesh>,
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

fn animate_eyes(
    roots: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver, &CreatureVisualRig)>,
    mut cache: ResMut<CreatureMeshCache>,
    mut eyes: Query<(&CreatureAttachmentMesh, &mut Eyelids, &mut Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (part, mut lids, mut mesh) in &mut eyes {
        let Ok((bp, driver, rig)) = roots.get(lids.owner) else { continue };
        if bp.dirty {
            continue;
        }
        let mood = match driver.expression {
            CreatureExpression::Pained => 4,
            CreatureExpression::Tired => 3,
            CreatureExpression::Happy => 2,
            _ => 0,
        };
        let step = if rig.tier == RenderTier::Far && driver.activity != AnimationActivity::Sleeping {
            0
        } else {
            lid_step(driver.activity, driver.time_sec).max(mood)
        };
        if step == lids.step {
            continue;
        }
        lids.step = step;
        if step == 0 {
            mesh.0 = lids.open.clone();
            continue;
        }
        let Some(att) = bp.blueprint.attachments.iter().find(|a| a.id == part.attachment_id) else { continue };
        if let Some(handle) = cache.lid(att, part.mirrored, &bp.blueprint.coat, step, &mut meshes) {
            mesh.0 = handle;
        }
    }
}

/// Pin a visual to a budget or use distance from the closest 3D camera.
/// Studio and Interactive keep full motion. Interactive uses a coarser
/// surface during sculpting and both editor tiers bake edits in the background.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Default)]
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
    fn config(self, base: MeshConfig) -> MeshConfig {
        match self {
            Self::Studio => MeshConfig::HIGH_QUALITY,
            Self::Interactive => MeshConfig::INTERACTIVE,
            Self::Mid => MeshConfig { resolution: base.resolution.min(25), ..base },
            Self::Far => MeshConfig { resolution: base.resolution.min(18), project_steps: 1, ..base },
            _ => base,
        }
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

/// Body and accessories have independent lifetimes. The Forge root is the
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
    last_driver: Option<CreatureAnimationDriver>,
    since_pose: f32,
    spine: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PartKey {
    Body,
    Part(u32, bool),
    Jaw(u32, bool),
}

struct Piece {
    entity: Entity,
    mesh: Option<Handle<Mesh>>,
    skin: Option<skin::Skin>,
    shells: Vec<Entity>,
    rest: Transform,
    follow: Option<creature_forge_core::SdfSample>,
    style: Option<rebuild::Finish>,
    mounted: bool,
    scene: bool,
}

#[derive(Component)]
pub struct CreatureBodyMesh;

#[derive(Component)]
pub struct CreatureAttachmentMesh {
    pub attachment_id: u32,
    pub mirrored: bool,
}

pub(crate) fn visual_transform(
    driver: &CreatureAnimationDriver,
    pose: &creature_forge_core::SolvedCreaturePose,
) -> Transform {
    let s = driver.visual_scale.clamp(0.35, 1.6);

    let [x, y, z] = pose.root_rotation_xyz;
    Transform {
        translation: Vec3::Y * (pose.root_y_offset * s),
        rotation: Quat::from_rotation_y(driver.turntable_yaw) * Quat::from_euler(EulerRot::XYZ, x, y, z),
        scale: Vec3::splat(s),
    }
}

fn attachment_transform(
    pos: [f32; 3],
    normal: [f32; 3],
    mirrored: bool,
    rotation_xyz: [f32; 3],
    scale_arr: [f32; 3],
) -> Transform {
    let align = math::attachment_frame_quat(normal);
    let mut euler = rotation_xyz;
    if mirrored {
        euler[1] = -euler[1];
        euler[2] = -euler[2];
    }
    let extra = math::quat_from_euler_xyz(euler);
    let q = math::quat_mul(align, extra);
    let rot = Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    // Keep strictly positive scale so triangle winding is never inverted under back-face culling!
    let scale = Vec3::from_array(scale_arr);
    Transform { translation: Vec3::from_array(pos), rotation: rot, scale }
}

fn release_visual(
    event: On<Remove, CreatureBlueprintComponent>,
    rigs: Query<&CreatureVisualRig>,
    mut commands: Commands,
) {
    if let Ok(rig) = rigs.get(event.entity) {
        commands.entity(rig.root).try_despawn();
        commands.entity(event.entity).try_remove::<CreatureVisualRig>();
    }
}

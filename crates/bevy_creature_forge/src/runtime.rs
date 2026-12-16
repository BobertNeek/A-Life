//! Minimal Bevy runtime plugin for spawning, caching, and procedurally animating creatures
//! from `creature_forge_core::CreatureBlueprint` with triplanar PBR surfaces and volumetric fur shells.

use std::sync::Arc;

use bevy::{gltf::GltfAssetLabel, light::NotShadowCaster, mesh::MeshTag, prelude::*};
use creature_forge_core::{
    bake_limb_chain_mesh, math, resolve_limb_joint_points, solve_creature_pose, AnimationActivity, AttachmentAnchor,
    CreatureBlueprint, MeshConfig, MorphologyMetrics, PartCatalog, PartRole, SpineSdf,
};

use crate::{
    mesh_convert::{baked_mesh_to_bevy_mesh, CreatureMeshCache},
    textures::{
        create_fur_shell_material, create_surface_material, install_surface_materials, CreatureFurShellMaterial,
        CreatureSurfaceMaterial, CreatureTextureLibrary, FUR_SHELL_LAYERS,
    },
};

/// Drop-in runtime plugin: bake, cache, spawn, and animate `CreatureBlueprint` entities.
#[derive(Debug, Clone)]
pub struct CreatureForgeRuntimePlugin {
    pub mesh_config: MeshConfig,
}

impl Default for CreatureForgeRuntimePlugin {
    fn default() -> Self {
        Self { mesh_config: MeshConfig::default() }
    }
}

impl Plugin for CreatureForgeRuntimePlugin {
    fn build(&self, app: &mut App) {
        install_surface_materials(app);
        app.insert_resource(CreatureRuntimeConfig { mesh_config: self.mesh_config })
            .init_resource::<CreatureMeshCache>()
            .insert_resource(CreaturePartRegistry::starter())
            .init_resource::<CreatureStatsFormatter>()
            .add_systems(
                Update,
                (
                    sync_creature_blueprints,
                    animate_creatures.after(sync_creature_blueprints),
                    animate_eyes.after(animate_creatures),
                ),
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

/// Optional game hook to append custom derived stats (e.g. A-Life biology or RPG stats)
/// into the studio HUD without coupling `bevy_creature_forge` to any game crate.
#[derive(Resource, Clone)]
pub struct CreatureStatsFormatter {
    formatter: Option<Arc<dyn Fn(&CreatureBlueprint, &MorphologyMetrics) -> Vec<(String, String)> + Send + Sync>>,
}

impl Default for CreatureStatsFormatter {
    fn default() -> Self {
        Self { formatter: None }
    }
}

impl CreatureStatsFormatter {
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
#[derive(Component, Debug, Clone)]
pub struct CreatureAnimationDriver {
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

// The shared open-eye mesh must stay immutable. Each eye reuses one private
// mesh while blinking, even when multiple creatures wear the same coat.
#[derive(Component)]
struct Eyelids {
    owner: Entity,
    open: Handle<Mesh>,
    moving: Option<Handle<Mesh>>,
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
    roots: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver)>,
    mut eyes: Query<(&CreatureAttachmentMesh, &mut Eyelids, &mut Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (part, mut lids, mut mesh) in &mut eyes {
        let Ok((bp, driver)) = roots.get(lids.owner) else { continue };
        let step = lid_step(driver.activity, driver.time_sec);
        if step == lids.step {
            continue;
        }
        lids.step = step;
        if step == 0 {
            mesh.0 = lids.open.clone();
            continue;
        }
        let Some(att) = bp.blueprint.attachments.iter().find(|a| a.id == part.attachment_id) else { continue };
        let Some(mut baked) =
            creature_forge_core::mesher::bake_lidded_eye(&att.part_id, &bp.blueprint.coat, f32::from(step) / 10.0)
        else {
            continue;
        };
        if part.mirrored {
            baked = creature_forge_core::mirror_baked_mesh_x(&baked);
        }
        let posed = baked_mesh_to_bevy_mesh(&baked);
        if let Some(handle) = &lids.moving {
            if let Some(existing) = meshes.get_mut(handle) {
                *existing = posed;
                mesh.0 = handle.clone();
                continue;
            }
        }
        let handle = meshes.add(posed);
        lids.moving = Some(handle.clone());
        mesh.0 = handle;
    }
}

/// Marker on the visual root child holding body + attachment meshes so root entity transforms
/// stay cleanly separated from animated ground-offset and root tilt.
#[derive(Component)]
pub struct CreatureVisualRig {
    pub last_digest: [u8; 32],
    pub body_entity: Option<Entity>,
    /// `(attachment_id, mirrored, base_limb_entity, shared_mesh_handle)`
    pub limb_entities: Vec<(u32, bool, Entity, Handle<Mesh>)>,
    /// `(attachment_id, mirrored, part_entity)` for parts anchored to live IK limbs (`LimbJoint`).
    pub limb_mounted_parts: Vec<(u32, bool, Entity)>,
}

#[derive(Component)]
pub struct CreatureBodyMesh;

#[derive(Component)]
pub struct CreatureAttachmentMesh {
    pub attachment_id: u32,
    pub mirrored: bool,
}

#[allow(clippy::too_many_arguments)]
fn sync_creature_blueprints(
    mut commands: Commands,
    config: Res<CreatureRuntimeConfig>,
    registry: Res<CreaturePartRegistry>,
    asset_server: Res<AssetServer>,
    tex_lib: Res<CreatureTextureLibrary>,
    mut cache: ResMut<CreatureMeshCache>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut surface_materials: ResMut<Assets<CreatureSurfaceMaterial>>,
    mut fur_materials: ResMut<Assets<CreatureFurShellMaterial>>,
    mut query: Query<(Entity, &mut CreatureBlueprintComponent, Option<&Children>, Option<&mut CreatureVisualRig>)>,
) {
    for (root_entity, mut bp_comp, children, existing_rig) in &mut query {
        let digest = bp_comp.blueprint.digest();
        let needs_rebuild = bp_comp.dirty || existing_rig.as_ref().is_none_or(|rig| rig.last_digest != digest);

        if !needs_rebuild {
            continue;
        }
        bp_comp.dirty = false;

        // Despawn previous generated children cleanly.
        if let Some(children) = children {
            for child in children.iter() {
                commands.entity(child).despawn();
            }
        }

        let bp = &bp_comp.blueprint;
        let sdf = SpineSdf::from_blueprint(bp);
        let body_handle = cache.get_or_bake_body(bp, config.mesh_config, &mut meshes);

        let coat_mat = create_surface_material(&bp.coat, &tex_lib, &mut surface_materials);

        // Compute up to 8 prioritized torso-space face-feature fur clearance spheres
        // (1: mouths, 2: noses, 3: torso-anchored eyes) so volumetric fur smoothly parts
        // around facial features without ever starving the mouth or burying eyes/noses.
        let mut face_clearance = [Vec4::ZERO; 8];
        let mut fc_idx = 0usize;
        let mut push_clearance = |att: &creature_forge_core::ModularAttachment, base_r: f32, min_r: f32, max_r: f32| {
            if matches!(att.anchor, AttachmentAnchor::LimbJoint { .. }) {
                return;
            }
            let mean_s = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
            let clear_r = (base_r * mean_s).clamp(min_r, max_r);
            for pt in sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale) {
                if fc_idx < face_clearance.len() {
                    face_clearance[fc_idx] = Vec4::new(pt.position[0], pt.position[1], pt.position[2], clear_r);
                    fc_idx += 1;
                }
            }
        };
        for att in bp.attachments.iter().filter(|a| a.role == PartRole::Mouth) {
            push_clearance(att, 0.075, 0.044, 0.15);
        }
        for att in bp.attachments.iter().filter(|a| a.part_id.starts_with("nose-")) {
            push_clearance(att, 0.044, 0.026, 0.085);
        }
        for att in bp.attachments.iter().filter(|a| a.role == PartRole::VisionOrgan) {
            push_clearance(att, 0.052, 0.028, 0.105);
        }
        let fur_shell_mat = create_fur_shell_material(&bp.coat, face_clearance, &tex_lib, &mut fur_materials);
        // Separate zero-clearance shell material for limbs, ears & wings (independent local spaces).
        let part_fur_shell_mat = create_fur_shell_material(&bp.coat, [Vec4::ZERO; 8], &tex_lib, &mut fur_materials);

        let visual_root = commands
            .spawn((Name::new("CreatureVisualRoot"), Transform::default(), Visibility::default(), ChildOf(root_entity)))
            .id();

        let body_entity = commands
            .spawn((
                Name::new("CreatureBodyMesh"),
                CreatureBodyMesh,
                Mesh3d(body_handle.clone()),
                MeshMaterial3d(coat_mat.clone()),
                Transform::default(),
                ChildOf(visual_root),
            ))
            .id();

        // Volumetric fur/feather shells share the exact same mesh & material handles (zero extra VRAM).
        if let Some(shell_mat) = &fur_shell_mat {
            spawn_fur_shells(
                &mut commands,
                visual_root,
                &body_handle,
                shell_mat,
                Transform::default(),
                FUR_SHELL_LAYERS,
            );
        }

        let initial_pose = solve_creature_pose(bp, AnimationActivity::Idle, 0.0, 0.0, 0.0);
        let mut limb_entities = Vec::new();
        let mut limb_mounted_parts = Vec::new();

        for att in &bp.attachments {
            if let Some(chain) = &att.limb_chain {
                let radius_scale = ((att.scale[0] + att.scale[1] + att.scale[2]) / 3.0).max(0.15);
                let is_slime_limb = att.part_id.starts_with("slime-");
                let is_keratin_limb = matches!(att.part_id.as_str(), "arm-pincer" | "leg-insect" | "tail-club");
                let skip_fur_limb =
                    is_slime_limb || is_keratin_limb || matches!(att.part_id.as_str(), "tail-fin" | "arm-flipper");

                for solved in initial_pose.limbs.iter().filter(|l| l.attachment_id == att.id) {
                    let baked = bake_limb_chain_mesh(&solved.joints, chain, radius_scale, &bp.coat);
                    let handle = meshes.add(baked_mesh_to_bevy_mesh(&baked));
                    let limb_ent = if is_slime_limb {
                        commands
                            .spawn((
                                Name::new(format!("LimbSlime_{}_{}", att.id, solved.mirrored)),
                                CreatureAttachmentMesh { attachment_id: att.id, mirrored: solved.mirrored },
                                Mesh3d(handle.clone()),
                                MeshMaterial3d(tex_lib.slime_gloss_material.clone()),
                                Transform::default(),
                                ChildOf(visual_root),
                            ))
                            .id()
                    } else if is_keratin_limb {
                        commands
                            .spawn((
                                Name::new(format!("LimbKeratin_{}_{}", att.id, solved.mirrored)),
                                CreatureAttachmentMesh { attachment_id: att.id, mirrored: solved.mirrored },
                                Mesh3d(handle.clone()),
                                MeshMaterial3d(tex_lib.keratin_material.clone()),
                                Transform::default(),
                                ChildOf(visual_root),
                            ))
                            .id()
                    } else {
                        commands
                            .spawn((
                                Name::new(format!("Limb_{}_{}", att.id, solved.mirrored)),
                                CreatureAttachmentMesh { attachment_id: att.id, mirrored: solved.mirrored },
                                Mesh3d(handle.clone()),
                                MeshMaterial3d(coat_mat.clone()),
                                Transform::default(),
                                ChildOf(visual_root),
                            ))
                            .id()
                    };

                    // Add lighter 6-layer fur shells on furry limbs & tails (reuses the same limb Mesh handle
                    // so updating the limb mesh automatically animates all its fur shells too!).
                    if !skip_fur_limb {
                        if let Some(shell_mat) = &part_fur_shell_mat {
                            spawn_fur_shells(
                                &mut commands,
                                visual_root,
                                &handle,
                                shell_mat,
                                Transform::default(),
                                FUR_SHELL_LAYERS / 2,
                            );
                        }
                    }
                    limb_entities.push((att.id, solved.mirrored, limb_ent, handle));
                }
            } else {
                let external_glb = registry.catalog.get(&att.part_id).and_then(|d| d.external_asset.clone());
                let is_limb_mounted = matches!(att.anchor, AttachmentAnchor::LimbJoint { .. });
                let resolved_points: Vec<([f32; 3], [f32; 3], bool)> = if is_limb_mounted {
                    resolve_limb_joint_points(bp, &initial_pose, &att.anchor, att.symmetry)
                        .into_iter()
                        .map(|p| (p.position, p.normal, p.mirrored))
                        .collect()
                } else {
                    sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale)
                        .into_iter()
                        .map(|p| (p.position, p.normal, p.mirrored))
                        .collect()
                };
                let is_gloss_eye = att.role == PartRole::VisionOrgan;
                let is_slime = att.part_id.starts_with("slime-");
                let is_glow = att.part_id == "glow-bulb";
                let is_keratin = att.part_id.starts_with("horn-")
                    || att.part_id.starts_with("shell-")
                    || att.part_id.starts_with("armor-")
                    || matches!(
                        att.part_id.as_str(),
                        "mouth-beak" | "mouth-mandibles" | "crest-dorsal" | "foot-hoof" | "foot-talon"
                    );
                let is_wet_snout =
                    matches!(att.part_id.as_str(), "mouth-grazer" | "mouth-fangs" | "nose-button" | "nose-pig");
                let is_furry_part = matches!(
                    att.part_id.as_str(),
                    "mouth-snout"
                        | "ear-pointed"
                        | "ear-floppy"
                        | "ear-round"
                        | "ear-fennec"
                        | "ear-tuft"
                        | "wing-feathered"
                );

                for (pos, normal, mirrored) in resolved_points {
                    let tf = attachment_transform(pos, normal, mirrored, att.rotation_xyz, att.scale);

                    let spawned_ent = if let Some(glb_path) = &external_glb {
                        commands
                            .spawn((
                                Name::new(format!("GlbPart_{}_{}", att.part_id, mirrored)),
                                CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(glb_path.clone()))),
                                tf,
                                ChildOf(visual_root),
                            ))
                            .id()
                    } else {
                        let part_handle =
                            cache.get_or_bake_part(&att.part_id, att.role, mirrored, &bp.coat, &mut meshes);
                        if is_gloss_eye {
                            let eye = commands
                                .spawn((
                                    Name::new(format!("Eye_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(tex_lib.eye_gloss_material.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id();
                            if matches!(att.part_id.as_str(), "eye-round" | "eye-wide" | "eye-cyclops" | "eye-slit") {
                                commands.entity(eye).insert(Eyelids {
                                    owner: root_entity,
                                    open: part_handle,
                                    moving: None,
                                    step: 0,
                                });
                            }
                            eye
                        } else if is_slime {
                            commands
                                .spawn((
                                    Name::new(format!("Slime_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(tex_lib.slime_gloss_material.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id()
                        } else if is_glow {
                            commands
                                .spawn((
                                    Name::new(format!("Glow_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(tex_lib.glow_bulb_material.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id()
                        } else if is_keratin {
                            commands
                                .spawn((
                                    Name::new(format!("Keratin_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(tex_lib.keratin_material.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id()
                        } else if is_wet_snout {
                            commands
                                .spawn((
                                    Name::new(format!("Snout_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(tex_lib.wet_nose_material.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id()
                        } else {
                            let ent = commands
                                .spawn((
                                    Name::new(format!("Part_{}_{}", att.part_id, mirrored)),
                                    CreatureAttachmentMesh { attachment_id: att.id, mirrored },
                                    Mesh3d(part_handle.clone()),
                                    MeshMaterial3d(coat_mat.clone()),
                                    tf,
                                    ChildOf(visual_root),
                                ))
                                .id();
                            if is_furry_part && !is_limb_mounted {
                                if let Some(shell_mat) = &part_fur_shell_mat {
                                    spawn_fur_shells(
                                        &mut commands,
                                        visual_root,
                                        &part_handle,
                                        shell_mat,
                                        tf,
                                        FUR_SHELL_LAYERS / 2,
                                    );
                                }
                            }
                            ent
                        }
                    };
                    if is_limb_mounted {
                        limb_mounted_parts.push((att.id, mirrored, spawned_ent));
                    }
                }
            }
        }

        let rig = CreatureVisualRig {
            last_digest: digest,
            body_entity: Some(body_entity),
            limb_entities,
            limb_mounted_parts,
        };
        if let Some(mut existing) = existing_rig {
            *existing = rig;
        } else {
            commands.entity(root_entity).insert(rig);
        }
    }
}

fn spawn_fur_shells(
    commands: &mut Commands,
    parent: Entity,
    mesh: &Handle<Mesh>,
    shell_mat: &Handle<CreatureFurShellMaterial>,
    transform: Transform,
    layer_count: u32,
) {
    let step = (FUR_SHELL_LAYERS / layer_count.max(1)).max(1);
    let mut layer = step;
    while layer <= FUR_SHELL_LAYERS {
        commands.spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(shell_mat.clone()),
            MeshTag(layer),
            NotShadowCaster,
            transform,
            ChildOf(parent),
        ));
        layer += step;
    }
}

pub(crate) fn visual_transform(
    driver: &CreatureAnimationDriver,
    pose: &creature_forge_core::SolvedCreaturePose,
) -> Transform {
    let s = driver.visual_scale.clamp(0.35, 1.6);
    let breath_y = (driver.time_sec * 2.2).sin() * 0.008 * s;
    let [x, y, z] = pose.root_rotation_xyz;
    Transform {
        translation: Vec3::Y * (pose.root_y_offset * s + breath_y),
        rotation: Quat::from_rotation_y(driver.turntable_yaw) * Quat::from_euler(EulerRot::XYZ, x, y, z),
        scale: Vec3::splat(s),
    }
}

fn animate_creatures(
    time: Res<Time>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut roots: Query<(&CreatureBlueprintComponent, &mut CreatureAnimationDriver, &CreatureVisualRig, &Children)>,
    mut transforms: Query<&mut Transform>,
) {
    let dt = time.delta_secs().min(0.05);

    for (bp_comp, mut driver, rig, children) in &mut roots {
        if !driver.paused {
            driver.time_sec += dt;
            if driver.turntable_spin_rad_per_sec.abs() > 1.0e-5 {
                driver.turntable_yaw =
                    (driver.turntable_yaw + driver.turntable_spin_rad_per_sec * dt) % std::f32::consts::TAU;
            }
        }
        let pose =
            solve_creature_pose(&bp_comp.blueprint, driver.activity, driver.time_sec, driver.speed, driver.ground_y);

        // Apply root ground clearance, life-stage scale & gentle body tilt to the visual root child.
        if let Some(&visual_root) = children.first() {
            if let Ok(mut tf) = transforms.get_mut(visual_root) {
                *tf = visual_transform(&driver, &pose);
            }
        }

        // Update shared limb mesh handles in place so both the limb AND its fur shells animate together.
        for (att_id, mirrored, _limb_ent, mesh_handle) in &rig.limb_entities {
            let Some(att) = bp_comp.blueprint.attachments.iter().find(|a| a.id == *att_id) else {
                continue;
            };
            let Some(chain) = &att.limb_chain else {
                continue;
            };
            let Some(solved) = pose.limbs.iter().find(|l| l.attachment_id == *att_id && l.mirrored == *mirrored) else {
                continue;
            };
            if let Some(existing_mesh) = meshes.get_mut(mesh_handle) {
                let radius_scale = ((att.scale[0] + att.scale[1] + att.scale[2]) / 3.0).max(0.15);
                let baked = bake_limb_chain_mesh(&solved.joints, chain, radius_scale, &bp_comp.blueprint.coat);
                *existing_mesh = baked_mesh_to_bevy_mesh(&baked);
            }
        }

        // Keep parts attached onto limb segments (`AttachmentAnchor::LimbJoint`) tracking live IK!
        for &(att_id, mirrored, part_ent) in &rig.limb_mounted_parts {
            let Some(att) = bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id) else {
                continue;
            };
            let pts = resolve_limb_joint_points(&bp_comp.blueprint, &pose, &att.anchor, att.symmetry);
            if let Some(pt) = pts.into_iter().find(|p| p.mirrored == mirrored) {
                if let Ok(mut tf) = transforms.get_mut(part_ent) {
                    *tf = attachment_transform(pt.position, pt.normal, pt.mirrored, att.rotation_xyz, att.scale);
                }
            }
        }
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

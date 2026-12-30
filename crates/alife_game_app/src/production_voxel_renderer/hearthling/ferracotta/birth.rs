//! The painted ball is pulled around the infant's own rig. Only a thin
//! outer layer spins off, while the whole creature keeps its solid volume.
mod slip;
use super::*;
use crate::production_voxel_renderer::live_food_projection::CLAY_RADIUS;
use bevy::mesh::VertexAttributeValues;
use bevy_ferracotta::runtime::EyelidClosure;
use bevy_ferracotta::{ferracotta_core::PartRole, CreatureAttachmentMesh, CreatureVisualRig};

const DURATION: f32 = 8.2;
const BASE_END: f32 = 5.58;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct Awakening;

#[derive(Resource)]
pub(in crate::production_voxel_renderer) struct Clay {
    pub ball: Handle<Mesh>,
    pub surface: Handle<bevy_ferracotta::CreatureSurfaceMaterial>,
    wet: Handle<StandardMaterial>,
}

pub(super) fn install(app: &mut App) {
    let world = app.world_mut();
    let mut mesh = Sphere::new(CLAY_RADIUS).mesh().ico(15).expect("fixed clay detail");
    let fallback = LinearRgba::from(Color::srgb(0.78, 0.365, 0.19)).to_f32_array();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![fallback; mesh.count_vertices()]);
    let ball = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let wet = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        perceptual_roughness: 0.23,
        reflectance: 0.44,
        ..default()
    });
    app.insert_resource(Clay { ball, surface: default(), wet })
        .add_systems(Startup, fire_surface)
        // The desktop worker takes the world between Update and PostUpdate.
        // Paint new care objects after projection while their forms are still available.
        .add_systems(Update, update_balls.in_set(ProductionVoxelPresentationSet::ProceduralAnimation))
        .add_systems(PostUpdate, restore_pose.before(FerracottaPresentation))
        .add_systems(
            PostUpdate,
            unfold.in_set(Awakening).after(FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
        );
}

// Ferracotta creates its triplanar texture library during PreStartup.
// The waiting ball, kiln preview and deforming pedestal share one material.
fn fire_surface(
    mut clay: ResMut<Clay>,
    textures: Res<bevy_ferracotta::CreatureTextureLibrary>,
    mut materials: ResMut<Assets<bevy_ferracotta::CreatureSurfaceMaterial>>,
) {
    use bevy_ferracotta::ferracotta_core::{CoatAppearance, SurfaceTexture};
    let coat = CoatAppearance { surface: SurfaceTexture::Terracotta, ..default() };
    clay.surface = bevy_ferracotta::textures::create_surface_material(&coat, &textures, &mut materials);
}

// The world replaces the shared blueprint on acceptance, including when
// paused. Each waiting ball holds only its own last projected design.
#[derive(Component)]
pub(in crate::production_voxel_renderer) struct Ball {
    id: WorldEntityId,
    shown: Option<Arc<CreatureBlueprint>>,
}

impl Ball {
    pub(in crate::production_voxel_renderer) fn new(id: WorldEntityId) -> Self {
        Self { id, shown: None }
    }

    pub(super) fn repaint(&mut self, form: &Arc<CreatureBlueprint>, mesh: &mut Mesh3d, assets: &mut Assets<Mesh>) {
        if self.shown.as_ref().is_some_and(|last| Arc::ptr_eq(last, form)) {
            return;
        }
        let baby = form.variants.as_ref().map_or(form.as_ref(), |v| v.baby.as_ref());
        if let Some((surface, _, _)) = painted_clay(baby, 1.) {
            mesh.0 = assets.add(surface);
            self.shown = Some(form.clone());
        }
    }
}

fn update_balls(
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    library: Option<Res<Wardrobe>>,
    mut balls: Query<(&mut Ball, &mut Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Some(runtime) = runtime else { return };
    let Some(state) = runtime.runtime.world().island_dressing_state() else { return };
    for (mut ball, mut mesh) in &mut balls {
        let Some(egg) = state.eggs.get(&ball.id.raw()) else { continue };
        if let Some(form) = egg.form.as_ref().or_else(|| library.as_ref().map(|l| &l.0[0].adult)) {
            ball.repaint(form, &mut mesh, &mut meshes);
        }
    }
}

fn lump(dir: Vec3) -> Vec3 {
    let v = dir * CLAY_RADIUS;
    let ripple = (v.y * 71. + v.x * 6. + (v.z * 17.).sin()).sin();
    v * (1. + 0.005 * ripple)
}

#[cfg(test)]
pub(in crate::production_voxel_renderer) fn check_held_clay(family: &CreatureBlueprint, mesh: &Mesh) {
    let baby = family.variants.as_ref().map_or(family, |v| v.baby.as_ref());
    let (expected, _, _) = painted_clay(baby, 1.).expect("paintable Studio ball");
    fn positions(m: &Mesh) -> &[[f32; 3]] {
        m.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap()
    }
    fn colors(m: &Mesh) -> &[[f32; 4]] {
        let Some(VertexAttributeValues::Float32x4(v)) = m.attribute(Mesh::ATTRIBUTE_COLOR) else {
            panic!("missing clay pigment");
        };
        v
    }
    assert!(positions(mesh) == positions(&expected), "held ball still has the wrong surface");
    assert!(colors(mesh) == colors(&expected), "held ball does not show the saved pigment");
    eprintln!("Verified Studio clay surface and pigment at {} vertices", mesh.count_vertices());
}

#[derive(Component)]
pub(super) struct Birth {
    clay: Option<Entity>,
    wheel: slip::Wheel,
    wet: Option<(Entity, Handle<Mesh>)>,
    pivot: Option<Entity>,
    mesh: Handle<Mesh>,
    points: Vec<Vec3>,
    slip: Vec<Slip>,
    posed: Vec<(Entity, Transform)>,
    center: Vec3,
    seconds: f32,
    started_paused: bool,
}

struct Slip {
    ray: Vec3,
    pigment: [f32; 4],
    angle: f32,
}

#[cfg(test)]
pub(in crate::production_voxel_renderer) fn review_clock(world: &mut World) -> Option<f32> {
    world.query::<&Birth>().iter(world).next().map(|b| b.seconds)
}

fn imported_pigment(baby: &CreatureBlueprint, origin: Vec3, positions: &[[f32; 3]]) -> Vec<[f32; 4]> {
    use bevy_ferracotta::ferracotta_core::mesher::bake_body_mesh;
    type Sample = (Vec3, [f32; 4]);
    // A flat k-d tree avoids a full scan of a high-poly import for every ray.
    fn partition(points: &mut [Sample], axis: usize) {
        if points.len() < 2 {
            return;
        }
        let (l, _, r) = points.select_nth_unstable_by(points.len() / 2, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        partition(l, (axis + 1) % 3);
        partition(r, (axis + 1) % 3);
    }
    fn nearest(points: &[Sample], ray: Vec3, axis: usize, best: &mut (f32, [f32; 4])) {
        if points.is_empty() {
            return;
        }
        let (left, rest) = points.split_at(points.len() / 2);
        let ((p, color), right) = rest.split_first().unwrap();
        let dist = p.distance_squared(ray);
        if dist < best.0 {
            *best = (dist, *color);
        }
        let delta = ray[axis] - p[axis];
        let (near, far) = if delta < 0. { (left, right) } else { (right, left) };
        nearest(near, ray, (axis + 1) % 3, best);
        if delta * delta < best.0 {
            nearest(far, ray, (axis + 1) % 3, best);
        }
    }
    let body = bake_body_mesh(baby, default());
    let direction = |p: &[f32; 3]| (Vec3::from(*p) - origin).normalize_or(Vec3::Y);
    let mut samples: Vec<_> = body.positions.iter().map(direction).zip(body.colors).collect();
    partition(&mut samples, 0);
    positions
        .iter()
        .map(|p| {
            let mut best = (f32::INFINITY, [1.; 4]);
            nearest(&samples, direction(p), 0, &mut best);
            best.1
        })
        .collect()
}

fn painted_clay(baby: &CreatureBlueprint, scale: f32) -> Option<(Mesh, Vec<Vec3>, Vec3)> {
    use bevy_ferracotta::ferracotta_core::mesher::{apply_mask, mask_patches};
    // Keep a closed, regular sphere throughout. Project its rays to the
    // baby's actual torso once, avoiding folded faces at narrow necks.
    let sdf = SpineSdf::from_blueprint(baby);
    let node = sdf.nodes().get(sdf.nodes().len() / 2)?;
    let origin = Vec3::from(node.position);
    let (lo, hi) = sdf.bounds();
    let span = Vec3::from(hi).distance(Vec3::from(lo));
    let orient = Vec3::new(-1., 1., -1.) * scale;
    let center = origin * orient;
    let mut mesh = Sphere::new(1.).mesh().ico(22).expect("fixed clay detail");
    let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) else {
        return None;
    };
    let mut samples = bevy_ferracotta::ferracotta_core::mesher::BakedMesh::empty();
    let points = vertices
        .iter_mut()
        .map(|vertex| {
            let v = *vertex;
            *vertex = lump(Vec3::from(v)).to_array();
            let ray = Vec3::from(v) * Vec3::new(-1., 1., -1.);
            let (mut inside, mut outside) = (0., span);
            for _ in 0..12 {
                let mid = (inside + outside) * 0.5;
                if sdf.eval((origin + ray * mid).to_array()) < 0. {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            let point = origin + ray * inside;
            samples.positions.push(point.to_array());
            point * orient
        })
        .collect::<Vec<_>>();
    if baby.design.source.is_some() {
        // Imported vertex colors and region paint live on the original topology.
        // Project the finished surface by direction, never by vertex index.
        samples.colors = imported_pigment(baby, origin, &samples.positions);
    } else {
        for &p in &samples.positions {
            let normal = sdf.normal(p);
            let u = sdf.sample(p).spine_u;
            samples.normals.push(normal);
            samples.uvs.push([0., u]);
            samples.colors.push(baby.design.style.color(&baby.coat, p, normal, u));
        }
        apply_mask(&mask_patches(baby, &sdf), &baby.coat, &mut samples);
        baby.design.apply_paint(&mut samples);
    }
    let colors: Vec<_> = samples
        .colors
        .into_iter()
        .map(|[r, g, b, a]| LinearRgba::from(Color::srgba(r, g, b, a)).to_f32_array())
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.compute_area_weighted_normals();
    Some((mesh, points, center))
}

pub(in crate::production_voxel_renderer) fn start(world: &mut World, root: Entity) {
    let Some(clay) = world.get_resource::<Clay>() else { return };
    let Some(dressed) = world.get::<Dressed>(root) else { return };
    let baby = dressed.family.form(Form::Baby);
    let Some((mut mesh, points, center)) = painted_clay(&baby, dressed.family.scale) else { return };
    let started_paused = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.settings.paused);
    let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR) else { return };
    let slip: Vec<_> = points
        .iter()
        .zip(colors)
        .map(|(p, &pigment)| {
            let ray = (*p - center).normalize_or(Vec3::Y);
            Slip { ray, pigment, angle: ray.x.atan2(ray.z) }
        })
        .collect();
    let mut birth = Birth {
        clay: None,
        wheel: slip::Wheel::measure(&points, &slip),
        wet: None,
        pivot: None,
        mesh: default(),
        points,
        slip,
        posed: vec![],
        center,
        started_paused,
        seconds: 0.,
    };
    birth.reshape(&mut mesh, 0.);
    let material = clay.surface.clone();
    birth.mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    birth.clay = Some(
        world
            .spawn((
                ChildOf(root),
                Mesh3d(birth.mesh.clone()),
                MeshMaterial3d(material),
                Transform::default(),
                bevy::camera::visibility::NoFrustumCulling,
            ))
            .id(),
    );
    world.entity_mut(root).insert((birth, EyelidClosure(1.)));
}

fn ease(a: f32, b: f32, t: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn pulse(a: f32, b: f32, t: f32) -> f32 {
    (std::f32::consts::PI * ease(a, b, t)).sin().max(0.)
}

// Seconds from first motion. The core stays at full size while the slip
// turns, then inhales, looks about and returns to its ordinary animator.
fn first_breath(t: f32) -> Transform {
    let broad = ease(0.91, 2.02, t);
    let tall = ease(1.04, 2.27, t);
    let inhale = 0.065 * pulse(1.43, 2.51, t) - 0.036 * pulse(2.25, 2.92, t) + 0.022 * pulse(3.02, 4.27, t)
        - 0.018 * pulse(4.20, 5.24, t)
        + 0.061 * pulse(5.17, 6.33, t)
        - 0.044 * pulse(6.14, 6.81, t)
        + 0.045 * pulse(6.67, 7.59, t)
        - 0.014 * pulse(7.38, DURATION, t);
    let side = broad * (1. - 0.46 * inhale);
    Transform {
        scale: Vec3::new(side, tall * (1. + inhale), side).max(Vec3::splat(0.001)),
        translation: Vec3::Y * 0.21 * (1. - ease(1.08, 2.24, t)),
        rotation: Quat::from_euler(
            EulerRot::YXZ,
            0.42 * (1. - ease(1.30, 2.72, t)) - 0.15 * pulse(2.63, 3.93, t) + 0.18 * pulse(3.52, 5.64, t)
                - 0.13 * pulse(6.55, 7.71, t)
                + 0.074 * pulse(7.48, DURATION, t),
            0.23 * (1. - ease(1.51, 2.76, t)) + 0.085 * pulse(2.93, 5.92, t) - 0.09 * pulse(5.51, 6.57, t)
                + 0.063 * pulse(6.42, 7.09, t)
                - 0.055 * pulse(6.85, 7.83, t),
            0.081 * pulse(1.25, 2.42, t) - 0.065 * pulse(2.24, 3.32, t) + 0.044 * pulse(3.02, 4.70, t)
                - 0.039 * pulse(4.65, 5.94, t)
                + 0.052 * pulse(6.74, 7.80, t),
        ),
    }
}

impl Birth {
    pub(super) fn framing(&self) -> (f32, Vec3, Vec2, f32) {
        (self.seconds, self.wheel.center, self.wheel.half, self.wheel.height)
    }

    fn reshape(&self, mesh: &mut Mesh, t: f32) {
        let press = 0.074 * pulse(0.08, 0.85, t) + 0.15 * pulse(0.71, 1.53, t);
        let fold = pulse(0.12, 2.05, t);
        let pull = pulse(0.91, 2.52, t);
        let ribs = 1. + 0.53 * press;
        let pose = first_breath(t);
        let wheel = &self.wheel;
        let (base_height, sink) = wheel.support(t);
        let base_radius = wheel.half * 0.58 + Vec2::splat(0.112);
        let sway = 0.074 * pulse(0.23, 0.98, t) - 0.092 * pulse(0.88, 1.92, t);
        let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) else {
            return;
        };
        for ((point, &target), s) in vertices.iter_mut().zip(&self.points).zip(&self.slip) {
            let ray = s.ray;
            let belt = 1. - ray.y * ray.y;
            // Uneven finger-width indentations. Push some material up and
            // some out around each dent, leaving the underside in contact.
            let wave = (ray.y * 10. + 2. * s.angle - 5.2 * t).sin() * belt;
            let groove = ((ray.y + 0.09 * ray.x + 0.12 * ray.z) * 9. + 2.6 * t).sin();
            let twist = (s.angle * 3. - t * 5.2 + ray.y * 6.4).sin() * belt;
            let dent = ray.dot(Vec3::new((t * 3.).sin() * 0.78, 0.62, (t * 3.).cos() * 0.78)).max(0.).powi(12);
            let shape = fold * (0.077 * groove + 0.052 * wave + 0.065 * twist - 0.19 * dent);
            let mut clay = (lump(ray) + Vec3::Y * CLAY_RADIUS) * Vec3::new(ribs, 1. - press, ribs);
            let flare = 1. + shape - 0.19 * pull * ease(-0.58, 0.63, ray.y);
            clay.x *= flare;
            clay.z *= flare;
            clay.y *= 1. + 0.28 * pull + fold * (0.048 * wave - 0.096 * dent);
            clay = Quat::from_rotation_y(fold * (0.21 + 0.48 * ray.y) + pull * 0.12) * clay;
            clay.x += clay.y * sway;

            // Draw up the crown first. The upper coating is progressively
            // tucked under the skin, retaining a solid pedestal at the feet.
            let rise = ease(1.20, 2.07, t + 0.18 * ray.y + 0.054 * wave + 0.033 * ray.z);
            let release = ease(1.68, 2.45, t + 0.14 * ray.y + 0.048 * twist);
            let wrap = pose.transform_point(target.lerp(self.center, 0.13) + ray * (0.035 * pull));
            let mut base = Vec3::new(ray.x * base_radius.x, (ray.y + 1.) * 0.5 * base_height, ray.z * base_radius.y);
            // Set the underside on the wheel and spread it into the pool.
            base.y *= ease(-1., 0.14, ray.y);
            let belly = 1. + 0.015 * wave + 0.036 * twist - 0.12 * ray.y;
            base.x *= belly;
            base.z *= belly;
            base *= Vec3::new(1. - sink * sink, 1. - sink, 1. - sink * sink);
            base += Vec3::new(wheel.center.x, 0., wheel.center.z);
            let top = ease(-0.22, 0.66, ray.y) * (1. - release);
            let lifted = base.lerp(wrap, top);
            *point = clay.lerp(lifted, rise).to_array();
        }
        mesh.compute_area_weighted_normals();
    }

    fn update_slip(&mut self, owner: Entity, clay: &Clay, commands: &mut Commands, meshes: &mut Assets<Mesh>, t: f32) {
        if !(slip::START..slip::END).contains(&t) {
            if let Some((entity, _)) = self.wet.take() {
                commands.entity(entity).despawn();
            }
            return;
        }
        let surface = self.wheel.surface(t);
        if let Some((_, handle)) = &self.wet {
            if let Some(mut mesh) = meshes.get_mut(handle) {
                *mesh = surface;
            }
        } else {
            let handle = meshes.add(surface);
            let entity = commands
                .spawn((
                    ChildOf(owner),
                    Mesh3d(handle.clone()),
                    MeshMaterial3d(clay.wet.clone()),
                    Transform::default(),
                    bevy::camera::visibility::NoFrustumCulling,
                ))
                .id();
            self.wet = Some((entity, handle));
        }
    }
}

// Restore before Ferracotta runs. In particular, a distant rig may reuse its
// previous pose for several frames. Never integrate a fold into the next one.
fn restore_pose(mut actors: Query<&mut Birth>, mut transforms: Query<&mut Transform>) {
    for mut birth in &mut actors {
        for (e, original) in birth.posed.drain(..) {
            if let Ok(mut tf) = transforms.get_mut(e) {
                *tf = original;
            }
        }
    }
}

fn emerge(tf: &mut Transform, role: PartRole, anchor: Vec3, side: f32, t: f32) {
    let u = t + 0.078 * side;
    let (size, swing) = match role {
        PartRole::LocomotionLimb => {
            (ease(3.32, 4.86, u), 0.19 * (1. - ease(4.04, 5.04, u)) - 0.051 * pulse(4.74, 5.44, u))
        }
        PartRole::ManipulatorLimb => (
            ease(1.74, 2.79, u),
            0.77 * (1. - ease(2.32, 3.32, u)) + 0.32 * pulse(2.85, 4.93, u) + 0.22 * pulse(4.54, 5.98, u),
        ),
        PartRole::Tail | PartRole::WingOrFin => (ease(4.36, 5.87, u), -0.74 * pulse(4.12, 6.05, u)),
        PartRole::HearingOrgan => (
            0.18 * ease(2.46, 3.16, u) + 0.82 * ease(5.64, 6.30, u) + 0.082 * pulse(6.06, 6.41, u),
            -0.89 * (1. - ease(5.74, 6.19, u)) + 0.23 * pulse(6.05, 6.44, u) - 0.102 * pulse(6.37, 6.78, u),
        ),
        PartRole::VisionOrgan => (0.84 * ease(1.84, 2.58, t) + 0.16 * ease(5.29, 5.98, t), 0.),
        PartRole::Mouth | PartRole::ChemicalSensor => (0.87 * ease(1.78, 2.52, t) + 0.13 * ease(4.85, 5.68, t), 0.),
        PartRole::ArmorOrOrnament => (ease(5.08, 6.18, u), 0.),
    };
    let size = size.max(0.001);
    let turn = Quat::from_rotation_z(side * swing);
    tf.translation = anchor + turn * ((tf.translation - anchor) * size);
    tf.rotation = turn * tf.rotation;
    tf.scale *= size;
}

// Fold every mounted part around the same joint as its parent. A claw
// painted onto a custom wing must travel with the wing from its first frame.
fn open_parts(
    birth: &mut Birth,
    skin: &Skin,
    rig: &CreatureVisualRig,
    children: &Query<&Children>,
    parts: &Query<(&CreatureAttachmentMesh, Has<bevy::mesh::skinning::SkinnedMesh>)>,
    transforms: &mut Query<&mut Transform>,
    t: f32,
) {
    use bevy_ferracotta::ferracotta_core::AttachmentAnchor;
    let Ok(entities) = children.get(rig.root) else { return };
    let attachments = &skin.blueprint.attachments;
    for e in entities.iter() {
        let Ok((piece, skinned)) = parts.get(e) else { continue };
        let Some(mut root) = attachments.iter().find(|a| a.id == piece.attachment_id) else { continue };
        let mut mirrored = piece.mirrored;
        for _ in 0..attachments.len() {
            let (id, other_side) = match root.anchor {
                AttachmentAnchor::PartSurface { parent_attachment_id, parent_mirrored, .. }
                | AttachmentAnchor::LimbJoint { parent_attachment_id, parent_mirrored, .. } => {
                    (parent_attachment_id, parent_mirrored)
                }
                _ => break,
            };
            if matches!(root.symmetry, bevy_ferracotta::ferracotta_core::SymmetryMode::Single) {
                mirrored = other_side;
            }
            let Some(parent) = attachments.iter().find(|a| a.id == id) else { break };
            root = parent;
        }
        let mut anchor = rig
            .last_pose
            .as_ref()
            .and_then(|pose| pose.limbs.iter().find(|l| l.attachment_id == root.id && l.mirrored == mirrored))
            .and_then(|l| l.joints.first())
            .copied()
            .map(Vec3::from);
        if skinned && anchor.is_none() {
            // Welded regions share the body's skeleton.
            continue;
        }
        if anchor.is_none() && root.id != piece.attachment_id {
            anchor = entities
                .iter()
                .find(|&e| parts.get(e).is_ok_and(|(p, _)| p.attachment_id == root.id && p.mirrored == mirrored))
                .and_then(|p| {
                    birth
                        .posed
                        .iter()
                        .find(|(e, _)| *e == p)
                        .map(|(_, tf)| tf.translation)
                        .or_else(|| transforms.get(p).ok().map(|tf| tf.translation))
                });
        }
        if let Ok(mut tf) = transforms.get_mut(e) {
            let side = if mirrored { -1. } else { 1. };
            birth.posed.push((e, *tf));
            let anchor = anchor.unwrap_or(tf.translation);
            emerge(&mut tf, root.role, anchor, side, t);
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "Bevy injects the independent birth system resources and queries")]
fn unfold(
    mut commands: Commands,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    clay: Res<Clay>,
    mut actors: Query<(Entity, &mut Birth, &Skin, &CreatureVisualRig, &mut EyelidClosure)>,
    children: Query<&Children>,
    parts: Query<(&CreatureAttachmentMesh, Has<bevy::mesh::skinning::SkinnedMesh>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut transforms: Query<&mut Transform>,
) {
    for (owner, mut birth, skin, rig, mut lids) in &mut actors {
        if birth.started_paused || !ux.as_ref().is_some_and(|u| u.settings.paused) {
            birth.seconds += time.delta_secs().min(0.1);
        }
        let t = birth.seconds.clamp(0., DURATION);
        let pivot = *birth.pivot.get_or_insert_with(|| {
            let pivot = commands.spawn((first_breath(t), Visibility::Inherited, ChildOf(owner))).id();
            commands.entity(rig.root).insert(ChildOf(pivot));
            pivot
        });
        if t < BASE_END {
            if let Some(mut mesh) = meshes.get_mut(&birth.mesh) {
                birth.reshape(&mut mesh, t)
            }
        } else if let Some(clay) = birth.clay.take() {
            commands.entity(clay).despawn();
        }
        birth.update_slip(owner, &clay, &mut commands, &mut meshes, t);
        if let Ok(mut pose) = transforms.get_mut(pivot) {
            *pose = first_breath(t);
        }
        if t < 6.91 {
            open_parts(&mut birth, skin, rig, &children, &parts, &mut transforms, t);
        }
        lids.0 = 1. - ease(6.44, 6.88, t) + 0.91 * pulse(7.29, 7.61, t);
        if t >= DURATION {
            commands.entity(rig.root).insert(ChildOf(owner));
            commands.entity(pivot).despawn();
            commands.entity(owner).remove::<(Birth, EyelidClosure)>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::view::screenshot::{save_to_disk, ScreenshotCaptured};

    #[test]
    fn solid_through_the_spin_and_gently_settled_at_the_end() {
        for i in 90..=150 {
            let pose = first_breath(i as f32 / 30.);
            assert!(pose.scale.min_element() > 0.94);
            assert!(pose.translation.abs().max_element() < 1e-5);
            assert!((pose.scale.element_product() - 1.).abs() < 0.01);
        }
        assert!(first_breath(DURATION).to_matrix().abs_diff_eq(Mat4::IDENTITY, 1e-5));
    }

    #[test]
    fn painted_slip_is_bounded_and_finite_across_studio_body_plans() {
        for name in ["serpent", "glider", "quadruped", "blank", "kilnivore", "ripple"] {
            let family = Family::new(CreatureBlueprint::starter(name).unwrap()).unwrap();
            let baby = family.form(Form::Baby);
            let (ball, points, center) = painted_clay(&baby, family.scale).unwrap();
            let Some(VertexAttributeValues::Float32x4(colors)) = ball.attribute(Mesh::ATTRIBUTE_COLOR) else {
                panic!()
            };
            let paint: Vec<_> = points
                .iter()
                .zip(colors)
                .map(|(p, &pigment)| Slip { ray: (*p - center).normalize_or(Vec3::Y), pigment, angle: 0. })
                .collect();
            let wheel = slip::Wheel::measure(&points, &paint);
            for step in 0..=49 {
                let (height, sink) = wheel.support(step as f32 * 0.1);
                assert!(height * (1. - sink) >= wheel.floor, "unsupported {name} on frame {step}");
            }
            assert_eq!(wheel.support(BASE_END).1, 1.);
            for t in [2.85, 3.21, 4.4, 5.03, 5.87, 6.48] {
                let mesh = wheel.surface(t);
                assert!(mesh.count_vertices() < 8000);
                for attr in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
                    let Some(VertexAttributeValues::Float32x3(values)) = mesh.attribute(attr) else { panic!() };
                    assert!(values.iter().flatten().all(|x| x.is_finite()), "{name}, {t}");
                }
            }
        }
    }

    #[test]
    fn kilnkin_is_seven_tenths_the_height_and_has_no_furnace() {
        let kin = Skin::from_bytes(include_bytes!("../../../../assets/creatures/kilnkin.json")).unwrap().blueprint;
        assert!(!kin.attachments.iter().any(|part| part.part_id == "shell-kiln"));
        let height = |bp: CreatureBlueprint| {
            let family = Family::new(bp).unwrap();
            let sdf = SpineSdf::from_blueprint(&family.adult);
            family.scale * sdf.nodes().iter().map(|n| n.position[1] + n.radius * n.stretch[1]).fold(0.0_f32, f32::max)
        };
        assert!((height(kin) / height(CreatureBlueprint::preset_kilnivore()) - 0.7).abs() < 0.001);
    }

    #[test]
    fn each_ball_uses_its_own_edited_baby_surface() {
        use bevy_ferracotta::ferracotta_core::BodyCore;
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>().init_resource::<Assets<StandardMaterial>>();
        install(&mut app);
        let world = app.world_mut();
        let original = Family::new(CreatureBlueprint::preset_biped()).unwrap();
        let mut edited = (*original.adult).clone();
        let BodyCore::SdfSpine { nodes, .. } = &mut edited.variants.as_mut().unwrap().baby.core else {
            panic!("expected the biped spine");
        };
        for node in nodes {
            node.stretch[0] *= 1.25;
        }
        let spawn = |world: &mut World, family| {
            let root = world.spawn(Dressed { family, form: Form::Baby }).id();
            start(world, root);
            root
        };
        let a = spawn(world, original);
        let b = spawn(world, Family::new(edited).unwrap());
        let (a, b) = (world.get::<Birth>(a).unwrap(), world.get::<Birth>(b).unwrap());
        assert_ne!(a.mesh, b.mesh);
        let width = |shape: &Birth| shape.points.iter().map(|p| p.x.abs()).fold(0.0_f32, f32::max);
        assert!(width(b) > width(a) * 1.1);
    }

    #[test]
    fn waiting_ball_repaints_only_on_save_and_matches_the_first_animation_frame() {
        let family = Family::new(CreatureBlueprint::preset_biped()).unwrap();
        let mut ball = Ball::new(WorldEntityId(9));
        let mut assets = Assets::default();
        let mut mesh = Mesh3d::default();
        ball.repaint(&family.adult, &mut mesh, &mut assets);
        let before = mesh.0.clone();
        ball.repaint(&family.adult, &mut mesh, &mut assets);
        assert_eq!(before, mesh.0);
        let mut edited = family.adult.clone();
        let baby = &mut Arc::make_mut(&mut edited).variants.as_mut().unwrap().baby;
        baby.coat.primary_rgb = [24, 100, 117];
        baby.coat.secondary_rgb = [253, 189, 93];
        baby.coat.pattern = bevy_ferracotta::ferracotta_core::CoatPattern::Striped;
        baby.coat.marking_density = 1.;
        let (animation, _, _) = painted_clay(baby, family.scale).unwrap();
        ball.repaint(&edited, &mut mesh, &mut assets);
        fn colors(m: &Mesh) -> &[[f32; 4]] {
            let Some(VertexAttributeValues::Float32x4(c)) = m.attribute(Mesh::ATTRIBUTE_COLOR) else { panic!() };
            c
        }
        let after = colors(assets.get(&mesh.0).unwrap());
        assert!(after.iter().any(|c| c[0] > 0.5) && after.iter().any(|c| c[0] < 0.1));
        assert_ne!(colors(assets.get(&before).unwrap()), after);
        assert_eq!(colors(&animation), after);
    }

    #[test]
    fn imported_vertex_paint_tracks_direction_instead_of_sphere_indices() {
        use bevy_ferracotta::ferracotta_core::{BodyCore, SourceMesh};
        let mut baby = CreatureBlueprint::preset_biped();
        let BodyCore::SdfSpine { nodes, .. } = &baby.core else { unreachable!() };
        let vertices = vec![[0.13, 0.91, -0.21], [-0.13, 0.91, -0.21], [0., 1.1, -0.22]];
        baby.design.source = Some(Arc::new(SourceMesh {
            vertices: vertices.clone(),
            triangles: vec![[0, 1, 2]],
            rest: nodes.clone(),
            contacts: vec![],
            colors: vec![[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        }));
        let colors = imported_pigment(&baby, Vec3::ZERO, &[vertices[2], vertices[0], vertices[1]]);
        for (c, channel) in colors.iter().zip([2, 0, 1]) {
            assert!(c[channel] > 0.);
            assert_eq!(c[(channel + 1) % 3], 0.);
        }
    }

    #[derive(Resource, Default)]
    struct Review {
        frame: u32,
        written: u32,
    }

    #[test]
    #[ignore = "Hidden-window GPU render. Run alone with --ignored."]
    fn render_clay_birth() {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(bevy::winit::WinitPlugin { run_on_any_thread: true })
                .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        visible: false,
                        focused: false,
                        resolution: (800, 640).into(),
                        ..default()
                    }),
                    ..default()
                })
                .disable::<bevy::audio::AudioPlugin>(),
        )
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(1. / 30.)))
        .insert_resource(ClearColor(Color::srgb(0.102, 0.075, 0.09)))
        .init_resource::<Review>();
        super::super::install(&mut app);
        let world = app.world_mut();
        let families = &world.resource::<Wardrobe>().0;
        let a = &families[0].adult;
        let b = &families.get(1).unwrap_or(&families[0]).adult;
        let mut child = bevy_ferracotta::ferracotta_core::crossover_and_mutate(a, b, 467, default());
        if a.name == "Kilnkin" && b.name == "Kilnkin" {
            child.name = a.name.clone();
        }
        child.auto_generate_variants();
        let coat = &mut child.variants.as_mut().unwrap().baby.coat;
        coat.pattern = bevy_ferracotta::ferracotta_core::CoatPattern::Striped;
        coat.primary_rgb = [209, 101, 59];
        coat.secondary_rgb = [111, 53, 44];
        coat.accent_rgb = [255, 218, 160];
        coat.marking_density = 0.92;
        let family = Family::new(child).unwrap();
        let subject = (*family.adult).clone();
        let baby = family.form(Form::Baby);
        let review_name =
            std::env::var("ALIFE_FERRACOTTA_SKIN").ok().filter(|s| CreatureBlueprint::starter(s).is_some());
        let framing = if review_name.is_some() { 1.7 } else { 1. };
        let camera_offset = if review_name.is_some() { Vec3::new(1., 0.23, 0.96) } else { Vec3::new(0.46, 0.17, 1.28) };
        let focus = Vec3::Y * (0.32 * framing);
        let root = world
            .spawn((
                Transform::default(),
                Visibility::Inherited,
                Skin::new(baby),
                Driver { visual_scale: family.scale, turntable_yaw: std::f32::consts::PI, ..default() },
                RenderTier::Studio,
                Dressed { family, form: Form::Baby },
            ))
            .id();
        let camera = world
            .spawn((
                Camera3d::default(),
                Transform::from_translation(focus + camera_offset * framing).looking_at(focus, Vec3::Y),
                Projection::Perspective(PerspectiveProjection { fov: 0.65, ..default() }),
            ))
            .id();
        world.spawn((
            DirectionalLight { illuminance: 4500., shadow_maps_enabled: true, ..default() },
            Transform::from_xyz(2., 4., 3.).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        world.spawn((
            PointLight { intensity: 18000., color: Color::srgb(1., 0.72, 0.45), ..default() },
            Transform::from_xyz(-1., 1., -0.6),
        ));
        let mesh = world.resource_mut::<Assets<Mesh>>().add(Cylinder::new(0.63 * framing, 0.07));
        let mat = world.resource_mut::<Assets<StandardMaterial>>().add(Color::srgb(0.21, 0.16, 0.17));
        world.spawn((Mesh3d(mesh), MeshMaterial3d(mat), Transform::from_xyz(0., -0.035, 0.)));
        app.add_systems(PostStartup, move |world: &mut World| {
            start(world, root);
            // Allow the hidden window to present before recording the resting ball.
            world.get_mut::<Birth>(root).unwrap().seconds = -0.5;
        });
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/clay-awakening");
        let dir = dir.join(review_name.unwrap_or_default());
        std::fs::create_dir_all(&dir).unwrap();
        app.add_systems(
            First,
            move |mut commands: Commands,
                  mut state: ResMut<Review>,
                  mut drivers: Query<&mut Driver>,
                  mut draft: Query<&mut Skin, With<bevy_ferracotta::StudioCreatureRoot>>,
                  mut studio: ResMut<bevy_ferracotta::StudioSession>,
                  mut exit: MessageWriter<AppExit>| {
                let n = state.frame;
                // Exercise game-owned sessions in the same live scene as the rig.
                match n {
                    274 => {
                        commands.queue(move |world: &mut World| {
                            assert!(!world.entity(root).contains::<Birth>());
                            assert!(!world.entity(root).contains::<EyelidClosure>());
                            let rig = world.get::<CreatureVisualRig>(root).unwrap();
                            assert_eq!(world.get::<ChildOf>(rig.root).unwrap().parent(), root);
                        });
                        studio.edit(subject.clone()).unwrap()
                    }
                    289 => {
                        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join("studio.png")));
                    }
                    294 => studio.cancel(),
                    295 => {
                        assert!(matches!(studio.take_result(), Some(bevy_ferracotta::StudioOutcome::Cancelled)));
                        studio.edit(subject.clone()).unwrap();
                    }
                    300 => {
                        let mut edit = draft.single_mut().unwrap();
                        edit.blueprint.coat.primary_rgb = [46, 133, 136];
                        edit.blueprint.coat.secondary_rgb = [255, 214, 130];
                        edit.blueprint.coat.pattern = bevy_ferracotta::ferracotta_core::CoatPattern::Spotted;
                        edit.dirty = true;
                    }
                    303 => {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(dir.join("studio-edited.png")));
                    }
                    304 => studio.accept(),
                    305 => {
                        let Some(bevy_ferracotta::StudioOutcome::Accepted(result)) = studio.take_result() else {
                            panic!("missing Studio result")
                        };
                        let mut expected = subject.clone();
                        let coat = &mut expected.variants.as_mut().unwrap().baby.coat;
                        coat.primary_rgb = [46, 133, 136];
                        coat.secondary_rgb = [255, 214, 130];
                        coat.pattern = bevy_ferracotta::ferracotta_core::CoatPattern::Spotted;
                        assert!(*result == expected, "Studio must return exactly the edited family");
                        commands.queue(move |world: &mut World| {
                            let mut ball = Ball::new(WorldEntityId(9));
                            let mut mesh = Mesh3d::default();
                            let family = Family::from_forms(Arc::new(*result));
                            ball.repaint(&family.adult, &mut mesh, &mut world.resource_mut::<Assets<Mesh>>());
                            world.entity_mut(root).insert((
                                Visibility::Hidden,
                                Skin::new(family.form(Form::Baby)),
                                Dressed { family, form: Form::Baby },
                            ));
                            let material = world.resource::<Clay>().surface.clone();
                            world.spawn((ball, mesh, MeshMaterial3d(material), Transform::from_xyz(0., 0.27, 0.)));
                        });
                    }
                    308 => {
                        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join("saved-ball.png")));
                    }
                    324 => {
                        commands.entity(root).insert(Visibility::Inherited);
                        commands.queue(move |world: &mut World| {
                            let ball = world.query_filtered::<Entity, With<Ball>>().single(world).unwrap();
                            world.despawn(ball);
                            start(world, root);
                        });
                    }
                    579 => {
                        commands
                            .entity(camera)
                            .insert(Transform::from_xyz(2.8, 1.75, 4.2).looking_at(Vec3::Y * 0.25, Vec3::Y));
                        let mut d = drivers.get_mut(root).unwrap();
                        d.activity = AnimationActivity::Moving;
                        d.expression = Expression::Curious;
                        d.speed = 0.75;
                    }
                    584 | 591 | 598 => {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(dir.join(format!("stride-{n}.png"))));
                    }
                    _ => {}
                }
                let frame = match n {
                    4..274 => Some(format!("{:03}.png", n - 4)),
                    309..579 => Some(format!("edited-{:03}.png", n - 309)),
                    _ => None,
                };
                if let Some(file) = frame {
                    commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(file))).observe(
                        |_: On<ScreenshotCaptured>, mut state: ResMut<Review>| {
                            state.written += 1;
                        },
                    );
                }
                state.frame += 1;
                if state.written >= 540 && n > 608 {
                    exit.write(AppExit::Success);
                }
                if n > 820 {
                    exit.write(AppExit::error());
                }
            },
        );
        assert!(app.run().is_success());
    }
}

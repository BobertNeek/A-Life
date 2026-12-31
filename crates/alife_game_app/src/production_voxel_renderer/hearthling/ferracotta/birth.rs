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
        .add_systems(Update, update_balls.in_set(PresentationSet::ProceduralAnimation))
        .add_systems(PostUpdate, restore_pose.before(FerracottaPresentation))
        .add_systems(
            PostUpdate,
            unfold.in_set(Awakening).after(FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
        );
}

fn fire_surface(
    mut clay: ResMut<Clay>,
    textures: Res<bevy_ferracotta::CreatureTextureLibrary>,
    mut materials: ResMut<Assets<bevy_ferracotta::CreatureSurfaceMaterial>>,
) {
    use bevy_ferracotta::ferracotta_core::{CoatAppearance, SurfaceTexture};
    let coat = CoatAppearance { surface: SurfaceTexture::Terracotta, ..default() };
    clay.surface = bevy_ferracotta::textures::create_surface_material(&coat, &textures, &mut materials);
}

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
    runtime: Option<NonSend<BrainRuntime>>,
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
    v * (1. + 0.005 * (v.y * 71. + v.x * 6. + (v.z * 17.).sin()).sin())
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

fn imported_pigment(baby: &CreatureBlueprint, origin: Vec3, positions: &[[f32; 3]]) -> Vec<[f32; 4]> {
    type Sample = (Vec3, [f32; 4]);
    fn partition(pts: &mut [Sample], axis: usize) {
        if pts.len() < 2 {
            return;
        }
        let (l, _, r) = pts.select_nth_unstable_by(pts.len() / 2, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        partition(l, (axis + 1) % 3);
        partition(r, (axis + 1) % 3);
    }
    fn nearest(pts: &[Sample], ray: Vec3, axis: usize, best: &mut (f32, [f32; 4])) {
        if pts.is_empty() {
            return;
        }
        let (left, rest) = pts.split_at(pts.len() / 2);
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
    let body = bevy_ferracotta::ferracotta_core::mesher::bake_body_mesh(baby, default());
    let dir = |p: &[f32; 3]| (Vec3::from(*p) - origin).normalize_or(Vec3::Y);
    let mut samples: Vec<_> = body.positions.iter().map(dir).zip(body.colors).collect();
    partition(&mut samples, 0);
    positions
        .iter()
        .map(|p| {
            let mut best = (f32::INFINITY, [1.; 4]);
            nearest(&samples, dir(p), 0, &mut best);
            best.1
        })
        .collect()
}

fn painted_clay(baby: &CreatureBlueprint, scale: f32) -> Option<(Mesh, Vec<Vec3>, Vec3)> {
    use bevy_ferracotta::ferracotta_core::mesher::{apply_mask, mask_patches, BakedMesh};
    let sdf = SpineSdf::from_blueprint(baby);
    let origin = Vec3::from(sdf.nodes().get(sdf.nodes().len() / 2)?.position);
    let (lo, hi) = sdf.bounds();
    let span = Vec3::from(hi).distance(Vec3::from(lo));
    let orient = Vec3::new(-1., 1., -1.) * scale;
    let mut mesh = Sphere::new(1.).mesh().ico(22).expect("fixed clay detail");
    let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) else {
        return None;
    };
    let mut samples = BakedMesh::empty();
    let points: Vec<_> = vertices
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
        .collect();
    if baby.design.source.is_some() {
        samples.colors = imported_pigment(baby, origin, &samples.positions);
    } else {
        for &p in &samples.positions {
            let (normal, u) = (sdf.normal(p), sdf.sample(p).spine_u);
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
    Some((mesh, points, origin * orient))
}

pub(in crate::production_voxel_renderer) fn start(world: &mut World, root: Entity) {
    let (Some(clay), Some(dressed)) = (world.get_resource::<Clay>(), world.get::<Dressed>(root)) else { return };
    let material = clay.surface.clone();
    let Some((mut mesh, points, center)) = painted_clay(&dressed.family.form(Form::Baby), dressed.family.scale) else {
        return;
    };
    let started_paused = world.get_resource::<PlayState>().is_some_and(|u| u.settings.paused);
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

fn first_breath(t: f32) -> Transform {
    let (broad, tall) = (ease(0.91, 2.02, t), ease(1.04, 2.27, t));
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
        let (fold, pull, ribs, pose) = (pulse(0.12, 2.05, t), pulse(0.91, 2.52, t), 1. + 0.53 * press, first_breath(t));
        let (wheel, (base_height, sink)) = (&self.wheel, self.wheel.support(t));
        let base_radius = wheel.half * 0.58 + Vec2::splat(0.112);
        let sway = 0.074 * pulse(0.23, 0.98, t) - 0.092 * pulse(0.88, 1.92, t);
        let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) else {
            return;
        };
        for ((point, &target), s) in vertices.iter_mut().zip(&self.points).zip(&self.slip) {
            let (ray, belt) = (s.ray, 1. - s.ray.y * s.ray.y);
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

            let rise = ease(1.20, 2.07, t + 0.18 * ray.y + 0.054 * wave + 0.033 * ray.z);
            let release = ease(1.68, 2.45, t + 0.14 * ray.y + 0.048 * twist);
            let wrap = pose.transform_point(target.lerp(self.center, 0.13) + ray * (0.035 * pull));
            let belly = 1. + 0.015 * wave + 0.036 * twist - 0.12 * ray.y;
            let base = Vec3::new(
                ray.x * base_radius.x * belly,
                (ray.y + 1.) * 0.5 * base_height * ease(-1., 0.14, ray.y),
                ray.z * base_radius.y * belly,
            ) * Vec3::new(1. - sink * sink, 1. - sink, 1. - sink * sink)
                + Vec3::new(wheel.center.x, 0., wheel.center.z);
            *point = clay.lerp(base.lerp(wrap, ease(-0.22, 0.66, ray.y) * (1. - release)), rise).to_array();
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
    let (size, turn) = (size.max(0.001), Quat::from_rotation_z(side * swing));
    tf.translation = anchor + turn * ((tf.translation - anchor) * size);
    tf.rotation = turn * tf.rotation;
    tf.scale *= size;
}

fn open_parts(
    birth: &mut Birth,
    skin: &Skin,
    rig: &CreatureVisualRig,
    children: &Query<&Children>,
    parts: &Query<(&CreatureAttachmentMesh, Has<bevy::mesh::skinning::SkinnedMesh>)>,
    transforms: &mut Query<&mut Transform>,
    t: f32,
) {
    use bevy_ferracotta::ferracotta_core::{AttachmentAnchor, SymmetryMode};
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
            if matches!(root.symmetry, SymmetryMode::Single) {
                mirrored = other_side;
            }
            let Some(parent) = attachments.iter().find(|a| a.id == id) else { break };
            root = parent;
        }
        let mut anchor = rig
            .last_pose
            .as_ref()
            .and_then(|p| p.limbs.iter().find(|l| l.attachment_id == root.id && l.mirrored == mirrored))
            .and_then(|l| l.joints.first())
            .copied()
            .map(Vec3::from);
        if skinned && anchor.is_none() {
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
            birth.posed.push((e, *tf));
            let pos = anchor.unwrap_or(tf.translation);
            emerge(&mut tf, root.role, pos, if mirrored { -1. } else { 1. }, t);
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "Bevy injects the independent birth system resources and queries")]
fn unfold(
    mut commands: Commands,
    time: Res<Time>,
    ux: Option<Res<PlayState>>,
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
                birth.reshape(&mut mesh, t);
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

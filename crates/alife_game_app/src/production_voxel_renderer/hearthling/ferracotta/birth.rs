//! A private, transient mesh pulls the clay into the actual infant torso.
//! The animated skeleton unfolds inside it. No shared mesh or world pose changes.
use super::*;
use bevy::mesh::VertexAttributeValues;
use bevy_ferracotta::CreatureVisualRig;

#[derive(Resource)]
pub(in crate::production_voxel_renderer) struct Clay {
    pub ball: Handle<Mesh>,
    pub surface: Handle<StandardMaterial>,
}

pub(super) fn install(app: &mut App) {
    let world = app.world_mut();
    let mut mesh = Sphere::new(0.27).mesh().ico(15).expect("fixed clay detail");
    let fallback = LinearRgba::from(Color::srgb(0.78, 0.365, 0.19)).to_f32_array();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![fallback; mesh.count_vertices()]);
    let ball = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let surface = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.74,
        ..default()
    });
    app.insert_resource(Clay { ball, surface }).add_systems(PostUpdate, update_balls).add_systems(
        PostUpdate,
        unfold.after(FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
    );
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
    let v = dir * 0.27;
    let ripple = (v.y * 71. + v.x * 6. + (v.z * 17.).sin()).sin();
    v * (1. + 0.005 * ripple)
}

#[derive(Component)]
struct Birth {
    clay: Entity,
    pivot: Option<Entity>,
    mesh: Handle<Mesh>,
    points: Vec<Vec3>,
    center: Vec3,
    seconds: f32,
    sole: f32,
    started_paused: bool,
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
    let sole = points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let mut birth = Birth {
        clay: Entity::PLACEHOLDER,
        pivot: None,
        mesh: default(),
        points,
        center,
        sole,
        started_paused,
        seconds: 0.,
    };
    birth.reshape(&mut mesh, 0.);
    let material = clay.surface.clone();
    birth.mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    birth.clay = world
        .spawn((
            ChildOf(root),
            Mesh3d(birth.mesh.clone()),
            MeshMaterial3d(material),
            Transform::default(),
            bevy::camera::visibility::NoFrustumCulling,
        ))
        .id();
    world.entity_mut(root).insert(birth);
}

fn ease(a: f32, b: f32, t: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0., 1.);
    u * u * (3. - 2. * u)
}

impl Birth {
    fn reshape(&self, mesh: &mut Mesh, t: f32) {
        if let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
            let press = (std::f32::consts::PI * (t / 0.34).min(1.)).sin() * 0.15;
            for (point, &target) in vertices.iter_mut().zip(&self.points) {
                let dir = (target - self.center).normalize_or(Vec3::Y);
                let start = (lump(dir) + Vec3::Y * 0.27) * Vec3::new(1. + press * 0.5, 1. - press, 1. + press * 0.5);
                let rise = ease(0.14, 0.65, t);
                let grounded = target - Vec3::Y * self.sole;
                let mut p = start.lerp(grounded, rise);
                // Pull the crown down to the chest as the ears lift clear.
                // The feet take the weight before the last clay disappears.
                p.y *= 1. - 0.62 * ease(0.47, 0.73, t);
                p = p.lerp(self.center, ease(0.47, 0.80, t));
                *point = p.to_array();
            }
        }
        // The angle-weighted method drops corners below its size threshold
        // as the ball shrinks, leaving black patches on the clay.
        mesh.compute_area_weighted_normals();
    }
}

fn unfold(
    mut commands: Commands,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut actors: Query<(Entity, &mut Birth, Option<&CreatureVisualRig>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut transforms: Query<&mut Transform>,
) {
    for (owner, mut birth, rig) in &mut actors {
        let Some(rig) = rig else { continue };
        let pivot = *birth.pivot.get_or_insert_with(|| {
            let pivot =
                commands.spawn((Transform::from_scale(Vec3::splat(0.001)), Visibility::Inherited, ChildOf(owner))).id();
            commands.entity(rig.root).insert(ChildOf(pivot));
            pivot
        });
        if !birth.started_paused && ux.as_ref().is_some_and(|u| u.settings.paused) {
            continue;
        }
        birth.seconds += time.delta_secs().min(0.1);
        let t = (birth.seconds / 1.85).clamp(0., 1.);
        if let Some(mut mesh) = meshes.get_mut(&birth.mesh) {
            birth.reshape(&mut mesh, t)
        }
        if let Ok(mut pose) = transforms.get_mut(pivot) {
            let grow = ease(0.26, 0.85, t);
            let settle = (std::f32::consts::PI * ease(0.73, 1., t)).sin();
            pose.scale = Vec3::new(grow, ease(0.27, 0.88, t), grow).max(Vec3::splat(0.001))
                * Vec3::new(1. - 0.04 * settle, 1. + 0.075 * settle, 1. - 0.04 * settle);
            pose.translation = Vec3::Y * 0.19 * (1. - ease(0.32, 0.63, t));
        }
        if t >= 1. {
            commands.entity(rig.root).insert(ChildOf(owner));
            commands.entity(pivot).despawn();
            commands.entity(birth.clay).despawn();
            commands.entity(owner).remove::<Birth>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::view::screenshot::{save_to_disk, ScreenshotCaptured};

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
                .set(bevy::winit::WinitPlugin { run_on_any_thread: true, ..default() })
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
        .insert_resource(ClearColor(Color::srgb(0.13, 0.20, 0.21)))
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
                Transform::from_xyz(0.46, 0.49, 1.28).looking_at(Vec3::Y * 0.32, Vec3::Y),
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
        let mesh = world.resource_mut::<Assets<Mesh>>().add(Cylinder::new(0.63, 0.07));
        let mat = world.resource_mut::<Assets<StandardMaterial>>().add(Color::srgb(0.36, 0.52, 0.49));
        world.spawn((Mesh3d(mesh), MeshMaterial3d(mat), Transform::from_xyz(0., -0.035, 0.)));
        start(world, root);
        // Allow the hidden window to present before recording the resting ball.
        world.get_mut::<Birth>(root).unwrap().seconds = -0.5;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/clay-awakening");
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
                    100 => studio.edit(subject.clone()).unwrap(),
                    115 => {
                        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join("studio.png")));
                    }
                    120 => studio.cancel(),
                    121 => {
                        assert!(matches!(studio.take_result(), Some(bevy_ferracotta::StudioOutcome::Cancelled)));
                        studio.edit(subject.clone()).unwrap();
                    }
                    126 => {
                        let mut edit = draft.single_mut().unwrap();
                        edit.blueprint.coat.primary_rgb = [46, 133, 136];
                        edit.blueprint.coat.secondary_rgb = [255, 214, 130];
                        edit.blueprint.coat.pattern = bevy_ferracotta::ferracotta_core::CoatPattern::Spotted;
                        edit.dirty = true;
                    }
                    129 => {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(dir.join("studio-edited.png")));
                    }
                    130 => studio.accept(),
                    131 => {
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
                    134 => {
                        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join("saved-ball.png")));
                    }
                    150 => {
                        commands.entity(root).insert(Visibility::Inherited);
                        commands.queue(move |world: &mut World| {
                            let ball = world.query_filtered::<Entity, With<Ball>>().single(world).unwrap();
                            world.despawn(ball);
                            start(world, root);
                        });
                    }
                    231 => {
                        commands
                            .entity(camera)
                            .insert(Transform::from_xyz(2.8, 1.75, 4.2).looking_at(Vec3::Y * 0.25, Vec3::Y));
                        let mut d = drivers.get_mut(root).unwrap();
                        d.activity = AnimationActivity::Moving;
                        d.expression = Expression::Curious;
                        d.speed = 0.75;
                    }
                    236 | 243 | 250 => {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(dir.join(format!("stride-{n}.png"))));
                    }
                    _ => {}
                }
                let frame = match n {
                    4..100 => Some(format!("{:03}.png", n - 4)),
                    135..231 => Some(format!("edited-{:03}.png", n - 135)),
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
                if state.written >= 192 && n > 260 {
                    exit.write(AppExit::Success);
                }
                if n > 500 {
                    exit.write(AppExit::error());
                }
            },
        );
        assert!(app.run().is_success());
    }
}

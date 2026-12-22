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
    let mut mesh = Sphere::new(0.27).mesh().uv(48, 32);
    if let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in points {
            let v = Vec3::from(*p);
            let ripple = (v.y * 71. + v.x * 6. + (v.z * 17.).sin()).sin();
            *p = (v * (1. + 0.009 * ripple)).to_array();
        }
    }
    mesh.compute_area_weighted_normals();
    let ball = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let surface = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::srgb(0.78, 0.365, 0.19),
        perceptual_roughness: 0.74,
        ..default()
    });
    app.insert_resource(Clay { ball, surface }).add_systems(
        PostUpdate,
        unfold.after(FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
    );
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
}

pub(in crate::production_voxel_renderer) fn start(world: &mut World, root: Entity) {
    let Some(clay) = world.get_resource::<Clay>() else { return };
    let Some(dressed) = world.get::<Dressed>(root) else { return };
    let baby = dressed.family.form(Form::Baby);
    // Keep a closed, regular sphere throughout. Project its rays to the
    // baby's actual torso once, avoiding folded faces at narrow necks.
    let sdf = SpineSdf::from_blueprint(&baby);
    let Some(node) = sdf.nodes().get(sdf.nodes().len() / 2) else { return };
    let origin = Vec3::from(node.position);
    let (lo, hi) = sdf.bounds();
    let span = Vec3::from(hi).distance(Vec3::from(lo));
    let orient = Vec3::new(-1., 1., -1.) * dressed.family.scale;
    let center = origin * orient;
    let mut mesh = Sphere::new(1.).mesh().ico(15).expect("fixed clay detail");
    let Some(VertexAttributeValues::Float32x3(vertices)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { return };
    let points = vertices
        .iter()
        .map(|&v| {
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
            (origin + ray * inside) * orient
        })
        .collect::<Vec<_>>();
    let sole = points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let mut birth =
        Birth { clay: Entity::PLACEHOLDER, pivot: None, mesh: default(), points, center, sole, seconds: 0. };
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
                let start = (dir + Vec3::Y) * 0.27 * Vec3::new(1. + press * 0.5, 1. - press, 1. + press * 0.5);
                let rise = ease(0.14, 0.65, t);
                let grounded = target - Vec3::Y * self.sole;
                let mut p = start.lerp(grounded, rise);
                // Pull the crown down to the chest as the ears lift clear.
                // The feet take the weight before the last clay disappears.
                p.y *= 1. - 0.62 * ease(0.47, 0.73, t);
                p = p.lerp(self.center, ease(0.56, 0.87, t));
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
        if ux.as_ref().is_some_and(|u| u.settings.paused) {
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
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/clay-birth");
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
                        edit.blueprint.coat.iris_rgb = [121, 84, 49];
                        edit.dirty = true;
                    }
                    130 => studio.accept(),
                    131 => {
                        let Some(bevy_ferracotta::StudioOutcome::Accepted(result)) = studio.take_result() else {
                            panic!("missing Studio result")
                        };
                        let mut expected = subject.clone();
                        expected.coat.iris_rgb = [121, 84, 49];
                        assert!(*result == expected, "Studio must return exactly the edited family");
                    }
                    135 => {
                        commands
                            .entity(camera)
                            .insert(Transform::from_xyz(2.8, 1.75, 4.2).looking_at(Vec3::Y * 0.25, Vec3::Y));
                        let mut d = drivers.get_mut(root).unwrap();
                        d.activity = AnimationActivity::Moving;
                        d.expression = Expression::Curious;
                        d.speed = 0.75;
                    }
                    140 | 147 | 154 => {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(dir.join(format!("stride-{n}.png"))));
                    }
                    _ => {}
                }
                if (4..100).contains(&n) {
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(dir.join(format!("{:03}.png", n - 4))))
                        .observe(|_: On<ScreenshotCaptured>, mut state: ResMut<Review>| {
                            state.written += 1;
                        });
                }
                state.frame += 1;
                if state.written >= 96 && n > 162 {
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

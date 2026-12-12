//! Put the world's actual blocking and hazardous bodies on the island.
//! No decorative copies, guessed placement, or second collision system.
use super::*;
use bevy::{
    gltf::GltfAssetLabel,
    image::{ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor},
    prelude::{AssetServer, Query},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Boulder,
    Emberstone,
    PressurePlate,
}
impl Form {
    fn of(kind: WorldObjectKind) -> Option<Self> {
        match kind {
            WorldObjectKind::Obstacle => Some(Self::Boulder),
            WorldObjectKind::Hazard => Some(Self::Emberstone),
            WorldObjectKind::PressurePlate => Some(Self::PressurePlate),
            _ => None,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Boulder => "Grounded mossy boulder",
            Self::Emberstone => "Grounded emberstone",
            Self::PressurePlate => "Grounded pressure plate",
        }
    }
}

#[derive(Default)]
struct Model {
    mesh: Handle<Mesh>,
    material: StandardMaterial,
}

impl Model {
    fn load(server: &AssetServer, form: Form) -> Self {
        let rock = |stem: &str| {
            server.load(
                GltfAssetLabel::Primitive {
                    mesh: 0,
                    primitive: 0,
                }
                .from_asset(format!("landscape/island-v2/sanctuary/{stem}.glb")),
            )
        };
        let (mesh, surface) = match form {
            Form::Boulder => (rock("mossy_boulder_a"), "lichengranite"),
            Form::Emberstone => (rock("volcanic_emberstone"), "magmacrust"),
            Form::PressurePlate => (server.add(pressure_plate()), "brass"),
        };
        // Share the island's PBR maps, but keep object tint, opacity and
        // roughness private to the corresponding authoritative world row.
        let map = |suffix: &str, srgb| {
            server.load_with_settings(
                format!("landscape/island-v2/materials/{surface}-{suffix}"),
                move |settings: &mut ImageLoaderSettings| {
                    settings.is_srgb = srgb;
                    settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                        address_mode_u: ImageAddressMode::Repeat,
                        address_mode_v: ImageAddressMode::Repeat,
                        ..ImageSamplerDescriptor::linear()
                    });
                },
            )
        };
        let orm = map("orm.png", false);
        let mut material = StandardMaterial {
            base_color_texture: Some(map("paint.jpg", true)),
            normal_map_texture: Some(map("normal.png", false)),
            metallic_roughness_texture: Some(orm.clone()),
            occlusion_texture: Some(orm),
            metallic: 1.,
            ..default()
        };
        if form == Form::Emberstone {
            material.emissive_texture = Some(map("glow.png", true));
            material.emissive = bevy::color::LinearRgba::rgb(5.4, 3.62, 1.89);
        }
        Self { mesh, material }
    }
}

// Authored island dressing has its own complete scenes. Only load these
// single-mesh projections when a scenario actually uses a landmark.
#[derive(bevy::ecs::system::SystemParam)]
struct Models<'w, 's> {
    server: Option<Res<'w, AssetServer>>,
    cache: Local<'s, [Option<Model>; 3]>,
}

impl Models<'_, '_> {
    fn get(&mut self, form: Form) -> &Model {
        self.cache[form as usize].get_or_insert_with(|| {
            self.server
                .as_deref()
                .map_or_else(Model::default, |server| Model::load(server, form))
        })
    }
}

fn pressure_plate() -> Mesh {
    // One solid tread with a dark clearance groove between the moving
    // centre and the fixed collar. Radius and height are in body-local units.
    const SIDES: u32 = 48;
    let profile = [
        (1.0, 0.00, 0.22),
        (1.0, 0.33, 0.46),
        (0.963, 0.60, 0.83),
        (0.913, 0.65, 1.14),
        (0.862, 0.65, 0.72),
        (0.839, 0.42, 0.19),
        (0.835, 0.29, 0.055),
        (0.794, 0.29, 0.055),
        (0.787, 0.76, 0.47),
        (0.752, 0.98, 1.15),
        (0.699, 1.00, 0.89),
        (0.675, 0.92, 0.35),
        (0.658, 0.92, 0.32),
        (0.641, 1.00, 0.91),
        (0.24, 1.00, 1.05),
    ];
    let mut positions = vec![[0., 1., 0.]];
    let mut colors = vec![[1.08, 1.08, 1.08, 1.]];
    let mut uv = vec![[0.5, 0.5]];
    let mut indices = Vec::new();
    for (ring, &(radius, y, light)) in profile.iter().enumerate() {
        let first = positions.len() as u32;
        for i in 0..SIDES {
            let angle = std::f32::consts::TAU * i as f32 / SIDES as f32;
            let (s, c) = angle.sin_cos();
            positions.push([radius * c, y, -radius * s]);
            colors.push([light, light, light, 1.]);
            // Give the vertical skirt a narrow UV strip of its own.
            let r = if ring == 0 { 0.5 } else { 0.48 * radius };
            uv.push([0.5 + r * c, 0.5 - r * s]);
            let a = first + i;
            let b = first + (i + 1) % SIDES;
            if ring > 0 {
                indices.extend([a - SIDES, b - SIDES, b, a - SIDES, b, a]);
            }
            if ring == profile.len() - 1 {
                indices.extend([a, b, 0]);
            }
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(indices));
    mesh.compute_area_weighted_normals();
    mesh.generate_tangents()
        .expect("pressure plate has radial UVs");
    mesh
}

#[derive(Clone, Copy, PartialEq)]
struct Finish {
    tint: [f32; 3],
    roughness: f32,
    opacity: f32,
}
impl Finish {
    fn apply(self, material: &mut StandardMaterial) {
        let [r, g, b] = self.tint;
        material.base_color = Color::srgba(r, g, b, self.opacity);
        material.alpha_mode = if self.opacity < 1.0 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        material.perceptual_roughness = self.roughness;
    }
}

#[derive(Component)]
struct Landmark {
    id: WorldEntityId,
    form: Form,
    finish: Finish,
}

struct Body {
    form: Form,
    pose: Transform,
    finish: Finish,
}
fn body(
    object: &alife_world::WorldObject,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Option<Body> {
    let form = Form::of(object.kind)?;
    if object.label.starts_with("island-landmark-")
        || object.consumed
        || object.radius <= 0.0
        || !object.radius.is_finite()
        || object.optical_opacity <= 0.0
        || !object.optical_opacity.is_finite()
    {
        return None;
    }
    let physical = object.grounded_physical;
    let mut origin =
        live_food_projection::grounded_object_origin(object.position, terrain_bound, surface);
    let r = object.radius;
    // Maximum XZ radius of primitive zero in the two sanctuary GLBs.
    // The scene assets are in metres, not unit-radius collision space.
    let scale = match form {
        Form::Boulder => r / 1.641_812,
        Form::Emberstone => r / 1.416_233,
        Form::PressurePlate => r,
    };
    let height = match form {
        Form::PressurePlate => 0.12 * r,
        _ => scale * (0.80 + 0.36 * physical.shape[1]),
    };
    if form == Form::Emberstone {
        // The crust starts 1 cm above the original scene's basalt foot.
        origin.y -= 0.01 * height;
    }
    Some(Body {
        form,
        pose: Transform::from_translation(origin)
            .with_rotation(Quat::from_rotation_y(object.body_yaw))
            .with_scale(Vec3::new(scale, height, scale)),
        finish: Finish {
            tint: physical.color.map(|c| 0.62 + 0.38 * c.clamp(0.0, 1.0)),
            roughness: 0.50 + 0.42 * physical.material[0].clamp(0.0, 1.0),
            opacity: object.optical_opacity.min(1.0),
        },
    })
}

pub(super) fn install(app: &mut App) {
    if !app.world().contains_resource::<AssetServer>() {
        return;
    }
    app.add_systems(
        Update,
        project.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
    );
}

fn project(
    mut commands: Commands,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut models: Models,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut roots: Query<(
        Entity,
        &mut Landmark,
        &mut Transform,
        &MeshMaterial3d<StandardMaterial>,
    )>,
) {
    let Some(frame) = frame else {
        return;
    };
    if !frame.is_changed() {
        return;
    }
    let mut bodies: BTreeMap<_, _> = frame
        .current
        .objects()
        .filter_map(|object| {
            body(object, terrain.is_some(), &surface).map(|b| (object.id.raw(), b))
        })
        .collect();
    if bodies.is_empty() && roots.is_empty() {
        return;
    }
    for (entity, mut mark, mut transform, material) in &mut roots {
        let std::collections::btree_map::Entry::Occupied(entry) = bodies.entry(mark.id.raw())
        else {
            commands.entity(entity).despawn();
            continue;
        };
        if entry.get().form != mark.form {
            commands.entity(entity).despawn();
            continue; // Its replacement is still in the map for creation below.
        }
        let b = entry.remove();
        if mark.finish != b.finish {
            if let Some(mat) = materials.get_mut(&material.0) {
                b.finish.apply(mat);
            }
            mark.finish = b.finish;
        }
        transform.set_if_neq(b.pose);
    }
    for (id, b) in bodies {
        let model = models.get(b.form);
        let mut material = model.material.clone();
        b.finish.apply(&mut material);
        commands.spawn((
            Name::new(b.form.label()),
            Landmark {
                id: WorldEntityId(id),
                form: b.form,
                finish: b.finish,
            },
            Mesh3d(model.mesh.clone()),
            MeshMaterial3d(materials.add(material)),
            b.pose,
            Visibility::default(),
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_plate_is_grounded_inside_the_load_radius_and_respects_opacity() {
        let world = alife_world::HeadlessScenarioBuilder::new(89)
            .pressure_plate("tread", Vec3f::new(2., 1., 4.), 0.26)
            .build()
            .unwrap();
        let mut plate = world
            .object_snapshots()
            .into_iter()
            .find(|o| o.kind == WorldObjectKind::PressurePlate)
            .unwrap();
        let surface =
            creature_grounding::RenderedTerrainSurface::from_meshes(std::iter::empty(), 1.);
        plate.optical_opacity = 0.45;
        let b = body(&plate, true, &surface).unwrap();
        let mesh = pressure_plate();
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(vertices)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing tread")
        };
        let mut edge = 0.0_f32;
        let mut bottom = f32::INFINITY;
        for &v in vertices {
            let p = b.pose.transform_point(Vec3::from(v)) - b.pose.translation;
            edge = edge.max(p.x.hypot(p.z));
            bottom = bottom.min(p.y);
            assert!(p.y <= 0.12 * plate.radius + 1e-6);
        }
        assert!((edge - plate.radius).abs() < 1e-6);
        assert_eq!(bottom, 0.);
        let mut material = StandardMaterial::default();
        b.finish.apply(&mut material);
        assert_eq!(material.alpha_mode, AlphaMode::Blend);
        plate.optical_opacity = 0.;
        assert!(body(&plate, true, &surface).is_none());
    }

    #[test]
    fn moving_recoloring_consuming_and_replacing_world_rows_leave_no_ghosts() {
        let source = alife_world::HeadlessScenarioBuilder::new(89)
            .obstacle("rock", Vec3f::new(3., 1., 9.), 1.2)
            .hazard("vent", Vec3f::ZERO, 0.2)
            .build()
            .unwrap();
        let mut rows = source.object_snapshots();
        let rock = rows
            .iter()
            .position(|o| o.kind == WorldObjectKind::Obstacle)
            .unwrap();
        let vent = rows
            .iter()
            .position(|o| o.kind == WorldObjectKind::Hazard)
            .unwrap();
        let frame = |objects: Vec<_>| {
            LiveBrainPresentationFrameResource::from_current_frame(
                LiveBrainPresentationFrame::try_new(Vec::new(), alife_core::Tick(8), objects)
                    .unwrap(),
            )
        };
        let mut app = App::new();
        app.insert_resource(Assets::<StandardMaterial>::default())
            .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
                std::iter::empty(),
                1.,
            ))
            .insert_resource(frame(rows.clone()))
            .add_systems(Update, project);
        let observed = |app: &mut App| {
            let w = app.world_mut();
            w.query::<(
                Entity,
                &Landmark,
                &Transform,
                &MeshMaterial3d<StandardMaterial>,
            )>()
            .iter(w)
            .map(|(e, b, t, m)| (b.id.raw(), (e, t.translation, m.0.clone())))
            .collect::<BTreeMap<_, _>>()
        };
        app.update();
        let initial = observed(&mut app);
        assert_eq!(initial.len(), 2);
        let id = rows[rock].id.raw();
        let first = initial[&id].clone();
        rows[rock].position.x += 3.;
        rows[rock].grounded_physical.color = [1., 0., 0.];
        rows[vent].consumed = true;
        app.insert_resource(frame(rows.clone()));
        app.update();
        let moved = observed(&mut app);
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[&id].0, first.0);
        assert_eq!(moved[&id].2, first.2);
        assert_eq!(moved[&id].1.x, first.1.x + 3.);
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&first.2)
                .unwrap()
                .base_color,
            Color::srgb(1., 0.62, 0.62)
        );
        rows[rock].kind = WorldObjectKind::Hazard;
        app.insert_resource(frame(rows));
        app.update();
        let changed = observed(&mut app);
        assert_ne!(changed[&id].0, first.0);
        assert_eq!(changed.len(), 1);
        app.insert_resource(frame(Vec::new()));
        app.update();
        assert!(observed(&mut app).is_empty());
    }
}

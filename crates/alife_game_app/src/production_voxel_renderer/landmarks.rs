//! Put the world's actual blocking and hazardous bodies on the island.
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
        let rock = |stem| {
            server.load(
                GltfAssetLabel::Primitive { mesh: 0, primitive: 0 }
                    .from_asset(format!("landscape/island-v2/sanctuary/{stem}.glb")),
            )
        };
        let (mesh, surface) = match form {
            Form::Boulder => (rock("mossy_boulder_a"), "lichengranite"),
            Form::Emberstone => (rock("volcanic_emberstone"), "magmacrust"),
            Form::PressurePlate => (server.add(pressure_plate()), "brass"),
        };
        let map = |suffix, srgb| {
            server
                .load_builder()
                .with_settings(move |s: &mut ImageLoaderSettings| {
                    s.is_srgb = srgb;
                    s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                        address_mode_u: ImageAddressMode::Repeat,
                        address_mode_v: ImageAddressMode::Repeat,
                        ..ImageSamplerDescriptor::linear()
                    });
                })
                .load(format!("landscape/island-v2/materials/{surface}-{suffix}"))
        };
        let orm = map("orm.png", false);
        let mut material = StandardMaterial {
            base_color_texture: Some(map("paint.jpg", true)),
            normal_map_texture: Some(map("normal.png", false)),
            metallic_roughness_texture: Some(orm.clone()),
            occlusion_texture: Some(orm),
            metallic: 1.0,
            ..default()
        };
        if form == Form::Emberstone {
            material.emissive_texture = Some(map("glow.png", true));
            material.emissive = bevy::color::LinearRgba::rgb(5.4, 3.62, 1.89);
        }
        Self { mesh, material }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct Models<'w, 's> {
    server: Option<Res<'w, AssetServer>>,
    cache: Local<'s, [Option<Model>; 3]>,
}
impl Models<'_, '_> {
    fn get(&mut self, form: Form) -> &Model {
        self.cache[form as usize]
            .get_or_insert_with(|| self.server.as_deref().map_or_else(Model::default, |s| Model::load(s, form)))
    }
}

fn pressure_plate() -> Mesh {
    const SIDES: u32 = 48;
    const PROFILE: [(f32, f32, f32); 15] = [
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
    let (mut pos, mut col, mut uv, mut idx) =
        (vec![[0.0, 1.0, 0.0]], vec![[1.08, 1.08, 1.08, 1.0]], vec![[0.5, 0.5]], Vec::new());
    for (ring, &(radius, y, light)) in PROFILE.iter().enumerate() {
        let first = pos.len() as u32;
        for i in 0..SIDES {
            let (s, c) = (std::f32::consts::TAU * i as f32 / SIDES as f32).sin_cos();
            pos.push([radius * c, y, -radius * s]);
            col.push([light, light, light, 1.0]);
            let r = if ring == 0 { 0.5 } else { 0.48 * radius };
            uv.push([0.5 + r * c, 0.5 - r * s]);
            let (a, b) = (first + i, first + (i + 1) % SIDES);
            if ring > 0 {
                idx.extend([a - SIDES, b - SIDES, b, a - SIDES, b, a]);
            }
            if ring == PROFILE.len() - 1 {
                idx.extend([a, b, 0]);
            }
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_indices(Indices::U32(idx));
    mesh.compute_area_weighted_normals();
    mesh.generate_tangents().expect("pressure plate has radial UVs");
    mesh
}

#[derive(Clone, Copy, PartialEq)]
struct Finish {
    tint: [f32; 3],
    roughness: f32,
    opacity: f32,
}
impl Finish {
    fn apply(self, m: &mut StandardMaterial) {
        let [r, g, b] = self.tint;
        m.base_color = Color::srgba(r, g, b, self.opacity);
        m.alpha_mode = if self.opacity < 1.0 { AlphaMode::Blend } else { AlphaMode::Opaque };
        m.perceptual_roughness = self.roughness;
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
    let phys = object.grounded_physical;
    let mut origin = live_food_projection::grounded_object_origin(object.position, terrain_bound, surface);
    let r = object.radius;
    let scale = match form {
        Form::Boulder => r / 1.641_812,
        Form::Emberstone => r / 1.416_233,
        Form::PressurePlate => r,
    };
    let height = if form == Form::PressurePlate { 0.12 * r } else { scale * (0.80 + 0.36 * phys.shape[1]) };
    if form == Form::Emberstone {
        origin.y -= 0.01 * height;
    }
    Some(Body {
        form,
        pose: Transform::from_translation(origin)
            .with_rotation(Quat::from_rotation_y(object.body_yaw))
            .with_scale(Vec3::new(scale, height, scale)),
        finish: Finish {
            tint: phys.color.map(|c| 0.62 + 0.38 * c.clamp(0.0, 1.0)),
            roughness: 0.50 + 0.42 * phys.material[0].clamp(0.0, 1.0),
            opacity: object.optical_opacity.min(1.0),
        },
    })
}

pub(super) fn install(app: &mut App) {
    if app.world().contains_resource::<AssetServer>() {
        app.add_systems(Update, project.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection));
    }
}

fn project(
    mut commands: Commands,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut models: Models,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut roots: Query<(Entity, &mut Landmark, &mut Transform, &MeshMaterial3d<StandardMaterial>)>,
) {
    let Some(frame) = frame.filter(|f| f.is_changed()) else { return };
    let mut bodies: BTreeMap<_, _> =
        frame.current.objects().filter_map(|o| body(o, terrain.is_some(), &surface).map(|b| (o.id.raw(), b))).collect();
    if bodies.is_empty() && roots.is_empty() {
        return;
    }
    for (entity, mut mark, mut tf, mat) in &mut roots {
        let std::collections::btree_map::Entry::Occupied(entry) = bodies.entry(mark.id.raw()) else {
            commands.entity(entity).despawn();
            continue;
        };
        if entry.get().form != mark.form {
            commands.entity(entity).despawn();
            continue;
        }
        let b = entry.remove();
        if mark.finish != b.finish {
            if let Some(mut m) = materials.get_mut(&mat.0) {
                b.finish.apply(&mut m);
            }
            mark.finish = b.finish;
        }
        tf.set_if_neq(b.pose);
    }
    for (id, b) in bodies {
        let model = models.get(b.form);
        let mut mat = model.material.clone();
        b.finish.apply(&mut mat);
        commands.spawn((
            Name::new(b.form.label()),
            Landmark { id: WorldEntityId(id), form: b.form, finish: b.finish },
            Mesh3d(model.mesh.clone()),
            MeshMaterial3d(materials.add(mat)),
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
    fn landmarks_ground_pressure_plates_and_reconcile_moves_recolors_and_replacements() {
        let surface = creature_grounding::RenderedTerrainSurface::from_meshes(std::iter::empty(), 1.0);
        let source = alife_world::HeadlessScenarioBuilder::new(89)
            .pressure_plate("tread", Vec3f::new(2.0, 1.0, 4.0), 0.26)
            .obstacle("rock", Vec3f::new(3.0, 1.0, 9.0), 1.2)
            .hazard("vent", Vec3f::ZERO, 0.2)
            .build()
            .unwrap();
        let mut rows = source.object_snapshots();
        let mut plate = rows.iter().find(|o| o.kind == WorldObjectKind::PressurePlate).unwrap().clone();
        plate.optical_opacity = 0.45;
        let b = body(&plate, true, &surface).unwrap();
        let mesh = pressure_plate();
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(verts)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
            panic!()
        };
        let (mut edge, mut bottom) = (0.0_f32, f32::INFINITY);
        for &v in verts {
            let p = b.pose.transform_point(Vec3::from(v)) - b.pose.translation;
            edge = edge.max(p.x.hypot(p.z));
            bottom = bottom.min(p.y);
            assert!(p.y <= 0.12 * plate.radius + 1e-6);
        }
        assert!((edge - plate.radius).abs() < 1e-6 && bottom == 0.0);
        plate.optical_opacity = 0.0;
        assert!(body(&plate, true, &surface).is_none());

        rows.retain(|o| o.kind != WorldObjectKind::PressurePlate);
        let rock = rows.iter().position(|o| o.kind == WorldObjectKind::Obstacle).unwrap();
        let vent = rows.iter().position(|o| o.kind == WorldObjectKind::Hazard).unwrap();
        let frame = |objs| {
            LiveBrainPresentationFrameResource::from_current_frame(
                LiveBrainPresentationFrame::try_new(Vec::new(), alife_core::Tick(8), objs).unwrap(),
            )
        };
        let mut app = App::new();
        app.insert_resource(Assets::<StandardMaterial>::default())
            .insert_resource(surface)
            .insert_resource(frame(rows.clone()))
            .add_systems(Update, project);
        let obs = |app: &mut App| {
            app.world_mut()
                .query::<(Entity, &Landmark, &Transform, &MeshMaterial3d<StandardMaterial>)>()
                .iter(app.world())
                .map(|(e, b, t, m)| (b.id.raw(), (e, t.translation, m.0.clone())))
                .collect::<BTreeMap<_, _>>()
        };
        app.update();
        let id = rows[rock].id.raw();
        let first = obs(&mut app)[&id].clone();
        rows[rock].position.x += 3.0;
        rows[rock].grounded_physical.color = [1.0, 0.0, 0.0];
        rows[vent].consumed = true;
        app.insert_resource(frame(rows.clone()));
        app.update();
        let moved = obs(&mut app);
        assert_eq!((moved.len(), moved[&id].0, moved[&id].1.x), (1, first.0, first.1.x + 3.0));
        rows[rock].kind = WorldObjectKind::Hazard;
        app.insert_resource(frame(rows));
        app.update();
        assert_ne!(obs(&mut app)[&id].0, first.0);
        app.insert_resource(frame(Vec::new()));
        app.update();
        assert!(obs(&mut app).is_empty());
    }
}

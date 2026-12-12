//! A soft foot of shade at an actual displayed object's contact with the soil.
//! One unlit material serves the habitat. The patch is a child for lifetime
//! only: a rolling rattle must never turn its shade upright.
use super::*;
use bevy::{
    light::{NotShadowCaster, NotShadowReceiver},
    prelude::*,
    transform::TransformSystems,
};

#[derive(Component)]
pub(super) struct ContactArea(f32);
impl ContactArea {
    /// World-space outer radius of this model's soft contact edge.
    pub(super) fn new(radius: f32) -> Self {
        Self(radius)
    }
}

#[derive(Component)]
struct Pool {
    model: Option<Entity>,
    posts: Option<(Entity, f32)>,
    last: Option<(Transform, f32)>,
}

pub(super) fn install(app: &mut App) {
    if !app.world().contains_resource::<AssetServer>() {
        return;
    }
    app.add_systems(
        Update,
        attach.in_set(ProductionVoxelPresentationSet::RootReaders),
    )
    .add_systems(PostUpdate, seat.before(TransformSystems::Propagate));
}
fn attach(
    mut commands: Commands,
    areas: Query<(Entity, Option<&Children>), Added<ContactArea>>,
    art: Query<&SceneRoot, With<live_food_projection::CareArt>>,
    models: Query<(Entity, &ChildOf), Added<hearthling::HearthlingModel>>,
    island: Option<Res<island::IslandActive>>,
    fallback: Query<(), With<crate::Fvr11ProductionContactShadow>>,
    meshes: Option<ResMut<Assets<Mesh>>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
    mut print: Local<Option<(Handle<Mesh>, Handle<StandardMaterial>)>>,
) {
    // The low shadow profile already supplies its own creature discs.
    let paws = island.is_some() && !models.is_empty() && fallback.is_empty();
    if areas.is_empty() && !paws {
        return;
    }
    let (Some(mut meshes), Some(mut materials)) = (meshes, materials) else {
        return;
    };
    let (mesh, material) = print.get_or_insert_with(|| {
        (
            meshes.add(penumbra(None)),
            materials.add(StandardMaterial {
                alpha_mode: AlphaMode::Blend,
                depth_bias: 2.0,
                unlit: true,
                ..default()
            }),
        )
    });
    let mut spawn = |source, model, posts: Option<(Entity, f32)>| {
        let shape = posts.map_or_else(
            || mesh.clone(),
            |(_, span)| meshes.add(penumbra(Some(span))),
        );
        commands.spawn((
            Name::new("Ground contact"),
            Pool {
                model,
                posts,
                last: None,
            },
            ChildOf(source),
            Mesh3d(shape),
            MeshMaterial3d(material.clone()),
            Visibility::Hidden,
            NotShadowCaster,
            NotShadowReceiver,
            bevy::picking::Pickable::IGNORE,
        ));
    };
    for (source, children) in &areas {
        let posts = children.into_iter().flatten().find_map(|&id| {
            let path = art.get(id).ok()?.0.path()?;
            // Half-spans at ground level on the splayed Orchard uprights.
            match path.path().file_name()?.to_str()? {
                "rope_swing.glb" => Some((id, 1.406)),
                "wind_chime_arch.glb" => Some((id, 1.156)),
                _ => None,
            }
        });
        spawn(source, None, posts);
    }
    if paws {
        for (model, root) in &models {
            spawn(root.parent(), Some(model), None);
        }
    }
}

/// Fit a single plane through both post contacts. Work in the parent's local
/// space so the child transform also cancels parent scale on uneven ground.
fn post_pose(
    source: &Transform,
    art: &Transform,
    span: f32,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Option<Transform> {
    if source.scale.min_element() <= 0. || art.scale.min_element() <= 0. {
        return None;
    }
    // Before articulation the art may still carry a transient local Z swing.
    // Only the yaw belongs to the frame. Both sets of posts rake back 97 mm.
    let yaw = Quat::from_rotation_y(art.rotation.to_euler(EulerRot::YXZ).0);
    let center = art.translation - yaw * Vec3::Z * (0.097 * art.scale.z);
    let side = yaw * Vec3::X * (span * art.scale.x);
    let depth = yaw * Vec3::Z * (0.16 * art.scale.z);
    let vertical = (source.rotation.inverse() * Vec3::Y) / source.scale;
    let seat = |at: Vec3| {
        let world = source.transform_point(at);
        let delta = surface.height(world)? - world.y;
        (delta.abs() <= 0.18 * art.scale.y * source.scale.y)
            .then_some(at + vertical * (delta + 0.006))
    };
    let left = seat(center - side)?;
    let right = seat(center + side)?;
    let across = (right - left) / (2. * span);
    let along = (seat(center + depth)? - seat(center - depth)?) / 0.32;
    let x = across.try_normalize()?;
    let up = along.cross(x).try_normalize()?;
    Some(Transform {
        translation: (right + left) * 0.5,
        rotation: Quat::from_mat3(&Mat3::from_cols(x, up, x.cross(up))),
        scale: Vec3::new(across.length(), 1., along.length()),
    })
}

/// A tangent to the rendered soil, never a horizontal sticker through a slope.
/// Missing central ground, an object well above it, or a real grip has no print.
fn foot_pose(
    source: Transform,
    radius: f32,
    surface: &creature_grounding::RenderedTerrainSurface,
    paws: bool,
) -> Option<Transform> {
    if !radius.is_finite() || radius <= 0.0 || source.scale.min_element() <= 0.0 {
        return None;
    }
    // The soles straddle local X = +/-0.14 and extend forward along +Z.
    // One soft oval spans the stride without stamping stationary footprints.
    let mut center = source.translation;
    if paws {
        center += source.rotation * Vec3::Z * (0.18 * radius);
    }
    let h = surface.height(center)?;
    let clearance = if paws { 0.16 } else { radius * 1.7 + 0.10 };
    if !(-0.025..=clearance).contains(&(center.y - h)) {
        return None;
    }
    let slope = |axis: Vec3| {
        let step = radius * 0.68;
        let low = surface.height(center - axis * step).unwrap_or(h);
        let high = surface.height(center + axis * step).unwrap_or(h);
        (high - low) / (step * 2.0)
    };
    let normal = Vec3::new(-slope(Vec3::X), 1.0, -slope(Vec3::Z));
    // Transform the plane normal by the transpose of the parent's linear
    // transform. Decomposing an inverse matrix loses shear on broad bodies.
    let inverse = source.rotation.inverse();
    let local_up = (source.scale * (inverse * normal)).normalize();
    let offset = center.with_y(h + 0.006) - source.translation;
    let depth = if paws { radius * 0.74 } else { radius };
    Some(Transform {
        translation: (inverse * offset) / source.scale,
        rotation: Quat::from_rotation_arc(Vec3::Y, local_up),
        scale: Vec3::new(radius, radius, depth) / source.scale,
    })
}

fn seat(
    surface: Option<Res<creature_grounding::RenderedTerrainSurface>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    gfx: Option<Res<super::settings_runtime::GraphicsQualityRuntime>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    art: Query<Ref<Transform>, (With<live_food_projection::CareArt>, Without<Pool>)>,
    models: Query<
        &Transform,
        (
            With<hearthling::HearthlingModel>,
            With<bevy::scene::SceneInstance>,
            Without<Pool>,
        ),
    >,
    sources: Query<
        (
            Option<&ContactArea>,
            &Transform,
            Option<&live_food_projection::LiveCareObject>,
            Option<&ProductionCreatureAssemblyRoot>,
        ),
        Without<Pool>,
    >,
    mut pools: Query<(&ChildOf, &mut Pool, &mut Transform, &mut Visibility)>,
) {
    if gfx.is_some_and(|g| !g.contact_shadows_enabled) {
        for (_, mut pool, _, mut visible) in &mut pools {
            pool.last = None;
            visible.set_if_neq(Visibility::Hidden);
        }
        return;
    }
    let Some(surface) = surface else {
        return;
    };
    let held = hand.as_ref().and_then(|h| h.held);
    for (child, mut pool, mut local, mut visible) in &mut pools {
        let Ok((area, source, care, actor)) = sources.get(child.parent()) else {
            continue;
        };
        let radius = if let Some(model) = pool.model {
            // Follow the actual stage/LOD scene, including while it streams.
            if actor.is_some_and(|a| Some(a.stable_id) == held) {
                0.0
            } else {
                models
                    .get(model)
                    .map_or(0.0, |pose| 0.34 * source.scale.x * pose.scale.x)
            }
        } else if care.is_some_and(|id| {
            Some(id.0) == held
                || frame
                    .as_ref()
                    .and_then(|f| f.current.object(id.0))
                    .is_some_and(|body| !can_cast(body))
        }) {
            // Never reveal a transparent or carried object through its shadow.
            0.0
        } else {
            area.map_or(0.0, |a| a.0)
        };
        let state = (*source, radius);
        let posts = if let Some((id, span)) = pool.posts {
            let Ok(pose) = art.get(id) else {
                pool.last = None;
                visible.set_if_neq(Visibility::Hidden);
                continue;
            };
            Some((pose, span))
        } else {
            None
        };
        if !surface.is_changed()
            && pool.last == Some(state)
            && posts.as_ref().is_none_or(|(pose, _)| !pose.is_changed())
        {
            continue;
        }
        pool.last = Some(state);
        let pose = match posts {
            Some((pose, span)) if radius > 0. => post_pose(source, &pose, span, &surface),
            Some(_) => None,
            None => foot_pose(*source, radius, &surface, pool.model.is_some()),
        };
        if let Some(pose) = pose {
            local.set_if_neq(pose);
            visible.set_if_neq(Visibility::Inherited);
        } else {
            visible.set_if_neq(Visibility::Hidden);
        }
    }
}

fn can_cast(body: &alife_world::WorldObject) -> bool {
    body.carried_by.is_none() && body.optical_opacity >= 1.0 && body.optical_opacity.is_finite()
}

fn penumbra(posts: Option<f32>) -> Mesh {
    let mut points = Vec::new();
    // Unlit coloured pigment can brighten the soil at night. Attenuate
    // the light already there and let the directional shadow own the reach.
    let pigment = |alpha| [0., 0., 0., alpha];
    let mut colors = Vec::new();
    let mut triangles = Vec::new();
    let mut disc = |center: f32, extent: f32, steps: u32| {
        let origin = points.len() as u32;
        points.push([center, 0., 0.]);
        colors.push(pigment(0.38));
        for (band, (radius, alpha)) in [(0.32, 0.32), (0.57, 0.18), (0.79, 0.055), (1., 0.)]
            .into_iter()
            .enumerate()
        {
            let first = origin + 1 + band as u32 * steps;
            for i in 0..steps {
                let (z, x) = (std::f32::consts::TAU * i as f32 / steps as f32).sin_cos();
                points.push([center + extent * radius * x, 0., extent * radius * z]);
                colors.push(pigment(alpha));
                let a = first + i;
                let b = first + (i + 1) % steps;
                if band == 0 {
                    triangles.extend([origin, b, a]);
                } else {
                    triangles.extend([a - steps, b, a, a - steps, b - steps, b]);
                }
            }
        }
    };
    // Same 140 triangles and one draw. Each 10 cm radius post covers a dense core.
    if let Some(span) = posts {
        disc(-span, 0.23, 10);
        disc(span, 0.23, 10);
    } else {
        disc(0., 1., 20);
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; points.len()]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(triangles));
    mesh
}

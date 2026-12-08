//! Render the world-owned sanctuary layout using its authored glTF scenes.
use super::*;
use alife_world::sanctuary::{sanctuary_placements, SanctuaryModel};
use bevy::camera::primitives::Aabb;
use bevy::gltf::GltfAssetLabel;

#[derive(Component)]
struct SanctuaryLod {
    scenes: [Handle<Scene>; 3],
    active: usize,
}

#[derive(Component)]
struct CanopyLeaf;

#[derive(Component)]
struct HearthLight {
    emberstone: bool,
}

#[derive(Component)]
struct RainPuddle;

#[derive(Component)]
struct EmberMote {
    source: Vec3,
    index: u8,
    emberstone: bool,
}

pub(super) fn start(world: &mut World, terrain: &alife_world::WorldTerrain) {
    let server = world.resource::<AssetServer>().clone();
    let mote_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Sphere::new(0.031).mesh().uv(8, 4));
    let mote_material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.57, 0.16),
            emissive: LinearRgba::rgb(13.0, 4.6, 0.28),
            ..default()
        });
    spawn_puddles(world, terrain);
    for placement in sanctuary_placements(terrain) {
        let model = placement.model;
        let path = format!("landscape/island-v2/sanctuary/{}.glb", model.asset());
        let load = |lod| server.load::<Scene>(GltfAssetLabel::Scene(lod).from_asset(path.clone()));
        let pose = Transform::from_xyz(
            placement.position.x,
            placement.position.y,
            placement.position.z,
        )
        .with_rotation(Quat::from_rotation_y(placement.yaw))
        .with_scale(Vec3::splat(placement.scale));
        let mut root = world.spawn((
            Name::new(model.asset()),
            SceneRoot(load(0)),
            pose,
            Fvr04ProductionRuntimeSceneRoot,
            bevy::picking::Pickable::IGNORE,
        ));
        root.observe(configure_scene);
        if model.has_lod() {
            root.insert(SanctuaryLod {
                scenes: std::array::from_fn(load),
                active: 0,
            });
        }
        if matches!(model, SanctuaryModel::Pavilion | SanctuaryModel::Emberstone) {
            let emberstone = model == SanctuaryModel::Emberstone;
            let offset = if emberstone {
                Vec3::new(0., 0.83, 0.)
            } else {
                Vec3::new(0., 0.86, -2.01)
            };
            let source = pose.transform_point(offset);
            world.spawn((
                Name::new(if emberstone {
                    "Volcanic glow"
                } else {
                    "Pavilion firelight"
                }),
                Transform::from_translation(source),
                HearthLight { emberstone },
                PointLight {
                    intensity: 180.,
                    color: Color::srgb(1., 0.49, 0.18),
                    range: if emberstone { 5.5 } else { 9. },
                    radius: 0.24,
                    shadows_enabled: !emberstone,
                    ..default()
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            for index in 0..10 {
                world.spawn((
                    EmberMote {
                        source,
                        index,
                        emberstone,
                    },
                    Mesh3d(mote_mesh.clone()),
                    MeshMaterial3d(mote_material.clone()),
                    Transform::from_translation(source),
                    Visibility::Hidden,
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
    }
}

fn spawn_puddles(world: &mut World, terrain: &alife_world::WorldTerrain) {
    let mesh = world.resource_mut::<Assets<Mesh>>().add(Circle::new(1.));
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgba(0.25, 0.39, 0.49, 0.36),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.18,
            reflectance: 0.66,
            cull_mode: None,
            ..default()
        });
    for ([x, z], radius) in alife_world::sanctuary::RAIN_PUDDLES {
        if let Some((y, [dx, dz])) = terrain.surface().sample(x, z) {
            let normal = Vec3::new(-dx, 1., -dz).normalize();
            world.spawn((
                RainPuddle,
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::from_xyz(x, y + 0.04, z)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, normal))
                    .with_scale(Vec3::splat(radius)),
                Visibility::Hidden,
                NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}

fn configure_scene(
    ready: On<bevy::scene::SceneInstanceReady>,
    children: Query<&Children>,
    names: Query<&Name>,
    mut commands: Commands,
) {
    for child in children.iter_descendants(ready.entity) {
        let mut entity = commands.entity(child);
        entity.insert(bevy::picking::Pickable::IGNORE);
        if let Ok(name) = names.get(child) {
            if name.as_str().starts_with("Canopy_") {
                entity.insert(CanopyLeaf);
            } else if name.as_str().starts_with("Fruit_") {
                // The `alife_world` food objects supply the fruit a Hearthling can take.
                entity.insert(Visibility::Hidden);
            }
        }
    }
}

pub(in crate::production_voxel_renderer) fn update(world: &mut World) {
    let Some(climate) = atmosphere::world_climate(world) else {
        return;
    };
    let puddles = if climate.weather == alife_world::IslandWeather::Rain {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for mut visibility in world
        .query_filtered::<&mut Visibility, With<RainPuddle>>()
        .iter_mut(world)
    {
        visibility.set_if_neq(puddles);
    }
    let Some(camera) = world
        .query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>()
        .iter(world)
        .next()
        .copied()
    else {
        return;
    };
    let focus = world
        .get_resource::<IslandAssets>()
        .map(|terrain| focus_on_surface(&camera, &terrain.surface))
        .unwrap_or(camera.translation);
    for (pose, mut scene, mut lod) in world
        .query::<(&Transform, &mut SceneRoot, &mut SanctuaryLod)>()
        .iter_mut(world)
    {
        let distance = pose.translation.xz().distance(focus.xz());
        let level = if distance < 50. {
            0
        } else if distance < 150. {
            1
        } else {
            2
        };
        if lod.active != level {
            scene.0 = lod.scenes[level].clone();
            lod.active = level;
        }
    }
    let creatures: Vec<_> = world
        .query_filtered::<&Transform, With<ProductionCreatureAssemblyRoot>>()
        .iter(world)
        .map(|pose| pose.translation + Vec3::Y * 0.8)
        .collect();
    for (pose, bounds, mut visibility) in world
        .query_filtered::<(&GlobalTransform, &Aabb, &mut Visibility), With<CanopyLeaf>>()
        .iter_mut(world)
    {
        let center = pose.transform_point(bounds.center.into());
        let radius = bounds.half_extents.min_element().max(1.6);
        let hides_body = creatures.iter().any(|at| {
            let sight = *at - camera.translation;
            let t = (center - camera.translation).dot(sight) / sight.length_squared().max(0.001);
            (0. ..1.).contains(&t)
                && (center - camera.translation - sight * t).length_squared() < radius * radius
        });
        visibility.set_if_neq(if hides_body {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        });
    }
    let evening = matches!(
        climate.phase(),
        alife_world::DayPhase::Dusk | alife_world::DayPhase::Night
    );
    let elapsed = world.resource::<Time>().elapsed_secs();
    for (hearth, mut light) in world
        .query::<(&HearthLight, &mut PointLight)>()
        .iter_mut(world)
    {
        let base = if hearth.emberstone {
            2400.
        } else if evening {
            3900.
        } else {
            220.
        };
        light.intensity =
            base * (1. + (elapsed * 11.3).sin() * 0.085 + (elapsed * 20.7).sin() * 0.055);
    }
    for (mote, mut pose, mut visibility) in world
        .query::<(&EmberMote, &mut Transform, &mut Visibility)>()
        .iter_mut(world)
    {
        let active = (mote.emberstone || evening) && focus.distance(mote.source) < 85.;
        if active {
            let index = f32::from(mote.index);
            let t = (elapsed * (0.41 + index * 0.009) + index * 0.173).fract();
            let angle = 2.399_96 * index + t * 2.;
            let drift = 0.11 + 0.20 * t;
            pose.translation =
                mote.source + Vec3::new(angle.cos() * drift, t * 1.65, angle.sin() * drift);
            pose.scale = Vec3::splat((1. - t).sqrt() * (0.49 + 0.065 * index));
        }
        visibility.set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

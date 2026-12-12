//! One transparent draw for the whole local shower. The shader moves every
//! streak in world space and clips it against the island and sanctuary.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    mesh::{Indices, PrimitiveTopology},
    pbr::{Material, MaterialPlugin},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Shower {
    #[uniform(0)]
    bounds: Vec4,
    #[texture(1)]
    #[sampler(2)]
    heights: Handle<Image>,
    #[uniform(3)]
    pavilion: Vec4,
    #[uniform(4)]
    bridge: Vec4,
}

impl Material for Shower {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_rain.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_rain.wgsl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn enable_shadows() -> bool {
        false
    }
    fn enable_prepass() -> bool {
        false
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<Shower>::default());
}

#[derive(Component)]
struct RainField;

// A normalized particle index lets lower settings reject whole quads before
// the height lookup. All four vertices of a drop have the same seed.
const DROPS: u32 = 8192;
fn rain_mesh() -> Mesh {
    let mut vertices = Vec::with_capacity(4 * DROPS as usize);
    let mut indices = Vec::with_capacity(6 * DROPS as usize);
    for i in 0..DROPS {
        let t = (i as f32 + 0.5) / DROPS as f32;
        let k = i * 4;
        vertices.extend([[-1., -1., t], [1., -1., t], [1., 1., t], [-1., 1., t]]);
        indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vertices)
    .with_inserted_indices(Indices::U32(indices))
}

fn structures(surface: &alife_world::TerrainSurface) -> (Vec4, Vec4) {
    use alife_world::sanctuary::{BRIDGE_XZ, PAVILION_XZ};
    let [x, z] = PAVILION_XZ;
    // Same foundation sink, eaves and ridge as the placement and thatch mesh.
    let floor = surface.bed_height(x, z).unwrap_or_default() - 0.10;
    let pavilion = Vec4::new(x, z, floor + 3.26, floor + 5.71);
    let [x, z] = BRIDGE_XZ;
    let deck = surface.height(x, z).unwrap_or_default();
    (pavilion, Vec4::new(x, z, deck, 11.))
}

pub(super) fn spawn(world: &mut World, surface: &alife_world::TerrainSurface) {
    let maps = world.resource::<materials::IslandMaterials>();
    let (pavilion, bridge) = structures(surface);
    let field = Shower {
        bounds: maps.bounds,
        heights: maps.heights.clone(),
        pavilion,
        bridge,
    };
    let material = world.resource_mut::<Assets<Shower>>().add(field);
    let mesh = world.resource_mut::<Assets<Mesh>>().add(rain_mesh());
    world.spawn((
        Name::new("Island rainfall"),
        RainField,
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::default(),
        Visibility::Hidden,
        NoFrustumCulling,
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

pub(super) fn sync(
    world: &mut World,
    focus: Vec3,
    span: f32,
    raining: bool,
    tier: crate::player_settings::QualityLevelWithOff,
) {
    use crate::player_settings::QualityLevelWithOff::*;
    let density = match tier {
        Off => 0.,
        Low => 0.22,
        Medium => 0.52,
        High => 1.,
    };
    for (mut pose, mut visibility) in world
        .query_filtered::<(&mut Transform, &mut Visibility), With<RainField>>()
        .iter_mut(world)
    {
        if raining && density > 0. {
            // Scale carries the fraction of active drops and the field radius.
            pose.set_if_neq(
                Transform::from_translation(focus).with_scale(Vec3::new(density, 1., span)),
            );
            visibility.set_if_neq(Visibility::Inherited);
        } else {
            visibility.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player_settings::QualityLevelWithOff;
    #[test]
    fn dry_and_off_hide_the_field_and_density_tracks_quality() {
        let mut world = World::new();
        let entity = world
            .spawn((RainField, Transform::default(), Visibility::Inherited))
            .id();
        let focus = Vec3::new(15., 9., 130.);
        for (rain, tier, visible) in [
            (false, QualityLevelWithOff::High, false),
            (true, QualityLevelWithOff::Low, true),
            (true, QualityLevelWithOff::Off, false),
            (true, QualityLevelWithOff::High, true),
            (false, QualityLevelWithOff::High, false),
        ] {
            sync(&mut world, focus, 18., rain, tier);
            assert_eq!(
                world.get::<Visibility>(entity) == Some(&Visibility::Inherited),
                visible
            );
            if visible {
                let pose = world.get::<Transform>(entity).unwrap();
                assert_eq!(pose.translation, focus);
                assert_eq!(
                    pose.scale.x == 1.,
                    matches!(tier, QualityLevelWithOff::High)
                );
            }
        }
    }

    #[test]
    fn rain_obstacles_follow_the_live_layout_and_walkable_deck() {
        let terrain = alife_world::island_v2_terrain();
        let (roof, bridge) = structures(terrain.surface());
        let pavilion = alife_world::sanctuary::sanctuary_placements(&terrain)
            .into_iter()
            .find(|p| p.model == alife_world::sanctuary::SanctuaryModel::Pavilion)
            .unwrap();
        assert_eq!(
            roof.xy(),
            Vec2::new(pavilion.position.x, pavilion.position.z)
        );
        assert!((roof.z - pavilion.position.y - 3.26).abs() < 0.01);
        assert!(bridge.z > terrain.surface().bed_height(bridge.x, bridge.y).unwrap() + 1.);
    }
}

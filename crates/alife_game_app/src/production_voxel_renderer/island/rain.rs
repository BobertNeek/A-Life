//! One transparent draw for the whole local shower, clipped against the island and sanctuary.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin},
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError},
    shader::ShaderRef,
};

#[derive(Clone, Copy, ShaderType)]
struct RainCover {
    pavilion: Vec4,
    bridge: Vec4,
    banks: Vec4,
    tree_den: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Shower {
    #[uniform(0)]
    bounds: Vec4,
    #[texture(1)]
    #[sampler(2)]
    heights: Handle<Image>,
    #[uniform(3)]
    cover: RainCover,
}

impl Material for Shower {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_rain.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_rain.wesl".into()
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
    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        materials::strip_unshadowed_view_shader_defs(descriptor);
        Ok(())
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<Shower>::default());
}

#[derive(Component)]
struct RainField;

const DROPS: u32 = 8192;
fn rain_mesh() -> Mesh {
    let mut verts = Vec::with_capacity(4 * DROPS as usize);
    let mut idx = Vec::with_capacity(6 * DROPS as usize);
    for i in 0..DROPS {
        let (t, k) = ((i as f32 + 0.5) / DROPS as f32, i * 4);
        verts.extend([[-1., -1., t], [1., -1., t], [1., 1., t], [-1., 1., t]]);
        idx.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, verts)
        .with_inserted_indices(Indices::U32(idx))
}

fn structures(surface: &alife_world::TerrainSurface) -> RainCover {
    use alife_world::sanctuary::{BRIDGE_XZ, MOTHER_TREE_XZ, PAVILION_XZ};
    let [px, pz] = PAVILION_XZ;
    let floor = surface.bed_height(px, pz).unwrap_or_default() - 0.10;
    let [bx, bz] = BRIDGE_XZ;
    let bridge = Vec4::new(bx, bz, 11., 1.19);
    let corner = |dx: f32, dz: f32| surface.bed_height(bx + dx, bz + dz).unwrap_or_default() + 0.055;
    let [mx, mz] = MOTHER_TREE_XZ;
    RainCover {
        pavilion: Vec4::new(px, pz, floor + 3.26, floor + 5.71),
        bridge,
        banks: Vec4::new(
            corner(-bridge.z, -bridge.w),
            corner(bridge.z, -bridge.w),
            corner(-bridge.z, bridge.w),
            corner(bridge.z, bridge.w),
        ),
        tree_den: Vec4::new(mx, mz, 2.5, 2.6),
    }
}

pub(super) fn spawn(world: &mut World, surface: &alife_world::TerrainSurface) {
    let maps = world.resource::<materials::IslandMaterials>();
    let field = Shower { bounds: maps.bounds, heights: maps.heights.clone(), cover: structures(surface) };
    let mat = world.resource_mut::<Assets<Shower>>().add(field);
    let mesh = world.resource_mut::<Assets<Mesh>>().add(rain_mesh());
    world.spawn((
        Name::new("Island rainfall"),
        RainField,
        Mesh3d(mesh),
        MeshMaterial3d(mat),
        Transform::default(),
        Visibility::Hidden,
        NoFrustumCulling,
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn move_pavilion(world: &mut World, p: Vec3) {
    for (_, rain) in world.resource_mut::<Assets<Shower>>().iter_mut() {
        rain.cover.pavilion = Vec4::new(p.x, p.z, p.y + 3.26, p.y + 5.71);
    }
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
    for (mut pose, mut vis) in
        world.query_filtered::<(&mut Transform, &mut Visibility), With<RainField>>().iter_mut(world)
    {
        if raining && density > 0. {
            pose.set_if_neq(Transform::from_translation(focus).with_scale(Vec3::new(density, 1., span)));
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

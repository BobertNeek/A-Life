//! Single-pass contact and geographic geology across all island mesh resolutions.
mod escarpments;
use super::*;
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

type TerrainMaterial = ExtendedMaterial<StandardMaterial, Geography>;

#[derive(Asset, AsBindGroup, TypePath, Clone)]
struct Geography {
    #[texture(100)]
    #[sampler(101)]
    pigment: Handle<Image>,
    #[texture(102)]
    #[sampler(103)]
    relief: Handle<Image>,
    #[texture(104)]
    #[sampler(105)]
    root_map: Handle<Image>,
    #[texture(106)]
    #[sampler(107)]
    contact_normal: Handle<Image>,
    #[texture(108)]
    #[sampler(109)]
    contact_roughness: Handle<Image>,
    #[uniform(110)]
    tuning: Vec4,
    #[texture(111)]
    #[sampler(112)]
    ground: Handle<Image>,
    #[uniform(113)]
    bounds: Vec4,
    #[texture(114)]
    #[sampler(115)]
    garden_cover: Handle<Image>,
    #[uniform(116)]
    meadow: foliage::MeadowCover,
    #[texture(117)]
    edit_mask: Handle<Image>,
}

impl MaterialExtension for Geography {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_terrain.wesl".into()
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());
    app.add_systems(
        PostUpdate,
        bind_layers.after(super::atmosphere::sync).before(bevy::transform::TransformSystems::Propagate),
    );
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn bind_layers(
    island: Option<Res<IslandAssets>>,
    maps: Option<Res<super::materials::IslandMaterials>>,
    garden: Option<Res<garden_ground::Cover>>,
    wind: Option<Res<foliage::WindMaterials>>,
    gfx: Option<Res<super::super::settings_runtime::GraphicsQualityRuntime>>,
    gltfs: Res<Assets<Gltf>>,
    base_materials: Res<Assets<StandardMaterial>>,
    mut pbr: GltfMaterials,
    mut materials: ResMut<Assets<TerrainMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut cached: Local<Option<(AssetId<Image>, Handle<TerrainMaterial>)>>,
    mut commands: Commands,
    chunks: Query<Entity, (Or<(With<TerrainLod>, With<portrait::Boulder>)>, With<MeshMaterial3d<StandardMaterial>>)>,
) {
    let Some(island) = island.filter(|i| i.v2) else {
        *cached = None;
        return;
    };
    let (Some(maps), Some(garden), Some(wind)) = (maps, garden, wind) else { return };
    let Some(gltf) = gltfs.get(&island.terrain) else { return };
    let Some(contact) = gltf.named_materials.get("Contact geology").and_then(|h| base_materials.get(pbr.standard(h)))
    else {
        return;
    };
    let tuning =
        Vec4::new(gfx.as_deref().map_or(1.0, |g| g.ao_strength), garden.mapping.x, garden.mapping.y, garden.mapping.z);
    if cached.as_ref().is_none_or(|(id, _)| *id != maps.heights.id()) {
        let Some(geo) = gltf.named_materials.get("Catchment geology").and_then(|h| base_materials.get(pbr.standard(h)))
        else {
            return;
        };
        let (Some(pigment), Some(relief)) = (&geo.base_color_texture, &geo.normal_map_texture) else { return };
        let mut base = contact.clone();
        let (Some(contact_normal), Some(contact_roughness)) =
            (base.normal_map_texture.take(), base.metallic_roughness_texture.take())
        else {
            return;
        };
        base.base_color_texture = None;
        base.occlusion_texture = None;
        let mat = materials.add(TerrainMaterial {
            base,
            extension: Geography {
                ground: maps.heights.clone(),
                bounds: maps.bounds,
                pigment: pigment.clone(),
                relief: relief.clone(),
                root_map: wind.root_map.clone(),
                meadow: wind.cover,
                edit_mask: wind.edit_mask.clone(),
                contact_normal,
                contact_roughness,
                garden_cover: garden.image.clone(),
                tuning,
            },
        });
        escarpments::spawn(&mut commands, &mut meshes, &mat, &island.surface);
        *cached = Some((maps.heights.id(), mat));
    }
    let Some((_, handle)) = cached.as_ref() else { return };
    if materials.get(handle).is_some_and(|m| {
        m.base.perceptual_roughness != contact.perceptual_roughness
            || m.extension.tuning != tuning
            || m.extension.garden_cover != garden.image
            || m.extension.meadow != wind.cover
            || m.extension.edit_mask != wind.edit_mask
    }) {
        let mut m = materials.get_mut(handle).expect("cached terrain material");
        m.base.perceptual_roughness = contact.perceptual_roughness;
        m.extension.tuning = tuning;
        m.extension.garden_cover = garden.image.clone();
        m.extension.meadow = wind.cover;
        m.extension.edit_mask = wind.edit_mask.clone();
    }
    for entity in &chunks {
        commands.entity(entity).remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(handle.clone()));
    }
}

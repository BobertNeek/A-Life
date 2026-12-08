//! Single-pass contact and geographic geology for the near island mesh.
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
}

impl MaterialExtension for Geography {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_terrain.wgsl".into()
    }
}

#[derive(Component)]
struct ContactLayers;

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());
    app.add_systems(
        bevy::prelude::PostUpdate,
        bind_layers
            .after(super::atmosphere::sync)
            .before(bevy::transform::TransformSystems::Propagate),
    );
}

fn bind_layers(
    island: Option<Res<IslandAssets>>,
    gltfs: Res<Assets<Gltf>>,
    base_materials: Res<Assets<StandardMaterial>>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
    mut cached: Local<Option<(AssetId<Gltf>, Handle<TerrainMaterial>)>>,
    mut commands: Commands,
    chunks: Query<(Entity, &TerrainLod, Has<ContactLayers>)>,
) {
    let Some(island) = island.filter(|island| island.v2) else {
        *cached = None;
        return;
    };
    let Some(gltf) = gltfs.get(&island.terrain) else {
        return;
    };
    let Some(contact) = gltf
        .named_materials
        .get("Contact geology")
        .and_then(|handle| base_materials.get(handle))
    else {
        return;
    };
    if cached
        .as_ref()
        .is_none_or(|(id, _)| *id != island.terrain.id())
    {
        let Some(geo) = gltf
            .named_materials
            .get("Catchment geology")
            .and_then(|handle| base_materials.get(handle))
        else {
            return;
        };
        let (Some(pigment), Some(relief)) = (&geo.base_color_texture, &geo.normal_map_texture)
        else {
            return;
        };
        let material = materials.add(TerrainMaterial {
            base: contact.clone(),
            extension: Geography {
                pigment: pigment.clone(),
                relief: relief.clone(),
            },
        });
        *cached = Some((island.terrain.id(), material));
    }
    let Some((_, handle)) = cached.as_ref() else {
        return;
    };
    if materials
        .get(handle)
        .is_some_and(|material| material.base.perceptual_roughness != contact.perceptual_roughness)
    {
        materials
            .get_mut(handle)
            .expect("cached terrain material")
            .base
            .perceptual_roughness = contact.perceptual_roughness;
    }
    for (entity, lod, layered) in &chunks {
        match (lod.current == 0, layered) {
            (true, false) => {
                commands
                    .entity(entity)
                    .remove::<MeshMaterial3d<StandardMaterial>>()
                    .insert((MeshMaterial3d(handle.clone()), ContactLayers));
            }
            (false, true) => {
                commands
                    .entity(entity)
                    .remove::<(MeshMaterial3d<TerrainMaterial>, ContactLayers)>()
                    .insert(MeshMaterial3d(lod.materials[lod.current].clone()));
            }
            _ => {}
        }
    }
}

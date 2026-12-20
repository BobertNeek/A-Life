//! Atlas-backed PBR materials for the display-only production terrain.

use std::collections::BTreeMap;

use bevy::{
    image::{ImageAddressMode, ImageFilterMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor},
    prelude::{AlphaMode, App, AssetServer, Assets, Color, Handle, Image, Resource, StandardMaterial},
};

use crate::{Fvr03ProductionVoxelMaterialKind as M, Fvr11TerrainSurfaceRole as R};

pub(crate) const TERRAIN_ALBEDO_ATLAS_PATH: &str = "production_voxel_v1/terrain/terrain_albedo_atlas.png";
pub(crate) const TERRAIN_NORMAL_ATLAS_PATH: &str = "production_voxel_v1/terrain/terrain_normal_atlas.png";
pub(crate) const TERRAIN_ORM_ATLAS_PATH: &str = "production_voxel_v1/terrain/terrain_orm_atlas.png";

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProductionTerrainMaterialSpec {
    pub kind: M,
    pub top_slot: u8,
    pub side_slot: u8,
    pub base_tint: [f32; 4],
    pub perceptual_roughness: f32,
    pub base_color_path: &'static str,
    pub normal_path: &'static str,
    pub orm_path: &'static str,
}

impl ProductionTerrainMaterialSpec {
    pub fn atlas_slot(self, role: R) -> u8 {
        if role == R::Cliff {
            self.side_slot
        } else {
            self.top_slot
        }
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct Fvr11ProductionTerrainMaterialContract {
    pub material_count: usize,
    pub atlas_dimensions: [u32; 2],
    pub base_color_path: &'static str,
    pub normal_path: &'static str,
    pub orm_path: &'static str,
    pub real_assets_requested: bool,
    pub display_only: bool,
}

pub(crate) struct TerrainMaterialLibrary {
    top: BTreeMap<M, Handle<StandardMaterial>>,
    side: BTreeMap<M, Handle<StandardMaterial>>,
    transition: BTreeMap<M, Handle<StandardMaterial>>,
    pub water: Handle<StandardMaterial>,
}

impl TerrainMaterialLibrary {
    pub fn handle_for(&self, role: R, material: M) -> Handle<StandardMaterial> {
        let map = match role {
            R::Water => return self.water.clone(),
            R::Top => &self.top,
            R::Cliff => &self.side,
            R::Transition => &self.transition,
        };
        map.get(&material).unwrap_or_else(|| panic!("missing FVR11 terrain material {role:?}/{material:?}")).clone()
    }
}

#[derive(Clone)]
struct TerrainTextureHandles {
    detail: Handle<Image>,
    albedo: Handle<Image>,
    normal: Handle<Image>,
    orm: Handle<Image>,
}

pub(crate) fn production_terrain_material_specs() -> [ProductionTerrainMaterialSpec; 8] {
    let s = |kind, top_slot, side_slot, base_tint, perceptual_roughness| ProductionTerrainMaterialSpec {
        kind,
        top_slot,
        side_slot,
        base_tint,
        perceptual_roughness,
        base_color_path: TERRAIN_ALBEDO_ATLAS_PATH,
        normal_path: TERRAIN_NORMAL_ATLAS_PATH,
        orm_path: TERRAIN_ORM_ATLAS_PATH,
    };
    [
        s(M::SafeGrass, 0, 1, [0.30, 0.57, 0.22, 1.0], 0.86),
        s(M::Soil, 2, 3, [0.52, 0.43, 0.27, 1.0], 0.94),
        s(M::Resource, 4, 5, [0.47, 0.64, 0.27, 1.0], 0.78),
        s(M::Hazard, 6, 7, [0.28, 0.43, 0.31, 1.0], 0.72),
        s(M::Decay, 8, 9, [0.38, 0.36, 0.24, 1.0], 0.90),
        s(M::Stone, 10, 11, [0.51, 0.55, 0.52, 1.0], 0.92),
        s(M::Water, 12, 13, [0.66, 0.91, 0.94, 1.0], 0.18),
        s(M::Sand, 14, 15, [0.76, 0.67, 0.43, 1.0], 0.88),
    ]
}

pub(crate) fn production_terrain_material_spec(kind: M) -> ProductionTerrainMaterialSpec {
    production_terrain_material_specs()
        .into_iter()
        .find(|spec| spec.kind == kind)
        .unwrap_or_else(|| panic!("non-terrain material in FVR11 terrain mesh: {kind:?}"))
}

pub(crate) fn create_production_terrain_material_library(app: &mut App) -> TerrainMaterialLibrary {
    let textures = app.world().get_resource::<AssetServer>().map(|server| TerrainTextureHandles {
        detail: server
            .load_builder()
            .with_settings(|s: &mut ImageLoaderSettings| {
                s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                    address_mode_u: ImageAddressMode::Repeat,
                    address_mode_v: ImageAddressMode::Repeat,
                    mag_filter: ImageFilterMode::Linear,
                    min_filter: ImageFilterMode::Linear,
                    ..Default::default()
                });
            })
            .load("landscape/ground-detail.png"),
        albedo: server.load(TERRAIN_ALBEDO_ATLAS_PATH),
        normal: server
            .load_builder()
            .with_settings(|s: &mut ImageLoaderSettings| s.is_srgb = false)
            .load(TERRAIN_NORMAL_ATLAS_PATH),
        orm: server
            .load_builder()
            .with_settings(|s: &mut ImageLoaderSettings| s.is_srgb = false)
            .load(TERRAIN_ORM_ATLAS_PATH),
    });
    let real_assets_requested = textures.is_some();
    let specs = production_terrain_material_specs();
    let (mut top, mut side, mut transition) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let water = {
        let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
        for spec in specs {
            for (map, tint) in [(&mut top, 1.0), (&mut side, 0.78), (&mut transition, 0.90)] {
                map.insert(
                    spec.kind,
                    materials.add(StandardMaterial {
                        base_color: if tint == 1.0 {
                            Color::WHITE
                        } else {
                            Color::srgba(
                                spec.base_tint[0] * tint,
                                spec.base_tint[1] * tint,
                                spec.base_tint[2] * tint,
                                1.0,
                            )
                        },
                        base_color_texture: (tint == 1.0)
                            .then(|| textures.as_ref().map(|t| t.detail.clone()))
                            .flatten(),
                        perceptual_roughness: spec.perceptual_roughness,
                        metallic: 0.0,
                        unlit: false,
                        cull_mode: None,
                        alpha_mode: AlphaMode::Opaque,
                        ..Default::default()
                    }),
                );
            }
        }
        let ws = specs.iter().find(|s| s.kind == M::Water).copied().expect("water terrain material spec");
        materials.add(StandardMaterial {
            base_color: Color::srgba(ws.base_tint[0], ws.base_tint[1], ws.base_tint[2], 0.78),
            base_color_texture: textures.as_ref().map(|t| t.albedo.clone()),
            normal_map_texture: textures.as_ref().map(|t| t.normal.clone()),
            metallic_roughness_texture: textures.as_ref().map(|t| t.orm.clone()),
            occlusion_texture: textures.as_ref().map(|t| t.orm.clone()),
            perceptual_roughness: 0.18,
            reflectance: 0.42,
            metallic: 0.0,
            clearcoat: 0.35,
            clearcoat_perceptual_roughness: 0.12,
            alpha_mode: AlphaMode::Blend,
            cull_mode: None,
            unlit: false,
            ..Default::default()
        })
    };
    app.insert_resource(Fvr11ProductionTerrainMaterialContract {
        material_count: specs.len(),
        atlas_dimensions: [272, 272],
        base_color_path: TERRAIN_ALBEDO_ATLAS_PATH,
        normal_path: TERRAIN_NORMAL_ATLAS_PATH,
        orm_path: TERRAIN_ORM_ATLAS_PATH,
        real_assets_requested,
        display_only: true,
    });
    TerrainMaterialLibrary { top, side, transition, water }
}

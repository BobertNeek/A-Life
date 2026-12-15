//! Bevy terrain, creature, controls, and UI presentation of the live world.

#[cfg(feature = "gpu-runtime")]
use std::io::Read;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[cfg(feature = "gpu-runtime")]
use bevy::prelude::{NonSend, NonSendMut};

use crate::BevyEntityMap;
use alife_core::{OrganismId, Tick, Vec3f, WorldEntityId};
use alife_world::CreatureAppearanceGenome;
use alife_world::{
    persistence::{CreatureSaveState, GpuRuntimeSaveState, PortableSaveFile},
    PersistentVoxelWorldSnapshot, PresentationOutcomeSnapshot, ProceduralTerrainMaterial,
    ProceduralTileCoord, ProceduralWorldConfig, StableVoxelObjectRef, StableVoxelRefKind,
    VoxelChunkCoord, VoxelTileCoord, WorldObjectKind, WorldOrganismPresentationRow,
    FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA,
};
use bevy::{
    app::AppExit,
    asset::RenderAssetUsages,
    camera::{OrthographicProjection, ScalingMode},
    ecs::schedule::{IntoScheduleConfigs, SystemSet},
    math::primitives::InfinitePlane3d,
    mesh::Indices,
    prelude::{
        default, AlphaMode, App, Assets, BackgroundColor, ButtonInput, Camera, ChildOf, Children,
        Color, Commands, Component, Cuboid, DetectChanges, DetectChangesMut, DirectionalLight,
        Entity, EulerRot, GlobalTransform, Handle, Image, KeyCode, Local, Mesh, Mesh3d,
        MeshMaterial3d, MessageReader, MessageWriter, MouseButton, Name, Node, ParamSet,
        PositionType, Projection, Quat, Res, ResMut, Resource, StandardMaterial, Text, TextColor,
        TextFont, Time, Torus, Transform, Update, Val, Vec2, Vec3, Visibility, Window, With,
        Without, World,
    },
    render::{render_resource::PrimitiveTopology, view::screenshot::Screenshot},
    window::{PrimaryWindow, WindowFocused},
};

use crate::bevy_shell::{LiveBrainPresentationFrame, LiveBrainPresentationFrameResource};
#[cfg(feature = "gpu-runtime")]
use crate::bevy_shell::{
    ProductionCuratedFounderResetCommand, ProductionCuratedFounderResetResultResource,
    ProductionGpuBrainAuthorityResource, ProductionGpuBrainRuntimeResource,
    ProductionGpuBrainTickScheduleResource,
};
#[cfg(feature = "gpu-runtime")]
use crate::gpu_live_runtime::CuratedFounderResetRuntimePort;
use crate::terrain_mesh::{build_production_terrain_meshes, TerrainMeshBuild};
use crate::LiveBrainTickSummary;
#[cfg(feature = "gpu-runtime")]
use crate::ProductionConversationLineageUiState;
#[cfg(feature = "gpu-runtime")]
use crate::RuntimePlaybackState;
use crate::{creature_root_pose, grounded_root_height, CreatureVisualBounds};

mod camera_navigation;
#[cfg(feature = "gpu-runtime")]
pub(crate) use camera_navigation::{
    camera_navigation_only_between_ticks, drive_camera_between_ticks, is_camera_only_button,
    is_camera_only_key,
};
#[cfg(feature = "gpu-runtime")]
pub(crate) use ux_input::try_hud_input_between_ticks;
pub(crate) mod care_dock;
pub(crate) mod classical_soundtrack;
mod creature_grounding;
#[cfg(feature = "gpu-runtime")]
mod field_signs;
mod god_hand;
mod graphics_capture;
mod groundlight;
mod hearthling;
#[cfg(test)]
mod hearthling_asset_retirement_tests;
mod island;
#[cfg(feature = "gpu-runtime")]
mod island_feedback;
mod landmarks;
mod landscape;
mod live_care_feedback;
mod live_creature_projection;
mod live_food_projection;
mod live_sleep_feedback;
pub(crate) mod menu;
mod motion_clock;
mod orchard;
pub(crate) mod parchment;
mod parchment_glyphs;
#[cfg(feature = "gpu-runtime")]
mod performance_receipt;
#[cfg(feature = "gpu-runtime")]
mod phase31_performance_health;
#[cfg(feature = "gpu-runtime")]
mod phase31_slow_frame_ranking;
mod portrait;
pub(crate) mod renderer_benchmark;
pub(crate) mod sanctuary_audio;
pub(crate) mod sanctuary_ink;
pub(crate) mod settings_runtime;
#[cfg(feature = "gpu-runtime")]
pub(crate) mod spatial_audio;
pub(crate) mod status_hud;
mod terrain_water;
#[cfg(any(feature = "gpu-runtime", test))]
mod toy_play;
mod ux_input;
#[cfg(feature = "gpu-runtime")]
mod wildlife;
use crate::{
    creature_visual_snapshot_from_parts_with_appearance,
    production_terrain::{ProductionTerrainSample, ProductionTerrainSampleMap},
    production_voxel_save_with_population, CreatureAnimationState, CreatureExpressionState,
    CreatureVisualSnapshot, Fvr05ProductionInspectorTab, Fvr05ProductionOverlayKind,
    Fvr05ProductionUxSettings, Fvr11ProductionTerrainLayer, Fvr11ProductionTerrainSceneResource,
    Fvr11TerrainSurfaceRole, GameAppShellError, ProductionFrontendProfileBudget,
    ProductionFrontendProfileId, ProductionSaveMetadata, ProductionVoxelLaunchSummary,
    FVR11_PRODUCTION_TERRAIN_VISUAL_VERSION, PRODUCTION_VOXEL_RENDERER_PROFILE,
};
use crate::{
    terrain_dressing::{
        create_terrain_dressing_library, plan_production_terrain_dressing,
        ProductionTerrainDressingSpawn, TerrainDressingLibrary, TerrainDressingTile,
    },
    terrain_lighting::{
        production_camera_extent, production_camera_transform, production_follow_camera_transform,
        production_shadow_cascade_count, production_shadow_maximum_distance,
        spawn_production_terrain_camera, PRODUCTION_SHADOW_MINIMUM_DISTANCE,
    },
    terrain_materials::{create_production_terrain_material_library, TerrainMaterialLibrary},
    terrain_water::install_animated_water_material,
};
use live_creature_projection::project_live_world_to_fvr04_creature_roots;
#[cfg(feature = "gpu-runtime")]
use performance_receipt::write_phase31_performance_receipt;
#[cfg(feature = "gpu-runtime")]
use phase31_performance_health::validate_phase31_performance_authority;
#[cfg(feature = "gpu-runtime")]
use phase31_slow_frame_ranking::{
    retain_ranked_slow_frame, RankedSlowFrame, PHASE31_SLOW_FRAME_THRESHOLD_NS,
};
use ux_input::handle_fvr05_production_ux_input;

pub const FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA: &str = "alife.fvr03.production_voxel_renderer.v3";
pub const FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION: u16 = 3;
pub const FVR03_PERFORMANCE_ARTIFACT_DIR: &str = "target/artifacts/fvr03";
pub const FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA: &str =
    "alife.fvr04.production_creature_renderer.v1";
pub const FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA_VERSION: u16 = 1;
pub const FVR10_RENDERER_BACKEND_ID: &str =
    "fvr10-layered-grid-terrain+modular-heritable-creatures";
pub const FVR10_VISIBLE_SURFACE_VARIATION_VERSION: &str = "fvr10-visible-surface-variation-v1";
pub const FVR10_CUTE_BIPED_VISUAL_PROFILE: &str = "approved-hearthling-skinned-v2";
pub const FVR10_CUTE_BIPED_MATERIAL_VERSION: &str = "approved-blender-vertex-color-v2";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fvr09MesherMode {
    LayeredGridQuads,
}

impl Fvr09MesherMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LayeredGridQuads => "layered-grid-quads",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fvr09TerrainMeshStats {
    pub mode: Fvr09MesherMode,
    pub visible_voxels: usize,
    pub naive_visible_faces: usize,
    pub emitted_quads: usize,
    pub face_reduction_ratio: f32,
    pub remesh_time_micros: u128,
    pub dirty_chunks: usize,
    pub cached_chunks: usize,
    pub skipped_chunks: usize,
    pub remesh_budget_chunks_per_frame: usize,
    pub material_palette_version: &'static str,
    pub vertex_color_face_variation: bool,
    pub top_side_color_separation: bool,
    pub variation_bucket_count: usize,
    pub cache_key: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fvr03ProductionVoxelCameraMode {
    OrthographicIsometric,
    Orbit,
}

impl Fvr03ProductionVoxelCameraMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::OrthographicIsometric => "orthographic-isometric",
            Self::Orbit => "orbit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fvr03ProductionVoxelMaterialKind {
    SafeGrass,
    Soil,
    Resource,
    Hazard,
    Decay,
    Stone,
    Water,
    Sand,
    Creature,
    Selection,
}

impl Fvr03ProductionVoxelMaterialKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::SafeGrass => "safe-grass",
            Self::Soil => "soil",
            Self::Resource => "resource",
            Self::Hazard => "hazard",
            Self::Decay => "decay",
            Self::Stone => "stone",
            Self::Water => "water",
            Self::Sand => "sand",
            Self::Creature => "creature",
            Self::Selection => "selection",
        }
    }

    pub const fn is_terrain_surface(self) -> bool {
        matches!(
            self,
            Self::SafeGrass
                | Self::Soil
                | Self::Resource
                | Self::Hazard
                | Self::Decay
                | Self::Stone
                | Self::Water
                | Self::Sand
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fvr03ProductionVoxelMaterialEntry {
    pub kind: Fvr03ProductionVoxelMaterialKind,
    pub label: &'static str,
    pub rgba: [f32; 4],
    pub roughness: f32,
    pub top_texture: &'static str,
    pub side_texture: &'static str,
    pub natural_variation_seed: &'static str,
    pub debug_primary_color: bool,
}

impl Fvr03ProductionVoxelMaterialEntry {
    fn standard_material(self) -> StandardMaterial {
        let base_color = if self.kind.is_terrain_surface() {
            Color::srgba(1.0, 1.0, 1.0, self.rgba[3])
        } else {
            Color::srgba(self.rgba[0], self.rgba[1], self.rgba[2], self.rgba[3])
        };
        StandardMaterial {
            base_color,
            perceptual_roughness: self.roughness,
            metallic: 0.0,
            cull_mode: None,
            alpha_mode: if self.rgba[3] < 1.0 {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            },
            unlit: self.kind == Fvr03ProductionVoxelMaterialKind::Selection,
            ..default()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fvr03ProductionVoxelRendererSettings {
    pub profile_id: ProductionFrontendProfileId,
    pub target_fps: u16,
    pub max_population: u16,
    pub draw_radius_chunks: u16,
    pub hot_radius_chunks: u16,
    pub resident_chunk_budget: u16,
    pub tile_stride: u16,
    pub estimated_tile_budget: usize,
    pub internal_render_scale: f32,
    pub shadow_quality: &'static str,
    pub label_density: &'static str,
    pub production_dressing_cap: usize,
    pub production_vfx_marker_cap: usize,
    pub production_vfx_budget_state: &'static str,
    pub minimum_floor: bool,
    pub min_spec_comfort_default: bool,
    pub research_scale: bool,
    pub default_camera_modes: Vec<Fvr03ProductionVoxelCameraMode>,
    pub material_palette_version: &'static str,
    pub debug_primary_colors: bool,
    pub remesh_budget_chunks_per_frame: usize,
}

impl Fvr03ProductionVoxelRendererSettings {
    pub fn for_profile(profile_id: ProductionFrontendProfileId) -> Self {
        let budget = profile_id.budget();
        let draw_radius_chunks = budget.chunk_activation_radius;
        let resident_chunk_budget = budget.active_chunk_cap;
        let tile_stride = match profile_id {
            ProductionFrontendProfileId::MinimumSettings30x30 => 2,
            ProductionFrontendProfileId::MinSpecComfort1080p => 2,
            ProductionFrontendProfileId::Balanced1080p => 2,
            ProductionFrontendProfileId::HighSpecScaleUp => 2,
            ProductionFrontendProfileId::ResearchScale => 4,
        };
        let diameter = usize::from(draw_radius_chunks) * 2 + 1;
        let visible_window_chunks = diameter
            .saturating_mul(diameter)
            .min(usize::from(resident_chunk_budget));
        let sampled_tiles_per_chunk = usize::from(budget.chunk_tile_size)
            .div_ceil(usize::from(tile_stride))
            .pow(2);
        let (production_dressing_cap, production_vfx_marker_cap) = match profile_id {
            ProductionFrontendProfileId::MinimumSettings30x30 => (64, 32),
            ProductionFrontendProfileId::MinSpecComfort1080p => (224, 96),
            ProductionFrontendProfileId::Balanced1080p => (288, 192),
            ProductionFrontendProfileId::HighSpecScaleUp => (384, 320),
            ProductionFrontendProfileId::ResearchScale => (160, 128),
        };
        let remesh_budget_chunks_per_frame = match profile_id {
            ProductionFrontendProfileId::MinimumSettings30x30 => 4,
            ProductionFrontendProfileId::MinSpecComfort1080p => 8,
            ProductionFrontendProfileId::Balanced1080p => 12,
            ProductionFrontendProfileId::HighSpecScaleUp => 24,
            ProductionFrontendProfileId::ResearchScale => 8,
        };
        Self {
            profile_id,
            target_fps: budget.target_fps,
            max_population: budget.maximum_profile_population,
            draw_radius_chunks,
            hot_radius_chunks: draw_radius_chunks.clamp(1, 3),
            resident_chunk_budget,
            tile_stride,
            estimated_tile_budget: visible_window_chunks.saturating_mul(sampled_tiles_per_chunk),
            internal_render_scale: budget.default_internal_render_scale,
            shadow_quality: budget.shadow_quality,
            label_density: budget.label_density,
            production_dressing_cap,
            production_vfx_marker_cap,
            production_vfx_budget_state: budget.vfx_budget,
            minimum_floor: budget.hard_floor,
            min_spec_comfort_default: budget.comfort_default,
            research_scale: budget.research_mode,
            default_camera_modes: vec![
                Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
                Fvr03ProductionVoxelCameraMode::Orbit,
            ],
            material_palette_version: FVR10_VISIBLE_SURFACE_VARIATION_VERSION,
            debug_primary_colors: false,
            remesh_budget_chunks_per_frame,
        }
    }

    pub fn material_palette(&self) -> Vec<Fvr03ProductionVoxelMaterialEntry> {
        vec![
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::SafeGrass,
                label: "safe-grass",
                rgba: [0.18, 0.38, 0.20, 1.0],
                roughness: 0.92,
                top_texture: "grass-moss-top",
                side_texture: "dirt-rooted-side",
                natural_variation_seed: "fvr10-grass-moss-temperate-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Soil,
                label: "soil",
                rgba: [0.33, 0.25, 0.17, 1.0],
                roughness: 0.96,
                top_texture: "soil-loam-variegated",
                side_texture: "soil-clay-side",
                natural_variation_seed: "fvr10-soil-loam-warm-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Resource,
                label: "resource",
                rgba: [0.22, 0.46, 0.29, 1.0],
                roughness: 0.74,
                top_texture: "clover-food-leaf",
                side_texture: "herb-root-side",
                natural_variation_seed: "fvr10-resource-clover-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Hazard,
                label: "hazard",
                rgba: [0.38, 0.16, 0.18, 1.0],
                roughness: 0.72,
                top_texture: "thorn-fungal-warning-top",
                side_texture: "thorn-dirt-side",
                natural_variation_seed: "fvr10-hazard-thorn-fungal-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Decay,
                label: "decay",
                rgba: [0.21, 0.16, 0.13, 1.0],
                roughness: 0.88,
                top_texture: "leaf-rot-duff-top",
                side_texture: "dark-humus-side",
                natural_variation_seed: "fvr10-decay-leaf-rot-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Stone,
                label: "stone",
                rgba: [0.40, 0.42, 0.38, 1.0],
                roughness: 0.98,
                top_texture: "lichen-rock-top",
                side_texture: "fractured-stone-side",
                natural_variation_seed: "fvr10-stone-lichen-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Water,
                label: "water",
                rgba: [0.12, 0.25, 0.32, 0.82],
                roughness: 0.34,
                top_texture: "wet-reed-water-top",
                side_texture: "dark-wet-bank-side",
                natural_variation_seed: "fvr10-water-reed-bank-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Sand,
                label: "sand",
                rgba: [0.53, 0.47, 0.31, 1.0],
                roughness: 0.90,
                top_texture: "dry-sand-ripple-top",
                side_texture: "dry-soil-side",
                natural_variation_seed: "fvr10-sand-dry-soil-vertex-face",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Creature,
                label: "creature",
                rgba: [0.74, 0.62, 0.42, 1.0],
                roughness: 0.66,
                top_texture: "soft-biped-fur-top",
                side_texture: "soft-biped-fur-side",
                natural_variation_seed: "fvr10-creature-soft-biped",
                debug_primary_color: false,
            },
            Fvr03ProductionVoxelMaterialEntry {
                kind: Fvr03ProductionVoxelMaterialKind::Selection,
                label: "selection",
                rgba: [1.0, 0.86, 0.18, 0.90],
                roughness: 0.48,
                top_texture: "selection-hover-ring",
                side_texture: "selection-hover-edge",
                natural_variation_seed: "fvr10-selection-hover",
                debug_primary_color: false,
            },
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fvr04CreatureLod {
    FullVoxel,
    CompactVoxel,
    ImpostorVoxel,
}

impl Fvr04CreatureLod {
    pub const fn label(self) -> &'static str {
        match self {
            Self::FullVoxel => "full-voxel",
            Self::CompactVoxel => "compact-voxel",
            Self::ImpostorVoxel => "impostor-voxel",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fvr04ProductionCreatureRendererSettings {
    pub profile_id: ProductionFrontendProfileId,
    pub requested_population: u16,
    pub max_visible_creatures: u16,
    pub lod: Fvr04CreatureLod,
    pub selected_hover_label_only: bool,
    pub max_world_labels: u16,
    pub shared_mesh_material_buckets: bool,
    pub expression_buffer_channels: u8,
}

impl Fvr04ProductionCreatureRendererSettings {
    pub fn for_profile(profile_id: ProductionFrontendProfileId, requested_population: u16) -> Self {
        let budget = profile_id.budget();
        let lod = match (profile_id, requested_population) {
            (ProductionFrontendProfileId::MinimumSettings30x30, _) => {
                Fvr04CreatureLod::CompactVoxel
            }
            (ProductionFrontendProfileId::MinSpecComfort1080p, _) => Fvr04CreatureLod::CompactVoxel,
            (_, population) if population >= 250 => Fvr04CreatureLod::ImpostorVoxel,
            (_, population) if population >= 100 => Fvr04CreatureLod::CompactVoxel,
            _ => Fvr04CreatureLod::FullVoxel,
        };
        let max_world_labels = match profile_id {
            ProductionFrontendProfileId::MinimumSettings30x30 => 2,
            ProductionFrontendProfileId::MinSpecComfort1080p => 4,
            ProductionFrontendProfileId::Balanced1080p => 8,
            ProductionFrontendProfileId::HighSpecScaleUp => 12,
            ProductionFrontendProfileId::ResearchScale => 4,
        };
        Self {
            profile_id,
            requested_population,
            max_visible_creatures: budget.maximum_profile_population,
            lod,
            selected_hover_label_only: matches!(
                profile_id,
                ProductionFrontendProfileId::MinimumSettings30x30
                    | ProductionFrontendProfileId::MinSpecComfort1080p
                    | ProductionFrontendProfileId::ResearchScale
            ),
            max_world_labels,
            shared_mesh_material_buckets: true,
            expression_buffer_channels: 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fvr04CreatureRenderBucket {
    pub expression: CreatureExpressionState,
    pub animation: CreatureAnimationState,
    pub lod: Fvr04CreatureLod,
    pub species_archetype: u8,
    pub palette_family: u8,
    pub fur_pattern: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fvr04CreatureExpressionSample {
    pub stable_id: alife_core::WorldEntityId,
    pub organism_id: alife_core::OrganismId,
    pub display_label: String,
    pub brain_class_id: Option<u16>,
    pub brain_neuron_count: Option<u32>,
    pub hunger: f32,
    pub body_energy: Option<f32>,
    pub praise_signal: f32,
    /// Last confirmed response, retained for legibility after a brief tick.
    /// Presentation only; never selects an action or changes chemistry.
    pub last_response: Option<&'static str>,
    pub last_attempt_blocked: bool,
    pub fatigue: f32,
    pub fear: f32,
    pub cortisol: f32,
    pub dopamine: f32,
    pub reproductive_drive: f32,
    pub sleep_pressure: f32,
    pub social: f32,
    pub fast_memory_count: Option<u32>,
    pub lifetime_memory_count: Option<u32>,
    pub memory_record_count: Option<u32>,
    pub concept_count: Option<u32>,
    pub unresolved_gap_count: Option<u32>,
    pub lifetime_learning_enabled: Option<bool>,
    pub sleep_phase_raw: Option<u16>,
    pub consolidation_state_raw: Option<u16>,
    pub last_consolidated_tick: Option<u64>,
    pub topology_update_count: Option<u32>,
    pub expression: CreatureExpressionState,
    pub animation: CreatureAnimationState,
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct Fvr04ProductionCreatureSceneResource {
    pub schema: &'static str,
    pub schema_version: u16,
    pub requested_population: u16,
    pub rendered_creature_count: usize,
    pub expression_buffer: Vec<Fvr04CreatureExpressionSample>,
    pub material_bucket_count: usize,
    pub mesh_pool_count: usize,
    pub lod: Fvr04CreatureLod,
    pub stable_lookup_by_raw_id: BTreeMap<u64, usize>,

    pub expression_buffer_is_read_only_projection: bool,
    pub visual_profile: &'static str,
    pub mesh_material_version: &'static str,
    pub species_archetype_count: usize,
    pub creature_root_count: usize,
    pub creature_part_entity_count: usize,
    pub creature_join_cover_count: usize,
    pub creature_part_family_count: usize,
    pub creature_mixed_assembly_count: usize,
    pub creature_shared_mesh_handle_count: usize,
    pub production_visuals_display_only: bool,
}

impl Fvr04ProductionCreatureSceneResource {
    pub fn sample_for_stable_id(
        &self,
        stable_id: alife_core::WorldEntityId,
    ) -> Option<&Fvr04CreatureExpressionSample> {
        self.stable_lookup_by_raw_id
            .get(&stable_id.raw())
            .and_then(|index| self.expression_buffer.get(*index))
    }

    pub fn panel_text(&self, selection: Option<StableVoxelObjectRef>) -> String {
        let Some(selection) = selection else {
            return "Creature\nselection: none".to_string();
        };
        if selection.kind != StableVoxelRefKind::Creature {
            return "Creature\nselection: terrain".to_string();
        }
        let Some(stable_id) = selection.stable_id else {
            return "Creature\nselection: missing stable id".to_string();
        };
        let Some(sample) = self.sample_for_stable_id(stable_id) else {
            return format!("Creature\nstable: {}\nstate: unavailable", stable_id.raw());
        };
        format!(
            "Creature {}\norg: {}\nPRESENTATION METADATA (launch/save)\nexpression/body: {} / {}\nhunger {:.2} fatigue {:.2} fear {:.2}\ndopamine {:.2} cortisol {:.2} repro {:.2}\nsleep {:.2} social {:.2}",
            sample.stable_id.raw(),
            sample.organism_id.raw(),
            sample.expression.label(),
            sample.animation.label(),
            sample.hunger,
            sample.fatigue,
            sample.fear,
            sample.dopamine,
            sample.cortisol,
            sample.reproductive_drive,
            sample.sleep_pressure,
            sample.social,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct Fvr03ProductionVoxelSceneResource {
    pub schema: &'static str,
    pub schema_version: u16,
    pub snapshot_schema: String,
    pub profile_id: ProductionFrontendProfileId,
    pub population: u16,
    pub renderer_profile: String,
    pub backend_id: &'static str,
    pub uses_internal_voxel_terrain_mesh: bool,
    pub visible_chunk_count: usize,
    pub resident_chunk_count: usize,
    pub tile_mesh_count: usize,
    pub creature_render_count: usize,
    pub creature_material_bucket_count: usize,
    pub creature_lod: Fvr04CreatureLod,
    pub creature_root_count: usize,
    pub creature_part_entity_count: usize,
    pub creature_join_cover_count: usize,
    pub creature_part_family_count: usize,
    pub creature_mixed_assembly_count: usize,
    pub creature_shared_mesh_handle_count: usize,
    pub selection_ref_count: usize,
    pub dirty_chunk_count: usize,
    pub estimated_resident_bytes: usize,
    pub draw_radius_chunks: u16,
    pub target_fps: u16,
    pub performance_artifact_path: Option<PathBuf>,

    pub material_counts: BTreeMap<Fvr03ProductionVoxelMaterialKind, usize>,
    pub average_resource_bias: f32,
    pub average_hazard_pressure: f32,
    pub production_dressing_count: usize,
    pub production_vfx_marker_count: usize,
    pub production_gpu_vfx_emitter_count: usize,
    pub production_vfx_budget_state: &'static str,
    pub production_visuals_display_only: bool,
    pub production_vfx_uses_hanabi_gpu_particles: bool,
    pub mesh_stats: Fvr09TerrainMeshStats,
    visible_tiles: BTreeSet<VoxelTileCoord>,
    visible_chunks: BTreeSet<VoxelChunkCoord>,
    tile_summaries_by_tile: BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    creature_refs_by_tile: BTreeMap<VoxelTileCoord, StableVoxelObjectRef>,
    selection_positions_by_raw_id: BTreeMap<u64, Vec3>,
}

impl Fvr03ProductionVoxelSceneResource {
    pub fn selection_position(&self, stable_id: alife_core::WorldEntityId) -> Option<Vec3> {
        self.selection_positions_by_raw_id
            .get(&stable_id.raw())
            .copied()
    }

    pub fn contains_tile(&self, tile: VoxelTileCoord) -> bool {
        // Terrain meshes cover whole chunks even when their samples use a
        // two/four-tile stride. Unsampled tiles must still accept player input.
        self.visible_tiles.contains(&tile)
            || self
                .visible_chunks
                .contains(&VoxelChunkCoord::for_tile(16, tile))
    }

    pub fn contains_chunk(&self, chunk: VoxelChunkCoord) -> bool {
        self.visible_chunks.contains(&chunk)
    }

    pub fn selection_label(&self, selection: &StableVoxelObjectRef) -> String {
        let tile = selection
            .tile
            .map(|tile| format!("tile x={} z={}", tile.x, tile.z))
            .unwrap_or_else(|| "tile none".to_string());
        format!(
            "stable {} chunk x={} z={} {}",
            match selection.kind {
                StableVoxelRefKind::Chunk => "chunk",
                StableVoxelRefKind::Tile => "tile",
                StableVoxelRefKind::Creature => "creature",
                StableVoxelRefKind::Resource => "resource",
                StableVoxelRefKind::Hazard => "hazard",
            },
            selection.chunk.x,
            selection.chunk.z,
            tile
        )
    }

    fn tile_from_world_position(&self, world_position: Vec3) -> Option<VoxelTileCoord> {
        let tile = VoxelTileCoord::new(
            world_position.x.floor() as i32,
            world_position.z.floor() as i32,
        );
        self.contains_tile(tile).then_some(tile)
    }

    fn selectable_ref_at_tile(&self, tile: VoxelTileCoord) -> StableVoxelObjectRef {
        self.creature_refs_by_tile
            .get(&tile)
            .copied()
            .unwrap_or(StableVoxelObjectRef {
                kind: StableVoxelRefKind::Tile,
                stable_id: None,
                chunk: VoxelChunkCoord::for_tile(16, tile),
                tile: Some(tile),
            })
    }

    fn tile_summary_for_selection(
        &self,
        selection: Option<StableVoxelObjectRef>,
    ) -> Option<&Fvr05ProductionTileSummary> {
        let tile = selection.and_then(|selection| selection.tile)?;
        self.tile_summaries_by_tile.get(&tile)
    }

    fn stable_sim_signature(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}:{}:{}:{}:{}",
            self.schema,
            self.schema_version,
            self.profile_id.label(),
            self.population,
            self.visible_chunk_count,
            self.tile_mesh_count,
            self.creature_render_count,
            self.selection_ref_count,
            self.dirty_chunk_count
        )
    }

    fn tile_panel_text(&self, selection: Option<StableVoxelObjectRef>) -> String {
        let Some(tile) = self.tile_summary_for_selection(selection) else {
            return "Tile\nselection: none".to_string();
        };
        format!(
            "Tile\nx={} z={} | chunk {}:{}\nmaterial: {}\nheight {:.2}\nresource {:.2} | hazard {:.2}\nstable ref: {}",
            tile.tile.x,
            tile.tile.z,
            tile.chunk.x,
            tile.chunk.z,
            tile.material.label(),
            tile.height_units,
            tile.resource_bias,
            tile.hazard_pressure,
            self.selection_label(&tile.stable_ref)
        )
    }

    fn world_panel_text(&self) -> String {
        let material_line = self
            .material_counts
            .iter()
            .map(|(kind, count)| format!("{}={}", kind.label(), count))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "World / Ecology\nstartup chunks visible {} resident {} dirty {}\nstartup tiles sampled {} | live creatures {}\nstartup mesher {} | quads {} | face reduction {:.2}x | configured remesh budget {}/frame, snapshot dirty {} estimated cached {} deferred {}\nmaterial atlas {}\nresource avg {:.2} | hazard avg {:.2}\nmaterials {}\nproduction polish: dressing {} vfx {} gpu_emitters {} budget {} display_only {}\ncore authority: world/action legality only",
            self.visible_chunk_count,
            self.resident_chunk_count,
            self.dirty_chunk_count,
            self.tile_mesh_count,
            self.creature_render_count,
            self.mesh_stats.mode.label(),
            self.mesh_stats.emitted_quads,
            self.mesh_stats.face_reduction_ratio,
            self.mesh_stats.remesh_budget_chunks_per_frame,
            self.mesh_stats.dirty_chunks,
            self.mesh_stats.cached_chunks,
            self.mesh_stats.skipped_chunks,
            self.mesh_stats.material_palette_version,
            self.average_resource_bias,
            self.average_hazard_pressure,
            material_line,
            self.production_dressing_count,
            self.production_vfx_marker_count,
            self.production_gpu_vfx_emitter_count,
            self.production_vfx_budget_state,
            self.production_visuals_display_only
        )
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct Fvr03ProductionVoxelSelectionResource {
    pub hovered: Option<StableVoxelObjectRef>,
    pub selected: Option<StableVoxelObjectRef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Resource)]
pub struct Fvr04ProductionCreatureFollowResource {
    pub enabled: bool,
    pub target_stable_id: Option<alife_core::WorldEntityId>,
}

#[derive(Debug, Clone, Resource)]
pub struct Fvr03ProductionVoxelScreenshotResource {
    pub frame: u32,
    pub capture_after_frame: u32,
    pub measurement_sample_frames: u32,
    pub measurement_start_frame: u32,
    pub measurement_started_at: Option<Instant>,
    pub measurement_written: bool,
    pub path: PathBuf,
    pub product_screenshot_requested: bool,
    pub fvr05_capture_index: usize,
    pub fvr05_next_capture_frame: u32,
    pub fvr05_sequence_complete: bool,
    pub developer_overlay: bool,
    failure_started: Option<Instant>,
}

impl Fvr03ProductionVoxelScreenshotResource {
    fn fail(&mut self, message: String) {
        eprintln!("PRODUCTION_CAPTURE_ERROR {message}");
        self.failure_started.get_or_insert_with(Instant::now);
    }
}

const PHASE31_PERFORMANCE_SCHEMA: &str = "alife.phase31.performance-baseline.v4";
const PHASE31_PERFORMANCE_SCHEMA_VERSION: u16 = 4;
const PHASE31_WARMUP_DURATION: Duration = Duration::from_secs(5);
const PHASE31_MEASUREMENT_DURATION: Duration = Duration::from_secs(60);
const PHASE31_BENCHMARK_DRAIN_TIMEOUT: Duration = Duration::from_secs(600);
const PHASE31_BENCHMARK_DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(50);
const PHASE31_PERSISTENCE_DRAIN_TIMEOUT: Duration = Duration::from_secs(20);
const PHASE31_PERFORMANCE_ARTIFACT_DIR: &str = "target/artifacts/phase31-performance";

#[cfg(feature = "gpu-runtime")]
fn phase31_measurement_duration() -> Duration {
    std::env::var("ALIFE_PHASE31_MEASUREMENT_SECONDS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|seconds| (60..=600).contains(seconds))
        .map_or(PHASE31_MEASUREMENT_DURATION, Duration::from_secs)
}

#[cfg(feature = "gpu-runtime")]
fn phase31_lives(runtime: &crate::GpuLiveBrainRuntime) -> Vec<alife_core::PassiveLifeStatistics> {
    runtime
        .world()
        .organism_registry()
        .iter()
        .filter(|record| record.lifecycle().is_alive())
        .filter_map(|record| {
            runtime
                .passive_life_statistics(record.organism_id())
                .cloned()
        })
        .collect()
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
struct Phase31FrameUpdateCpu {
    input_ns: u64,
    live_gpu_tick_ns: u64,
    authoritative_projection_ns: u64,
    procedural_animation_ns: u64,
    ui_root_readers_ns: u64,
}

#[cfg(feature = "gpu-runtime")]
impl Phase31FrameUpdateCpu {
    fn total_ns(self) -> u64 {
        self.input_ns
            .saturating_add(self.live_gpu_tick_ns)
            .saturating_add(self.authoritative_projection_ns)
            .saturating_add(self.procedural_animation_ns)
            .saturating_add(self.ui_root_readers_ns)
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, Copy, Default)]
struct Phase31FrameSnapshot {
    runtime: crate::gpu_live_runtime::GpuLivePerformanceMetrics,
    scheduler: crate::bevy_shell::ProductionGpuTickPerformanceCounters,
    checkpoint: crate::gpu_live_runtime::ExactCheckpointPerformanceState,
    world_tick: u64,
    world_objects: u64,
    organisms: u64,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, Default, serde::Serialize)]
struct Phase31SlowFrameSample {
    frame_index: u64,
    frame_duration_ns: u64,
    world_tick_before: u64,
    world_tick_after: u64,
    world_ticks_completed: u64,
    world_objects_before: u64,
    world_objects_after: u64,
    organisms_before: u64,
    organisms_after: u64,
    checkpoint_before: crate::gpu_live_runtime::ExactCheckpointPerformanceState,
    checkpoint_after: crate::gpu_live_runtime::ExactCheckpointPerformanceState,
    scheduler_attempts: u64,
    scheduler_completed_ticks: u64,
    checkpoint_publication_waits: u64,
    checkpoint_failed_waits: u64,
    deferred_catch_up_ticks: u64,
    catch_up_ticks_dropped: u64,
    scheduler_debt_micros_before: u64,
    scheduler_debt_micros_after: u64,
    update_cpu: Phase31FrameUpdateCpu,
    renderer_present_and_uninstrumented_residual_ns: u64,
    runtime: crate::gpu_live_runtime::GpuLivePerformanceMetrics,
}

#[cfg(feature = "gpu-runtime")]
impl RankedSlowFrame for Phase31SlowFrameSample {
    fn frame_duration_ns(&self) -> u64 {
        self.frame_duration_ns
    }

    fn frame_index(&self) -> u64 {
        self.frame_index
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, serde::Serialize)]
struct Phase31PaidWorkStage {
    opening_tick: u64,
    end_tick: u64,
    paid_decisions: u64,
    active_synapse_visits: u64,
}

#[cfg(feature = "gpu-runtime")]
const QUALIA_RENDER_PAID_DECISIONS_PER_STAGE: u64 = 4_096;

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Resource)]
pub(crate) struct Phase31PerformanceMetricsResource {
    profile: String,
    population: u16,
    resolution: [u32; 2],
    backend: String,
    adapter: String,
    launched_at: Instant,
    last_frame_at: Instant,
    measurement_started_at: Option<Instant>,
    measurement_duration: Duration,
    measurement_completed_at: Option<Instant>,
    measurement_start_world_tick: Option<u64>,
    runtime_baseline: Option<crate::gpu_live_runtime::GpuLivePerformanceMetrics>,
    scheduler_baseline: Option<crate::bevy_shell::ProductionGpuTickPerformanceCounters>,
    stage_mark: Option<Instant>,
    frame_snapshot: Option<Phase31FrameSnapshot>,
    current_frame_update_cpu: Phase31FrameUpdateCpu,
    frame_ns: Vec<u64>,
    completed_tick_ns: Vec<u64>,
    active_synapse_visits: u64,
    paid_work_stages: Vec<Phase31PaidWorkStage>,
    teacher_exposures: u64,
    opening_lives: Vec<alife_core::PassiveLifeStatistics>,
    slow_frame_count: u64,
    slow_frames: Vec<Phase31SlowFrameSample>,
    input_cpu_ns: u64,
    live_gpu_tick_cpu_ns: u64,
    authoritative_projection_cpu_ns: u64,
    procedural_animation_cpu_ns: u64,
    ui_root_readers_cpu_ns: u64,
    ui_updates: u64,
    gpu_samples: Vec<alife_gpu_backend::GpuNeuralTimingSample>,
    artifact_path: Option<PathBuf>,
    write_error: Option<String>,
}

#[cfg(feature = "gpu-runtime")]
impl Phase31PerformanceMetricsResource {
    fn new(summary: &ProductionVoxelLaunchSummary) -> Self {
        let now = Instant::now();
        Self {
            profile: summary.profile_id.label().to_string(),
            population: summary.effective_population,
            resolution: [summary.resolution.0, summary.resolution.1],
            backend: summary.diagnostics.selected_backend.clone(),
            adapter: summary
                .diagnostics
                .adapter_name
                .clone()
                .unwrap_or_else(|| "unavailable".to_string()),
            launched_at: now,
            last_frame_at: now,
            measurement_started_at: None,
            measurement_duration: phase31_measurement_duration(),
            measurement_completed_at: None,
            measurement_start_world_tick: None,
            runtime_baseline: None,
            scheduler_baseline: None,
            stage_mark: None,
            frame_snapshot: None,
            current_frame_update_cpu: Phase31FrameUpdateCpu::default(),
            frame_ns: Vec::new(),
            completed_tick_ns: Vec::new(),
            active_synapse_visits: 0,
            paid_work_stages: Vec::new(),
            teacher_exposures: 0,
            opening_lives: Vec::new(),
            slow_frame_count: 0,
            slow_frames: Vec::new(),
            input_cpu_ns: 0,
            live_gpu_tick_cpu_ns: 0,
            authoritative_projection_cpu_ns: 0,
            procedural_animation_cpu_ns: 0,
            ui_root_readers_cpu_ns: 0,
            ui_updates: 0,
            gpu_samples: Vec::new(),
            artifact_path: None,
            write_error: None,
        }
    }

    pub(crate) fn measuring(&self) -> bool {
        self.measurement_started_at.is_some_and(|started| {
            started.elapsed() < self.measurement_duration
                && self.artifact_path.is_none()
                && self.write_error.is_none()
        })
    }

    pub(crate) fn draining(&self) -> bool {
        self.measurement_started_at.is_some_and(|started| {
            started.elapsed() >= self.measurement_duration
                && self.artifact_path.is_none()
                && self.write_error.is_none()
        })
    }

    fn take_stage_elapsed_ns(&mut self) -> u64 {
        let now = Instant::now();
        self.stage_mark.replace(now).map_or(0, |started| {
            u64::try_from(now.duration_since(started).as_nanos()).unwrap_or(u64::MAX)
        })
    }

    pub(crate) fn record_gpu_sample(&mut self, sample: alife_gpu_backend::GpuNeuralTimingSample) {
        if self.measuring() {
            self.gpu_samples.push(sample);
        }
    }

    pub(crate) fn record_completed_tick(
        &mut self,
        elapsed: Duration,
        runtime: &crate::GpuLiveBrainRuntime,
    ) {
        self.completed_tick_ns
            .push(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
        let end_tick = runtime.world().tick().raw();
        let work = runtime.last_activity_work_receipts();
        let paid = work.len() as u64;
        let visits = work
            .iter()
            .map(|receipt| receipt.counters.synapse_ops)
            .sum::<u64>();
        self.active_synapse_visits = self.active_synapse_visits.saturating_add(visits);
        if self.paid_work_stages.last().is_none_or(|stage| {
            stage.paid_decisions + paid > QUALIA_RENDER_PAID_DECISIONS_PER_STAGE
        }) {
            self.paid_work_stages.push(Phase31PaidWorkStage {
                opening_tick: end_tick.saturating_sub(1),
                end_tick,
                paid_decisions: 0,
                active_synapse_visits: 0,
            });
        }
        if let Some(stage) = self.paid_work_stages.last_mut() {
            stage.end_tick = end_tick;
            stage.paid_decisions += paid;
            stage.active_synapse_visits = stage.active_synapse_visits.saturating_add(visits);
        }
        for patch in runtime.last_sealed_patches() {
            if patch.outcome().outcome_tick != runtime.world().tick() {
                continue;
            }
            let exposed = patch
                .pre_action()
                .perception()
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .filter(|word| word.source_kind == alife_core::UtteranceSourceKind::Teacher)
                .count();
            self.teacher_exposures = self.teacher_exposures.saturating_add(exposed as u64);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr03ProductionVoxelCamera {
    pub mode: Fvr03ProductionVoxelCameraMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr03ProductionVoxelCreatureMarker {
    pub stable_id: alife_core::WorldEntityId,
    pub tile: VoxelTileCoord,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr04ProductionCreatureVisualMarker {
    pub stable_id: alife_core::WorldEntityId,
    pub organism_id: alife_core::OrganismId,
    pub tile: VoxelTileCoord,
    pub expression: CreatureExpressionState,
    pub animation: CreatureAnimationState,
    pub lod: Fvr04CreatureLod,
    pub base_translation: Vec3,
    pub local_offset: Vec3,
    pub base_scale: Vec3,
    pub local_bounds: CreatureVisualBounds,
    pub surface_height: f32,
    pub body_yaw: f32,
    pub head_yaw: f32,
    pub phase: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct ProductionCreatureAssemblyRoot {
    pub stable_id: alife_core::WorldEntityId,
    pub organism_id: OrganismId,
    pub display_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
struct Fvr04ProductionRuntimeSceneRoot;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ProductionVoxelPresentationSet {
    Input,
    LiveGpuTick,
    AuthoritativeProjection,
    ProceduralAnimation,
    RootReaders,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr03ProductionVoxelSelectionMarker;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr04ProductionCreatureWorldLabel;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr04ProductionCreatureAffordanceCue {
    pub stable_id: alife_core::WorldEntityId,
    pub expression: CreatureExpressionState,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr03ProductionVoxelTerrainBatch {
    pub material: Fvr03ProductionVoxelMaterialKind,
    pub tile_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionOverlayBatch {
    pub kind: Fvr05ProductionOverlayKind,
    pub cell_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fvr07ProductionDressingKind {
    LeafPatch,
    MushroomCluster,
    PebbleCluster,
    NestMarker,
    FoodResource,
    FlowerPatch,
    ReedCluster,
    LichenRock,
    HazardFungus,
    DeadLeafPatch,
    AlienFern,
    CrimsonSpire,
    GlowBulbCluster,
}

impl Fvr07ProductionDressingKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LeafPatch => "leaf-patch",
            Self::MushroomCluster => "mushroom-cluster",
            Self::PebbleCluster => "pebble-cluster",
            Self::NestMarker => "nest-marker",
            Self::FoodResource => "food-resource",
            Self::FlowerPatch => "flower-patch",
            Self::ReedCluster => "reed-cluster",
            Self::LichenRock => "lichen-rock",
            Self::HazardFungus => "hazard-fungus",
            Self::DeadLeafPatch => "dead-leaf-patch",
            Self::AlienFern => "alien-fern",
            Self::CrimsonSpire => "crimson-spire",
            Self::GlowBulbCluster => "glow-bulb-cluster",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fvr07ProductionVfxKind {
    SporeDrift,
    DangerHazardParticles,
    WaterDecayAmbient,
}

impl Fvr07ProductionVfxKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::SporeDrift => "spore-drift",
            Self::DangerHazardParticles => "danger-hazard-particles",
            Self::WaterDecayAmbient => "water-decay-ambient",
        }
    }

    #[cfg(not(feature = "vfx-hanabi"))]
    const fn pulse_speed(self) -> f32 {
        match self {
            Self::SporeDrift => 0.9,
            Self::DangerHazardParticles => 3.4,
            Self::WaterDecayAmbient => 0.8,
        }
    }

    #[cfg(not(feature = "vfx-hanabi"))]
    const fn bob_height(self) -> f32 {
        match self {
            Self::DangerHazardParticles => 0.16,
            _ => 0.08,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr07ProductionVisualDressing {
    pub kind: Fvr07ProductionDressingKind,
    pub tile: VoxelTileCoord,
    pub display_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr07ProductionGpuVfxMarker {
    pub kind: Fvr07ProductionVfxKind,
    pub tile: Option<VoxelTileCoord>,
    pub stable_id: Option<alife_core::WorldEntityId>,
    pub display_only: bool,

    pub budget_state: &'static str,
    pub base_translation: Vec3,
    pub base_scale: Vec3,
    pub phase: f32,
}

#[cfg(feature = "vfx-hanabi")]
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr07ProductionHanabiVfxEmitter {
    pub kind: Fvr07ProductionVfxKind,
    pub stable_id: Option<alife_core::WorldEntityId>,
    pub display_only: bool,

    pub budget_state: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionTopRuntimeBar;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionLeftControlPanel;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionRightInspectorPanel;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionBottomOverlayToolbar;

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr05ProductionFooterStatusBar;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub struct V0PlayerStatusChip;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub struct V0PlayerCreaturePanel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub struct V0PlayerControlStrip;

struct Fvr11TerrainSpawnReceipt {
    mesh_stats: Fvr09TerrainMeshStats,
    top_layer_count: usize,
    cliff_layer_count: usize,
    transition_edge_count: usize,
    water_layer_count: usize,
    confetti_detail_quad_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fvr05ProductionTileSummary {
    pub tile: VoxelTileCoord,
    pub chunk: VoxelChunkCoord,
    pub material: Fvr03ProductionVoxelMaterialKind,
    pub height_units: f32,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
    pub stable_ref: StableVoxelObjectRef,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fvr05OverlayCell {
    center_x: f32,
    center_z: f32,
    y: f32,
    footprint: f32,
}

#[derive(Debug, Clone, PartialEq)]
struct Fvr04CreatureVisualRecord {
    stable_ref: StableVoxelObjectRef,
    tile: VoxelTileCoord,
    display_label: String,
    brain_class_id: Option<u16>,
    brain_neuron_count: Option<u32>,
    social_affinity: f32,
    reproductive_drive: f32,
    fast_memory_count: Option<u32>,
    lifetime_memory_count: Option<u32>,
    memory_record_count: Option<u32>,
    concept_count: Option<u32>,
    unresolved_gap_count: Option<u32>,
    lifetime_learning_enabled: Option<bool>,
    sleep_phase_raw: Option<u16>,
    consolidation_state_raw: Option<u16>,
    last_consolidated_tick: Option<u64>,
    topology_update_count: Option<u32>,
    visual: CreatureVisualSnapshot,
}

#[derive(Debug, Resource)]
pub(crate) struct Fvr04CreatureSpawnContext {
    settings: Fvr04ProductionCreatureRendererSettings,
}

#[derive(Debug, Clone)]
struct Fvr04RuntimeSceneState {
    terrain: Option<alife_world::WorldTerrain>,
    snapshot: PersistentVoxelWorldSnapshot,
    creatures: Vec<Fvr04CreatureVisualRecord>,
}

#[derive(Resource)]
struct Fvr04RuntimeSceneAssets {
    selection_material: Handle<StandardMaterial>,
    terrain_materials: TerrainMaterialLibrary,
    dressing_library: TerrainDressingLibrary,
    vfx_unit_mesh: Option<Handle<Mesh>>,
    vfx_materials: BTreeMap<Fvr07ProductionVfxKind, Handle<StandardMaterial>>,
    overlay_materials: BTreeMap<Fvr05ProductionOverlayKind, Handle<StandardMaterial>>,
    selection_mesh: Handle<Mesh>,
}

struct Fvr04OverlaySpawnPlan {
    kind: Fvr05ProductionOverlayKind,
    cells: Vec<Fvr05OverlayCell>,
    visible: bool,
}

#[derive(Resource)]
struct Fvr05OverlayGeometryCache {
    cells_by_kind: BTreeMap<Fvr05ProductionOverlayKind, Vec<Fvr05OverlayCell>>,
}

struct Fvr04RuntimeSceneCandidate {
    runtime_state: Fvr04RuntimeSceneState,
    settings: Fvr03ProductionVoxelRendererSettings,
    visible_tiles: BTreeSet<VoxelTileCoord>,
    visible_chunks: BTreeSet<VoxelChunkCoord>,
    tile_summaries_by_tile: BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    material_counts: BTreeMap<Fvr03ProductionVoxelMaterialKind, usize>,
    terrain_samples: ProductionTerrainSampleMap,
    terrain_build: TerrainMeshBuild,
    tile_mesh_count: usize,
    overlay_spawns: Vec<Fvr04OverlaySpawnPlan>,
    dressing_spawns: Vec<ProductionTerrainDressingSpawn>,
    vfx_spawns: Vec<Fvr07VfxSpawn>,
}

struct Fvr04PreparedCreature {
    record: Fvr04CreatureVisualRecord,
    root_transform: Transform,
    root_visual: Fvr04ProductionCreatureVisualMarker,
}

struct Fvr04PreparedCreatureBatch {
    settings: Fvr04ProductionCreatureRendererSettings,
    creatures: Vec<Fvr04PreparedCreature>,
}

#[derive(Debug, Clone, Copy)]
struct Fvr04PreparedContactShadow {
    tile: VoxelTileCoord,
    translation: Vec3,
    scale: f32,
    source_kind: &'static str,
    stable_id: Option<alife_core::WorldEntityId>,
}

struct Fvr04PreparedLighting {
    directional_shadows: bool,
    shadow_cascades: usize,
    shadow_maximum_distance: f32,
    contact_shadow_mesh: Option<Handle<Mesh>>,
    contact_shadow_material: Option<Handle<StandardMaterial>>,
    contact_shadows: Vec<Fvr04PreparedContactShadow>,
}

struct Fvr04PreparedRuntimeScene {
    candidate: Fvr04RuntimeSceneCandidate,
    creatures: Fvr04PreparedCreatureBatch,
    lighting: Fvr04PreparedLighting,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Default, Resource)]
struct ProductionRuntimeLoadRequest {
    pending: bool,
}

#[cfg(feature = "gpu-runtime")]
impl ProductionRuntimeLoadRequest {
    fn queue(&mut self) -> bool {
        if self.pending {
            return false;
        }
        self.pending = true;
        true
    }

    fn take(&mut self) -> bool {
        std::mem::replace(&mut self.pending, false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fvr07VfxSpawn {
    kind: Fvr07ProductionVfxKind,
    tile: Option<VoxelTileCoord>,
    stable_id: Option<alife_core::WorldEntityId>,
    translation: Vec3,
    scale: Vec3,
    color: [f32; 4],
    phase: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fvr07ProductionPolishSummary {
    dressing_count: usize,
    vfx_marker_count: usize,
    gpu_vfx_emitter_count: usize,
    vfx_budget_state: &'static str,
    display_only: bool,
    uses_hanabi_gpu_particles: bool,
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct Fvr05ProductionUxStateResource {
    pub settings: Fvr05ProductionUxSettings,
    /// Derived from completed authoritative intervals, never persisted as policy.
    pub animation_speed: f32,
    pub debug_mode: bool,
    pub show_help: bool,
    pub ui_settings_path: PathBuf,
    pub source_save_path: PathBuf,
    pub asset_root: PathBuf,
    pub profile_id: ProductionFrontendProfileId,
    pub profile_budget: ProductionFrontendProfileBudget,
    pub population: u16,
    pub resolution: (u32, u32),
    pub save_metadata: ProductionSaveMetadata,
    pub selected_backend: String,
    pub adapter_name: String,
    pub backend_api: String,
    pub graphics_backend: String,
    pub unavailable_reason: String,
    pub renderer_profile: String,
    pub state_trace: String,
    pub gpu_runtime_state: GpuRuntimeSaveState,
    pub last_action: String,
    pub last_error: Option<String>,
    // Pending input only: the object remains in the authoritative world.
    pending_food_move: Option<WorldEntityId>,
    #[cfg(feature = "gpu-runtime")]
    last_manual_checkpoint_status: Option<crate::GpuManualCheckpointStatus>,
}

impl Fvr05ProductionUxStateResource {
    pub fn from_summary(summary: &ProductionVoxelLaunchSummary) -> Self {
        let mut settings = summary.ui_settings.clone();
        settings.show_menu = summary.developer_overlay;
        settings.show_settings = false;
        settings.show_overlays = false;
        if summary.developer_overlay {
            settings.active_inspector_tab = Fvr05ProductionInspectorTab::GpuRuntime;
        }
        Self {
            settings,
            animation_speed: 0.0,
            debug_mode: summary.developer_overlay,
            show_help: false,
            ui_settings_path: summary.ui_settings_path.clone(),
            source_save_path: summary.save_path.clone(),
            asset_root: summary.asset_root.clone(),
            profile_id: summary.profile_id,
            profile_budget: summary.profile_budget,
            population: summary.effective_population,
            resolution: summary.resolution,
            save_metadata: summary.save_metadata.clone(),
            selected_backend: summary.diagnostics.selected_backend.clone(),
            adapter_name: summary
                .diagnostics
                .adapter_name
                .clone()
                .unwrap_or_else(|| "unavailable".to_string()),
            backend_api: summary
                .diagnostics
                .backend_api
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
            graphics_backend: summary.diagnostics.graphics_backend.clone(),
            unavailable_reason: summary
                .diagnostics
                .unavailable_reason
                .clone()
                .unwrap_or_else(|| "None".to_string()),
            renderer_profile: summary.renderer_profile.clone(),
            state_trace: summary.state_labels().join(">"),
            gpu_runtime_state: summary.gpu_runtime_state.clone(),
            last_action: "Ready: production voxel world loaded from validated save".to_string(),
            last_error: summary.ui_settings_load_error.clone(),
            pending_food_move: None,
            #[cfg(feature = "gpu-runtime")]
            last_manual_checkpoint_status: None,
        }
    }

    fn active_overlay(&self, kind: Fvr05ProductionOverlayKind) -> bool {
        self.debug_mode
            && self.settings.show_overlays
            && self.settings.enabled_overlays.contains(&kind)
    }

    fn toggle_overlay(&mut self, kind: Fvr05ProductionOverlayKind) {
        if let Some(index) = self
            .settings
            .enabled_overlays
            .iter()
            .position(|overlay| *overlay == kind)
        {
            self.settings.enabled_overlays.remove(index);
            self.last_action = format!("Overlay hidden: {}", kind.label());
        } else {
            self.settings.enabled_overlays.push(kind);
            self.settings.enabled_overlays.sort();
            self.last_action = format!("Overlay shown: {}", kind.label());
        }
    }

    fn update_selection_snapshot(
        &mut self,
        selection: Option<StableVoxelObjectRef>,
        follow_enabled: bool,
    ) {
        self.settings.selected_stable_id =
            selection.and_then(|selected| selected.stable_id.map(|stable_id| stable_id.raw()));
        self.settings.follow_selection = follow_enabled;
    }

    fn write_runtime_save(&mut self, create_world: bool) {
        let target_path = if create_world {
            PathBuf::from(&self.settings.created_world_save_path)
        } else {
            PathBuf::from(&self.settings.runtime_save_path)
        };
        let result = (|| -> Result<PathBuf, GameAppShellError> {
            let save = PortableSaveFile::from_json_file(&self.source_save_path)?;
            let production_save = production_voxel_save_with_population(
                &save,
                &self.asset_root,
                self.profile_id,
                self.population,
            )?;
            let production_save =
                production_save.with_gpu_runtime_state(self.gpu_runtime_state.clone())?;
            if let Some(parent) = target_path.parent() {
                fs::create_dir_all(parent)?;
            }
            production_save.to_json_file(&target_path)?;
            Ok(target_path.clone())
        })();
        match result {
            Ok(path) => {
                self.last_error = None;
                self.last_action = if create_world {
                    format!("Created production world save: {}", path.display())
                } else {
                    format!("Saved production runtime state: {}", path.display())
                };
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                self.last_action = "Save failed".to_string();
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn write_gpu_runtime_save(
        &mut self,
        create_world: bool,
        runtime: &mut crate::GpuLiveBrainRuntime,
    ) {
        let target_path = if create_world {
            PathBuf::from(&self.settings.created_world_save_path)
        } else {
            PathBuf::from(&self.settings.runtime_save_path)
        };
        match runtime.request_manual_checkpoint(target_path.clone()) {
            Ok(_) => {
                self.last_error = None;
                self.last_action = if create_world {
                    format!("Queued exact GPU world save: {}", target_path.display())
                } else {
                    format!("Queued exact GPU runtime save: {}", target_path.display())
                };
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                self.last_action = "GPU checkpoint save failed; prior save retained".to_string();
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn observe_gpu_runtime_save_status(&mut self, status: &crate::GpuManualCheckpointStatus) {
        match status {
            crate::GpuManualCheckpointStatus::Complete {
                destination,
                checkpoint_tick,
            } => {
                self.gpu_runtime_state.last_safe_checkpoint.world_tick = *checkpoint_tick;
                self.gpu_runtime_state.last_safe_checkpoint.checkpoint_label = format!(
                    "{}:GpuAuthoritative:checkpoint-tick={}",
                    self.profile_id.label(),
                    checkpoint_tick.raw()
                );
                self.last_error = None;
                self.last_action = format!(
                    "Saved exact GPU checkpoint asynchronously: {}",
                    destination.display()
                );
            }
            crate::GpuManualCheckpointStatus::Failed {
                destination,
                message,
            } => {
                self.last_error = Some(message.clone());
                self.last_action = format!(
                    "GPU checkpoint save failed; prior save retained: {}",
                    destination.display()
                );
            }
            crate::GpuManualCheckpointStatus::Idle
            | crate::GpuManualCheckpointStatus::Queued { .. } => {}
        }
    }

    fn persist_ui_settings(&mut self) {
        match self.settings.to_json_file(&self.ui_settings_path) {
            Ok(()) => {
                self.last_error = None;
                self.last_action =
                    format!("Saved UX settings: {}", self.ui_settings_path.display());
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                self.last_action = "UX settings save failed".to_string();
            }
        }
    }
}

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
pub fn production_archive_birth_manifest_for_test(
    app: &mut App,
    organism_id: OrganismId,
) -> Option<alife_core::Blake3Digest> {
    app.world_mut()
        .get_non_send_resource_mut::<ProductionGpuBrainRuntimeResource>()
        .and_then(|runtime| runtime.runtime.archive_birth_manifest(organism_id))
}

fn configure_production_voxel_presentation_schedule(app: &mut App) {
    app.configure_sets(
        Update,
        (
            ProductionVoxelPresentationSet::Input,
            ProductionVoxelPresentationSet::LiveGpuTick,
            ProductionVoxelPresentationSet::AuthoritativeProjection,
            ProductionVoxelPresentationSet::ProceduralAnimation,
            ProductionVoxelPresentationSet::RootReaders,
        )
            .chain(),
    );
    app.add_systems(
        bevy::prelude::PostUpdate,
        live_food_projection::align_carried_care_objects
            .after(creature_grounding::ground_creatures)
            .before(bevy::transform::TransformSystems::Propagate),
    );
}

#[cfg(feature = "gpu-runtime")]
fn production_entities_with<T: Component>(world: &mut World) -> Vec<Entity> {
    let mut query = world.query_filtered::<Entity, With<T>>();
    query.iter(world).collect()
}

#[cfg(feature = "gpu-runtime")]
fn despawn_production_entity_hierarchy(world: &mut World, entity: Entity) {
    let children = world
        .get::<Children>(entity)
        .map(|children| children.iter().copied().collect::<Vec<_>>())
        .unwrap_or_default();
    for child in children {
        despawn_production_entity_hierarchy(world, child);
    }
    let _ = world.despawn(entity);
}

#[cfg(feature = "gpu-runtime")]
fn despawn_fvr04_runtime_scene(world: &mut World) {
    let roots = production_entities_with::<Fvr04ProductionRuntimeSceneRoot>(world);
    for root in roots {
        if let Some(mut map) = world.get_resource_mut::<BevyEntityMap>() {
            map.remove_by_entity(root);
        }
        despawn_production_entity_hierarchy(world, root);
    }
    for mut visible in world
        .query_filtered::<&mut Visibility, With<Fvr04ProductionCreatureWorldLabel>>()
        .iter_mut(world)
    {
        *visible = Visibility::Hidden;
    }
}

const QUALIA_VILLAGE_REVIEW: bool = cfg!(feature = "qualia-village-review");
const _: () = assert!(
    QUALIA_VILLAGE_REVIEW == alife_world::orchard::ORCHARD_COURT_REVIEW,
    "select qualia-village-review through alife_game_app so the safe input and World agree"
);

#[cfg(feature = "gpu-runtime")]
fn clear_production_load_focus(world: &mut World) {
    god_hand::clear_chime_hand_on_load(world);
    if let Some(mut selection) = world.get_resource_mut::<Fvr03ProductionVoxelSelectionResource>() {
        selection.hovered = None;
        selection.selected = None;
    }
    if let Some(mut follow) = world.get_resource_mut::<Fvr04ProductionCreatureFollowResource>() {
        follow.enabled = false;
        follow.target_stable_id = None;
    }
    if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
        ux.settings.selected_stable_id = None;
        ux.settings.follow_selection = false;
        ux.pending_food_move = None;
    }

    let profile_id = world
        .get_resource::<Fvr03ProductionVoxelSceneResource>()
        .map(|scene| scene.profile_id);
    if let Some(profile_id) = profile_id {
        let extent = production_camera_extent(profile_id);
        let mut cameras = world.query_filtered::<
            (&mut Transform, &mut Projection, &Fvr03ProductionVoxelCamera),
            Without<ProductionCreatureAssemblyRoot>,
        >();
        for (mut transform, mut projection, camera) in cameras.iter_mut(world) {
            *transform = production_camera_transform(camera.mode, extent);
            if let Projection::Orthographic(orthographic) = &mut *projection {
                orthographic.scaling_mode = ScalingMode::FixedVertical {
                    viewport_height: extent,
                };
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn report_production_runtime_load_failure(world: &mut World, message: String) {
    if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
        ux.last_error = Some(message);
        ux.last_action = "Load failed; current world left unchanged".to_string();
    }
}

#[cfg(feature = "gpu-runtime")]
fn build_production_load_presentation_frame(
    save: &PortableSaveFile,
) -> Result<LiveBrainPresentationFrameResource, GameAppShellError> {
    let candidate_world = save.restore_headless_world()?;
    LiveBrainPresentationFrameResource::from_authoritative_world(&candidate_world).map_err(
        |error| GameAppShellError::InvalidProductionFrontend {
            message: format!("FVR04 presentation frame restore failed: {error:?}"),
        },
    )
}

#[cfg(feature = "gpu-runtime")]
fn apply_production_runtime_load(world: &mut World) {
    let requested = world
        .get_resource_mut::<ProductionRuntimeLoadRequest>()
        .is_some_and(|mut request| request.take());
    if !requested {
        return;
    }

    let available = menu::load_application_available(world);
    let consent = world
        .get_resource_mut::<menu::MenuState>()
        .is_some_and(|mut menu| menu.begin_load_application(available));
    if !consent {
        report_production_runtime_load_failure(
            world,
            "Load cancelled or unavailable; current world left unchanged".into(),
        );
        return;
    }

    let result = (|| -> Result<(), GameAppShellError> {
        let current_ux = world
            .get_resource::<Fvr05ProductionUxStateResource>()
            .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: "FVR05 UX resource missing during runtime load".to_string(),
            })?
            .clone();
        let slot_path = world
            .get_resource::<menu::MenuState>()
            .and_then(|menu| menu.slot_to_load.clone());
        let save_path = slot_path
            .clone()
            .unwrap_or_else(|| PathBuf::from(&current_ux.settings.runtime_save_path));
        let worker_path = save_path.clone();
        let asset_root = current_ux.asset_root.clone();
        let (durable, loaded) = crate::bevy_shell::run_authoritative_command(world, move |_| {
            crate::GpuDurableSaveManifest::open_loaded(worker_path, asset_root).map_err(Into::into)
        })?;
        let population = if slot_path.is_some() {
            loaded.save.creatures.len().try_into().map_err(|_| {
                GameAppShellError::InvalidProductionFrontend {
                    message: "World slot has an unsupported population".into(),
                }
            })?
        } else {
            current_ux.population
        };
        let candidate_runtime_state = load_fvr04_runtime_state_from_save(
            &loaded.save,
            &current_ux.asset_root,
            current_ux.profile_id,
            population,
        )?;
        let candidate_frame = build_production_load_presentation_frame(&loaded.save)?;
        let mut candidate_settings = current_ux.settings.clone();
        if current_ux.ui_settings_path.exists() {
            candidate_settings =
                Fvr05ProductionUxSettings::from_json_file(&current_ux.ui_settings_path)?;
            candidate_settings.refresh_runtime_context(&current_ux.settings);
            candidate_settings.validate()?;
        }
        let renderer_settings =
            Fvr03ProductionVoxelRendererSettings::for_profile(current_ux.profile_id);
        if !world.contains_resource::<Fvr04CreatureSpawnContext>() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "FVR04 spawn context missing during runtime load".to_string(),
            });
        }
        let candidate_scene = prepare_fvr04_runtime_scene_candidate(
            candidate_runtime_state,
            renderer_settings,
            &candidate_settings,
        )?;
        let prepared_scene = world.resource_scope(|world, mut context| {
            prepare_fvr04_runtime_scene(world, candidate_scene, &mut context)
        })?;
        for (present, message) in [
            (
                world.contains_resource::<Fvr04RuntimeSceneAssets>(),
                "FVR04 scene assets missing during runtime load",
            ),
            (
                world.contains_resource::<ProductionGpuBrainTickScheduleResource>(),
                "production GPU schedule missing during runtime load",
            ),
            (
                world.contains_resource::<Fvr03ProductionVoxelSelectionResource>(),
                "FVR03 selection resource missing during runtime load",
            ),
            (
                world.contains_resource::<Fvr04ProductionCreatureFollowResource>(),
                "FVR04 follow resource missing during runtime load",
            ),
        ] {
            if !present {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: message.to_string(),
                });
            }
        }
        let menu_open = world
            .get_resource::<menu::MenuState>()
            .is_some_and(menu::is_open);
        let playback = if menu_open || candidate_settings.paused {
            RuntimePlaybackState::Paused
        } else {
            RuntimePlaybackState::Running
        };
        let mode = candidate_settings.playback_mode();
        let cross_world =
            slot_path.is_some() && save_path != Path::new(&current_ux.settings.runtime_save_path);
        let cross_world_launch = cross_world.then(|| {
            let launch = crate::AppShellLaunchConfig {
                fixture_root: current_ux.asset_root.clone(),
                config_path: PathBuf::new(),
                asset_manifest_path: PathBuf::from(&current_ux.settings.asset_manifest_path),
                save_path: save_path.clone(),
                asset_root: current_ux.asset_root.clone(),
                start_paused: true,
                brain_policy: alife_core::PolicyBackend::NeuralClosedLoopGpu,
            };
            let archive = menu::sanctuary::archive_path(&current_ux, &save_path);
            (launch, archive, loaded.save.config)
        });
        crate::bevy_shell::run_authoritative_command(world, move |runtime| {
            let staging_backend = runtime.new_staging_like_live()?;
            if let Some((launch, archive, config)) = cross_world_launch {
                let mut candidate = crate::GpuLiveBrainRuntime::from_validated_launch_config(
                    staging_backend,
                    &launch,
                    &config,
                )?;
                candidate.attach_lineage_archive(
                    alife_archive::LineageLibraryConfig::profile_default(&archive),
                    alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
                )?;
                *runtime = candidate;
                Ok(())
            } else {
                runtime.replace_from_durable_save(staging_backend, durable)
            }
        })?;

        if let Some(mut menu) = world.get_resource_mut::<menu::MenuState>() {
            menu.note_loaded_pause(candidate_settings.paused);
        }
        world.insert_resource(candidate_frame);
        if let Some(mut trace) = world.get_resource_mut::<field_signs::Trail>() {
            trace.clear();
        }
        if let Some(mut dock) = world.get_resource_mut::<care_dock::State>() {
            dock.reset();
        }
        world
            .resource_mut::<ProductionGpuBrainTickScheduleResource>()
            .reset_after_load(playback, mode);
        {
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            ux.settings = candidate_settings;
            if menu_open {
                ux.settings.paused = true;
            }
            ux.settings.selected_stable_id = None;
            ux.settings.follow_selection = false;
            ux.source_save_path = save_path.clone();
            ux.population = population;
            if slot_path.is_some() {
                ux.settings.runtime_save_path = save_path.to_string_lossy().into_owned();
                ux.settings.source_save_path = ux.settings.runtime_save_path.clone();
                ux.persist_ui_settings();
            }
            ux.last_error = None;
        }

        despawn_fvr04_runtime_scene(world);
        let assets = world
            .remove_resource::<Fvr04RuntimeSceneAssets>()
            .expect("FVR04 scene assets passed precommit validation");
        let (scene, creature_scene) =
            spawn_fvr04_runtime_scene_candidate(world, prepared_scene, &assets);
        world.insert_resource(assets);
        install_fvr04_runtime_scene_resources(world, scene, creature_scene);
        clear_production_load_focus(world);
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.last_action = format!(
                "Loaded authoritative production runtime: {}",
                save_path.display()
            );
            ux.last_error = None;
        }
        Ok(())
    })();

    if let Some(mut menu) = world.get_resource_mut::<menu::MenuState>() {
        menu.finish_load();
    }
    if let Err(error) = result {
        report_production_runtime_load_failure(world, error.to_string());
    }
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn dispatch_production_curated_founder_reset_core<R: CuratedFounderResetRuntimePort>(
    commands: &[ProductionCuratedFounderResetCommand],
    runtime: &mut R,
    result: &mut ProductionCuratedFounderResetResultResource,
) {
    if commands.len() != 1 {
        result.outcome =
            crate::gpu_live_runtime::CuratedFounderResetDispatchResult::PreCommitRejected {
                rejection:
                    crate::gpu_live_runtime::CuratedFounderResetDispatchRejection::MultipleCommands,
            };
        return;
    }
    let runtime_result = match &commands[0] {
        ProductionCuratedFounderResetCommand::Attempt(intent) => {
            runtime.dispatch_attempt(intent.clone())
        }
        ProductionCuratedFounderResetCommand::Retry => runtime.dispatch_retry(),
    };
    result.outcome = crate::gpu_live_runtime::project_curated_founder_reset_result(runtime_result);
}

#[cfg(feature = "gpu-runtime")]
fn dispatch_production_curated_founder_reset(
    mut commands: MessageReader<ProductionCuratedFounderResetCommand>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut result: ResMut<ProductionCuratedFounderResetResultResource>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
) {
    let pending = commands.read().cloned().collect::<Vec<_>>();
    if pending.is_empty() {
        return;
    }
    ux.pending_food_move = None;
    dispatch_production_curated_founder_reset_core(&pending, &mut runtime.runtime, &mut result);
}

pub fn spawn_fvr03_production_voxel_scene(
    app: &mut App,
    summary: &ProductionVoxelLaunchSummary,
) -> Result<(), GameAppShellError> {
    app.init_resource::<Assets<Image>>();
    if app.world().contains_resource::<bevy::asset::AssetServer>() {
        island::materials::install(app);
    }
    let settings = Fvr03ProductionVoxelRendererSettings::for_profile(summary.profile_id);
    let creature_settings = Fvr04ProductionCreatureRendererSettings::for_profile(
        summary.profile_id,
        summary.effective_population,
    );
    let runtime_state = load_fvr04_runtime_state(summary)?;
    let scene_assets = create_fvr04_runtime_scene_assets(app, &settings);
    let mut creature_spawn_context = Fvr04CreatureSpawnContext {
        settings: creature_settings,
    };
    let candidate = prepare_fvr04_runtime_scene_candidate(
        runtime_state,
        settings.clone(),
        &summary.ui_settings,
    )?;
    let selected =
        fvr04_runtime_scene_selection(&candidate.runtime_state, &candidate.visible_tiles);
    let prepared =
        prepare_fvr04_runtime_scene(app.world_mut(), candidate, &mut creature_spawn_context)?;
    let (mut scene, creature_scene) =
        spawn_fvr04_runtime_scene_candidate(app.world_mut(), prepared, &scene_assets);
    spawn_production_terrain_camera(app, &settings);
    {
        let world = app.world_mut();
        let mode = match summary.player_settings.gameplay.default_camera_mode {
            crate::player_settings::CameraViewMode::Orbit => Fvr03ProductionVoxelCameraMode::Orbit,
            crate::player_settings::CameraViewMode::Isometric => {
                Fvr03ProductionVoxelCameraMode::OrthographicIsometric
            }
        };
        let dist_scale = summary
            .player_settings
            .gameplay
            .default_camera_distance
            .scale_factor();
        let extent = production_camera_extent(settings.profile_id);
        let is_v2 = world
            .get_resource::<creature_grounding::SelectedTerrain>()
            .filter(|terrain| island::is_v2(&terrain.0))
            .map(|terrain| terrain.0.clone());
        for (mut transform, mut projection, mut camera) in world
            .query::<(
                &mut Transform,
                &mut Projection,
                &mut Fvr03ProductionVoxelCamera,
            )>()
            .iter_mut(world)
        {
            configure_camera_view_and_distance(
                &mut transform,
                &mut projection,
                &mut camera,
                mode,
                dist_scale,
                true,
                extent,
                is_v2.as_ref(),
            );
        }
    }
    graphics_capture::frame_review_camera(app.world_mut());

    if summary.record_performance {
        scene.performance_artifact_path = Some(write_fvr03_performance_artifact(&scene, None)?);
    }

    install_fvr04_runtime_scene_resources(app.world_mut(), scene, creature_scene);
    app.insert_resource(creature_spawn_context);
    app.insert_resource(scene_assets);
    app.insert_resource(Fvr05ProductionUxStateResource::from_summary(summary));
    app.insert_resource(Fvr03ProductionVoxelSelectionResource {
        hovered: selected,
        selected,
    });
    app.insert_resource(Fvr04ProductionCreatureFollowResource {
        enabled: summary.player_settings.gameplay.auto_follow_selection
            && summary.ui_settings.follow_selection,
        target_stable_id: selected.and_then(|selection| {
            (selection.kind == StableVoxelRefKind::Creature)
                .then_some(selection.stable_id)
                .flatten()
        }),
    });
    #[cfg(feature = "gpu-runtime")]
    app.insert_resource(ProductionRuntimeLoadRequest::default());
    configure_production_voxel_presentation_schedule(app);
    // DesktopUpdate can skip Update while the worker owns the world.
    // Sample the last committed targets on every rendered frame, before
    // Bevy evaluates the skeletons or the camera follows the displayed root.
    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            animate_fvr04_creatures,
            hearthling::animate,
            hearthling::update_models.after(hearthling::animate),
            creature_grounding::ground_creatures
                .after(hearthling::animate)
                .after(animate_fvr04_creatures),
            sync_fvr11_creature_contact_shadows.after(creature_grounding::ground_creatures),
            sync_fvr04_creature_label.after(creature_grounding::ground_creatures),
        )
            .before(bevy::app::AnimationSystems)
            .before(sync_fvr04_camera_follow)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        bevy::prelude::PostUpdate,
        wildlife::present.before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            hearthling::apply_inherited_proportions,
            hearthling::apply_head_direction,
        )
            .after(bevy::app::AnimationSystems)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    graphics_capture::install(app);
    renderer_benchmark::install(app);
    #[cfg(feature = "gpu-runtime")]
    toy_play::install(app);
    #[cfg(feature = "gpu-runtime")]
    spatial_audio::install(app);
    #[cfg(feature = "gpu-runtime")]
    app.init_resource::<field_signs::Trail>();
    // Interpolate camera and weather presentation on render frames between
    // commits, using the last published creature poses and weather.
    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            camera_navigation::pan_camera
                .run_if(orchard::ordinary_hand)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            sync_fvr04_camera_follow,
            camera_navigation::yield_map_to_focus,
            menu::island_map::glide,
            island::constrain_camera,
            island::update,
            island::atmosphere::sync,
            god_hand::animate,
            parchment::sync_tooltips,
        )
            .chain()
            .before(bevy::transform::TransformSystems::Propagate)
            .before(bevy::ui::UiSystems::Layout),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        bevy::prelude::PostUpdate,
        orchard::fx::frame_hand_focus
            .after(menu::island_map::glide)
            .before(island::constrain_camera),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        (
            (field_signs::sample, field_signs::draw).chain(),
            orchard::sync_plants,
            wildlife::sync,
            live_food_projection::animate_lanterns,
            // Flush newly sown beds before positioning their first receipt.
            orchard::fx::project.after(orchard::sync_plants),
            orchard::fx::drift,
        )
            .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        island_feedback::sync.in_set(ProductionVoxelPresentationSet::RootReaders),
    );
    landmarks::install(app);
    groundlight::install(app);
    app.add_systems(
        Update,
        (
            project_live_world_to_fvr04_creature_roots,
            live_food_projection::sync_care_objects,
        )
            .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
    )
    .add_systems(
        Update,
        (
            status_hud::collect_input.before(care_dock::collect_input),
            care_dock::collect_input.before(menu::handle_input),
            handle_fvr03_mouse_selection
                .before(god_hand::input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            god_hand::input
                .run_if(orchard::ordinary_hand)
                .before(handle_fvr05_production_ux_input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            camera_view_input_systems(),
            handle_fvr04_camera_follow_input
                .after(god_hand::input)
                .before(handle_fvr05_production_ux_input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(status_hud::navigation_input_allowed),
            handle_pause_on_focus_loss
                .before(handle_fvr05_production_ux_input)
                .before(menu::handle_input),
            handle_fvr05_production_ux_input.after(menu::handle_input),
        )
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        landscape::reveal_creatures.in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
    )
    .add_systems(
        Update,
        (
            god_hand::highlight,
            live_sleep_feedback::sync,
            live_care_feedback::sync,
            sync_fvr05_panel_visibility,
            sync_fvr05_overlay_visibility,
            sync_fvr05_top_runtime_bar,
            sync_fvr05_left_control_panel,
            sync_fvr05_right_inspector_panel,
            sync_fvr05_bottom_overlay_toolbar,
            sync_fvr05_footer_status_bar,
        )
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    )
    .add_systems(
        Update,
        (
            sync_v0_player_control_strip,
            care_dock::sync,
            status_hud::sync,
        )
            .chain()
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
    #[cfg(not(feature = "vfx-hanabi"))]
    app.add_systems(
        Update,
        animate_fvr07_production_vfx.in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        apply_production_runtime_load
            .in_set(ProductionVoxelPresentationSet::Input)
            .after(handle_fvr05_production_ux_input)
            .after(dispatch_production_curated_founder_reset)
            .before(ProductionVoxelPresentationSet::LiveGpuTick),
    );
    #[cfg(feature = "gpu-runtime")]
    crate::install_production_conversation_lineage_ui(app, summary);
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        dispatch_production_curated_founder_reset
            .in_set(ProductionVoxelPresentationSet::Input)
            .after(crate::production_conversation_lineage_ui::handle_production_conversation_lineage_input)
            .before(ProductionVoxelPresentationSet::LiveGpuTick),
    );
    if summary.record_performance && !summary.dry_run {
        #[cfg(feature = "gpu-runtime")]
        {
            app.insert_resource(Phase31PerformanceMetricsResource::new(summary))
                .add_systems(
                    Update,
                    phase31_performance_frame_begin.before(ProductionVoxelPresentationSet::Input),
                )
                .add_systems(
                    Update,
                    phase31_performance_after_input
                        .after(ProductionVoxelPresentationSet::Input)
                        .before(ProductionVoxelPresentationSet::LiveGpuTick),
                )
                .add_systems(
                    Update,
                    phase31_performance_after_live_gpu_tick
                        .after(ProductionVoxelPresentationSet::LiveGpuTick)
                        .before(ProductionVoxelPresentationSet::AuthoritativeProjection),
                )
                .add_systems(
                    Update,
                    phase31_performance_after_authoritative_projection
                        .after(ProductionVoxelPresentationSet::AuthoritativeProjection)
                        .before(ProductionVoxelPresentationSet::ProceduralAnimation),
                )
                .add_systems(
                    Update,
                    phase31_performance_after_procedural_animation
                        .after(ProductionVoxelPresentationSet::ProceduralAnimation)
                        .before(ProductionVoxelPresentationSet::RootReaders),
                )
                .add_systems(
                    Update,
                    phase31_performance_after_ui
                        .after(ProductionVoxelPresentationSet::RootReaders)
                        .before(request_fvr03_recorded_screenshot),
                );
        }
        let screenshot_path = PathBuf::from(FVR03_PERFORMANCE_ARTIFACT_DIR).join(format!(
            "{}_runtime_screenshot.png",
            summary.profile_id.label()
        ));
        app.insert_resource(Fvr03ProductionVoxelScreenshotResource {
            frame: 0,
            capture_after_frame: fvr03_screenshot_capture_frame(&settings),
            measurement_sample_frames: 60,
            measurement_start_frame: 0,
            measurement_started_at: None,
            measurement_written: false,
            path: screenshot_path,
            product_screenshot_requested: false,
            fvr05_capture_index: 0,
            fvr05_next_capture_frame: 0,
            fvr05_sequence_complete: false,
            developer_overlay: summary.developer_overlay,
            failure_started: None,
        })
        .add_systems(Update, request_fvr03_recorded_screenshot);
    }
    settings_runtime::install(app, summary);
    menu::install(app, summary);
    spawn_fvr05_production_ux_ui(app);
    spawn_v0_player_experience_ui(app);
    spawn_creature_focus_lantern(app);
    Ok(())
}

fn load_fvr04_runtime_state(
    summary: &ProductionVoxelLaunchSummary,
) -> Result<Fvr04RuntimeSceneState, GameAppShellError> {
    let save = PortableSaveFile::from_json_file(&summary.save_path)?;
    load_fvr04_runtime_state_from_save(
        &save,
        &summary.asset_root,
        summary.profile_id,
        summary.effective_population,
    )
}

fn load_fvr04_runtime_state_from_save(
    save: &PortableSaveFile,
    asset_root: &Path,
    profile_id: ProductionFrontendProfileId,
    population: u16,
) -> Result<Fvr04RuntimeSceneState, GameAppShellError> {
    let production_save =
        production_voxel_save_with_population(save, asset_root, profile_id, population)?;
    let snapshot = crate::saved_terrain_view(&production_save)?;
    if snapshot.schema != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!(
                "FVR04 expected FVR02 snapshot schema, got {}",
                snapshot.schema
            ),
        });
    }
    let creatures = fvr04_creature_visual_records_from_save(&production_save, &snapshot)?;
    Ok(Fvr04RuntimeSceneState {
        terrain: alife_world::WorldTerrain::restore(
            production_save.world.terrain,
            production_save.world.terrain_state.as_ref(),
        )?,
        snapshot,
        creatures,
    })
}

fn fvr04_creature_visual_records_from_save(
    save: &PortableSaveFile,
    snapshot: &PersistentVoxelWorldSnapshot,
) -> Result<Vec<Fvr04CreatureVisualRecord>, GameAppShellError> {
    let objects_by_stable_id = save
        .world
        .objects
        .iter()
        .filter(|object| object.kind == WorldObjectKind::Agent)
        .map(|object| (object.id.raw(), object))
        .collect::<BTreeMap<_, _>>();
    let creatures_by_organism = save
        .creatures
        .iter()
        .map(|creature| (creature.organism_id.raw(), creature))
        .collect::<BTreeMap<_, _>>();
    let mut records = Vec::with_capacity(snapshot.creatures.len());
    for anchor in &snapshot.creatures {
        let object = objects_by_stable_id
            .get(&anchor.stable_id.raw())
            .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "FVR04 voxel creature {} missing world object",
                    anchor.stable_id.raw()
                ),
            })?;
        let organism_id =
            object
                .organism_id
                .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                    message: format!(
                        "FVR04 voxel creature {} missing organism_id",
                        anchor.stable_id.raw()
                    ),
                })?;
        let creature = creatures_by_organism
            .get(&organism_id.raw())
            .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "FVR04 organism {} missing creature save state",
                    organism_id.raw()
                ),
            })?;
        // Body contributions have already been blended into the birth record.
        let appearance = creature.appearance;
        let position = object.position;
        let rendered = world_position_for_render(position, save.world.terrain.is_some());
        let tile = VoxelTileCoord::new(rendered.x.floor() as i32, rendered.z.floor() as i32);
        let visual = creature_visual_snapshot_from_parts_with_appearance(
            organism_id,
            anchor.stable_id,
            position,
            None,
            None,
            &creature.mind.homeostasis,
            fvr04_sleep_phase_from_creature_save(creature),
            None,
            appearance,
        )?;
        records.push(Fvr04CreatureVisualRecord {
            stable_ref: StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(anchor.stable_id),
                chunk: VoxelChunkCoord::for_tile(16, tile),
                tile: Some(tile),
            },
            tile,
            display_label: object.label.clone(),
            brain_class_id: Some(creature.brain_class.default_class_id().raw()),
            brain_neuron_count: creature.brain_class.neuron_count(),
            social_affinity: object.social_affinity,
            reproductive_drive: creature.mind.homeostasis.drives.reproductive_drive,
            fast_memory_count: None,
            lifetime_memory_count: None,
            memory_record_count: Some(creature.mind.memory_record_count),
            concept_count: Some(creature.mind.concept_count),
            unresolved_gap_count: Some(creature.mind.unresolved_gap_count),
            lifetime_learning_enabled: Some(creature.learning.lifetime_learning_enabled),
            sleep_phase_raw: Some(fvr04_sleep_phase_from_creature_save(creature).raw()),
            consolidation_state_raw: None,
            last_consolidated_tick: creature
                .learning
                .last_consolidated_tick
                .map(|tick| tick.raw()),
            topology_update_count: None,
            visual,
        });
    }
    records.sort_by_key(|record| record.visual.stable_id.raw());
    Ok(records)
}

fn fvr04_sleep_phase_from_creature_save(creature: &CreatureSaveState) -> alife_core::SleepPhase {
    match creature.mind.sleep_state_label.as_str() {
        "sleeping" | "consolidating" => alife_core::SleepPhase::Consolidating,
        "entering_sleep" => alife_core::SleepPhase::EnteringSleep,
        "waking" => alife_core::SleepPhase::Waking,
        "forced_recovery_sleep" => alife_core::SleepPhase::ForcedRecoverySleep,
        _ => alife_core::SleepPhase::Awake,
    }
}

fn validate_fvr04_creature_spawn_inputs(
    creatures: &[Fvr04CreatureVisualRecord],
) -> Result<(), GameAppShellError> {
    for creature in creatures {
        creature.visual.validate()?;
    }
    Ok(())
}

fn procedural_config_from_snapshot(
    snapshot: &PersistentVoxelWorldSnapshot,
) -> ProceduralWorldConfig {
    ProceduralWorldConfig {
        schema_version: alife_world::PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION,
        seed: snapshot.world_seed,
        chunk_tile_size: i32::from(snapshot.profile_budget.chunk_tile_size),
        activation_radius_chunks: i32::from(snapshot.profile_budget.activation_radius_chunks),
        max_active_chunks: usize::from(snapshot.profile_budget.active_chunk_cap),
        max_active_content_candidates: usize::from(snapshot.profile_budget.max_content_candidates),
        virtual_half_extent_chunks: snapshot.profile_budget.virtual_half_extent_chunks,
    }
}

fn fvr04_runtime_scene_selection(
    runtime_state: &Fvr04RuntimeSceneState,
    visible_tiles: &BTreeSet<VoxelTileCoord>,
) -> Option<StableVoxelObjectRef> {
    runtime_state
        .creatures
        .first()
        .map(|creature| creature.stable_ref)
        .or_else(|| {
            visible_tiles
                .iter()
                .copied()
                .find_map(|tile| runtime_state.snapshot.lookup_tile(tile))
        })
        .or_else(|| {
            runtime_state
                .snapshot
                .selection_refs
                .iter()
                .copied()
                .find(|reference| reference.tile.is_some())
        })
}

fn prepare_fvr04_runtime_scene_candidate(
    runtime_state: Fvr04RuntimeSceneState,
    settings: Fvr03ProductionVoxelRendererSettings,
    ux_settings: &Fvr05ProductionUxSettings,
) -> Result<Fvr04RuntimeSceneCandidate, GameAppShellError> {
    validate_fvr04_creature_spawn_inputs(&runtime_state.creatures)?;
    let snapshot = &runtime_state.snapshot;
    let visible_chunks = snapshot
        .visible_chunks
        .iter()
        .map(|chunk| chunk.coord)
        .collect::<BTreeSet<_>>();
    let procedural_config = procedural_config_from_snapshot(snapshot);
    let mut visible_tiles = BTreeSet::new();
    let mut tile_summaries_by_tile = BTreeMap::new();
    let mut material_counts = BTreeMap::new();
    let mut terrain_samples = ProductionTerrainSampleMap::new();
    let mut tile_mesh_count = 0_usize;
    for chunk in &snapshot.visible_chunks {
        tile_mesh_count = tile_mesh_count.saturating_add(prepare_fvr03_chunk_tiles(
            snapshot,
            procedural_config,
            &settings,
            chunk.coord,
            (&mut visible_tiles, &mut tile_summaries_by_tile),
            &mut material_counts,
            &mut terrain_samples,
        )?);
    }
    if let Some(terrain) = runtime_state.terrain.as_ref() {
        for sample in terrain_samples.values_mut() {
            if let Some(height) = terrain.surface().height(sample.center_x, sample.center_z) {
                sample.height = height;
            }
        }
        for summary in tile_summaries_by_tile.values_mut() {
            if let Some(height) = terrain
                .surface()
                .height(summary.tile.x as f32, summary.tile.z as f32)
            {
                summary.height_units = height;
            }
        }
    }
    let terrain_build = if island::has_baked_art(runtime_state.terrain.as_ref()) {
        TerrainMeshBuild {
            layers: Vec::new(),
            stats: crate::terrain_mesh::TerrainMeshStats {
                source_tiles: 0,
                top_quads: 0,
                cliff_quads: 0,
                transition_edges: 0,
                water_quads: 0,
                confetti_detail_quads: 0,
                max_vertices_per_source_tile: 0,
            },
        }
    } else if let Some(terrain) = runtime_state.terrain.as_ref() {
        crate::terrain_mesh::build_heightfield_meshes(terrain.surface())
    } else {
        build_production_terrain_meshes(
            &terrain_samples,
            f32::from(settings.tile_stride.max(1)),
            crate::production_terrain::TerrainAtlasLayout::PRODUCTION,
        )
    };
    let overlay_spawns = Fvr05ProductionOverlayKind::all()
        .iter()
        .copied()
        .map(|kind| Fvr04OverlaySpawnPlan {
            kind,
            cells: fvr05_overlay_cells(
                kind,
                &settings,
                &tile_summaries_by_tile,
                &visible_chunks,
                snapshot.profile_budget.chunk_tile_size,
            ),
            visible: ux_settings.show_overlays && ux_settings.enabled_overlays.contains(&kind),
        })
        .collect();
    let dressing_tiles = tile_summaries_by_tile
        .values()
        .map(|tile| {
            (
                tile.tile,
                TerrainDressingTile {
                    tile: tile.tile,
                    material: tile.material,
                    height: tile.height_units,
                    resource_bias: tile.resource_bias,
                    hazard_pressure: tile.hazard_pressure,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let occupied_tiles = runtime_state
        .creatures
        .iter()
        .map(|creature| creature.tile)
        .collect::<BTreeSet<_>>();
    let dressing_spawns = if runtime_state.terrain.is_some() {
        Vec::new()
    } else {
        plan_production_terrain_dressing(
            &dressing_tiles,
            &occupied_tiles,
            settings.production_dressing_cap,
            settings.tile_stride,
            settings.minimum_floor,
        )
    };
    let vfx_spawns = if runtime_state.terrain.is_some() {
        Vec::new()
    } else {
        fvr07_vfx_spawns(&settings, &tile_summaries_by_tile)
    };
    Ok(Fvr04RuntimeSceneCandidate {
        runtime_state,
        settings,
        visible_tiles,
        visible_chunks,
        tile_summaries_by_tile,
        material_counts,
        terrain_samples,
        terrain_build,
        tile_mesh_count,
        overlay_spawns,
        dressing_spawns,
        vfx_spawns,
    })
}

fn prepare_fvr04_creature_batch(
    creatures: &[Fvr04CreatureVisualRecord],
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    context: &Fvr04CreatureSpawnContext,
) -> Result<Fvr04PreparedCreatureBatch, GameAppShellError> {
    validate_fvr04_creature_spawn_inputs(creatures)?;
    let settings = context.settings.clone();
    let mut prepared = Vec::new();
    for (index, creature) in creatures
        .iter()
        .take(usize::from(settings.max_visible_creatures))
        .enumerate()
    {
        let visual = &creature.visual;
        let surface_height = tile_summaries
            .get(&creature.tile)
            .map(|tile| tile.height_units)
            .unwrap_or(0.44);
        let base_scale = hearthling::scale(visual.appearance);
        let local_bounds = hearthling::LOCAL_BOUNDS;
        let base_height = grounded_root_height(
            surface_height,
            0.04,
            local_bounds,
            base_scale.to_array(),
            bevy::math::Mat3::IDENTITY.to_cols_array(),
        );
        let base_translation = Vec3::new(visual.position.x, base_height, visual.position.z);
        let root_transform = Transform::from_translation(base_translation).with_scale(base_scale);
        let phase = (index as f32 * 0.37) + (visual.stable_id.raw() % 17) as f32 * 0.11;
        prepared.push(Fvr04PreparedCreature {
            record: creature.clone(),
            root_transform,
            root_visual: Fvr04ProductionCreatureVisualMarker {
                stable_id: visual.stable_id,
                organism_id: visual.organism_id,
                tile: creature.tile,
                expression: visual.expression,
                animation: visual.animation,
                lod: settings.lod,
                base_translation,
                local_offset: Vec3::ZERO,
                base_scale,
                local_bounds,
                surface_height,
                body_yaw: 0.0,
                head_yaw: 0.0,
                phase,
            },
        });
    }
    Ok(Fvr04PreparedCreatureBatch {
        settings,
        creatures: prepared,
    })
}

fn prepare_fvr04_lighting(
    world: &mut World,
    candidate: &Fvr04RuntimeSceneCandidate,
    creatures: &Fvr04PreparedCreatureBatch,
) -> Fvr04PreparedLighting {
    let shadow_cascades = production_shadow_cascade_count(&candidate.settings);
    let directional_shadows = shadow_cascades > 0;
    let shadow_maximum_distance = production_shadow_maximum_distance(&candidate.settings);
    if directional_shadows {
        return Fvr04PreparedLighting {
            directional_shadows,
            shadow_cascades,
            shadow_maximum_distance,
            contact_shadow_mesh: None,
            contact_shadow_material: None,
            contact_shadows: Vec::new(),
        };
    }
    let contact_shadow_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(fvr04_contact_shadow_mesh());
    let contact_shadow_material =
        world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgba(0.055, 0.075, 0.038, 0.24),
                alpha_mode: AlphaMode::Blend,
                perceptual_roughness: 1.0,
                cull_mode: None,
                unlit: true,
                ..default()
            });
    let height_for = |tile: VoxelTileCoord| {
        candidate
            .tile_summaries_by_tile
            .get(&tile)
            .map(|summary| summary.height_units)
            .unwrap_or(0.0)
            + 0.018
    };
    let mut contact_shadows = creatures
        .creatures
        .iter()
        .map(|creature| Fvr04PreparedContactShadow {
            tile: creature.record.tile,
            translation: Vec3::new(
                creature.root_transform.translation.x,
                height_for(creature.record.tile),
                creature.root_transform.translation.z,
            ),
            scale: 1.0,
            source_kind: "creature",
            stable_id: Some(creature.record.visual.stable_id),
        })
        .collect::<Vec<_>>();
    contact_shadows.extend(
        candidate
            .dressing_spawns
            .iter()
            .filter(|spawn| spawn.scale.y >= 1.0)
            .map(|spawn| Fvr04PreparedContactShadow {
                tile: spawn.tile,
                translation: Vec3::new(
                    spawn.translation.x,
                    height_for(spawn.tile),
                    spawn.translation.z,
                ),
                scale: 0.78,
                source_kind: "dressing",
                stable_id: None,
            }),
    );
    Fvr04PreparedLighting {
        directional_shadows,
        shadow_cascades,
        shadow_maximum_distance,
        contact_shadow_mesh: Some(contact_shadow_mesh),
        contact_shadow_material: Some(contact_shadow_material),
        contact_shadows,
    }
}

fn spawn_fvr04_prepared_lighting(world: &mut World, lighting: Fvr04PreparedLighting) {
    let light = DirectionalLight {
        color: Color::srgb(1.0, 0.96, 0.88),
        illuminance: 8500.0,
        shadows_enabled: lighting.directional_shadows,
        ..default()
    };
    let transform = Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -1.05, 0.62, -0.42));
    if lighting.directional_shadows {
        world.spawn((
            Name::new(format!(
                "A-Life FVR11 warm {}-cascade directional sun",
                lighting.shadow_cascades
            )),
            light,
            crate::terrain_lighting::player_view_layers(),
            bevy::light::CascadeShadowConfigBuilder {
                num_cascades: lighting.shadow_cascades,
                minimum_distance: PRODUCTION_SHADOW_MINIMUM_DISTANCE,
                maximum_distance: lighting.shadow_maximum_distance,
                first_cascade_far_bound: 28.0,
                overlap_proportion: 0.18,
            }
            .build(),
            transform,
            Fvr04ProductionRuntimeSceneRoot,
        ));
        return;
    }
    world.spawn((
        Name::new("A-Life FVR11 minimum-profile warm directional sun"),
        light,
        crate::terrain_lighting::player_view_layers(),
        transform,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    let (Some(mesh), Some(material)) = (
        lighting.contact_shadow_mesh,
        lighting.contact_shadow_material,
    ) else {
        return;
    };
    for shadow in lighting.contact_shadows {
        world.spawn((
            Name::new(format!(
                "A-Life FVR11 minimum contact shadow {} {}:{}",
                shadow.source_kind, shadow.tile.x, shadow.tile.z
            )),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(shadow.translation).with_scale(Vec3::splat(shadow.scale)),
            bevy::light::NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            crate::Fvr11ProductionContactShadow {
                source_kind: shadow.source_kind,
                tile: shadow.tile,
                stable_id: shadow.stable_id,
                display_only: true,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

fn fvr04_contact_shadow_mesh() -> Mesh {
    const SEGMENTS: u32 = 12;
    const RADIUS: f32 = 0.36;
    let mut positions = Vec::with_capacity((SEGMENTS + 1) as usize);
    let mut normals = Vec::with_capacity((SEGMENTS + 1) as usize);
    let mut uvs = Vec::with_capacity((SEGMENTS + 1) as usize);
    let mut indices = Vec::with_capacity((SEGMENTS * 3) as usize);
    positions.push([0.0, 0.0, 0.0]);
    normals.push([0.0, 1.0, 0.0]);
    uvs.push([0.5, 0.5]);
    for index in 0..SEGMENTS {
        let angle = index as f32 * std::f32::consts::TAU / SEGMENTS as f32;
        positions.push([angle.cos() * RADIUS, 0.0, angle.sin() * RADIUS]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([angle.cos() * 0.5 + 0.5, angle.sin() * 0.5 + 0.5]);
    }
    for index in 0..SEGMENTS {
        indices.extend([0, index + 1, ((index + 1) % SEGMENTS) + 1]);
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn prepare_fvr04_runtime_scene(
    world: &mut World,
    candidate: Fvr04RuntimeSceneCandidate,
    context: &mut Fvr04CreatureSpawnContext,
) -> Result<Fvr04PreparedRuntimeScene, GameAppShellError> {
    let creatures = prepare_fvr04_creature_batch(
        &candidate.runtime_state.creatures,
        &candidate.tile_summaries_by_tile,
        context,
    )?;
    let lighting = prepare_fvr04_lighting(world, &candidate, &creatures);
    Ok(Fvr04PreparedRuntimeScene {
        candidate,
        creatures,
        lighting,
    })
}

fn create_fvr04_runtime_scene_assets(
    app: &mut App,
    settings: &Fvr03ProductionVoxelRendererSettings,
) -> Fvr04RuntimeSceneAssets {
    let selection_material = create_fvr03_selection_material(app, &settings.material_palette());
    let terrain_materials = create_production_terrain_material_library(app);
    install_animated_water_material(app, terrain_materials.water.clone());
    let dressing_library = create_terrain_dressing_library(app);
    let (vfx_unit_mesh, selection_mesh) = {
        let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
        (
            (!cfg!(feature = "vfx-hanabi")).then(|| meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
            meshes.add(Torus::new(0.66, 0.68)),
        )
    };
    let vfx_materials = if cfg!(feature = "vfx-hanabi") {
        BTreeMap::new()
    } else {
        fvr07_vfx_materials(app.world_mut())
    };
    let overlay_materials = Fvr05ProductionOverlayKind::all()
        .iter()
        .copied()
        .map(|kind| {
            let handle = app
                .world_mut()
                .resource_mut::<Assets<StandardMaterial>>()
                .add(fvr05_overlay_material(kind));
            (kind, handle)
        })
        .collect();
    Fvr04RuntimeSceneAssets {
        selection_material,
        terrain_materials,
        dressing_library,
        vfx_unit_mesh,
        vfx_materials,
        overlay_materials,
        selection_mesh,
    }
}

fn spawn_fvr04_runtime_scene_candidate(
    world: &mut World,
    prepared: Fvr04PreparedRuntimeScene,
    assets: &Fvr04RuntimeSceneAssets,
) -> (
    Fvr03ProductionVoxelSceneResource,
    Fvr04ProductionCreatureSceneResource,
) {
    let Fvr04PreparedRuntimeScene {
        candidate,
        creatures,
        lighting,
    } = prepared;
    let Fvr04RuntimeSceneCandidate {
        runtime_state,
        settings,
        visible_tiles,
        visible_chunks,
        tile_summaries_by_tile,
        material_counts,
        terrain_samples,
        terrain_build,
        tile_mesh_count,
        overlay_spawns,
        dressing_spawns,
        vfx_spawns,
    } = candidate;
    let snapshot = &runtime_state.snapshot;
    let selected = fvr04_runtime_scene_selection(&runtime_state, &visible_tiles);
    spawn_fvr04_prepared_lighting(world, lighting);
    if let Some(terrain) = runtime_state.terrain.as_ref() {
        world.insert_resource(creature_grounding::SelectedTerrain(terrain.clone()));
    } else {
        world.remove_resource::<creature_grounding::SelectedTerrain>();
    }
    if island::has_baked_art(runtime_state.terrain.as_ref()) {
        island::start(world);
    } else {
        world.remove_resource::<island::IslandActive>();
        island::stop(world);
    }
    let terrain_receipt = spawn_fvr11_layered_terrain_meshes(
        world,
        &assets.terrain_materials,
        &settings,
        snapshot,
        &terrain_samples,
        terrain_build,
        tile_mesh_count,
    );
    let terrain_scene = Fvr11ProductionTerrainSceneResource {
        visual_version: FVR11_PRODUCTION_TERRAIN_VISUAL_VERSION,
        sample_count: terrain_samples.len(),
        top_layer_count: terrain_receipt.top_layer_count,
        cliff_layer_count: terrain_receipt.cliff_layer_count,
        transition_edge_count: terrain_receipt.transition_edge_count,
        water_layer_count: terrain_receipt.water_layer_count,
        confetti_detail_quad_count: terrain_receipt.confetti_detail_quad_count,
        display_only: true,
    };
    let creature_scene = spawn_fvr04_prepared_creature_batch(world, creatures);
    god_hand::spawn(world);
    spawn_fvr05_overlay_batches(world, overlay_spawns, &assets.overlay_materials);
    let polish = spawn_fvr07_production_visual_polish(
        world,
        &settings,
        dressing_spawns,
        vfx_spawns,
        &assets.dressing_library,
        &assets.vfx_unit_mesh,
        &assets.vfx_materials,
    );
    if let Some(selection) = selected {
        spawn_fvr03_selection_marker(
            world,
            assets.selection_material.clone(),
            assets.selection_mesh.clone(),
            selection,
        );
    }
    let scene = Fvr03ProductionVoxelSceneResource {
        schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
        schema_version: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION,
        snapshot_schema: snapshot.schema.clone(),
        profile_id: settings.profile_id,
        population: runtime_state.creatures.len().min(u16::MAX as usize) as u16,
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE.to_string(),
        backend_id: FVR10_RENDERER_BACKEND_ID,
        uses_internal_voxel_terrain_mesh: true,
        visible_chunk_count: snapshot.visible_chunks.len(),
        resident_chunk_count: snapshot.visible_chunks.len(),
        tile_mesh_count,
        creature_render_count: creature_scene.rendered_creature_count,
        creature_material_bucket_count: creature_scene.material_bucket_count,
        creature_lod: creature_scene.lod,
        creature_root_count: creature_scene.creature_root_count,
        creature_part_entity_count: creature_scene.creature_part_entity_count,
        creature_join_cover_count: creature_scene.creature_join_cover_count,
        creature_part_family_count: creature_scene.creature_part_family_count,
        creature_mixed_assembly_count: creature_scene.creature_mixed_assembly_count,
        creature_shared_mesh_handle_count: creature_scene.creature_shared_mesh_handle_count,
        selection_ref_count: snapshot.selection_refs.len(),
        dirty_chunk_count: snapshot.dirty_regions.len(),
        estimated_resident_bytes: fvr03_estimated_resident_bytes(
            tile_mesh_count,
            snapshot.visible_chunks.len(),
        ),
        draw_radius_chunks: settings.draw_radius_chunks,
        target_fps: settings.target_fps,
        performance_artifact_path: None,
        material_counts,
        average_resource_bias: fvr05_average_resource_bias(&tile_summaries_by_tile),
        average_hazard_pressure: fvr05_average_hazard_pressure(&tile_summaries_by_tile),
        production_dressing_count: polish.dressing_count,
        production_vfx_marker_count: polish.vfx_marker_count,
        production_gpu_vfx_emitter_count: polish.gpu_vfx_emitter_count,
        production_vfx_budget_state: polish.vfx_budget_state,
        production_visuals_display_only: polish.display_only,
        production_vfx_uses_hanabi_gpu_particles: polish.uses_hanabi_gpu_particles,
        mesh_stats: terrain_receipt.mesh_stats,
        visible_tiles,
        visible_chunks,
        tile_summaries_by_tile,
        creature_refs_by_tile: runtime_state
            .creatures
            .iter()
            .map(|creature| (creature.tile, creature.stable_ref))
            .collect(),
        selection_positions_by_raw_id: runtime_state
            .creatures
            .iter()
            .map(|creature| {
                (
                    creature.visual.stable_id.raw(),
                    Vec3::new(
                        creature.tile.x as f32 + 0.5,
                        1.52,
                        creature.tile.z as f32 + 0.5,
                    ),
                )
            })
            .collect(),
    };
    world.insert_resource(terrain_scene);
    (scene, creature_scene)
}

fn install_fvr04_runtime_scene_resources(
    world: &mut World,
    scene: Fvr03ProductionVoxelSceneResource,
    creatures: Fvr04ProductionCreatureSceneResource,
) {
    world.insert_resource(scene);
    world.insert_resource(creatures);
}

fn create_fvr03_selection_material(
    app: &mut App,
    palette: &[Fvr03ProductionVoxelMaterialEntry],
) -> Handle<StandardMaterial> {
    let material = palette
        .iter()
        .find(|entry| entry.kind == Fvr03ProductionVoxelMaterialKind::Selection)
        .expect("FVR03 selection material exists")
        .standard_material();
    app.world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(material)
}

fn prepare_fvr03_chunk_tiles(
    snapshot: &PersistentVoxelWorldSnapshot,
    procedural_config: ProceduralWorldConfig,
    settings: &Fvr03ProductionVoxelRendererSettings,
    chunk: VoxelChunkCoord,
    (visible_tiles, tile_summaries_by_tile): (
        &mut BTreeSet<VoxelTileCoord>,
        &mut BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    ),
    material_counts: &mut BTreeMap<Fvr03ProductionVoxelMaterialKind, usize>,
    terrain_samples: &mut ProductionTerrainSampleMap,
) -> Result<usize, GameAppShellError> {
    let chunk_tile_size = i32::from(snapshot.profile_budget.chunk_tile_size);
    let base_x = chunk.x * chunk_tile_size;
    let base_z = chunk.z * chunk_tile_size;
    let stride = usize::from(settings.tile_stride.max(1));
    let mut count = 0_usize;
    for dz in (0..chunk_tile_size).step_by(stride) {
        for dx in (0..chunk_tile_size).step_by(stride) {
            let tile = VoxelTileCoord::new(base_x + dx, base_z + dz);
            let sample = alife_world::sample_procedural_terrain_tile(
                procedural_config,
                ProceduralTileCoord::from(tile),
            )?;
            let material = fvr03_material_kind(sample.material, tile);
            let height = fvr03_tile_height(
                sample.material,
                sample.resource_bias,
                sample.hazard_pressure,
                sample.roughness,
            );
            let stable_ref = snapshot.lookup_tile(tile).unwrap_or(StableVoxelObjectRef {
                kind: StableVoxelRefKind::Tile,
                stable_id: None,
                chunk,
                tile: Some(tile),
            });
            visible_tiles.insert(tile);
            *material_counts.entry(material).or_default() += 1;
            tile_summaries_by_tile.insert(
                tile,
                Fvr05ProductionTileSummary {
                    tile,
                    chunk,
                    material,
                    height_units: height,
                    resource_bias: sample.resource_bias,
                    hazard_pressure: sample.hazard_pressure,
                    stable_ref,
                },
            );
            terrain_samples.insert(
                tile,
                ProductionTerrainSample {
                    tile,
                    material,
                    center_x: tile.x as f32 + 0.5,
                    center_z: tile.z as f32 + 0.5,
                    height: fvr09_visual_height_bucket(height),
                    resource_bias: sample.resource_bias,
                    hazard_pressure: sample.hazard_pressure,
                    visual_bucket: fvr10_terrain_variation_bucket(
                        material,
                        tile,
                        sample.resource_bias,
                        sample.hazard_pressure,
                    ),
                },
            );
            count = count.saturating_add(1);
        }
    }
    Ok(count)
}

fn spawn_fvr11_layered_terrain_meshes(
    world: &mut World,
    materials: &TerrainMaterialLibrary,
    settings: &Fvr03ProductionVoxelRendererSettings,
    snapshot: &PersistentVoxelWorldSnapshot,
    terrain_samples: &ProductionTerrainSampleMap,
    build: TerrainMeshBuild,
    tile_mesh_count: usize,
) -> Fvr11TerrainSpawnReceipt {
    let started = Instant::now();
    world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
        build
            .layers
            .iter()
            .filter(|layer| {
                matches!(
                    layer.role,
                    Fvr11TerrainSurfaceRole::Top | Fvr11TerrainSurfaceRole::Water
                )
            })
            .map(|layer| &layer.mesh),
        f32::from(settings.tile_stride.max(1)),
    ));
    let selected = world
        .get_resource::<creature_grounding::SelectedTerrain>()
        .map(|t| t.0.surface().clone());
    world
        .resource_mut::<creature_grounding::RenderedTerrainSurface>()
        .set_surface(selected);
    let terrain_stats = build.stats.clone();
    if !world.contains_resource::<creature_grounding::SelectedTerrain>() {
        landscape::spawn(
            world,
            terrain_samples,
            snapshot,
            f32::from(settings.tile_stride.max(1)),
        );
    }
    let top_layer_count = build
        .layers
        .iter()
        .filter(|layer| layer.role == Fvr11TerrainSurfaceRole::Top)
        .count();
    let cliff_layer_count = build
        .layers
        .iter()
        .filter(|layer| layer.role == Fvr11TerrainSurfaceRole::Cliff)
        .count();
    let water_layer_count = build
        .layers
        .iter()
        .filter(|layer| layer.role == Fvr11TerrainSurfaceRole::Water)
        .count();
    for layer in build.layers {
        let role = layer.role;
        let material = layer.material;
        let material_handle = materials.handle_for(role, material);
        let source_tile_count = layer.source_tile_count;
        let mesh_handle = world.resource_mut::<Assets<Mesh>>().add(layer.mesh);
        let name = Name::new(format!(
            "A-Life FVR11 terrain {} {}",
            match role {
                Fvr11TerrainSurfaceRole::Top => "top",
                Fvr11TerrainSurfaceRole::Cliff => "cliff",
                Fvr11TerrainSurfaceRole::Transition => "transition",
                Fvr11TerrainSurfaceRole::Water => "water",
            },
            material.label()
        ));
        let marker = Fvr11ProductionTerrainLayer {
            role,
            material,
            source_tile_count,
            display_only: true,
        };
        if matches!(
            role,
            Fvr11TerrainSurfaceRole::Top | Fvr11TerrainSurfaceRole::Water
        ) {
            world.spawn((
                name,
                Mesh3d(mesh_handle),
                MeshMaterial3d(material_handle),
                Transform::default(),
                marker,
                Fvr03ProductionVoxelTerrainBatch {
                    material,
                    tile_count: source_tile_count,
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
        } else {
            world.spawn((
                name,
                Mesh3d(mesh_handle),
                MeshMaterial3d(material_handle),
                Transform::default(),
                marker,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
    let visible_voxels = terrain_samples
        .values()
        .map(fvr09_visible_voxels_for_tile)
        .sum::<usize>()
        .max(tile_mesh_count);
    let naive_visible_faces = tile_mesh_count.saturating_mul(6);
    let emitted_quads = terrain_stats
        .top_quads
        .saturating_add(terrain_stats.cliff_quads)
        .saturating_add(terrain_stats.transition_edges)
        .saturating_add(terrain_stats.water_quads)
        .clamp(1, naive_visible_faces.max(1));
    let face_reduction_ratio = if emitted_quads == 0 {
        0.0
    } else {
        naive_visible_faces as f32 / emitted_quads as f32
    };
    let dirty_source = snapshot.dirty_regions.len();
    let dirty_chunks = dirty_source.min(settings.remesh_budget_chunks_per_frame);
    let cached_chunks = snapshot.visible_chunks.len().saturating_sub(dirty_chunks);
    let skipped_chunks = dirty_source.saturating_sub(dirty_chunks);
    let variation_bucket_count = terrain_samples
        .values()
        .map(|sample| (sample.material, sample.visual_bucket))
        .collect::<BTreeSet<_>>()
        .len();
    Fvr11TerrainSpawnReceipt {
        mesh_stats: Fvr09TerrainMeshStats {
            mode: Fvr09MesherMode::LayeredGridQuads,
            visible_voxels,
            naive_visible_faces,
            emitted_quads,
            face_reduction_ratio,
            remesh_time_micros: started.elapsed().as_micros(),
            dirty_chunks,
            cached_chunks,
            skipped_chunks,
            remesh_budget_chunks_per_frame: settings.remesh_budget_chunks_per_frame,
            material_palette_version: settings.material_palette_version,
            vertex_color_face_variation: true,
            top_side_color_separation: true,
            variation_bucket_count,
            cache_key: fvr09_mesh_cache_key(snapshot, settings),
        },
        top_layer_count,
        cliff_layer_count,
        transition_edge_count: terrain_stats.transition_edges,
        water_layer_count,
        confetti_detail_quad_count: terrain_stats.confetti_detail_quads,
    }
}

fn spawn_fvr05_overlay_batches(
    world: &mut World,
    plans: Vec<Fvr04OverlaySpawnPlan>,
    materials: &BTreeMap<Fvr05ProductionOverlayKind, Handle<StandardMaterial>>,
) {
    let mut cells_by_kind = BTreeMap::new();
    for plan in plans {
        let Fvr04OverlaySpawnPlan {
            kind,
            cells,
            visible,
        } = plan;
        if visible && !cells.is_empty() {
            spawn_fvr05_overlay_batch(world, kind, &cells, materials, Visibility::Visible);
        }
        cells_by_kind.insert(kind, cells);
    }
    world.insert_resource(Fvr05OverlayGeometryCache { cells_by_kind });
}

fn spawn_fvr05_overlay_batch(
    world: &mut World,
    kind: Fvr05ProductionOverlayKind,
    cells: &[Fvr05OverlayCell],
    materials: &BTreeMap<Fvr05ProductionOverlayKind, Handle<StandardMaterial>>,
    visibility: Visibility,
) {
    if cells.is_empty() {
        return;
    }
    let mesh = fvr05_batched_overlay_mesh(cells);
    let mesh_handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let material_handle = materials
        .get(&kind)
        .expect("prepared FVR05 overlay material exists")
        .clone();
    world.spawn((
        Name::new(format!("A-Life FVR05 overlay {}", kind.label())),
        Mesh3d(mesh_handle),
        MeshMaterial3d(material_handle),
        Transform::default(),
        visibility,
        Fvr05ProductionOverlayBatch {
            kind,
            cell_count: cells.len(),
        },
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

fn fvr05_overlay_cells(
    kind: Fvr05ProductionOverlayKind,
    settings: &Fvr03ProductionVoxelRendererSettings,
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    visible_chunks: &BTreeSet<VoxelChunkCoord>,
    chunk_tile_size: u16,
) -> Vec<Fvr05OverlayCell> {
    let tile_footprint = f32::from(settings.tile_stride.max(1)) * 0.96;
    match kind {
        Fvr05ProductionOverlayKind::Resources => tile_summaries
            .values()
            .filter(|tile| tile.resource_bias >= 0.38)
            .map(|tile| fvr05_tile_overlay_cell(tile, tile_footprint, 0.055))
            .collect(),
        Fvr05ProductionOverlayKind::Danger => tile_summaries
            .values()
            .filter(|tile| tile.hazard_pressure >= 0.30)
            .map(|tile| fvr05_tile_overlay_cell(tile, tile_footprint, 0.070))
            .collect(),
        Fvr05ProductionOverlayKind::ChunkBoundaries => visible_chunks
            .iter()
            .map(|chunk| fvr05_chunk_overlay_cell(*chunk, chunk_tile_size))
            .collect(),
    }
}

fn fvr05_tile_overlay_cell(
    tile: &Fvr05ProductionTileSummary,
    footprint: f32,
    y_offset: f32,
) -> Fvr05OverlayCell {
    Fvr05OverlayCell {
        center_x: tile.tile.x as f32 + 0.5,
        center_z: tile.tile.z as f32 + 0.5,
        y: tile.height_units + y_offset,
        footprint,
    }
}

fn fvr05_chunk_overlay_cell(chunk: VoxelChunkCoord, chunk_tile_size: u16) -> Fvr05OverlayCell {
    let size = f32::from(chunk_tile_size);
    Fvr05OverlayCell {
        center_x: chunk.x as f32 * size + size * 0.5,
        center_z: chunk.z as f32 * size + size * 0.5,
        y: 0.05,
        footprint: size * 0.94,
    }
}

fn fvr05_overlay_material(kind: Fvr05ProductionOverlayKind) -> StandardMaterial {
    let rgba = match kind {
        Fvr05ProductionOverlayKind::Resources => [0.40, 1.00, 0.76, 0.34],
        Fvr05ProductionOverlayKind::Danger => [1.00, 0.15, 0.18, 0.36],
        Fvr05ProductionOverlayKind::ChunkBoundaries => [1.00, 1.00, 1.00, 0.18],
    };
    StandardMaterial {
        base_color: Color::srgba(rgba[0], rgba[1], rgba[2], rgba[3]),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.52,
        cull_mode: None,
        ..default()
    }
}

fn fvr05_batched_overlay_mesh(cells: &[Fvr05OverlayCell]) -> Mesh {
    let mut positions = Vec::<[f32; 3]>::with_capacity(cells.len() * 24);
    let mut normals = Vec::<[f32; 3]>::with_capacity(cells.len() * 24);
    let mut uvs = Vec::<[f32; 2]>::with_capacity(cells.len() * 24);
    let mut indices = Vec::<u32>::with_capacity(cells.len() * 36);
    for cell in cells {
        fvr03_append_cuboid(
            &mut positions,
            &mut normals,
            &mut uvs,
            &mut indices,
            Vec3::new(cell.center_x, cell.y, cell.center_z),
            Vec3::new(cell.footprint, 0.035, cell.footprint),
        );
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn spawn_fvr07_production_visual_polish(
    world: &mut World,
    settings: &Fvr03ProductionVoxelRendererSettings,
    dressing_spawns: Vec<ProductionTerrainDressingSpawn>,
    vfx_spawns: Vec<Fvr07VfxSpawn>,
    dressing_library: &TerrainDressingLibrary,
    unit_mesh: &Option<Handle<Mesh>>,
    vfx_materials: &BTreeMap<Fvr07ProductionVfxKind, Handle<StandardMaterial>>,
) -> Fvr07ProductionPolishSummary {
    for spawn in &dressing_spawns {
        let material = dressing_library.material(spawn.kind);
        let mesh = dressing_library.mesh(spawn.kind);
        let mut transform = Transform::from_translation(spawn.translation);
        transform.scale = spawn.scale;
        transform.rotation = Quat::from_rotation_y(spawn.yaw_radians);
        world.spawn((
            Name::new(format!(
                "A-Life FVR07 production dressing {} {}:{}",
                spawn.kind.label(),
                spawn.tile.x,
                spawn.tile.z
            )),
            Mesh3d(mesh),
            MeshMaterial3d(material),
            transform,
            Fvr07ProductionVisualDressing {
                kind: spawn.kind,
                tile: spawn.tile,
                display_only: spawn.display_only,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }

    let vfx_marker_count = unit_mesh.as_ref().map_or(0, |unit_mesh| {
        let mut count = 0;
        for spawn in &vfx_spawns {
            let Some(material) = vfx_materials.get(&spawn.kind).cloned() else {
                continue;
            };
            let mut transform = Transform::from_translation(spawn.translation);
            transform.scale = spawn.scale;
            world.spawn((
                Name::new(format!(
                    "A-Life FVR07 display-only VFX {}",
                    spawn.kind.label()
                )),
                Mesh3d(unit_mesh.clone()),
                MeshMaterial3d(material),
                transform,
                bevy::light::NotShadowCaster,
                Fvr07ProductionGpuVfxMarker {
                    kind: spawn.kind,
                    tile: spawn.tile,
                    stable_id: spawn.stable_id,
                    display_only: true,
                    budget_state: settings.production_vfx_budget_state,
                    base_translation: spawn.translation,
                    base_scale: spawn.scale,
                    phase: spawn.phase,
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            count += 1;
        }
        count
    });

    let gpu_vfx_emitter_count = spawn_fvr07_hanabi_gpu_vfx_emitters(world, settings, &vfx_spawns);
    Fvr07ProductionPolishSummary {
        dressing_count: dressing_spawns.len(),
        vfx_marker_count,
        gpu_vfx_emitter_count,
        vfx_budget_state: settings.production_vfx_budget_state,
        display_only: true,
        uses_hanabi_gpu_particles: cfg!(feature = "vfx-hanabi"),
    }
}

fn fvr07_vfx_materials(
    world: &mut World,
) -> BTreeMap<Fvr07ProductionVfxKind, Handle<StandardMaterial>> {
    [
        Fvr07ProductionVfxKind::SporeDrift,
        Fvr07ProductionVfxKind::DangerHazardParticles,
        Fvr07ProductionVfxKind::WaterDecayAmbient,
    ]
    .into_iter()
    .map(|kind| {
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(fvr07_vfx_material(kind));
        (kind, material)
    })
    .collect()
}

fn fvr07_vfx_material(kind: Fvr07ProductionVfxKind) -> StandardMaterial {
    let rgba = fvr07_vfx_color(kind);
    StandardMaterial {
        base_color: Color::srgba(rgba[0], rgba[1], rgba[2], rgba[3]),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.42,
        cull_mode: None,
        unlit: true,
        ..default()
    }
}

fn fvr07_vfx_spawns(
    settings: &Fvr03ProductionVoxelRendererSettings,
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
) -> Vec<Fvr07VfxSpawn> {
    let mut spawns = Vec::with_capacity(settings.production_vfx_marker_cap);
    let per_kind = (settings.production_vfx_marker_cap / 8).clamp(1, 12);
    for kind in [
        Fvr07ProductionVfxKind::SporeDrift,
        Fvr07ProductionVfxKind::DangerHazardParticles,
        Fvr07ProductionVfxKind::WaterDecayAmbient,
    ] {
        for tile in fvr07_tiles_for_vfx(kind, tile_summaries)
            .into_iter()
            .take(per_kind)
        {
            fvr07_push_tile_vfx(&mut spawns, settings, kind, tile);
        }
    }
    spawns.truncate(settings.production_vfx_marker_cap);
    spawns
}

fn fvr07_tiles_for_vfx(
    kind: Fvr07ProductionVfxKind,
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
) -> Vec<&Fvr05ProductionTileSummary> {
    let tiles = tile_summaries
        .values()
        .filter(|tile| match kind {
            Fvr07ProductionVfxKind::SporeDrift => {
                matches!(
                    tile.material,
                    Fvr03ProductionVoxelMaterialKind::Decay
                        | Fvr03ProductionVoxelMaterialKind::Resource
                ) && fvr07_tile_hash(tile.tile).is_multiple_of(3)
            }
            Fvr07ProductionVfxKind::DangerHazardParticles => {
                tile.hazard_pressure >= 0.30
                    || matches!(
                        tile.material,
                        Fvr03ProductionVoxelMaterialKind::Hazard
                            | Fvr03ProductionVoxelMaterialKind::Decay
                    )
            }
            Fvr07ProductionVfxKind::WaterDecayAmbient => {
                matches!(
                    tile.material,
                    Fvr03ProductionVoxelMaterialKind::Water
                        | Fvr03ProductionVoxelMaterialKind::Decay
                )
            }
        })
        .collect::<Vec<_>>();
    tiles
}

fn fvr07_push_tile_vfx(
    spawns: &mut Vec<Fvr07VfxSpawn>,
    settings: &Fvr03ProductionVoxelRendererSettings,
    kind: Fvr07ProductionVfxKind,
    tile: &Fvr05ProductionTileSummary,
) {
    if spawns.len() >= settings.production_vfx_marker_cap {
        return;
    }
    let phase = fvr07_hash_phase(tile.tile);
    spawns.push(Fvr07VfxSpawn {
        kind,
        tile: Some(tile.tile),
        stable_id: tile.stable_ref.stable_id,
        translation: Vec3::new(
            tile.tile.x as f32 + 0.5,
            tile.height_units + fvr07_vfx_y_offset(kind),
            tile.tile.z as f32 + 0.5,
        ),
        scale: fvr07_vfx_scale(kind, settings),
        color: fvr07_vfx_color(kind),
        phase,
    });
}

fn fvr07_vfx_y_offset(kind: Fvr07ProductionVfxKind) -> f32 {
    match kind {
        Fvr07ProductionVfxKind::SporeDrift => 0.72,
        Fvr07ProductionVfxKind::DangerHazardParticles => 0.62,
        Fvr07ProductionVfxKind::WaterDecayAmbient => 0.34,
    }
}

fn fvr07_vfx_scale(
    kind: Fvr07ProductionVfxKind,
    settings: &Fvr03ProductionVoxelRendererSettings,
) -> Vec3 {
    let profile_scale = if settings.minimum_floor { 0.96 } else { 1.08 };
    let base = match kind {
        Fvr07ProductionVfxKind::SporeDrift => Vec3::new(0.36, 0.36, 0.36),
        Fvr07ProductionVfxKind::DangerHazardParticles => Vec3::new(0.46, 0.52, 0.46),
        Fvr07ProductionVfxKind::WaterDecayAmbient => Vec3::new(0.64, 0.07, 0.64),
    };
    base * profile_scale
}

fn fvr07_vfx_color(kind: Fvr07ProductionVfxKind) -> [f32; 4] {
    match kind {
        Fvr07ProductionVfxKind::SporeDrift => [0.62, 0.95, 0.70, 0.54],
        Fvr07ProductionVfxKind::DangerHazardParticles => [1.00, 0.10, 0.24, 0.68],
        Fvr07ProductionVfxKind::WaterDecayAmbient => [0.18, 0.70, 0.92, 0.48],
    }
}

fn fvr07_tile_hash(tile: VoxelTileCoord) -> u32 {
    let x = tile.x as i64 as u64;
    let z = tile.z as i64 as u64;
    x.wrapping_mul(0x9E37_79B1_85EB_CA87)
        .wrapping_add(z.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .rotate_left(17) as u32
}

fn fvr07_hash_phase(tile: VoxelTileCoord) -> f32 {
    (fvr07_tile_hash(tile) % 10_000) as f32 / 10_000.0
}

#[cfg(any(test, feature = "vfx-hanabi"))]
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fvr07HanabiBudget {
    emitter_cap: usize,
    capacity: u32,
    rate: f32,
    alpha_scale: f32,
    particle_size: f32,
}

#[cfg(any(test, feature = "vfx-hanabi"))]
fn fvr07_hanabi_budget(profile_id: ProductionFrontendProfileId) -> Fvr07HanabiBudget {
    match profile_id {
        ProductionFrontendProfileId::MinimumSettings30x30 => Fvr07HanabiBudget {
            emitter_cap: 2,
            capacity: 64,
            rate: 2.5,
            alpha_scale: 0.42,
            particle_size: 0.085,
        },
        ProductionFrontendProfileId::MinSpecComfort1080p => Fvr07HanabiBudget {
            emitter_cap: 4,
            capacity: 128,
            rate: 5.0,
            alpha_scale: 0.45,
            particle_size: 0.10,
        },
        ProductionFrontendProfileId::Balanced1080p => Fvr07HanabiBudget {
            emitter_cap: 6,
            capacity: 192,
            rate: 8.0,
            alpha_scale: 0.48,
            particle_size: 0.11,
        },
        ProductionFrontendProfileId::HighSpecScaleUp => Fvr07HanabiBudget {
            emitter_cap: 8,
            capacity: 256,
            rate: 12.0,
            alpha_scale: 0.50,
            particle_size: 0.12,
        },
        ProductionFrontendProfileId::ResearchScale => Fvr07HanabiBudget {
            emitter_cap: 4,
            capacity: 128,
            rate: 4.0,
            alpha_scale: 0.44,
            particle_size: 0.095,
        },
    }
}

#[cfg(feature = "vfx-hanabi")]
fn spawn_fvr07_hanabi_gpu_vfx_emitters(
    world: &mut World,
    settings: &Fvr03ProductionVoxelRendererSettings,
    vfx_spawns: &[Fvr07VfxSpawn],
) -> usize {
    use bevy_hanabi::prelude::*;

    let budget = fvr07_hanabi_budget(settings.profile_id);
    let mut emitted = 0_usize;
    let mut effects_by_kind: BTreeMap<Fvr07ProductionVfxKind, Handle<EffectAsset>> =
        BTreeMap::new();
    for spawn in vfx_spawns.iter().take(budget.emitter_cap) {
        let effect = if let Some(effect) = effects_by_kind.get(&spawn.kind) {
            effect.clone()
        } else {
            let writer = ExprWriter::new();
            let init_age = SetAttributeModifier::new(Attribute::AGE, writer.lit(0.0).expr());
            let init_lifetime =
                SetAttributeModifier::new(Attribute::LIFETIME, writer.lit(1.85).expr());
            let init_pos = SetPositionSphereModifier {
                center: writer.lit(Vec3::ZERO).expr(),
                radius: writer.lit(0.32).expr(),
                dimension: ShapeDimension::Surface,
            };
            let init_vel = SetVelocitySphereModifier {
                center: writer.lit(Vec3::ZERO).expr(),
                speed: writer.lit(0.38).expr(),
            };
            let mut gradient = bevy_hanabi::Gradient::new();
            gradient.add_key(
                0.0,
                bevy::prelude::Vec4::new(
                    spawn.color[0],
                    spawn.color[1],
                    spawn.color[2],
                    spawn.color[3] * budget.alpha_scale,
                ),
            );
            gradient.add_key(
                0.72,
                bevy::prelude::Vec4::new(
                    spawn.color[0],
                    spawn.color[1],
                    spawn.color[2],
                    spawn.color[3] * budget.alpha_scale * 0.62,
                ),
            );
            gradient.add_key(1.0, bevy::prelude::Vec4::splat(0.0));
            let size_gradient =
                bevy_hanabi::Gradient::constant(bevy::prelude::Vec3::splat(budget.particle_size));
            let effect = world.resource_mut::<Assets<EffectAsset>>().add(
                EffectAsset::new(
                    budget.capacity,
                    SpawnerSettings::rate(budget.rate.into()),
                    writer.finish(),
                )
                .with_name(format!("fvr07-{}", spawn.kind.label()))
                .init(init_pos)
                .init(init_vel)
                .init(init_age)
                .init(init_lifetime)
                .render(ColorOverLifetimeModifier::new(gradient))
                .render(SizeOverLifetimeModifier {
                    gradient: size_gradient,
                    screen_space_size: false,
                }),
            );
            effects_by_kind.insert(spawn.kind, effect.clone());
            effect
        };
        world.spawn((
            Name::new(format!(
                "A-Life FVR07 Hanabi GPU VFX {}",
                spawn.kind.label()
            )),
            ParticleEffect::new(effect),
            Transform::from_translation(spawn.translation),
            Fvr07ProductionHanabiVfxEmitter {
                kind: spawn.kind,
                stable_id: spawn.stable_id,
                display_only: true,
                budget_state: settings.production_vfx_budget_state,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
        emitted = emitted.saturating_add(1);
    }
    emitted
}

#[cfg(not(feature = "vfx-hanabi"))]
fn spawn_fvr07_hanabi_gpu_vfx_emitters(
    _world: &mut World,
    _settings: &Fvr03ProductionVoxelRendererSettings,
    _vfx_spawns: &[Fvr07VfxSpawn],
) -> usize {
    0
}

fn fvr05_average_resource_bias(
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
) -> f32 {
    if tile_summaries.is_empty() {
        return 0.0;
    }
    let total = tile_summaries
        .values()
        .map(|tile| tile.resource_bias)
        .sum::<f32>();
    total / tile_summaries.len() as f32
}

fn fvr05_average_hazard_pressure(
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
) -> f32 {
    if tile_summaries.is_empty() {
        return 0.0;
    }
    let total = tile_summaries
        .values()
        .map(|tile| tile.hazard_pressure)
        .sum::<f32>();
    total / tile_summaries.len() as f32
}

fn fvr10_terrain_variation_bucket(
    material: Fvr03ProductionVoxelMaterialKind,
    tile: VoxelTileCoord,
    resource_bias: f32,
    hazard_pressure: f32,
) -> u8 {
    let hash = fvr10_coord_hash(
        tile.x,
        tile.z,
        material.label().bytes().fold(0_u32, |acc, byte| {
            acc.wrapping_mul(31).wrapping_add(u32::from(byte))
        }),
        ((resource_bias * 17.0) as u32) ^ ((hazard_pressure * 31.0) as u32),
    );
    (hash % 5) as u8
}
fn fvr10_coord_hash(x: i32, z: i32, salt_a: u32, salt_b: u32) -> u32 {
    let mut hash = 0x811c9dc5_u32;
    for value in [x as u32, z as u32, salt_a, salt_b] {
        hash ^= value;
        hash = hash.wrapping_mul(0x0100_0193);
        hash ^= hash >> 13;
    }
    hash
}

fn fvr09_visible_voxels_for_tile(tile: &ProductionTerrainSample) -> usize {
    (tile.height.ceil() as usize).max(1)
}

fn fvr09_visual_height_bucket(height: f32) -> f32 {
    (height * 4.0).round().max(1.0) / 4.0
}

fn fvr09_mesh_cache_key(
    snapshot: &PersistentVoxelWorldSnapshot,
    settings: &Fvr03ProductionVoxelRendererSettings,
) -> String {
    let version_sum = snapshot
        .visible_chunks
        .iter()
        .fold(0_u64, |acc, chunk| acc.wrapping_add(chunk.dirty_generation));
    let coord_sum = snapshot.visible_chunks.iter().fold(0_i64, |acc, chunk| {
        acc.wrapping_add((i64::from(chunk.coord.x) << 32) ^ i64::from(chunk.coord.z))
    });
    format!(
        "profile={};palette={};chunk_size={};stride={};chunks={};dirty_regions={};version_sum={};coord_sum={}",
        settings.profile_id.label(),
        settings.material_palette_version,
        snapshot.profile_budget.chunk_tile_size,
        settings.tile_stride,
        snapshot.visible_chunks.len(),
        snapshot.dirty_regions.len(),
        version_sum,
        coord_sum
    )
}

fn fvr03_append_cuboid(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut Vec<u32>,
    center: Vec3,
    size: Vec3,
) {
    let half = size * 0.5;
    let min_x = center.x - half.x;
    let max_x = center.x + half.x;
    let min_y = center.y - half.y;
    let max_y = center.y + half.y;
    let min_z = center.z - half.z;
    let max_z = center.z + half.z;
    let faces = [
        (
            [0.0, 1.0, 0.0],
            [
                [min_x, max_y, min_z],
                [max_x, max_y, min_z],
                [max_x, max_y, max_z],
                [min_x, max_y, max_z],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [min_x, min_y, max_z],
                [max_x, min_y, max_z],
                [max_x, min_y, min_z],
                [min_x, min_y, min_z],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [max_x, min_y, min_z],
                [max_x, min_y, max_z],
                [max_x, max_y, max_z],
                [max_x, max_y, min_z],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [min_x, min_y, max_z],
                [min_x, min_y, min_z],
                [min_x, max_y, min_z],
                [min_x, max_y, max_z],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [max_x, min_y, max_z],
                [min_x, min_y, max_z],
                [min_x, max_y, max_z],
                [max_x, max_y, max_z],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [min_x, min_y, min_z],
                [max_x, min_y, min_z],
                [max_x, max_y, min_z],
                [min_x, max_y, min_z],
            ],
        ),
    ];
    for (normal, face_positions) in faces {
        let base = positions.len() as u32;
        positions.extend(face_positions);
        normals.extend([normal; 4]);
        uvs.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn fvr04_creature_root_bundle(
    (stable_id, organism_id): (WorldEntityId, OrganismId),
    tile: VoxelTileCoord,
    transform: Transform,
    mut visual: Fvr04ProductionCreatureVisualMarker,
    display_only: bool,
) -> impl bevy::ecs::bundle::Bundle {
    visual.stable_id = stable_id;
    visual.organism_id = organism_id;
    visual.tile = tile;
    (
        Name::new(format!("A-Life creature stable {}", stable_id.raw())),
        transform,
        Visibility::Inherited,
        Fvr03ProductionVoxelCreatureMarker { stable_id, tile },
        visual,
        ProductionCreatureAssemblyRoot {
            stable_id,
            organism_id,
            display_only,
        },
        Fvr04ProductionRuntimeSceneRoot,
    )
}

fn spawn_fvr04_prepared_creature_batch(
    world: &mut World,
    prepared: Fvr04PreparedCreatureBatch,
) -> Fvr04ProductionCreatureSceneResource {
    let Fvr04PreparedCreatureBatch {
        settings,
        creatures,
    } = prepared;
    let mut expression_buffer = Vec::with_capacity(creatures.len());
    let mut stable_lookup_by_raw_id = BTreeMap::new();
    let mut part_families = BTreeSet::new();
    let mut species_archetypes = BTreeSet::new();
    let scene_mesh_handles = BTreeSet::<bevy::asset::AssetId<Mesh>>::new();
    let scene_material_handles = BTreeSet::<bevy::asset::AssetId<StandardMaterial>>::new();
    let part_entity_count = 0_usize;
    let mut mixed_assembly_count = 0_usize;

    for creature in creatures {
        let visual = &creature.record.visual;
        species_archetypes.insert(visual.appearance.species_archetype);
        let appearance_families = visual
            .appearance
            .part_sources
            .iter_slots()
            .into_iter()
            .map(|(_, family)| family)
            .collect::<BTreeSet<_>>();
        mixed_assembly_count += usize::from(appearance_families.len() > 1);
        part_families.extend(appearance_families);
        let root = world
            .spawn(fvr04_creature_root_bundle(
                (visual.stable_id, visual.organism_id),
                creature.record.tile,
                creature.root_transform,
                creature.root_visual,
                true,
            ))
            .id();
        world
            .resource_mut::<BevyEntityMap>()
            .bind(root, visual.stable_id)
            .expect("validated creature root stable ID must bind");
        hearthling::spawn(world, root, visual.appearance);
        stable_lookup_by_raw_id.insert(visual.stable_id.raw(), expression_buffer.len());
        expression_buffer.push(Fvr04CreatureExpressionSample {
            stable_id: visual.stable_id,
            organism_id: visual.organism_id,
            display_label: creature.record.display_label,
            brain_class_id: creature.record.brain_class_id,
            brain_neuron_count: creature.record.brain_neuron_count,
            hunger: visual.cues.hunger.value,
            body_energy: None,
            praise_signal: 0.0,
            last_response: None,
            last_attempt_blocked: false,
            fatigue: visual.cues.fatigue.value,
            fear: visual.cues.fear.value,
            cortisol: visual.endocrine.cortisol,
            dopamine: visual.endocrine.dopamine,
            reproductive_drive: creature.record.reproductive_drive,
            sleep_pressure: visual.cues.sleep_pressure.value,
            social: ((creature.record.social_affinity + 1.0) * 0.5).clamp(0.0, 1.0),
            fast_memory_count: creature.record.fast_memory_count,
            lifetime_memory_count: creature.record.lifetime_memory_count,
            memory_record_count: creature.record.memory_record_count,
            concept_count: creature.record.concept_count,
            unresolved_gap_count: creature.record.unresolved_gap_count,
            lifetime_learning_enabled: creature.record.lifetime_learning_enabled,
            sleep_phase_raw: creature.record.sleep_phase_raw,
            consolidation_state_raw: creature.record.consolidation_state_raw,
            last_consolidated_tick: creature.record.last_consolidated_tick,
            topology_update_count: creature.record.topology_update_count,
            expression: visual.expression,
            animation: visual.animation,
        });
    }
    Fvr04ProductionCreatureSceneResource {
        schema: FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA,
        schema_version: FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA_VERSION,
        requested_population: settings.requested_population,
        rendered_creature_count: expression_buffer.len(),
        material_bucket_count: scene_material_handles.len(),
        mesh_pool_count: scene_mesh_handles.len(),
        lod: settings.lod,
        stable_lookup_by_raw_id,
        expression_buffer_is_read_only_projection: true,
        visual_profile: "approved-hearthling-skinned-v2",
        mesh_material_version: "approved-blender-vertex-color-v2",
        species_archetype_count: species_archetypes.len(),
        creature_root_count: expression_buffer.len(),
        creature_part_entity_count: part_entity_count,
        creature_join_cover_count: 0,
        creature_part_family_count: part_families.len(),
        creature_mixed_assembly_count: mixed_assembly_count,
        creature_shared_mesh_handle_count: scene_mesh_handles.len(),
        production_visuals_display_only: true,
        expression_buffer,
    }
}

fn project_authoritative_creature_root_transform(
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    transform: &mut Transform,
    frame: &LiveBrainPresentationFrame,
) -> bool {
    let Some(object) = frame.object(stable_id) else {
        return false;
    };
    if object.kind != WorldObjectKind::Agent || object.organism_id != Some(organism_id) {
        return false;
    }

    // Current world objects and Bevy both use a Y-up, X/Z ground plane.
    let x = object.position.x;
    let z = object.position.z;
    if transform.translation.x != x {
        transform.translation.x = x;
    }
    if transform.translation.z != z {
        transform.translation.z = z;
    }
    true
}

#[cfg(any(feature = "gpu-runtime", test))]
fn fvr04_live_creature_visual_record(
    frame: &LiveBrainPresentationFrame,
    appearance: CreatureAppearanceGenome,
    object: &alife_world::WorldObject,
    tile: VoxelTileCoord,
    chunk: VoxelChunkCoord,
) -> Option<Fvr04CreatureVisualRecord> {
    let organism_id = object.organism_id?;
    let presentation = frame.organism(object.id)?;
    if presentation.organism_id != organism_id
        || presentation.world_entity_id != object.id
        || presentation.object.kind != WorldObjectKind::Agent
        || presentation.object.organism_id != Some(organism_id)
        || !presentation.lifecycle.is_alive()
    {
        return None;
    }
    let (selected_action_kind, target_entity) =
        presentation.motor.as_ref().map_or((None, None), |motor| {
            (motor.action_kind, motor.target_entity)
        });
    let target_position =
        target_entity.and_then(|target| frame.object(target).map(|object| object.position));
    let visual = creature_visual_snapshot_from_parts_with_appearance(
        presentation.organism_id,
        presentation.world_entity_id,
        presentation.object.position,
        target_entity,
        target_position,
        &presentation.biochemistry.homeostasis,
        presentation.sleep_phase,
        selected_action_kind,
        appearance,
    )
    .ok()?;
    let cognitive = frame.cognitive_for_organism(organism_id);
    let memory_record_count = cognitive.and_then(|snapshot| {
        snapshot
            .fast_memory_count
            .zip(snapshot.lifetime_memory_count)
            .and_then(|(fast, lifetime)| fast.checked_add(lifetime))
    });
    Some(Fvr04CreatureVisualRecord {
        stable_ref: StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(presentation.world_entity_id),
            chunk,
            tile: Some(tile),
        },
        tile,
        display_label: presentation.object.label.clone(),
        brain_class_id: cognitive.and_then(|snapshot| snapshot.brain_class_id),
        brain_neuron_count: cognitive.and_then(|snapshot| snapshot.brain_neuron_count),
        social_affinity: presentation.object.social_affinity,
        reproductive_drive: presentation
            .biochemistry
            .homeostasis
            .drives
            .reproductive_drive,
        fast_memory_count: cognitive.and_then(|snapshot| snapshot.fast_memory_count),
        lifetime_memory_count: cognitive.and_then(|snapshot| snapshot.lifetime_memory_count),
        memory_record_count,
        concept_count: cognitive.and_then(|snapshot| snapshot.concept_count),
        unresolved_gap_count: cognitive.and_then(|snapshot| snapshot.unresolved_gap_count),
        lifetime_learning_enabled: cognitive.and_then(|snapshot| snapshot.learning_active),
        sleep_phase_raw: cognitive.and_then(|snapshot| snapshot.sleep_phase_raw),
        consolidation_state_raw: cognitive.and_then(|snapshot| snapshot.consolidation_state_raw),
        last_consolidated_tick: cognitive.and_then(|snapshot| snapshot.last_consolidated_tick),
        topology_update_count: cognitive.and_then(|snapshot| snapshot.topology_update_count),
        visual,
    })
}

fn append_fvr04_creature_scene_resource(
    scene: &mut Fvr04ProductionCreatureSceneResource,
    added: Fvr04ProductionCreatureSceneResource,
) {
    let offset = scene.expression_buffer.len();
    for (index, sample) in added.expression_buffer.into_iter().enumerate() {
        scene
            .stable_lookup_by_raw_id
            .insert(sample.stable_id.raw(), offset + index);
        scene.expression_buffer.push(sample);
    }
    scene.rendered_creature_count = scene
        .rendered_creature_count
        .saturating_add(added.rendered_creature_count);
    scene.creature_root_count = scene
        .creature_root_count
        .saturating_add(added.creature_root_count);
    scene.creature_part_entity_count = scene
        .creature_part_entity_count
        .saturating_add(added.creature_part_entity_count);
    scene.creature_join_cover_count = scene
        .creature_join_cover_count
        .saturating_add(added.creature_join_cover_count);
}

fn animate_fvr04_creatures(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut animation_seconds: Local<f32>,
    mut creatures: bevy::prelude::Query<
        (&mut Transform, &Fvr04ProductionCreatureVisualMarker),
        Without<hearthling::HearthlingVisual>,
    >,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    let speed = ux.as_ref().map(|ux| ux.animation_speed).unwrap_or(1.0);
    let seconds =
        advance_fvr04_animation_phase(*animation_seconds, time.delta_secs(), speed, paused);
    *animation_seconds = seconds;
    if paused {
        return;
    }
    for (mut transform, marker) in &mut creatures {
        let wave = (seconds * fvr04_animation_speed(marker.animation) + marker.phase).sin();
        let lateral = (seconds * 7.0 + marker.phase * 1.7).sin();
        let pose = creature_root_pose(marker.animation, wave, lateral);
        let pose_rotation = Quat::from_euler(
            EulerRot::XYZ,
            pose.rotation_xyz[0],
            pose.rotation_xyz[1],
            pose.rotation_xyz[2],
        );
        let rotation = Quat::from_rotation_y(std::f32::consts::PI) * pose_rotation;
        let blend = 1.0 - (-8.0 * time.delta_secs().min(0.05)).exp();
        transform.rotation = transform.rotation.slerp(rotation, blend);
        transform.scale = marker.base_scale * Vec3::from_array(pose.scale);
    }
}

fn fvr04_animation_speed(animation: CreatureAnimationState) -> f32 {
    match animation {
        CreatureAnimationState::Idle => 1.7,
        CreatureAnimationState::Moving => 5.8,
        CreatureAnimationState::Inspecting | CreatureAnimationState::Curious => 2.7,
        CreatureAnimationState::Interacting | CreatureAnimationState::Signaling => 3.4,
        CreatureAnimationState::Resting => 0.9,
        CreatureAnimationState::Sleeping => 0.45,
        CreatureAnimationState::Hurt | CreatureAnimationState::Afraid => 8.0,
    }
}

fn advance_fvr04_animation_phase(
    current_seconds: f32,
    delta_seconds: f32,
    speed: f32,
    paused: bool,
) -> f32 {
    if paused {
        return current_seconds;
    }
    current_seconds + delta_seconds.max(0.0) * speed.max(0.0)
}

// Terrain binding selects grounding, not the current world's coordinate convention.
fn world_position_for_render(position: Vec3f, _terrain_bound: bool) -> Vec3 {
    Vec3::new(position.x, position.y, position.z)
}

fn live_agent_ground_position(
    frame: &LiveBrainPresentationFrameResource,
    stable_id: WorldEntityId,
    highlands: bool,
) -> Option<(VoxelTileCoord, Vec3)> {
    let object = frame.current.object(stable_id)?;
    (object.kind == WorldObjectKind::Agent).then(|| {
        let position = world_position_for_render(object.position, highlands);
        let tile = VoxelTileCoord::new(position.x.floor() as i32, position.z.floor() as i32);
        (tile, Vec3::new(position.x, 0.0, position.z))
    })
}

fn sync_fvr11_creature_contact_shadows(
    mut commands: Commands,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        &Transform,
        (
            With<ProductionCreatureAssemblyRoot>,
            Without<crate::Fvr11ProductionContactShadow>,
        ),
    >,
    mut shadows: bevy::prelude::Query<(
        Entity,
        &mut Transform,
        &mut crate::Fvr11ProductionContactShadow,
    )>,
) {
    let Some(frame) = frame else {
        return;
    };
    for (entity, mut transform, mut shadow) in &mut shadows {
        let Some(stable_id) = shadow.stable_id else {
            continue;
        };
        let Some((tile, position)) =
            live_agent_ground_position(&frame, stable_id, highlands.is_some())
        else {
            commands.entity(entity).despawn();
            continue;
        };
        shadow.tile = tile;
        // Fallback shadows follow the displayed stride between world ticks too.
        let position = entity_map
            .bevy_entity(stable_id)
            .and_then(|root| roots.get(root).ok())
            .map_or(position, |root| root.translation);
        transform.translation.x = position.x;
        transform.translation.z = position.z;
        let ground = highlands
            .as_deref()
            .and_then(|land| land.0.surface().height(position.x, position.z))
            .or_else(|| {
                scene
                    .tile_summaries_by_tile
                    .get(&tile)
                    .map(|summary| summary.height_units)
            });
        if let Some(height) = ground {
            transform.translation.y = height + 0.018;
        }
    }
}

#[cfg(not(feature = "vfx-hanabi"))]
fn animate_fvr07_production_vfx(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut animation_seconds: Local<f32>,
    mut markers: bevy::prelude::Query<(
        &mut Transform,
        &Fvr07ProductionGpuVfxMarker,
        &bevy::prelude::ViewVisibility,
    )>,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    let speed = ux.as_ref().map(|ux| ux.animation_speed).unwrap_or(1.0);
    let seconds =
        advance_fvr04_animation_phase(*animation_seconds, time.delta_secs(), speed, paused);
    *animation_seconds = seconds;
    if paused {
        return;
    }
    for (mut transform, marker, view_visibility) in &mut markers {
        if !view_visibility.get() {
            continue;
        }
        let wave = (seconds * marker.kind.pulse_speed() + marker.phase).sin();
        let pulse = 1.0 + wave * 0.10;
        transform.translation =
            marker.base_translation + Vec3::Y * (wave.abs() * marker.kind.bob_height());
        transform.scale = Vec3::new(
            marker.base_scale.x * pulse.max(0.84),
            marker.base_scale.y * (1.0 + wave.abs() * 0.18),
            marker.base_scale.z * pulse.max(0.84),
        );
    }
}

fn selected_live_creature_object(
    selection: Option<StableVoxelObjectRef>,
    frame: Option<&LiveBrainPresentationFrameResource>,
) -> Option<(WorldEntityId, OrganismId, u64, Vec3f)> {
    let stable_id = selection
        .filter(|selection| selection.kind == StableVoxelRefKind::Creature)
        .and_then(|selection| selection.stable_id)?;
    let frame = frame?;
    let object = frame.current.object(stable_id)?;
    if object.kind != WorldObjectKind::Agent {
        return None;
    }
    let organism_id = object.organism_id?;
    Some((
        stable_id,
        organism_id,
        frame.current.authoritative_world_tick.raw(),
        Vec3f::new(object.position.x, object.position.y, object.position.z),
    ))
}

fn fvr04_live_creature_inspector_text(
    selection: Option<StableVoxelObjectRef>,
    creatures: &Fvr04ProductionCreatureSceneResource,
    live_state: Option<(u64, Vec3f)>,
    frame: Option<&LiveBrainPresentationFrameResource>,
) -> String {
    let live_text = selection
        .filter(|selection| selection.kind == StableVoxelRefKind::Creature)
        .and_then(|selection| selection.stable_id)
        .map(|stable_id| match live_state {
            Some((tick, position)) => format!(
                "LIVE AUTHORITATIVE WORLD\nworld tick: {tick}\nworld position: x={:.2} y={:.2} z={:.2}",
                position.x, position.y, position.z
            ),
            None => format!(
                "LIVE AUTHORITATIVE WORLD\nlive state: unavailable for selected stable {}",
                stable_id.raw()
            ),
        })
        .unwrap_or_else(|| "LIVE AUTHORITATIVE WORLD\nstate: unavailable".to_string());
    format!(
        "{live_text}\n\n{}\n\n{}",
        fvr04_live_learning_explanation(selection, frame),
        creatures.panel_text(selection)
    )
}

fn fvr04_live_learning_explanation(
    selection: Option<StableVoxelObjectRef>,
    frame: Option<&LiveBrainPresentationFrameResource>,
) -> String {
    let unavailable = || "LEARNING EXPLANATION\nstate: unavailable".to_string();
    let Some(stable_id) = selection
        .filter(|selection| selection.kind == StableVoxelRefKind::Creature)
        .and_then(|selection| selection.stable_id)
    else {
        return unavailable();
    };
    let Some(frame) = frame else {
        return unavailable();
    };
    let Some(current_row) = frame.current.organism(stable_id) else {
        return format!(
            "LEARNING EXPLANATION\nstable {}: unavailable",
            stable_id.raw()
        );
    };
    let organism_id = current_row.organism_id;
    let current_summary = frame
        .current
        .tick_summaries
        .iter()
        .find(|summary| summary.organism_id == organism_id);
    let previous_row = frame
        .previous
        .organism(stable_id)
        .filter(|row| row.organism_id == organism_id);
    let previous_summary = previous_row.and_then(|_| {
        frame
            .previous
            .tick_summaries
            .iter()
            .find(|summary| summary.organism_id == organism_id)
    });
    let previous_action = fvr04_live_action_text(previous_row, previous_summary);
    let current_action = fvr04_live_action_text(Some(current_row), current_summary);
    let outcome_change = fvr04_measured_joint_outcome_change(
        previous_row.and_then(|row| row.outcome.as_ref()),
        Some(current_row).and_then(|row| row.outcome.as_ref()),
    );
    let sleep_phase = fvr04_sleep_phase_text(current_row.sleep_phase);

    format!(
        "LEARNING EXPLANATION\norganism {} | stable world {}\nbody heading: {:.0} deg | head offset: {:.0} deg\naction: previous {} -> current {}\nmeasured joint outcome: {}\nsleep current: {} | work units: {}\nupdates previous: {}\nupdates current: {}",
        organism_id.raw(),
        stable_id.raw(),
        current_row.object.body_yaw.to_degrees(),
        current_row.object.head_yaw.to_degrees(),
        previous_action,
        current_action,
        outcome_change,
        sleep_phase,
        current_row.sleep_work_units,
        fvr04_live_update_counts(previous_summary),
        fvr04_live_update_counts(current_summary),
    )
}

fn fvr04_live_action_text(
    row: Option<&WorldOrganismPresentationRow>,
    summary: Option<&LiveBrainTickSummary>,
) -> String {
    let action = summary
        .map(|summary| (summary.selected_action_kind, summary.selected_action_id))
        .or_else(|| {
            row.and_then(|row| {
                row.motor
                    .as_ref()
                    .map(|motor| (motor.action_kind, motor.action_id))
            })
        });
    let Some((kind, action_id)) = action else {
        return "unavailable".to_string();
    };
    match (kind, action_id) {
        (Some(kind), Some(action_id)) => format!("{kind:?} (id {})", action_id.raw()),
        (Some(kind), None) => format!("{kind:?} (id unavailable)"),
        (None, Some(action_id)) => format!("kind unavailable (id {})", action_id.raw()),
        (None, None) => "none".to_string(),
    }
}

fn fvr04_live_update_counts(summary: Option<&LiveBrainTickSummary>) -> String {
    summary.map_or_else(
        || "memory=unavailable learning=unavailable topology=unavailable".to_string(),
        |summary| {
            format!(
                "memory={} learning={} topology={}",
                summary.memory_updates, summary.learning_updates, summary.topology_updates
            )
        },
    )
}

fn fvr04_measured_joint_outcome_change(
    previous: Option<&PresentationOutcomeSnapshot>,
    current: Option<&PresentationOutcomeSnapshot>,
) -> &'static str {
    let (Some(previous), Some(current)) = (previous, current) else {
        return "unavailable";
    };
    if !previous.patch_sealed || !current.patch_sealed {
        return "unavailable";
    }
    if previous.patch_success == current.patch_success
        && previous.physical_contact == current.physical_contact
        && previous.action_failure == current.action_failure
    {
        "unchanged"
    } else {
        "changed"
    }
}

fn fvr04_sleep_phase_text(phase: alife_core::SleepPhase) -> &'static str {
    match phase {
        alife_core::SleepPhase::Awake => "awake",
        alife_core::SleepPhase::EnteringSleep => "entering sleep",
        alife_core::SleepPhase::Consolidating => "consolidating",
        alife_core::SleepPhase::Waking => "waking",
        alife_core::SleepPhase::ForcedRecoverySleep => "recovery sleep",
    }
}

fn spawn_fvr03_selection_marker(
    world: &mut World,
    material: Handle<StandardMaterial>,
    mesh: Handle<Mesh>,
    selection: StableVoxelObjectRef,
) {
    let Some(tile) = selection.tile else {
        return;
    };
    world.spawn((
        Name::new(format!("A-Life FVR03 selected tile {}:{}", tile.x, tile.z)),
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_xyz(tile.x as f32 + 0.5, 1.45, tile.z as f32 + 0.5),
        Visibility::Visible,
        Fvr03ProductionVoxelSelectionMarker,
        crate::terrain_lighting::player_guide_layer(),
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

fn spawn_creature_focus_lantern(app: &mut App) {
    let world = app.world_mut();
    // Subtle translucent golden ring at the creature's feet rather than a
    // floating diamond over its head. The parent keeps the +1.55 m anchor
    // expected by selection-tracking invariants while the ring sits at ground level.
    let ring = world
        .resource_mut::<Assets<Mesh>>()
        .add(bevy::math::primitives::Annulus::new(0.43, 0.48));
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgba(0.97, 0.82, 0.44, 0.48),
            unlit: true,
            alpha_mode: bevy::render::alpha::AlphaMode::Blend,
            cull_mode: None,
            ..default()
        });
    world
        .spawn((
            Name::new("Creature focus lantern"),
            Transform::default(),
            Visibility::Hidden,
            Fvr04ProductionCreatureWorldLabel,
            crate::terrain_lighting::player_guide_layer(),
        ))
        .with_children(|parent| {
            parent.spawn((
                Name::new("Creature focus ground ring"),
                Mesh3d(ring),
                MeshMaterial3d(material),
                Transform::from_xyz(0.0, -1.50, 0.0)
                    .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                Visibility::Inherited,
                bevy::light::NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                crate::terrain_lighting::player_guide_layer(),
            ));
        });
}

fn spawn_fvr05_production_ux_ui(app: &mut App) {
    app.world_mut().spawn((
        Name::new("A-Life FVR05 top runtime bar"),
        Text::new("A-Life"),
        TextFont {
            font_size: 15.0,
            ..default()
        },
        TextColor(Color::srgb(0.78, 0.98, 0.88)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(0.0),
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            height: Val::Px(38.0),
            padding: bevy::ui::UiRect::axes(Val::Px(16.0), Val::Px(8.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.010, 0.018, 0.018, 0.92)),
        Visibility::Hidden,
        Fvr05ProductionTopRuntimeBar,
    ));
    app.world_mut().spawn((
        Name::new("A-Life FVR05 left production control rail"),
        Text::new("Simulation"),
        TextFont {
            font_size: 12.0,
            ..default()
        },
        TextColor(Color::srgb(0.88, 0.94, 0.90)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(46.0),
            left: Val::Px(12.0),
            width: Val::Px(270.0),
            max_width: Val::Px(270.0),
            padding: bevy::ui::UiRect::all(Val::Px(12.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.015, 0.030, 0.032, 0.88)),
        Visibility::Hidden,
        Fvr05ProductionLeftControlPanel,
    ));
    app.world_mut().spawn((
        Name::new("A-Life FVR05 right inspector panel"),
        Text::new("Inspector"),
        TextFont {
            font_size: 13.0,
            ..default()
        },
        TextColor(Color::srgb(0.90, 0.98, 0.90)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(46.0),
            right: Val::Px(12.0),
            width: Val::Px(360.0),
            max_width: Val::Px(360.0),
            padding: bevy::ui::UiRect::all(Val::Px(12.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.012, 0.026, 0.028, 0.90)),
        Visibility::Hidden,
        Fvr05ProductionRightInspectorPanel,
    ));
    app.world_mut().spawn((
        Name::new("A-Life FVR05 bottom overlay toolbar"),
        Text::new("Overlays"),
        TextFont {
            font_size: 12.0,
            ..default()
        },
        TextColor(Color::srgb(0.86, 0.96, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(300.0),
            right: Val::Px(280.0),
            bottom: Val::Px(42.0),
            min_height: Val::Px(86.0),
            padding: bevy::ui::UiRect::all(Val::Px(12.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.012, 0.024, 0.028, 0.88)),
        Visibility::Hidden,
        Fvr05ProductionBottomOverlayToolbar,
    ));
    app.world_mut().spawn((
        Name::new("A-Life FVR05 footer status bar"),
        Text::new("Status"),
        TextFont {
            font_size: 13.0,
            ..default()
        },
        TextColor(Color::srgb(0.76, 0.90, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            bottom: Val::Px(0.0),
            height: Val::Px(34.0),
            padding: bevy::ui::UiRect::axes(Val::Px(16.0), Val::Px(8.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.010, 0.018, 0.020, 0.92)),
        Visibility::Hidden,
        Fvr05ProductionFooterStatusBar,
    ));
}

fn spawn_v0_player_experience_ui(app: &mut App) {
    status_hud::spawn(app.world_mut());
    status_hud::spawn_portrait(app.world_mut());
    care_dock::spawn(app.world_mut());
    app.world_mut().spawn((
        Name::new("A-Life explicit keyboard help"),
        Visibility::Hidden,
        Text::default(),
        TextFont {
            font_size: 16.0,
            ..default()
        },
        TextColor(Color::srgb(0.89, 0.88, 0.74)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(3.0),
            max_width: Val::Percent(94.0),
            top: Val::Percent(16.0),
            padding: bevy::ui::UiRect::axes(Val::Px(16.0), Val::Px(10.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.050, 0.066, 0.044, 0.88)),
        bevy::ui::GlobalZIndex(80),
        V0PlayerControlStrip,
    ));
}

fn sync_v0_player_control_strip(
    ux: Res<Fvr05ProductionUxStateResource>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    menu_state: Option<Res<menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")] authority: Option<Res<ProductionGpuBrainAuthorityResource>>,
    mut strips: bevy::prelude::Query<(&mut Text, &mut Visibility), With<V0PlayerControlStrip>>,
) {
    #[cfg(feature = "gpu-runtime")]
    let authority_changed = authority.as_ref().is_some_and(|state| state.is_changed());
    #[cfg(not(feature = "gpu-runtime"))]
    let authority_changed = false;
    let blocked = menu_state.as_deref().is_some_and(menu::is_captured);
    if !ux.is_changed()
        && !authority_changed
        && !settings.as_ref().is_some_and(|s| s.is_changed())
        && !menu_state.as_ref().is_some_and(|s| s.is_changed())
    {
        return;
    }
    if blocked || (!ux.debug_mode && !ux.show_help) {
        for (_, mut visibility) in &mut strips {
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
        }
        return;
    }

    use crate::player_settings::GameAction::*;
    let key = |action: crate::player_settings::GameAction| {
        settings.as_ref().map_or_else(
            || {
                action
                    .default_slot()
                    .primary
                    .map_or("Unbound", crate::player_settings::BindableKey::label)
            },
            |s| s.first_key_label(action),
        )
    };
    let mut text = if ux.show_help {
        format!("{} Close help   •   Esc Menu   •   {} Pause   •   {} 1x   {} 2x   {} 4x   {} Max   •   {} Save   {} Load\nClick Select   •   Hold Carry   •   Middle drag Pan   •   Wheel Zoom   •   {} Isometric   {} Orbit   {} Reset\n{} Previous   {} Next   {} Urgent   {} Find   {} Follow   •   {} Family   {} Map   {} Garden   {} Photo   F12 Screenshot\n{} Feed   {} Move food   {} Pet   {} Play   {} Praise   {} Scold   {} Slap   {} Plant   {} Inspect\n{} Talk   {} Narration   {} Translation   F2 Rename",
            key(ToggleHelp), key(PlayPause), key(Speed1x), key(Speed2x), key(Speed4x), key(SpeedMax), key(QuickSave), key(QuickLoad),
            key(CameraIsometric), key(CameraOrbit), key(CameraReset), key(PrevCreature), key(NextCreature), key(UrgentCreature),
            key(FindCreature), key(FollowToggle), key(OpenFamily), key(OpenMap), key(GardenSurvey), key(PhotoShutter),
            key(PlaceFood), key(MoveFood), key(Pet), key(OfferToy), key(Praise), key(Scold), key(Slap), key(GardenTool), key(Fieldglass),
            key(OpenSpeech), key(SpeechNarration), key(SpeechTranslation))
    } else {
        format!(
            "{} Help   •   {} Pause   •   {} Save   •   {} Load",
            key(ToggleHelp),
            key(PlayPause),
            key(QuickSave),
            key(QuickLoad)
        )
    };
    if ux.debug_mode {
        text.push_str(" | F3 Exit debug | 3 Headless max (closes window)");
    }
    #[cfg(feature = "gpu-runtime")]
    let simulation_failed = authority.as_ref().is_some_and(|state| {
        !state.telemetry.authoritative && state.telemetry.unavailable_reason.is_some()
    });
    #[cfg(not(feature = "gpu-runtime"))]
    let simulation_failed = false;
    if simulation_failed {
        text.push_str("\nSimulation stopped. F3 for details.");
    } else if let Some(error) = ux.last_error.as_deref() {
        // Keep detailed errors and file paths in the debug panel.
        let message = match error {
            "select a visible terrain tile first"
            | "invalid production voxel frontend launch: select a visible terrain tile first" => {
                "Select a ground tile before placing food."
            }
            "select a living creature first"
            | "invalid production voxel frontend launch: select a living creature first" => {
                "Select a living creature before giving care."
            }
            "GPU runtime unavailable" => "Care tools are unavailable. F3 has details.",
            "select loose food to move" => "Select loose food first.",
            "select ground for food move" => "Select a ground tile for the chosen food.",
            "food move source unavailable" => {
                "That food is no longer loose. Choose another food to move."
            }
            _ if ux.last_action.starts_with("Food move") => {
                "Food wasn't moved. Choose another ground tile; F3 has details."
            }
            _ if ux.last_action.starts_with("Food placement") => {
                "Food wasn't placed. Try another ground tile; F3 has details."
            }
            _ if ux.last_action.starts_with("Load") => {
                "The save couldn't be loaded. Your current world is unchanged. F3 has details."
            }
            _ if ux.last_action == "UX settings save failed" => {
                "Settings couldn't be saved. F3 has details."
            }
            _ if ux.last_action == "Save failed"
                || ux.last_action.starts_with("GPU checkpoint save failed") =>
            {
                "The world wasn't saved. Use Save to retry."
            }
            _ => "The last action couldn't finish. F3 has details.",
        };
        text.push('\n');
        text.push_str(message);
    } else {
        if ux.last_action == "Food placed" {
            text.push_str("\nFood placed.");
        } else if ux.last_action == "Food moved" {
            text.push_str("\nFood moved.");
        } else if ux.last_action == "Food move cancelled" {
            text.push_str("\nFood move cancelled.");
        } else if ux.last_action == care_dock::Action::Pet.queued_status() {
            text.push_str("\nPet queued.");
        } else if ux.last_action == care_dock::Action::Praise.queued_status() {
            text.push_str("\nPraise queued.");
        } else if ux.last_action == care_dock::Action::Scold.queued_status() {
            text.push_str("\nScold queued.");
        } else if ux.last_action == care_dock::Action::Slap.queued_status() {
            text.push_str("\nSlap queued.");
        } else if ux.last_action.starts_with("Plaything offered") {
            text.push_str("\nPlaything offered. The creature can investigate or ignore it.");
        }
        if ux.settings.paused
            && [
                care_dock::Action::Pet,
                care_dock::Action::Praise,
                care_dock::Action::Scold,
                care_dock::Action::Slap,
            ]
            .into_iter()
            .any(|action| ux.last_action == action.queued_status())
        {
            text.push_str(" Resume play to deliver the stimulus.");
        }
        #[cfg(feature = "gpu-runtime")]
        match ux.last_manual_checkpoint_status.as_ref() {
            Some(crate::GpuManualCheckpointStatus::Queued { .. }) => text.push_str(" | Saving..."),
            Some(crate::GpuManualCheckpointStatus::Complete { .. }) => text.push_str(" | Saved"),
            _ => {}
        }
    }
    if ux.pending_food_move.is_some() && !ux.debug_mode {
        text.push_str(&format!(
            "\nClick ground, then press {} to move food. Esc cancels.",
            key(MoveFood)
        ));
    }
    for (mut strip, mut visibility) in &mut strips {
        if strip.0 != text {
            strip.0.clone_from(&text);
        }
        visibility.set_if_neq(if ux.show_help || ux.debug_mode {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn v0_selected_creature_text(sample: &Fvr04CreatureExpressionSample) -> String {
    let display_name = v0_player_creature_name(&sample.display_label, sample.stable_id.raw());
    let mut text = format!(
        "{display_name}\n{} | {}\n\nHunger drive  {}\nBody-energy reserve  {}\nFatigue drive  {}\nCalm (1-fear)  {}\nSleep pressure  {}\nPraise hormone  {}",
        sample.animation.label(),
        sample.expression.label(),
        v0_need_bar(sample.hunger),
        sample.body_energy.map(v0_need_bar).unwrap_or_else(|| "unavailable".to_string()),
        v0_need_bar(sample.fatigue),
        v0_need_bar(1.0 - sample.fear),
        v0_need_bar(sample.sleep_pressure),
        v0_need_bar(sample.praise_signal),
    );
    if sample.last_attempt_blocked {
        text.push_str("\nCurrent attempt blocked");
    }
    if let Some(response) = sample.last_response {
        text.push_str("\n\nLast response: ");
        text.push_str(response);
    }
    text
}

/// Report consequences from the existing sealed world receipt, not intentions.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn v0_confirmed_creature_response(
    row: &alife_world::WorldOrganismPresentationRow,
    previous: Option<&alife_world::WorldOrganismPresentationRow>,
    target: Option<&alife_world::WorldObject>,
) -> Option<&'static str> {
    use alife_core::{ActionKind, PhysicalContactKind, ReferenceActionFailure};
    let outcome = row.outcome.as_ref().filter(|outcome| outcome.patch_sealed);
    if let Some(outcome) = outcome {
        // A different motor channel can fail in the same sealed bundle.
        // Consumption is still a physical fact in that aggregate receipt.
        if outcome.physical_contact == Some(PhysicalContactKind::Consumed) {
            return Some("Ate food");
        }
    }
    if let Some(previous) = previous.filter(|previous| previous.organism_id == row.organism_id) {
        let current = &row.biochemistry.homeostasis.hormones;
        let prior = &previous.biochemistry.homeostasis.hormones;
        if current.extension[0] > prior.extension[0] + 0.01 {
            return Some("Praise signal rose");
        }
        if current.oxytocin > prior.oxytocin + 0.01 {
            return Some("Comfort signal rose");
        }
    }
    if let Some(outcome) = outcome {
        if outcome.patch_success == Some(false)
            && (outcome.physical_contact == Some(PhysicalContactKind::Blocked)
                || outcome.action_failure == Some(ReferenceActionFailure::Blocked))
        {
            return Some("Attempt blocked");
        }
        if outcome.patch_success == Some(true)
            && target.is_some_and(|target| target.label == "player-plaything")
        {
            // The aggregate contact can belong to another motor channel.
            // Do not attribute it to this representative target.
            if row.motor.as_ref().and_then(|motor| motor.action_kind) == Some(ActionKind::Inspect) {
                return Some("Inspected plaything");
            }
        }
    }
    None
}

fn v0_player_creature_name(label: &str, stable_id: u64) -> String {
    let trimmed = label.trim();
    if trimmed.is_empty() || trimmed.starts_with("production-creature-") {
        return format!("Creature #{stable_id}");
    }
    let mut words = trimmed
        .split(['-', '_', ' '])
        .filter(|word| !word.is_empty())
        .map(|word| {
            let mut chars = word.chars();
            chars
                .next()
                .map(|first| first.to_uppercase().collect::<String>() + chars.as_str())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    if words.is_empty() {
        words.push("Creature".to_string());
    }
    words.join(" ")
}

fn v0_need_bar(value: f32) -> String {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return "unavailable".to_string();
    }
    let filled = (value.clamp(0.0, 1.0) * 8.0).round() as usize;
    format!("[{}{}]", "=".repeat(filled), "-".repeat(8 - filled))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn handle_fvr03_mouse_selection(
    mouse: Res<ButtonInput<MouseButton>>,
    review: Option<Res<graphics_capture::ReviewPointer>>,
    windows: bevy::prelude::Query<&Window, With<PrimaryWindow>>,
    cameras: bevy::prelude::Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    highland: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    mut hand: ResMut<god_hand::HandInteraction>,
    interactions: bevy::prelude::Query<&bevy::prelude::Interaction>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<ProductionConversationLineageUiState>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
) {
    let blocked = interactions
        .iter()
        .any(|i| *i != bevy::prelude::Interaction::None);
    #[cfg(feature = "gpu-runtime")]
    let blocked = blocked
        || conversation
            .as_ref()
            .is_some_and(|s| s.blocks_world_shortcuts());
    let sample = (|| {
        let window = windows.single().ok()?;
        if blocked {
            return None;
        }
        let (camera, camera_transform) = cameras.single().ok()?;
        #[cfg(feature = "gpu-runtime")]
        let chime = || {
            runtime
                .as_ref()
                .and_then(|live| god_hand::chime_body_pick_id(live.runtime.world()))
        };
        #[cfg(not(feature = "gpu-runtime"))]
        let chime = || None;
        let viewport = camera_navigation::game_viewport(window, Some(camera));
        let cursor = match &review {
            Some(pointer) => viewport.min + pointer.0 * viewport.size(),
            None => camera_navigation::viewport_cursor(window, viewport)?,
        };
        if !viewport.contains(cursor) {
            return None;
        }
        sample_fvr03_world_pointer(
            cursor,
            camera,
            camera_transform,
            Some(&*scene),
            highland.as_ref().map(|terrain| &terrain.0),
            frame.as_ref().map(|frame| &frame.current),
            &surface,
            chime,
        )
    })();
    publish_fvr03_world_pointer(
        &mut hand,
        &mut selection,
        sample,
        review.is_none() && mouse.just_pressed(MouseButton::Left),
    );
}

/// Resolve the existing view sample before applying any input or cursor state.
/// A signed terrain and live frame are the authoritative route; the legacy
/// grid scene remains the fallback when either is absent.
#[allow(clippy::too_many_arguments)]
fn sample_fvr03_world_pointer(
    cursor: Vec2,
    camera: &Camera,
    camera_transform: &GlobalTransform,
    scene: Option<&Fvr03ProductionVoxelSceneResource>,
    terrain: Option<&alife_world::WorldTerrain>,
    frame: Option<&LiveBrainPresentationFrame>,
    surface: &creature_grounding::RenderedTerrainSurface,
    chime: impl FnOnce() -> Option<WorldEntityId>,
) -> Option<(Vec3, StableVoxelObjectRef)> {
    let ray = camera.viewport_to_world(camera_transform, cursor).ok()?;
    let position = if let Some(terrain) = terrain {
        let hit = terrain.surface().ray_hit(
            Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z),
            Vec3f::new(ray.direction.x, ray.direction.y, ray.direction.z),
            10000.0,
        )?;
        Vec3::new(hit.x, hit.y, hit.z)
    } else {
        let distance = ray.intersect_plane(Vec3::ZERO, InfinitePlane3d::default())?;
        ray.get_point(distance)
    };
    let tile = if terrain.is_some() {
        VoxelTileCoord::new(position.x.floor() as i32, position.z.floor() as i32)
    } else {
        scene?.tile_from_world_position(position)?
    };
    let selected = if frame.is_some() {
        // Live bodies are picked below from their current world positions.
        // Launch-time tile indexes must not select a creature after it moves.
        StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        }
    } else {
        scene?.selectable_ref_at_tile(tile)
    };
    // As before, survey exact Chime authority only after admitting view and ground.
    let chime = chime();
    let body = frame.and_then(|frame| {
        pick_live_object_body_with_chime(frame, terrain.is_some(), surface, &ray, position, chime)
    });
    if let Some((_, id, kind, p)) = body {
        let tile = VoxelTileCoord::new(p.x.floor() as i32, p.z.floor() as i32);
        return Some((
            position,
            StableVoxelObjectRef {
                kind: if kind == WorldObjectKind::Agent {
                    StableVoxelRefKind::Creature
                } else {
                    StableVoxelRefKind::Resource
                },
                stable_id: Some(id),
                chunk: VoxelChunkCoord::for_tile(16, tile),
                tile: Some(tile),
            },
        ));
    }
    // Creature selection keeps priority at its ground tile. Food picking
    // follows current canonical objects, rather than launch-time resources.
    if selected.kind == StableVoxelRefKind::Creature {
        return Some((position, selected));
    }
    let food =
        frame.and_then(|frame| pick_live_food(frame, terrain.is_some(), surface, &ray, position));
    let target = food.map_or(selected, |(_, stable_id, ground)| {
        let tile = VoxelTileCoord::new(ground.x.floor() as i32, ground.z.floor() as i32);
        StableVoxelObjectRef {
            kind: StableVoxelRefKind::Resource,
            stable_id: Some(stable_id),
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        }
    });
    Some((position, target))
}

fn publish_fvr03_world_pointer(
    hand: &mut god_hand::HandInteraction,
    selection: &mut Fvr03ProductionVoxelSelectionResource,
    sample: Option<(Vec3, StableVoxelObjectRef)>,
    select: bool,
) {
    hand.ground = sample.map(|(position, _)| position);
    apply_fvr03_pointer_sample(selection, sample.map(|(_, hovered)| hovered), select);
}

// Keep the ray paths independently testable without creating a window or GPU.
// Called only after the existing f32 proxy hit test admits a sphere. Rank its
// first surface in wider precision, avoiding discriminant cancellation near a
// tangent. A rounding-only hit retains its closest point instead of disappearing.
fn admitted_pick_sphere_entry(ray: &bevy::math::Ray3d, center: Vec3, radius: f32) -> f64 {
    let direction = (*ray.direction).as_dvec3();
    let offset = center.as_dvec3() - ray.origin.as_dvec3();
    let length_squared = direction.length_squared();
    let middle = offset.dot(direction) / length_squared;
    let perpendicular_squared = (offset - direction * middle).length_squared();
    let radius = f64::from(radius);
    let half_span = ((radius * radius - perpendicular_squared).max(0.0) / length_squared).sqrt();
    (middle - half_span).max(0.0)
}

#[cfg(test)]
fn pick_live_object_body(
    frame: &LiveBrainPresentationFrame,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::math::Ray3d,
    ground_hit: Vec3,
) -> Option<(f64, WorldEntityId, WorldObjectKind, Vec3)> {
    pick_live_object_body_with_chime(frame, terrain_bound, surface, ray, ground_hit, None)
}

fn pick_live_object_body_with_chime(
    frame: &LiveBrainPresentationFrame,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::math::Ray3d,
    ground_hit: Vec3,
    chime: Option<WorldEntityId>,
) -> Option<(f64, WorldEntityId, WorldObjectKind, Vec3)> {
    frame
        .objects()
        .filter(|object| {
            !object.consumed
                && object.carried_by.is_none()
                && (matches!(
                    object.kind,
                    WorldObjectKind::Agent
                        | WorldObjectKind::Food
                        | WorldObjectKind::Ball
                        | WorldObjectKind::Token
                ) || (object.kind == WorldObjectKind::ActivityToy && chime == Some(object.id)))
        })
        .filter_map(|object| {
            let position = world_position_for_render(object.position, terrain_bound);
            let chime_shape = [(0.0, object.radius)];
            let (base, samples): (Vec3, &[(f32, f32)]) = match object.kind {
                WorldObjectKind::ActivityToy => (
                    live_food_projection::care_object_center(object, terrain_bound, surface),
                    &chime_shape,
                ),
                WorldObjectKind::Agent => (position, &[(0.35, 0.40), (0.90, 0.48), (1.35, 0.38)]),
                WorldObjectKind::Food | WorldObjectKind::Ball => (
                    live_food_projection::care_object_center(object, terrain_bound, surface),
                    &[(0.0, 0.42)],
                ),
                _ => (position, &[(0.30, 0.42)]),
            };
            let nearest = samples
                .iter()
                .filter_map(|(lift, radius)| {
                    let center = base + Vec3::Y * lift;
                    let along = (center - ray.origin).dot(*ray.direction);
                    let closest = ray.origin + *ray.direction * along;
                    (along >= 0.0
                        && along <= (ground_hit - ray.origin).length() + 0.5
                        && closest.distance_squared(center) <= radius * radius)
                        .then(|| admitted_pick_sphere_entry(ray, center, *radius))
                })
                .min_by(f64::total_cmp)?;
            Some((nearest, object.id, object.kind, position))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
}

fn pick_live_food(
    frame: &LiveBrainPresentationFrame,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::math::Ray3d,
    ground_hit: Vec3,
) -> Option<(f64, WorldEntityId, Vec3)> {
    frame
        .objects()
        .filter(|object| {
            object.kind == WorldObjectKind::Food && !object.consumed && object.carried_by.is_none()
        })
        .filter_map(|object| {
            let center = live_food_projection::care_object_center(object, terrain_bound, surface);
            let ground = Vec3::new(center.x, 0.0, center.z);
            let along = (center - ray.origin).dot(*ray.direction);
            let closest = ray.origin + *ray.direction * along;
            (along >= 0.0
                && along <= (ground_hit - ray.origin).length() + 0.42
                && closest.distance_squared(center) <= 0.42_f32.powi(2))
            .then(|| {
                (
                    admitted_pick_sphere_entry(ray, center, 0.42),
                    object.id,
                    ground,
                )
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
}

fn apply_fvr03_pointer_sample(
    selection: &mut Fvr03ProductionVoxelSelectionResource,
    hovered: Option<StableVoxelObjectRef>,
    select: bool,
) {
    selection.hovered = hovered;
    if select {
        if let Some(hovered) = hovered {
            selection.selected = Some(hovered);
        }
    }
}

fn handle_pause_on_focus_loss(
    mut focus_events: MessageReader<WindowFocused>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    menu: Option<ResMut<menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")] mut schedule: Option<
        ResMut<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>,
    >,
) {
    let lost_focus = focus_events.read().any(|event| !event.focused);
    let pause_on_focus_loss = settings
        .as_deref()
        .map_or(ux.settings.pause_on_focus_loss, |s| {
            s.live_preview().gameplay.pause_on_focus_loss
        });
    if !lost_focus || !pause_on_focus_loss {
        return;
    }
    if let Some(mut menu) = menu {
        menu.note_external_pause();
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(schedule) = schedule.as_deref_mut() {
        schedule.pause();
    }
    if !ux.settings.paused {
        ux.settings.paused = true;
        ux.last_action = "Paused production simulation after focus loss".to_string();
    }
}

fn fvr05_next_profile(profile: ProductionFrontendProfileId) -> ProductionFrontendProfileId {
    let all = ProductionFrontendProfileId::all();
    let index = all
        .iter()
        .position(|candidate| *candidate == profile)
        .unwrap_or_default();
    all[(index + 1) % all.len()]
}

fn fvr05_overlay_key_pressed(
    keyboard: &ButtonInput<KeyCode>,
) -> Option<Fvr05ProductionOverlayKind> {
    let shifted_mappings = [
        (KeyCode::Digit1, Fvr05ProductionOverlayKind::Resources),
        (KeyCode::Digit2, Fvr05ProductionOverlayKind::Danger),
        (KeyCode::Digit3, Fvr05ProductionOverlayKind::ChunkBoundaries),
    ];
    if fvr05_overlay_modifier_pressed(keyboard) {
        if let Some(kind) = shifted_mappings
            .iter()
            .find_map(|(key, kind)| keyboard.just_pressed(*key).then_some(*kind))
        {
            return Some(kind);
        }
    }
    keyboard
        .just_pressed(KeyCode::KeyC)
        .then_some(Fvr05ProductionOverlayKind::ChunkBoundaries)
}

fn fvr05_overlay_modifier_pressed(keyboard: &ButtonInput<KeyCode>) -> bool {
    keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight)
}

type Fvr05PanelVisibilityQueries<'w, 's> = (
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionTopRuntimeBar>>,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionLeftControlPanel>>,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionRightInspectorPanel>>,
    bevy::prelude::Query<
        'w,
        's,
        &'static mut Visibility,
        With<Fvr05ProductionBottomOverlayToolbar>,
    >,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionFooterStatusBar>>,
);

fn sync_fvr05_panel_visibility(
    ux: Res<Fvr05ProductionUxStateResource>,
    mut panels: ParamSet<Fvr05PanelVisibilityQueries>,
) {
    if !ux.is_changed() {
        return;
    }
    let menu_chrome = ux.debug_mode && (ux.settings.show_menu || ux.settings.show_settings);
    let overlay_chrome = ux.debug_mode && ux.settings.show_overlays;
    let menu_visibility = if menu_chrome {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let overlay_visibility = if overlay_chrome {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let footer_visibility = if menu_chrome || overlay_chrome {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut visibility in &mut panels.p0() {
        *visibility = if ux.debug_mode {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    for mut visibility in &mut panels.p1() {
        *visibility = menu_visibility;
    }
    for mut visibility in &mut panels.p2() {
        *visibility = menu_visibility;
    }
    for mut visibility in &mut panels.p3() {
        *visibility = overlay_visibility;
    }
    for mut visibility in &mut panels.p4() {
        *visibility = footer_visibility;
    }
}

fn sync_fvr05_overlay_visibility(
    mut commands: Commands,
    ux: Res<Fvr05ProductionUxStateResource>,
    cache: Res<Fvr05OverlayGeometryCache>,
    assets: Res<Fvr04RuntimeSceneAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut overlays: bevy::prelude::Query<(&Fvr05ProductionOverlayBatch, &mut Visibility)>,
) {
    if !ux.is_changed() {
        return;
    }
    let mut spawned = BTreeSet::new();
    for (overlay, mut visibility) in &mut overlays {
        spawned.insert(overlay.kind);
        *visibility = if ux.active_overlay(overlay.kind) {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    for kind in Fvr05ProductionOverlayKind::all().iter().copied() {
        if !ux.active_overlay(kind) || spawned.contains(&kind) {
            continue;
        }
        let Some(cells) = cache.cells_by_kind.get(&kind) else {
            continue;
        };
        if cells.is_empty() {
            continue;
        }
        let mesh = meshes.add(fvr05_batched_overlay_mesh(cells));
        let material = assets
            .overlay_materials
            .get(&kind)
            .expect("prepared FVR05 overlay material exists")
            .clone();
        commands.spawn((
            Name::new(format!("A-Life FVR05 overlay {}", kind.label())),
            Mesh3d(mesh),
            MeshMaterial3d(material),
            Transform::default(),
            Visibility::Visible,
            Fvr05ProductionOverlayBatch {
                kind,
                cell_count: cells.len(),
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

#[derive(Default)]
struct DebugFrameRate {
    seconds: f64,
    frames: u32,
    fps: f64,
}

fn sync_fvr05_top_runtime_bar(
    ux: Res<Fvr05ProductionUxStateResource>,
    time: Res<Time<bevy::time::Real>>,
    mut rate: Local<DebugFrameRate>,
    mut bars: bevy::prelude::Query<&mut Text, With<Fvr05ProductionTopRuntimeBar>>,
) {
    if !ux.debug_mode {
        *rate = DebugFrameRate::default();
        return;
    }
    // Real frame time keeps this live while the simulation is paused or sped up.
    rate.seconds += time.delta_secs_f64();
    rate.frames += 1;
    let sampled = rate.seconds >= 0.5;
    if sampled {
        rate.fps = f64::from(rate.frames) / rate.seconds;
        rate.seconds = 0.0;
        rate.frames = 0;
    }
    if !ux.is_changed() && !sampled {
        return;
    }
    let status = if ux.settings.paused {
        "Paused"
    } else {
        "Running"
    };
    let text = format!(
        "A-Life | FPS: {:.1} | GPU: {} | {}",
        rate.fps, ux.adapter_name, status,
    );
    for mut bar in &mut bars {
        bar.0 = text.clone();
    }
}

fn sync_fvr05_left_control_panel(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut panels: bevy::prelude::Query<&mut Text, With<Fvr05ProductionLeftControlPanel>>,
) {
    if !ux.debug_mode || !(ux.settings.show_menu || ux.settings.show_settings) {
        return;
    }
    if !ux.is_changed() && !scene.is_changed() {
        return;
    }
    let menu = if ux.settings.show_menu {
        "open"
    } else {
        "closed"
    };
    let settings = if ux.settings.show_settings {
        format!(
            "QUALITY PROFILE\nactive: {}\npreferred: {}\nrender scale {:.2}\nchunks radius {}\nlabels {}\n\n",
            ux.profile_id.label(),
            ux.settings.preferred_profile_for_next_launch.label(),
            ux.profile_budget.default_internal_render_scale,
            scene.draw_radius_chunks,
            ux.profile_budget.label_density
        )
    } else {
        String::new()
    };
    let error = ux
        .last_error
        .as_deref()
        .map(|error| format!("\nERROR\n{error}\n"))
        .unwrap_or_default();
    let text = format!(
        "SIMULATION ({menu})\nSpace/P play-pause: {}\nN step once | 1 1x | 2 Max | 3 Headless max\nHeadless closes the window; stop file path prints in launch log\nS save world + UX | L load\nM menu | G settings | H overlays\nTab inspector | Q next profile\nShift+1-3 or C terrain overlays\n\nQUICK CONTROLS\nfollow selection: {}\npause on focus loss: {}\noverlays: {}\n\nRUN MODE\n{}\n\nLIVE / STARTUP ESTIMATES\nlive creatures {}\nstartup chunks loaded {}\nstartup chunks resident {}\nstartup tiles sampled {}\nstartup mesher {} quads {} face reduction {:.2}x\nconfigured remesh budget {} snapshot dirty {} estimated cached {} deferred {}\nmaterial atlas {}\ncreature visual {}\nbackend {}\n{}LAST ACTION\n{}{}",
        if ux.settings.paused {
            "paused"
        } else {
            "running"
        },
        ux.settings.follow_selection,
        ux.settings.pause_on_focus_loss,
        ux.settings.show_overlays,
        ux.settings.playback_mode().label(),
        scene.creature_render_count,
        scene.visible_chunk_count,
        scene.resident_chunk_count,
        scene.tile_mesh_count,
        scene.mesh_stats.mode.label(),
        scene.mesh_stats.emitted_quads,
        scene.mesh_stats.face_reduction_ratio,
        scene.mesh_stats.remesh_budget_chunks_per_frame,
        scene.mesh_stats.dirty_chunks,
        scene.mesh_stats.cached_chunks,
        scene.mesh_stats.skipped_chunks,
        scene.mesh_stats.material_palette_version,
        FVR10_CUTE_BIPED_VISUAL_PROFILE,
        ux.selected_backend,
        settings,
        ux.last_action,
        error
    );
    for mut panel in &mut panels {
        panel.0 = text.clone();
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn sync_fvr05_right_inspector_panel(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<(
        &ProductionCreatureAssemblyRoot,
        &Fvr04ProductionCreatureVisualMarker,
    )>,
    authority: Option<Res<crate::bevy_shell::ProductionGpuBrainAuthorityResource>>,
    mut panels: bevy::prelude::Query<&mut Text, With<Fvr05ProductionRightInspectorPanel>>,
) {
    if !ux.debug_mode || !(ux.settings.show_menu || ux.settings.show_settings) {
        return;
    }
    if !ux.is_changed()
        && !scene.is_changed()
        && !selection.is_changed()
        && !creatures.is_changed()
        && !frame.as_ref().is_some_and(|frame| frame.is_changed())
        && !authority
            .as_ref()
            .is_some_and(|authority| authority.is_changed())
    {
        return;
    }
    let tabs = Fvr05ProductionInspectorTab::all()
        .iter()
        .map(|tab| {
            if *tab == ux.settings.active_inspector_tab {
                format!("[{}]", tab.label())
            } else {
                tab.label().to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let selected_live = selected_live_creature_object(selection.selected, frame.as_deref());
    let live_state = selected_live.and_then(|(stable_id, organism_id, tick, position)| {
        entity_map
            .bevy_entity(stable_id)
            .and_then(|entity| roots.get(entity).ok())
            .is_some_and(|(root, visual)| {
                root.stable_id == stable_id
                    && visual.stable_id == stable_id
                    && root.stable_id == visual.stable_id
                    && visual.organism_id == organism_id
            })
            .then_some((tick, position))
    });
    let body = match ux.settings.active_inspector_tab {
        Fvr05ProductionInspectorTab::Creature => {
            let row = live_state.and_then(|_| {
                frame
                    .as_ref()?
                    .current
                    .organism(selection.selected?.stable_id?)
            });
            let care = row
                .map(|r| &r.last_player_care)
                .unwrap_or(&alife_world::PresentationEvidence::Unknown);
            let history = row
                .map(|r| &r.familiarity)
                .unwrap_or(&alife_world::PresentationEvidence::Unknown);
            format!(
                "{}\n\nPRESENTATION DETAIL\n{}\n{}\n{}",
                fvr04_live_creature_inspector_text(
                    selection.selected,
                    &creatures,
                    live_state,
                    frame.as_deref(),
                ),
                selection
                    .selected
                    .and_then(|r| r.stable_id)
                    .and_then(|id| creatures.sample_for_stable_id(id))
                    .map(v0_selected_creature_text)
                    .unwrap_or_else(|| "unavailable".to_string()),
                status_hud::debug_care_line(care),
                status_hud::debug_familiarity_line(history)
            )
        }
        Fvr05ProductionInspectorTab::Tile => {
            scene.tile_panel_text(selection.selected.or(selection.hovered))
        }
        Fvr05ProductionInspectorTab::World => scene.world_panel_text(),
        Fvr05ProductionInspectorTab::GpuRuntime => authority.as_ref().map_or_else(
            || "GPU neural: unavailable\nFailure policy: stop learned actions".to_string(),
            |authority| authority.telemetry.overlay_text(),
        ),
    };
    let text = format!("{tabs}\n\n{body}");
    for mut panel in &mut panels {
        panel.0 = text.clone();
    }
}

fn sync_fvr05_bottom_overlay_toolbar(
    ux: Res<Fvr05ProductionUxStateResource>,
    mut panels: bevy::prelude::Query<&mut Text, With<Fvr05ProductionBottomOverlayToolbar>>,
) {
    if !ux.debug_mode || !ux.settings.show_overlays {
        return;
    }
    if !ux.is_changed() {
        return;
    }
    let labels = Fvr05ProductionOverlayKind::all()
        .iter()
        .map(|kind| {
            let marker = if ux.settings.enabled_overlays.contains(kind) {
                "on"
            } else {
                "off"
            };
            format!("{}={}", kind.label(), marker)
        })
        .collect::<Vec<_>>();
    let first = labels[..labels.len().min(7)].join(" | ");
    let second = labels[labels.len().min(7)..].join(" | ");
    let text = format!(
        "OVERLAYS\n{}\n{}\nkeys: Shift+1 terrain resources, Shift+2 terrain danger, Shift+3 or C chunk boundaries",
        first, second
    );
    for mut panel in &mut panels {
        panel.0 = text.clone();
    }
}

fn sync_fvr05_footer_status_bar(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut bars: bevy::prelude::Query<&mut Text, With<Fvr05ProductionFooterStatusBar>>,
) {
    if !ux.debug_mode
        || !(ux.settings.show_menu || ux.settings.show_settings || ux.settings.show_overlays)
    {
        return;
    }
    if !ux.is_changed() && !scene.is_changed() {
        return;
    }
    let text = format!(
        "Select LMB | Camera O orbit / I iso / F follow | startup chunks {} | LOD {} | mesher {} {:.2}x | estimated resident bytes {} | backend {} | config {} | sim signature {}",
        scene.visible_chunk_count,
        scene.creature_lod.label(),
        scene.mesh_stats.mode.label(),
        scene.mesh_stats.face_reduction_ratio,
        scene.estimated_resident_bytes,
        ux.selected_backend,
        ux.ui_settings_path.display(),
        scene.stable_sim_signature()
    );
    for mut bar in &mut bars {
        bar.0 = text.clone();
    }
}

fn camera_view_input_systems(
) -> bevy::ecs::schedule::ScheduleConfigs<bevy::ecs::system::ScheduleSystem> {
    (
        handle_fvr03_camera_mode_input
            .after(menu::handle_input)
            .after(handle_fvr05_production_ux_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::camera_keys_allowed),
        // Consume scrolling before the reset so R wins without deferring wheel input.
        camera_navigation::zoom_camera
            .before(handle_fvr03_camera_mode_input)
            .after(menu::handle_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::world_input_allowed),
    )
        .into_configs()
}

fn handle_fvr03_camera_mode_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut travel: camera_navigation::CameraTravel,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut cameras: bevy::prelude::Query<(
        &mut Transform,
        &mut Projection,
        &mut Fvr03ProductionVoxelCamera,
    )>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
) {
    let s_ref = settings.as_deref();
    let reset = settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::CameraReset,
    ) || gamepad_world
        .as_deref()
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::ResetView));
    if reset {
        if let Some(mut follow) = follow {
            follow.enabled = false;
        }
        if let Some(mut ux) = ux {
            ux.debug_mode = false;
            ux.settings.follow_selection = false;
            ux.settings.show_menu = false;
            ux.settings.show_settings = false;
            ux.settings.show_overlays = false;
            ux.last_action = "Recovered the player view".to_string();
        }
    }
    let next_mode = if settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::CameraOrbit,
    ) {
        Some(Fvr03ProductionVoxelCameraMode::Orbit)
    } else if settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::CameraIsometric,
    ) {
        Some(Fvr03ProductionVoxelCameraMode::OrthographicIsometric)
    } else if reset {
        Some(
            match s_ref.map(|s| s.live_preview().gameplay.default_camera_mode) {
                Some(crate::player_settings::CameraViewMode::Orbit) => {
                    Fvr03ProductionVoxelCameraMode::Orbit
                }
                _ => Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
            },
        )
    } else {
        None
    };
    let Some(next_mode) = next_mode else {
        return;
    };
    travel.interrupt();
    let extent = production_camera_extent(scene.profile_id);
    let dist_scale = s_ref.map_or(1.0, |s| {
        s.live_preview()
            .gameplay
            .default_camera_distance
            .scale_factor()
    });
    let v2_terrain = terrain
        .as_deref()
        .filter(|terrain| island::is_v2(&terrain.0))
        .map(|terrain| &terrain.0);
    for (mut transform, mut projection, mut camera) in &mut cameras {
        configure_camera_view_and_distance(
            &mut transform,
            &mut projection,
            &mut camera,
            next_mode,
            dist_scale,
            reset,
            extent,
            v2_terrain,
        );
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Applies initial or reset camera projection, transform, and distance uniformly."
)]
fn configure_camera_view_and_distance(
    transform: &mut Transform,
    projection: &mut Projection,
    camera: &mut Fvr03ProductionVoxelCamera,
    next_mode: Fvr03ProductionVoxelCameraMode,
    dist_scale: f32,
    apply_distance: bool,
    extent: f32,
    v2_terrain: Option<&alife_world::WorldTerrain>,
) {
    camera.mode = next_mode;
    if let Some(terrain) = v2_terrain {
        let focus = island::focus_on_surface(transform, terrain.surface());
        if next_mode == Fvr03ProductionVoxelCameraMode::Orbit {
            let mut orbit = island::field_view(focus);
            if apply_distance && (dist_scale - 1.0).abs() > 1e-4 {
                let target = focus + Vec3::Y * 0.70;
                orbit.translation = target + (orbit.translation - target) * dist_scale;
                orbit = orbit.looking_at(target, Vec3::Y);
            }
            *transform = orbit;
            *projection = Projection::Perspective(bevy::camera::PerspectiveProjection {
                fov: island::FIELD_FOV,
                near: 0.12,
                far: 2600.,
                ..default()
            });
            return;
        }
        if matches!(&*projection, Projection::Perspective(_)) {
            *projection = Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical {
                    viewport_height: extent,
                },
                scale: if apply_distance { dist_scale } else { 1.0 },
                ..OrthographicProjection::default_3d()
            });
            *transform =
                production_follow_camera_transform(next_mode, extent, focus - Vec3::Y * 0.70);
            return;
        }
    }
    *transform = production_camera_transform(next_mode, extent);
    if let Projection::Orthographic(orthographic) = &mut *projection {
        orthographic.scaling_mode = ScalingMode::FixedVertical {
            viewport_height: extent,
        };
        if apply_distance {
            orthographic.scale = dist_scale;
        }
    }
}

fn most_urgent_creature_index(
    creatures: &[StableVoxelObjectRef],
    frame: Option<&LiveBrainPresentationFrame>,
    _current: Option<WorldEntityId>,
) -> Option<usize> {
    let frame = frame?;
    creatures
        .iter()
        .enumerate()
        .filter_map(|(index, creature)| {
            let id = creature.stable_id?;
            let (_, score) = status_hud::urgent_need(frame.organism(id)?)?;
            Some((index, id, score))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.raw().cmp(&a.1.raw())))
        .map(|(index, _, _)| index)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn handle_fvr04_camera_follow_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    roots: bevy::prelude::Query<(
        &ProductionCreatureAssemblyRoot,
        &Fvr03ProductionVoxelCreatureMarker,
    )>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    hud: Option<Res<status_hud::HudInput>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<
        Res<crate::ProductionConversationLineageUiState>,
    >,
) {
    #[cfg(feature = "gpu-runtime")]
    if conversation
        .as_ref()
        .is_some_and(|state| state.blocks_world_shortcuts())
    {
        return;
    }
    let s_ref = settings.as_deref();
    let gw = gamepad_world.as_deref();
    let player_mode = ux.as_ref().is_none_or(|state| !state.debug_mode);
    use status_hud::Control;
    let action = hud.as_ref().and_then(|input| input.action);
    let shift = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
    let tab_bound_to_next = s_ref.is_none_or(|s| {
        let slot = s
            .live_preview()
            .kbm
            .slot_for(crate::player_settings::GameAction::NextCreature);
        slot.primary == Some(crate::player_settings::BindableKey::Tab)
            || slot.secondary == Some(crate::player_settings::BindableKey::Tab)
    });
    let tab_cycle = player_mode && tab_bound_to_next && keyboard.just_pressed(KeyCode::Tab);
    let previous = settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::PrevCreature,
    ) || gw
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::PrevCreature))
        || (tab_cycle && shift);
    let next = settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::NextCreature,
    ) || gw
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::NextCreature))
        || (tab_cycle && !shift)
        || action == Some(Control::Next);
    let urgent = (player_mode
        && (settings_runtime::is_action_just_pressed(
            s_ref,
            &keyboard,
            crate::player_settings::GameAction::UrgentCreature,
        ) || action == Some(Control::Urgent)))
        || gw.is_some_and(|g| {
            g.consumed_action(crate::player_settings::GamepadAction::UrgentCreature)
        });
    let recover = settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::FindCreature,
    );
    let follow_toggle = settings_runtime::is_action_just_pressed(
        s_ref,
        &keyboard,
        crate::player_settings::GameAction::FollowToggle,
    ) || gw
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::FollowToggle))
        || action == Some(Control::Follow);
    if !previous && !next && !urgent && !recover && !follow_toggle {
        return;
    }
    let mut selected_creature = selection
        .selected
        .and_then(|selection| {
            (selection.kind == StableVoxelRefKind::Creature)
                .then_some(selection.stable_id)
                .flatten()
        })
        .or(follow.target_stable_id);
    if previous || next || urgent || recover || selected_creature.is_none() {
        let mut creatures = roots
            .iter()
            .map(|(root, marker)| StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(root.stable_id),
                tile: Some(marker.tile),
                chunk: VoxelChunkCoord::for_tile(16, marker.tile),
            })
            .collect::<Vec<_>>();
        creatures.sort_unstable_by_key(|creature| creature.stable_id.map(WorldEntityId::raw));
        if urgent && creatures.is_empty() {
            return;
        }
        if !creatures.is_empty() {
            let current = creatures
                .iter()
                .position(|creature| creature.stable_id == selected_creature);
            let urgent_index = if urgent {
                if let Some(id) = hud.as_ref().and_then(|input| input.urgent) {
                    creatures
                        .iter()
                        .position(|creature| creature.stable_id == Some(id))
                        .filter(|_| {
                            frame
                                .as_ref()
                                .and_then(|frame| frame.current.organism(id))
                                .and_then(status_hud::urgent_need)
                                .is_some()
                        })
                } else if hud.is_none() {
                    most_urgent_creature_index(
                        &creatures,
                        frame.as_ref().map(|frame| &frame.current),
                        selected_creature,
                    )
                } else {
                    None
                }
            } else {
                None
            };
            // Urgency requires authoritative evidence; it is not a synonym for Home.
            if urgent && urgent_index.is_none() {
                return;
            }
            let index = urgent_index.unwrap_or_else(|| match current {
                Some(index) if previous => (index + creatures.len() - 1) % creatures.len(),
                Some(index) if next => (index + 1) % creatures.len(),
                Some(index) => index,
                None if previous => creatures.len() - 1,
                None => 0,
            });
            selection.selected = Some(creatures[index]);
            selected_creature = creatures[index].stable_id;
        }
    }
    let auto_follow = s_ref.is_none_or(|s| s.live_preview().gameplay.auto_follow_selection);
    if let Some(stable_id) = selected_creature {
        follow.enabled = if follow_toggle {
            follow.target_stable_id != Some(stable_id) || !follow.enabled
        } else if recover {
            // Find Creature is an explicit request to recover the camera,
            // even when selecting a creature normally leaves the view alone.
            true
        } else if previous || next || urgent {
            auto_follow || follow.enabled
        } else {
            follow.enabled
        };
        follow.target_stable_id = Some(stable_id);
    } else {
        follow.enabled = false;
        follow.target_stable_id = None;
    }
}

// The field camera has a fixed starting distance. Continuing to zoom a
// followed creature past the medium view brings the lens to its eye level.
// The optical zoom alone would still leave a one-metre adult 24 m away.
fn portrait_zoom(fov: f32) -> f32 {
    ((0.94 - fov) / (0.94 - 0.55)).clamp(0., 1.)
}

fn field_portrait(field: Transform, body: Vec3, yaw: f32, size: f32, amount: f32) -> Transform {
    if amount <= 0. {
        return field;
    }
    let t = amount.clamp(0., 1.);
    let t = t * t * (3. - 2. * t);
    let start = field.translation - body - Vec3::Y * 0.70;
    let radius = start.x.hypot(start.z);
    let heading = start.z.atan2(start.x);
    // Interpolate the shortest horizontal arc without rolling the horizon.
    // Turn near the subject so an about-face doesn't swing through the valley.
    let delta = yaw - heading;
    let angle = heading + delta.sin().atan2(delta.cos()) * t * t;
    let (sin, cos) = angle.sin_cos();
    // Reserve headroom for the raised ears and inherited crest. They
    // extend above the reference rig, particularly on hatchlings.
    let reach = radius * (3.18 * size / radius).powf(t);
    let slope = (start.y / radius) * (1. - t) + 0.11 * t;
    let focus = body + Vec3::Y * (0.70 * (1. - t) + 0.73 * size * t);
    Transform::from_translation(focus + Vec3::new(cos, slope, sin) * reach)
        .looking_at(focus, Vec3::Y)
}

#[derive(bevy::prelude::Component)]
struct PortraitObstacle;

// A lens can be just *inside* a post. Trace outwards from the face and
// include a little space behind the camera as well as the near plane.
fn portrait_heading(
    field: Transform,
    body: Vec3,
    yaw: f32,
    size: f32,
    mut blocked: impl FnMut(Vec3, Vec3) -> bool,
) -> f32 {
    let face = body + Vec3::Y * (0.87 * size);
    for offset in [0.43, -0.43, 0., 0.86, -0.86, 1.32, -1.32] {
        let angle = yaw + offset;
        let lens = field_portrait(field, body, angle, size, 1.);
        let eye = lens.translation - lens.forward() * 0.18;
        if [0., -0.28, 0.28]
            .into_iter()
            .all(|side| !blocked(face + lens.right() * (side * size), eye))
        {
            return angle;
        }
    }
    yaw + 0.43
}

/// Approaching a followed individual moves from the field camera into an eye-level
/// three-quarter portrait. The heading is latched on entry so a head turn is an
/// expression, not a camera cut. Normal field framing is unchanged at all profiles.
fn encounter_camera(field: Transform, body: Vec3, yaw: f32, amount: f32) -> Transform {
    let t = amount.clamp(0.0, 1.0);
    if t == 0.0 {
        return field;
    }
    let t = t * t * (3.0 - 2.0 * t);
    let focus = body + Vec3::Y * 0.70;
    let angle = yaw + 0.43;
    let portrait = Transform::from_translation(focus + Vec3::new(angle.cos(), 0.42, angle.sin()))
        .looking_at(focus, Vec3::Y);
    let rotation = field.rotation.slerp(portrait.rotation, t);
    Transform {
        translation: focus + rotation * Vec3::Z * field.translation.distance(focus),
        rotation,
        ..field
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS queries and camera state."
)]
fn sync_fvr04_camera_follow(
    mut rays: bevy::picking::mesh_picking::ray_cast::MeshRayCast,
    obstacles: bevy::prelude::Query<(), With<PortraitObstacle>>,
    boulders: bevy::prelude::Query<(&GlobalTransform, &Mesh3d), With<portrait::Boulder>>,
    meshes: Res<Assets<Mesh>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    time: Res<bevy::prelude::Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    follow: Res<Fvr04ProductionCreatureFollowResource>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        (
            &ProductionCreatureAssemblyRoot,
            &Transform,
            Option<&hearthling::HearthlingVisual>,
        ),
        Without<Fvr03ProductionVoxelCamera>,
    >,
    mut cameras: bevy::prelude::Query<
        (
            &mut Transform,
            &Fvr03ProductionVoxelCamera,
            Option<&Projection>,
        ),
        Without<ProductionCreatureAssemblyRoot>,
    >,
    mut portrait: Local<Option<portrait::Portrait>>,
    mut glide: Local<Option<(WorldEntityId, Transform, f32)>>,
) {
    let Some(id) = follow.target_stable_id.filter(|_| follow.enabled) else {
        *portrait = None;
        *glide = None;
        return;
    };
    let Some((body, size)) = entity_map
        .bevy_entity(id)
        .and_then(|e| roots.get(e).ok())
        .filter(|(root, _, _)| root.stable_id == id)
        .map(|(_, pose, visual)| {
            (
                pose.translation,
                visual.map_or(1., hearthling::HearthlingVisual::portrait_scale),
            )
        })
    else {
        *portrait = None;
        *glide = None;
        return;
    };
    let allow_portrait = settings.as_deref().is_none_or(|s| {
        let live = s.live_preview();
        live.gameplay.smooth_portrait_camera && !live.accessibility.reduced_motion
    });
    let extent = production_camera_extent(scene.profile_id);
    for (mut transform, camera, projection) in &mut cameras {
        let (field, amount, perspective) = match projection {
            Some(Projection::Perspective(p)) => {
                (island::field_view(body), portrait_zoom(p.fov), true)
            }
            _ => {
                let height = projection.map_or(extent, island::view_height);
                let amount = (camera_navigation::FIELD_HEIGHT - height)
                    / (camera_navigation::FIELD_HEIGHT - camera_navigation::ENCOUNTER_HEIGHT);
                (
                    production_follow_camera_transform(camera.mode, extent, body),
                    amount,
                    false,
                )
            }
        };
        if !allow_portrait || portrait.as_ref().is_some_and(|p| p.id != id) {
            *portrait = None;
        }
        if allow_portrait && amount > 0. && portrait.is_none() {
            *portrait = frame
                .as_deref()
                .and_then(|f| f.current.object(id))
                .filter(|o| o.kind == WorldObjectKind::Agent && !o.consumed)
                .map(|o| {
                    use bevy::picking::mesh_picking::ray_cast::{
                        MeshRayCastSettings, RayCastVisibility,
                    };
                    use bevy::prelude::{Dir3, Ray3d};
                    // Only test on entry. Keep the chosen side when the
                    // creature glances around, without raycasts per frame.
                    let heading = if perspective && !obstacles.is_empty() {
                        let obstacle = |e| obstacles.contains(e);
                        let settings = MeshRayCastSettings::default()
                            .with_visibility(RayCastVisibility::Visible)
                            .with_filter(&obstacle)
                            .always_early_exit();
                        portrait_heading(field, body, o.body_yaw, size, |origin, end| {
                            let delta = end - origin;
                            let Ok(direction) = Dir3::new(delta) else {
                                return false;
                            };
                            rays.cast_ray(Ray3d::new(origin, direction), &settings)
                                .first()
                                .is_some_and(|(_, hit)| hit.distance <= delta.length())
                        })
                    } else if perspective {
                        o.body_yaw + 0.43
                    } else {
                        o.body_yaw
                    };
                    portrait::Portrait {
                        id,
                        heading,
                        shown: 0.,
                        turn: 0.,
                    }
                });
        }
        let mut next = field;
        if let Some(portrait::Portrait {
            heading: yaw,
            shown,
            turn,
            ..
        }) = portrait.as_mut()
        {
            if perspective {
                // Ease wheel detents in both directions without chasing a
                // changing heading or creating a new scene on every frame.
                let blend = 1. - (-8. * time.delta_secs().min(0.1)).exp();
                *shown += (amount - *shown) * blend;
                if (*shown - amount).abs() < 0.001 {
                    *shown = amount;
                }
                next = field_portrait(field, body, *yaw, size, *shown);
                if *shown > 0.5 {
                    let nearby = boulders.iter().filter_map(|(pose, mesh)| {
                        let delta = pose.translation() - body;
                        let range = 5. * size + 2.5 * pose.affine().matrix3.x_axis.length();
                        if delta.length_squared() > range * range {
                            return None;
                        }
                        let vertices = meshes
                            .get(&mesh.0)?
                            .try_attribute(Mesh::ATTRIBUTE_POSITION)
                            .ok()?
                            .as_float3()?;
                        Some(
                            vertices
                                .iter()
                                .map(move |v| pose.transform_point(Vec3::from(*v))),
                        )
                    });
                    let desired =
                        portrait::clearance(next.translation - body, body, size, *turn, nearby);
                    next = portrait::steer(next, body, *shown, turn, desired, time.delta_secs());
                } else {
                    *turn = 0.;
                }
            } else {
                *shown = amount;
                next = encounter_camera(field, body, *yaw, amount);
            }
            if *shown <= 0. && amount <= 0. {
                *portrait = None;
            }
        }
        if glide.as_ref().is_some_and(|(target, _, _)| *target != id) {
            *glide = None;
        }
        let (_, origin, elapsed) = glide.get_or_insert((id, *transform, 0.));
        const GLIDE_SECONDS: f32 = 0.4;
        *elapsed = if ux
            .as_ref()
            .is_some_and(|ux| ux.settings.preferences.reduced_motion)
        {
            GLIDE_SECONDS
        } else {
            (*elapsed + time.delta_secs()).min(GLIDE_SECONDS)
        };
        let t = *elapsed / GLIDE_SECONDS;
        let t = t * t * (3. - 2. * t);
        transform.set_if_neq(Transform {
            translation: origin.translation.lerp(next.translation, t),
            rotation: origin.rotation.slerp(next.rotation, t),
            ..next
        });
    }
}

fn sync_fvr04_creature_label(
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        (
            &ProductionCreatureAssemblyRoot,
            &Fvr04ProductionCreatureVisualMarker,
            &Transform,
        ),
        Without<Fvr04ProductionCreatureWorldLabel>,
    >,
    mut lanterns: bevy::prelude::Query<
        (&mut Transform, &mut Visibility),
        With<Fvr04ProductionCreatureWorldLabel>,
    >,
) {
    if settings
        .as_deref()
        .is_some_and(|s| !s.live_preview().interface.show_focus_lantern)
    {
        for (_, mut visibility) in &mut lanterns {
            visibility.set_if_neq(Visibility::Hidden);
        }
        return;
    }
    let live_position = |target: StableVoxelObjectRef| {
        let id = target
            .stable_id
            .filter(|_| target.kind == StableVoxelRefKind::Creature)?;
        let object = frame.as_ref()?.current.object(id)?;
        let (root, visual, pose) = roots.get(entity_map.bevy_entity(id)?).ok()?;
        (object.kind == WorldObjectKind::Agent
            && !object.consumed
            && object.organism_id == Some(visual.organism_id)
            && root.stable_id == id
            && visual.stable_id == id)
            .then_some(pose.translation + Vec3::Y * 1.55)
    };
    let position = selection
        .hovered
        .and_then(live_position)
        .or_else(|| selection.selected.and_then(live_position));
    for (mut transform, mut visibility) in &mut lanterns {
        if let Some(position) = position {
            if transform.translation != position {
                transform.translation = position;
            }
            visibility.set_if_neq(Visibility::Visible);
        } else {
            visibility.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_frame_snapshot(
    runtime: &ProductionGpuBrainRuntimeResource,
    schedule: &ProductionGpuBrainTickScheduleResource,
    presentation: &LiveBrainPresentationFrameResource,
) -> Phase31FrameSnapshot {
    Phase31FrameSnapshot {
        runtime: runtime.runtime.performance_metrics(),
        scheduler: schedule.performance_counters(),
        checkpoint: runtime.runtime.exact_checkpoint_performance_state(),
        world_tick: presentation.current.authoritative_world_tick.raw(),
        world_objects: u64::try_from(presentation.current.object_count()).unwrap_or(u64::MAX),
        organisms: u64::try_from(presentation.current.organism_count()).unwrap_or(u64::MAX),
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_frame_begin(
    mut metrics: ResMut<Phase31PerformanceMetricsResource>,
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    schedule: Res<ProductionGpuBrainTickScheduleResource>,
    presentation: Res<LiveBrainPresentationFrameResource>,
) {
    let now = Instant::now();
    let end_snapshot = phase31_frame_snapshot(&runtime, &schedule, &presentation);
    if metrics.measurement_started_at.is_none()
        && metrics.launched_at.elapsed() >= PHASE31_WARMUP_DURATION
        && presentation.current.authoritative_world_tick > Tick::ZERO
    {
        metrics.measurement_started_at = Some(now);
        metrics.measurement_completed_at = None;
        metrics.measurement_start_world_tick =
            Some(presentation.current.authoritative_world_tick.raw());
        metrics.runtime_baseline = Some(runtime.runtime.performance_metrics());
        metrics.scheduler_baseline = Some(schedule.performance_counters());
        metrics.opening_lives = phase31_lives(&runtime.runtime);
        metrics.last_frame_at = now;
        metrics.frame_snapshot = Some(end_snapshot);
        eprintln!(
            "PHASE31_MEASUREMENT_BEGIN world_tick={}",
            presentation.current.authoritative_world_tick.raw()
        );
    } else if metrics.measuring() {
        let frame_ns =
            u64::try_from(now.duration_since(metrics.last_frame_at).as_nanos()).unwrap_or(u64::MAX);
        metrics.frame_ns.push(frame_ns);
        if let Some(start_snapshot) = metrics.frame_snapshot.replace(end_snapshot) {
            let runtime_delta = end_snapshot.runtime.delta_from(start_snapshot.runtime);
            let update_cpu = std::mem::take(&mut metrics.current_frame_update_cpu);
            if frame_ns > PHASE31_SLOW_FRAME_THRESHOLD_NS {
                metrics.slow_frame_count = metrics.slow_frame_count.saturating_add(1);
            }
            let sample = Phase31SlowFrameSample {
                frame_index: u64::try_from(metrics.frame_ns.len()).unwrap_or(u64::MAX),
                frame_duration_ns: frame_ns,
                world_tick_before: start_snapshot.world_tick,
                world_tick_after: end_snapshot.world_tick,
                world_ticks_completed: end_snapshot
                    .world_tick
                    .saturating_sub(start_snapshot.world_tick),
                world_objects_before: start_snapshot.world_objects,
                world_objects_after: end_snapshot.world_objects,
                organisms_before: start_snapshot.organisms,
                organisms_after: end_snapshot.organisms,
                checkpoint_before: start_snapshot.checkpoint,
                checkpoint_after: end_snapshot.checkpoint,
                scheduler_attempts: end_snapshot
                    .scheduler
                    .scheduler_attempts
                    .saturating_sub(start_snapshot.scheduler.scheduler_attempts),
                scheduler_completed_ticks: end_snapshot
                    .scheduler
                    .completed_ticks
                    .saturating_sub(start_snapshot.scheduler.completed_ticks),
                checkpoint_publication_waits: end_snapshot
                    .scheduler
                    .checkpoint_publication_waits
                    .saturating_sub(start_snapshot.scheduler.checkpoint_publication_waits),
                checkpoint_failed_waits: end_snapshot
                    .scheduler
                    .checkpoint_failed_waits
                    .saturating_sub(start_snapshot.scheduler.checkpoint_failed_waits),
                deferred_catch_up_ticks: end_snapshot
                    .scheduler
                    .deferred_catch_up_ticks
                    .saturating_sub(start_snapshot.scheduler.deferred_catch_up_ticks),
                catch_up_ticks_dropped: end_snapshot
                    .scheduler
                    .catch_up_ticks_dropped
                    .saturating_sub(start_snapshot.scheduler.catch_up_ticks_dropped),
                scheduler_debt_micros_before: start_snapshot.scheduler.deferred_debt_micros,
                scheduler_debt_micros_after: end_snapshot.scheduler.deferred_debt_micros,
                update_cpu,
                renderer_present_and_uninstrumented_residual_ns: frame_ns
                    .saturating_sub(update_cpu.total_ns()),
                runtime: runtime_delta,
            };
            retain_ranked_slow_frame(&mut metrics.slow_frames, sample);
        }
        metrics.last_frame_at = now;
    }
    if metrics.measurement_completed_at.is_none()
        && metrics
            .measurement_started_at
            .is_some_and(|started| now.duration_since(started) >= metrics.measurement_duration)
    {
        metrics.measurement_completed_at = Some(now);
        eprintln!(
            "PHASE31_MEASUREMENT_END world_tick={} completed_ticks={}",
            presentation.current.authoritative_world_tick.raw(),
            metrics.completed_tick_ns.len()
        );
    }
    metrics.stage_mark = metrics.measuring().then_some(now);
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_input(mut metrics: ResMut<Phase31PerformanceMetricsResource>) {
    if metrics.measuring() {
        let elapsed = metrics.take_stage_elapsed_ns();
        metrics.input_cpu_ns = metrics.input_cpu_ns.saturating_add(elapsed);
        metrics.current_frame_update_cpu.input_ns = elapsed;
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_live_gpu_tick(mut metrics: ResMut<Phase31PerformanceMetricsResource>) {
    if metrics.measuring() {
        let elapsed = metrics.take_stage_elapsed_ns();
        metrics.live_gpu_tick_cpu_ns = metrics.live_gpu_tick_cpu_ns.saturating_add(elapsed);
        metrics.current_frame_update_cpu.live_gpu_tick_ns = elapsed;
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_authoritative_projection(
    mut metrics: ResMut<Phase31PerformanceMetricsResource>,
) {
    if metrics.measuring() {
        let elapsed = metrics.take_stage_elapsed_ns();
        metrics.authoritative_projection_cpu_ns = metrics
            .authoritative_projection_cpu_ns
            .saturating_add(elapsed);
        metrics.current_frame_update_cpu.authoritative_projection_ns = elapsed;
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_procedural_animation(
    mut metrics: ResMut<Phase31PerformanceMetricsResource>,
) {
    if metrics.measuring() {
        let elapsed = metrics.take_stage_elapsed_ns();
        metrics.procedural_animation_cpu_ns =
            metrics.procedural_animation_cpu_ns.saturating_add(elapsed);
        metrics.current_frame_update_cpu.procedural_animation_ns = elapsed;
    }
}

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_ui(
    mut metrics: ResMut<Phase31PerformanceMetricsResource>,
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    schedule: Res<ProductionGpuBrainTickScheduleResource>,
    authority: Res<ProductionGpuBrainAuthorityResource>,
    presentation: Res<LiveBrainPresentationFrameResource>,
    mut exits: MessageWriter<AppExit>,
) {
    let measuring = metrics.measuring();
    let draining = metrics.draining();
    if !measuring && !draining {
        if schedule.performance_failed() {
            let reason = authority
                .telemetry
                .unavailable_reason
                .as_deref()
                .unwrap_or("production tick schedule failed");
            eprintln!("PHASE31_WARMUP_FAILED {reason}");
            metrics.write_error = Some(reason.to_string());
            exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        }
        return;
    }
    if measuring {
        let elapsed = metrics.take_stage_elapsed_ns();
        metrics.ui_root_readers_cpu_ns = metrics.ui_root_readers_cpu_ns.saturating_add(elapsed);
        metrics.current_frame_update_cpu.ui_root_readers_ns = elapsed;
        metrics.ui_updates = metrics.ui_updates.saturating_add(1);
    }
    let Some(started) = metrics.measurement_started_at else {
        return;
    };
    if !draining {
        return;
    }
    if !runtime.runtime.persistence_terminal_for_shutdown() {
        if metrics.measurement_completed_at.is_some_and(|completed| {
            Instant::now().duration_since(completed) >= PHASE31_BENCHMARK_DRAIN_TIMEOUT
        }) {
            let diagnostics = runtime.runtime.persistence_shutdown_diagnostics();
            eprintln!("PHASE31_PERSISTENCE_DRAIN_TIMEOUT {diagnostics}");
            metrics.write_error = Some(diagnostics);
            exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        } else {
            // The timing window is sealed. Yield CPU time to exact-save encoding.
            std::thread::sleep(PHASE31_BENCHMARK_DRAIN_POLL_INTERVAL);
        }
        return;
    }
    let persistence_failed = runtime.runtime.persistence_failed_for_shutdown();
    let performance_failed = schedule.performance_failed() || persistence_failed;
    match write_phase31_performance_receipt(
        &metrics,
        &runtime.runtime,
        schedule.performance_counters(),
        presentation.current.authoritative_world_tick.raw(),
        metrics
            .measurement_completed_at
            .unwrap_or_else(Instant::now)
            .duration_since(started),
        performance_failed,
        authority.telemetry.authoritative,
    ) {
        Ok(path) => metrics.artifact_path = Some(path),
        Err(error) => {
            let error = error.to_string();
            eprintln!(
                "PHASE31_PERFORMANCE_RECEIPT_ERROR error={error}; authority_reason={:?}; scheduler={:?}; persistence={}",
                authority.telemetry.unavailable_reason,
                schedule.performance_counters(),
                runtime.runtime.persistence_shutdown_diagnostics()
            );
            metrics.write_error = Some(error);
            exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
            return;
        }
    }
    if performance_failed {
        exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
    } else {
        exits.write(AppExit::Success);
    }
}

#[cfg(feature = "gpu-runtime")]
fn duration_summary(samples: &[u64]) -> serde_json::Value {
    if samples.is_empty() {
        return serde_json::json!({
            "count": 0,
            "total_ns": 0,
            "p50_ms": null,
            "p95_ms": null,
            "p99_ms": null,
            "max_ms": null,
            "hitches_over_100ms": 0
        });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let percentile = |numerator: usize| {
        let rank = sorted
            .len()
            .saturating_mul(numerator)
            .div_ceil(100)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[rank] as f64 / 1_000_000.0
    };
    serde_json::json!({
        "count": sorted.len(),
        "total_ns": sorted.iter().fold(0_u64, |total, value| total.saturating_add(*value)),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "max_ms": *sorted.last().unwrap_or(&0) as f64 / 1_000_000.0,
        "hitches_over_100ms": sorted.iter().filter(|value| **value > 100_000_000).count()
    })
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn gpu_timestamp_ns(ticks: u64, period_ns_q24: u64) -> u64 {
    let scaled = u128::from(ticks).saturating_mul(u128::from(period_ns_q24));
    u64::try_from(scaled >> 24).unwrap_or(u64::MAX)
}

#[cfg(feature = "gpu-runtime")]
fn file_blake3_hex(path: &Path) -> Result<String, GameAppShellError> {
    let mut file = fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn request_fvr03_recorded_screenshot(
    mut screenshots: graphics_capture::PrimaryWindowCapture,
    mut capture: ResMut<Fvr03ProductionVoxelScreenshotResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    presentation: Option<Res<LiveBrainPresentationFrameResource>>,
    mut ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    #[cfg(feature = "gpu-runtime")] mut conversation: Option<
        ResMut<ProductionConversationLineageUiState>,
    >,
    #[cfg(feature = "gpu-runtime")] phase31: Option<Res<Phase31PerformanceMetricsResource>>,
    #[cfg(feature = "gpu-runtime")] mut runtime: Option<
        NonSendMut<ProductionGpuBrainRuntimeResource>,
    >,
    #[cfg(feature = "gpu-runtime")] mut schedule: Option<
        ResMut<ProductionGpuBrainTickScheduleResource>,
    >,
    mut overlay_batches: bevy::prelude::Query<&mut Visibility, With<Fvr05ProductionOverlayBatch>>,
    mut exits: MessageWriter<AppExit>,
) {
    if let Some(started) = capture.failure_started {
        #[cfg(feature = "gpu-runtime")]
        {
            if let Some(schedule) = schedule.as_deref_mut() {
                schedule.pause();
            }
            if let Some(runtime) = runtime.as_deref_mut() {
                if let Err(error) = runtime.runtime.poll_persistence_for_shutdown() {
                    eprintln!("PRODUCTION_CAPTURE_PERSISTENCE_ERROR {error}");
                }
                if !runtime.runtime.persistence_terminal_for_shutdown()
                    && started.elapsed() < PHASE31_PERSISTENCE_DRAIN_TIMEOUT
                {
                    return;
                }
                if !runtime.runtime.persistence_terminal_for_shutdown() {
                    eprintln!(
                        "PRODUCTION_CAPTURE_DRAIN_TIMEOUT {}",
                        runtime.runtime.persistence_shutdown_diagnostics()
                    );
                }
            }
        }
        #[cfg(not(feature = "gpu-runtime"))]
        let _ = started;
        exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let legacy_capture_controls_lifetime =
        fvr03_legacy_capture_controls_lifetime(phase31.is_some());
    #[cfg(not(feature = "gpu-runtime"))]
    let legacy_capture_controls_lifetime = true;
    capture.frame = capture.frame.saturating_add(1);
    if capture.measurement_started_at.is_none() && capture.frame >= capture.capture_after_frame {
        capture.measurement_start_frame = capture.frame;
        capture.measurement_started_at = Some(Instant::now());
    }
    if !capture.measurement_written
        && capture.measurement_started_at.is_some()
        && capture.frame
            >= capture
                .measurement_start_frame
                .saturating_add(capture.measurement_sample_frames)
    {
        if let Some(started_at) = capture.measurement_started_at {
            let elapsed_seconds = started_at.elapsed().as_secs_f64().max(0.001);
            let measured_fps = f64::from(capture.measurement_sample_frames) / elapsed_seconds;
            if let Err(error) = write_fvr03_performance_artifact(
                &scene,
                Some((
                    measured_fps,
                    capture.measurement_sample_frames,
                    elapsed_seconds,
                )),
            ) {
                capture.fail(error.to_string());
                return;
            }
        }
        capture.measurement_written = true;
    }
    if !fvr03_visual_capture_ready(
        capture.frame,
        capture.capture_after_frame,
        selection.selected,
        presentation.as_deref(),
    ) {
        return;
    }
    if !capture.product_screenshot_requested {
        if let Some(parent) = capture.path.parent() {
            if let Err(error) = fs::create_dir_all(parent) {
                let message = format!(
                    "cannot create screenshot directory {}: {error}",
                    parent.display()
                );
                capture.fail(message);
                return;
            }
        }
        if let Some(ux) = ux.as_mut() {
            ux.debug_mode = false;
            ux.settings.show_menu = false;
            ux.settings.show_settings = false;
            ux.settings.show_overlays = false;
            ux.last_action =
                "Capture-mode selection (non-input evidence); requested clean product screenshot"
                    .to_string();
        }
        for mut visibility in &mut overlay_batches {
            *visibility = Visibility::Hidden;
        }
        screenshots
            .request()
            .observe(save_recorded_screenshot(capture.path.clone()));
        capture.product_screenshot_requested = true;
        capture.fvr05_next_capture_frame =
            capture.frame.saturating_add(FVR05_SCREENSHOT_SETTLE_FRAMES);
        if !capture.developer_overlay {
            capture.fvr05_capture_index = 4;
        }
        return;
    }
    if capture.fvr05_sequence_complete {
        if legacy_capture_controls_lifetime
            && capture.measurement_written
            && capture.frame >= capture.fvr05_next_capture_frame
        {
            exits.write(AppExit::Success);
        }
        return;
    }
    if capture.frame < capture.fvr05_next_capture_frame {
        return;
    }
    let Some((suffix, tab)) = fvr05_screenshot_step(capture.fvr05_capture_index) else {
        capture.fvr05_sequence_complete = true;
        capture.fvr05_next_capture_frame = capture.frame.saturating_add(24);
        return;
    };
    if let Some(parent) = capture.path.parent() {
        if let Err(error) = fs::create_dir_all(parent) {
            let message = format!(
                "cannot create screenshot directory {}: {error}",
                parent.display()
            );
            capture.fail(message);
            return;
        }
    }
    if let Some(ux) = ux.as_mut() {
        let show_developer_surfaces = capture.fvr05_capture_index < 4 || capture.developer_overlay;
        ux.debug_mode = show_developer_surfaces;
        ux.settings.show_menu = show_developer_surfaces;
        ux.settings.show_settings = show_developer_surfaces;
        ux.settings.show_overlays = show_developer_surfaces;
        ux.settings.active_inspector_tab = tab;
        ux.last_action = format!(
            "Capture-mode selection (non-input evidence); requested {} tab",
            tab.label()
        );
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(conversation) = conversation.as_mut() {
        match capture.fvr05_capture_index {
            4 => conversation.prepare_recorded_speech_capture(),
            5 => conversation.prepare_recorded_lineage_capture(),
            _ => conversation.clear_recorded_capture(),
        }
    }
    let path = fvr05_screenshot_path(&capture.path, suffix);
    screenshots
        .request()
        .observe(save_recorded_screenshot(path));
    capture.fvr05_capture_index = capture.fvr05_capture_index.saturating_add(1);
    capture.fvr05_next_capture_frame = capture.frame.saturating_add(FVR05_SCREENSHOT_SETTLE_FRAMES);
    if fvr05_screenshot_step(capture.fvr05_capture_index).is_none() {
        capture.fvr05_sequence_complete = true;
    }
}

fn save_recorded_screenshot(
    path: PathBuf,
) -> impl FnMut(
    bevy::prelude::On<bevy::render::view::screenshot::ScreenshotCaptured>,
    ResMut<Fvr03ProductionVoxelScreenshotResource>,
) {
    move |screenshot, mut capture| {
        let result = screenshot
            .image
            .clone()
            .try_into_dynamic()
            .map_err(|error| error.to_string())
            .and_then(|image| {
                image
                    .to_rgb8()
                    .save_with_format(&path, image::ImageFormat::Png)
                    .map_err(|error| error.to_string())
            });
        if let Err(error) = result {
            capture.fail(format!(
                "cannot save screenshot {}: {error}",
                path.display()
            ));
        }
    }
}

fn fvr03_legacy_capture_controls_lifetime(phase31_measurement_mode: bool) -> bool {
    !phase31_measurement_mode
}

const FVR03_VISUAL_CAPTURE_AFTER_FRAMES: u32 = 8;
const FVR05_SCREENSHOT_SETTLE_FRAMES: u32 = 2;

fn fvr03_screenshot_capture_frame(_settings: &Fvr03ProductionVoxelRendererSettings) -> u32 {
    FVR03_VISUAL_CAPTURE_AFTER_FRAMES
}

fn fvr03_visual_capture_ready(
    frame: u32,
    capture_after_frame: u32,
    selected: Option<StableVoxelObjectRef>,
    presentation: Option<&LiveBrainPresentationFrameResource>,
) -> bool {
    if frame < capture_after_frame {
        return false;
    }
    let Some(selected) = selected.filter(|selected| selected.kind == StableVoxelRefKind::Creature)
    else {
        return false;
    };
    let Some(stable_id) = selected.stable_id else {
        return false;
    };
    let Some(current) = presentation.map(|presentation| &presentation.current) else {
        return false;
    };
    if current.authoritative_world_tick == Tick::ZERO {
        return false;
    }
    let Some(organism) = current.organism(stable_id) else {
        return false;
    };
    current
        .cognitive_for_organism(organism.organism_id)
        .is_some()
        && current
            .tick_summaries
            .iter()
            .any(|summary| summary.organism_id == organism.organism_id)
}

fn fvr05_screenshot_step(index: usize) -> Option<(&'static str, Fvr05ProductionInspectorTab)> {
    match index {
        0 => Some(("fvr05_gpu_panel", Fvr05ProductionInspectorTab::GpuRuntime)),
        1 => Some((
            "fvr05_menu_settings_creature",
            Fvr05ProductionInspectorTab::Creature,
        )),
        2 => Some(("fvr05_tile_inspector", Fvr05ProductionInspectorTab::Tile)),
        3 => Some(("fvr05_world_inspector", Fvr05ProductionInspectorTab::World)),
        4 => Some(("m14_player_speech", Fvr05ProductionInspectorTab::Creature)),
        5 => Some(("m14_lineage_library", Fvr05ProductionInspectorTab::Creature)),
        _ => None,
    }
}

fn fvr05_screenshot_path(base_path: &Path, suffix: &str) -> PathBuf {
    let parent = base_path
        .parent()
        .map(|path| path.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = base_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("production_voxel");
    parent.join(format!("{stem}_{suffix}.png"))
}

fn fvr03_material_kind(
    material: ProceduralTerrainMaterial,
    tile: VoxelTileCoord,
) -> Fvr03ProductionVoxelMaterialKind {
    match material {
        ProceduralTerrainMaterial::SafeGrass => Fvr03ProductionVoxelMaterialKind::SafeGrass,
        ProceduralTerrainMaterial::NeutralSoil => Fvr03ProductionVoxelMaterialKind::Soil,
        ProceduralTerrainMaterial::ResourceGrove => Fvr03ProductionVoxelMaterialKind::Resource,
        ProceduralTerrainMaterial::HazardPressure => {
            if (tile.x + tile.z).rem_euclid(3) == 0 {
                Fvr03ProductionVoxelMaterialKind::Decay
            } else {
                Fvr03ProductionVoxelMaterialKind::Hazard
            }
        }
        ProceduralTerrainMaterial::StoneRough => Fvr03ProductionVoxelMaterialKind::Stone,
        ProceduralTerrainMaterial::Water => Fvr03ProductionVoxelMaterialKind::Water,
        ProceduralTerrainMaterial::Sand => Fvr03ProductionVoxelMaterialKind::Sand,
    }
}

fn fvr03_tile_height(
    material: ProceduralTerrainMaterial,
    resource_bias: f32,
    hazard_pressure: f32,
    roughness: f32,
) -> f32 {
    let base = match material {
        ProceduralTerrainMaterial::Water => 0.18,
        ProceduralTerrainMaterial::Sand => 0.24,
        ProceduralTerrainMaterial::SafeGrass => 0.44,
        ProceduralTerrainMaterial::NeutralSoil => 0.38,
        ProceduralTerrainMaterial::ResourceGrove => 0.64 + resource_bias * 0.18,
        ProceduralTerrainMaterial::HazardPressure => 0.72 + hazard_pressure * 0.24,
        ProceduralTerrainMaterial::StoneRough => 0.82 + roughness * 0.46,
    };
    base.clamp(0.16, 1.28)
}

fn fvr03_estimated_resident_bytes(tile_count: usize, chunk_count: usize) -> usize {
    tile_count
        .saturating_mul(192)
        .saturating_add(chunk_count.saturating_mul(512))
        .saturating_add(128 * 1024)
}

fn write_fvr03_performance_artifact(
    scene: &Fvr03ProductionVoxelSceneResource,
    measurement: Option<(f64, u32, f64)>,
) -> Result<PathBuf, GameAppShellError> {
    let root = PathBuf::from(FVR03_PERFORMANCE_ARTIFACT_DIR);
    fs::create_dir_all(&root)?;
    let path = root.join(format!(
        "{}_renderer_diagnostics.json",
        scene.profile_id.label()
    ));
    let (measured_fps, measured_frame_count, measured_seconds, performance_status) =
        if let Some((fps, frame_count, seconds)) = measurement {
            (
                format!("{fps:.2}"),
                frame_count.to_string(),
                format!("{seconds:.3}"),
                "measured-local-smoke-no-broad-claim",
            )
        } else {
            (
                "null".to_string(),
                "null".to_string(),
                "null".to_string(),
                "not-measured-no-performance-claim",
            )
        };
    let contents = format!(
        "{{\n  \"schema\": \"{}\",\n  \"profile\": \"{}\",\n  \"backend\": \"{}\",\n  \"target_fps\": {},\n  \"visible_chunks\": {},\n  \"resident_chunks\": {},\n  \"tile_mesh_count\": {},\n  \"mesher_mode\": \"{}\",\n  \"material_palette_version\": \"{}\",\n  \"visible_voxels\": {},\n  \"naive_visible_faces\": {},\n  \"emitted_quads\": {},\n  \"face_reduction_ratio\": {:.3},\n  \"remesh_time_micros\": {},\n  \"dirty_chunks\": {},\n  \"cached_chunks\": {},\n  \"skipped_chunks\": {},\n  \"remesh_budget_chunks_per_frame\": {},\n  \"mesh_cache_key\": \"{}\",\n  \"creature_render_count\": {},\n  \"creature_visual_profile\": \"{}\",\n  \"creature_mesh_material_version\": \"{}\",\n  \"creature_material_bucket_count\": {},\n  \"creature_lod\": \"{}\",\n  \"creature_root_count\": {},\n  \"creature_part_entity_count\": {},\n  \"creature_join_cover_count\": {},\n  \"creature_part_family_count\": {},\n  \"creature_mixed_assembly_count\": {},\n  \"creature_shared_mesh_handle_count\": {},\n  \"production_dressing_count\": {},\n  \"production_vfx_marker_count\": {},\n  \"production_gpu_vfx_emitter_count\": {},\n  \"production_vfx_budget_state\": \"{}\",\n  \"production_visuals_display_only\": {},\n  \"production_vfx_uses_hanabi_gpu_particles\": {},\n  \"estimated_resident_bytes\": {},\n  \"measured_fps\": {},\n  \"measured_frame_count\": {},\n  \"measured_seconds\": {},\n  \"performance_claim_status\": \"{}\"\n}}\n",
        scene.schema,
        scene.profile_id.label(),
        scene.backend_id,
        scene.target_fps,
        scene.visible_chunk_count,
        scene.resident_chunk_count,
        scene.tile_mesh_count,
        scene.mesh_stats.mode.label(),
        scene.mesh_stats.material_palette_version,
        scene.mesh_stats.visible_voxels,
        scene.mesh_stats.naive_visible_faces,
        scene.mesh_stats.emitted_quads,
        scene.mesh_stats.face_reduction_ratio,
        scene.mesh_stats.remesh_time_micros,
        scene.mesh_stats.dirty_chunks,
        scene.mesh_stats.cached_chunks,
        scene.mesh_stats.skipped_chunks,
        scene.mesh_stats.remesh_budget_chunks_per_frame,
        scene.mesh_stats.cache_key,
        scene.creature_render_count,
        FVR10_CUTE_BIPED_VISUAL_PROFILE,
        FVR10_CUTE_BIPED_MATERIAL_VERSION,
        scene.creature_material_bucket_count,
        scene.creature_lod.label(),
        scene.creature_root_count,
        scene.creature_part_entity_count,
        scene.creature_join_cover_count,
        scene.creature_part_family_count,
        scene.creature_mixed_assembly_count,
        scene.creature_shared_mesh_handle_count,
        scene.production_dressing_count,
        scene.production_vfx_marker_count,
        scene.production_gpu_vfx_emitter_count,
        scene.production_vfx_budget_state,
        scene.production_visuals_display_only,
        scene.production_vfx_uses_hanabi_gpu_particles,
        scene.estimated_resident_bytes,
        measured_fps,
        measured_frame_count,
        measured_seconds,
        performance_status
    );
    fs::write(&path, contents)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{OrganismId, Tick, WorldEntityId};
    use alife_world::{HeadlessScenarioBuilder, WorldObjectKind};

    #[test]
    fn portrait_chooses_the_clear_side_of_a_post() {
        let body = Vec3::new(99.25, 9.84, 186.4);
        let field = island::field_view(body);
        let yaw = std::f32::consts::FRAC_PI_2;
        let post = body + Vec3::new(-0.8, 0.9, 2.1);
        let blocked = |start: Vec3, end: Vec3| {
            let t = (post.z - start.z) / (end.z - start.z);
            (0.0..=1.0).contains(&t) && (start.lerp(end, t).x - post.x).abs() < 0.25
        };
        let angle = portrait_heading(field, body, yaw, 1., blocked);
        assert!(field_portrait(field, body, angle, 1., 1.).translation.x > body.x);
        assert_eq!(
            portrait_heading(field, body, yaw, 1., |_, _| false),
            yaw + 0.43
        );
    }

    #[test]
    fn perspective_approach_keeps_feet_and_ears_in_view_at_every_age() {
        let body = Vec3::new(99., 10., 186.);
        let field = island::field_view(body);
        assert_eq!(portrait_zoom(island::FIELD_FOV), 0.);
        assert!((portrait_zoom(0.55) - 1.).abs() < 1e-5);
        assert_eq!(field_portrait(field, body, 0., 1., 0.), field);
        for size in [0.56, 0.68, 0.86, 1., 0.99] {
            for yaw in [0., 1.57, -2.7, 4.7] {
                let mut previous = f32::INFINITY;
                for step in 0..=40 {
                    let pose = field_portrait(field, body, yaw, size, step as f32 / 40.);
                    let radius = pose.translation.distance(body);
                    assert!(radius < previous);
                    previous = radius;
                    assert!(pose.right().y.abs() < 0.001);
                    if step == 40 {
                        assert!(pose.translation.y > body.y + 0.43);
                        for h in [0., 1.48] {
                            let offset = body + Vec3::Y * (h * size) - pose.translation;
                            let depth = offset.dot(*pose.forward());
                            assert!(depth > 0.);
                            assert!(offset.dot(*pose.up()).abs() < depth * 0.275_f32.tan());
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    use crate::bevy_shell::{
        ProductionCuratedFounderResetCommand, ProductionCuratedFounderResetResultResource,
    };
    #[cfg(feature = "gpu-runtime")]
    use crate::curated_founder_staging::{
        CuratedFounderPublicationStatus, CuratedFounderSaveState,
    };
    #[cfg(feature = "gpu-runtime")]
    use crate::gpu_live_runtime::{
        CuratedFounderGpuResidencyState, CuratedFounderResetDispatchRejection,
        CuratedFounderResetDispatchResult, CuratedFounderResetRuntimeError,
        CuratedFounderResetRuntimeEvidence, CuratedFounderResetRuntimePort,
        CuratedFounderResetRuntimeResult, LiveAgentResetIntent,
    };
    #[cfg(feature = "gpu-runtime")]
    use crate::CuratedFounderAgentInput;

    #[derive(Resource, Default)]
    struct ProjectionScheduleOrder(Vec<&'static str>);

    fn record_live_gpu_tick(mut order: ResMut<ProjectionScheduleOrder>) {
        order.0.push("live-gpu-tick");
    }

    fn record_authoritative_projection(mut order: ResMut<ProjectionScheduleOrder>) {
        order.0.push("authoritative-projection");
    }

    fn record_procedural_animation(mut order: ResMut<ProjectionScheduleOrder>) {
        order.0.push("procedural-animation");
    }

    fn record_root_reader(mut order: ResMut<ProjectionScheduleOrder>) {
        order.0.push("root-reader");
    }

    #[cfg(feature = "gpu-runtime")]
    #[derive(Resource)]
    struct ResetInputFrames {
        frames: std::collections::VecDeque<Vec<ProductionCuratedFounderResetCommand>>,
    }

    #[cfg(feature = "gpu-runtime")]
    #[derive(Resource)]
    struct BorrowedResetRuntimePort {
        calls: Vec<&'static str>,
        attempt_results: std::collections::VecDeque<CuratedFounderResetRuntimeResult>,
        retry_results: std::collections::VecDeque<CuratedFounderResetRuntimeResult>,
    }

    #[cfg(feature = "gpu-runtime")]
    impl CuratedFounderResetRuntimePort for BorrowedResetRuntimePort {
        fn dispatch_attempt(
            &mut self,
            _intent: LiveAgentResetIntent,
        ) -> CuratedFounderResetRuntimeResult {
            self.calls.push("attempt");
            self.attempt_results
                .pop_front()
                .expect("test attempt result must be available")
        }

        fn dispatch_retry(&mut self) -> CuratedFounderResetRuntimeResult {
            self.calls.push("retry");
            self.retry_results
                .pop_front()
                .expect("test retry result must be available")
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn runtime_evidence(
        status: CuratedFounderPublicationStatus,
        save_state: CuratedFounderSaveState,
        proposed_save_digest: &str,
        archive_count: usize,
    ) -> CuratedFounderResetRuntimeEvidence {
        CuratedFounderResetRuntimeEvidence {
            status,
            save_state,
            gpu_residency: CuratedFounderGpuResidencyState::Pending,
            expected_save_digest: (status
                == CuratedFounderPublicationStatus::ArchiveCommittedSaveConflict)
                .then(|| "expected-digest".to_string()),
            actual_save_digest: (status
                == CuratedFounderPublicationStatus::ArchiveCommittedSaveConflict)
                .then(|| "actual-digest".to_string()),
            proposed_save_digest: proposed_save_digest.to_string(),
            cause: (status == CuratedFounderPublicationStatus::ArchiveCommittedSaveFailure)
                .then(|| "save publication state unknown".to_string()),
            archive_count,
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn record_lineage_reset_input(
        mut frames: ResMut<ResetInputFrames>,
        mut commands: bevy::prelude::MessageWriter<ProductionCuratedFounderResetCommand>,
        mut order: ResMut<ProjectionScheduleOrder>,
    ) {
        let Some(frame) = frames.frames.pop_front() else {
            return;
        };
        order.0.push("lineage-input");
        for command in frame {
            commands.write(command);
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn dispatch_test_reset_commands(
        mut commands: bevy::prelude::MessageReader<ProductionCuratedFounderResetCommand>,
        mut runtime: ResMut<BorrowedResetRuntimePort>,
        mut result: ResMut<ProductionCuratedFounderResetResultResource>,
        mut order: ResMut<ProjectionScheduleOrder>,
    ) {
        let pending = commands.read().cloned().collect::<Vec<_>>();
        if pending.is_empty() {
            return;
        }
        order.0.push("reset-dispatch");
        dispatch_production_curated_founder_reset_core(&pending, &mut *runtime, &mut result);
    }

    #[cfg(feature = "gpu-runtime")]
    fn reset_test_live_gpu_tick(mut order: ResMut<ProjectionScheduleOrder>) {
        order.0.push("live-gpu-tick");
    }

    #[cfg(feature = "gpu-runtime")]
    fn reset_test_intent() -> LiveAgentResetIntent {
        LiveAgentResetIntent {
            final_agents: vec![CuratedFounderAgentInput {
                world_entity_id: WorldEntityId(7),
                organism_id: Some(OrganismId(11)),
                final_population_slot: 0,
                legacy_genome_id: None,
            }],
        }
    }

    #[test]
    fn keyboard_navigation_finds_and_follows_creatures_outside_the_starting_view() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.insert_resource(Fvr03ProductionVoxelSelectionResource {
            selected: None,
            hovered: None,
        });
        app.insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: false,
            target_stable_id: None,
        });
        for id in [2, 1] {
            app.world_mut().spawn((
                ProductionCreatureAssemblyRoot {
                    stable_id: WorldEntityId(id),
                    organism_id: OrganismId(id),
                    display_only: true,
                },
                Fvr03ProductionVoxelCreatureMarker {
                    stable_id: WorldEntityId(id),
                    tile: VoxelTileCoord::new(200 + id as i32, 0),
                },
            ));
        }
        app.add_systems(Update, handle_fvr04_camera_follow_input);
        // Rendered roots are not evidence of urgent needs. N must not choose
        // an arbitrary first creature while the authoritative frame is absent.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyN);
        app.world_mut().run_schedule(Update);
        assert!(app
            .world()
            .resource::<Fvr03ProductionVoxelSelectionResource>()
            .selected
            .is_none());
        let follow = app
            .world()
            .resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(!follow.enabled);
        assert_eq!(follow.target_stable_id, None);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        for (key, expected) in [
            (KeyCode::Home, 1),
            (KeyCode::PageDown, 2),
            (KeyCode::PageDown, 1),
            (KeyCode::PageUp, 2),
        ] {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(key);
            app.world_mut().run_schedule(Update);
            let follow = app
                .world()
                .resource::<Fvr04ProductionCreatureFollowResource>();
            assert!(
                follow.enabled,
                "navigation must recover an off-camera creature"
            );
            assert_eq!(follow.target_stable_id, Some(WorldEntityId(expected)));
            assert_eq!(
                app.world()
                    .resource::<Fvr03ProductionVoxelSelectionResource>()
                    .selected
                    .unwrap()
                    .stable_id,
                Some(WorldEntityId(expected))
            );
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .reset_all();
        }
        // Manual pan disables follow. Home must bring the selected creature
        // back even when auto-follow on a selection change is turned off.
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.gameplay.auto_follow_selection = false;
        app.insert_resource(settings);
        app.world_mut()
            .resource_mut::<Fvr04ProductionCreatureFollowResource>()
            .enabled = false;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Home);
        app.world_mut().run_schedule(Update);
        let follow = app
            .world()
            .resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(follow.enabled);
        assert_eq!(follow.target_stable_id, Some(WorldEntityId(2)));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .remove_resource::<settings_runtime::PlayerSettingsState>();
        #[cfg(feature = "gpu-runtime")]
        {
            let world = app.world_mut();
            let target = |w: &World| {
                w.resource::<Fvr04ProductionCreatureFollowResource>()
                    .target_stable_id
            };
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Tab);
            assert!(camera_navigation_only_between_ticks(world));
            drive_camera_between_ticks(world);
            assert_eq!(target(world), Some(WorldEntityId(1)));
            world.resource_mut::<ButtonInput<KeyCode>>().clear();
            world.run_schedule(Update);
            assert_eq!(
                target(world),
                Some(WorldEntityId(1)),
                "the published tick must not cycle twice"
            );
            world.insert_resource(settings_runtime::GamepadWorldInput {
                just_pressed: vec![crate::player_settings::GamepadAction::PrevCreature],
                ..default()
            });
            assert!(camera_navigation_only_between_ticks(world));
            drive_camera_between_ticks(world);
            assert_eq!(target(world), Some(WorldEntityId(2)));
            world
                .resource_mut::<settings_runtime::GamepadWorldInput>()
                .just_pressed
                .clear();
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyF);
            drive_camera_between_ticks(world);
            assert!(
                !world
                    .resource::<Fvr04ProductionCreatureFollowResource>()
                    .enabled
            );
            assert_eq!(target(world), Some(WorldEntityId(2)));
            world.init_resource::<status_hud::HudInput>();
            world.resource_mut::<status_hud::HudInput>().deferred_panel =
                Some(status_hud::Control::Map);
            assert!(!camera_navigation_only_between_ticks(world));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn production_runtime_load_commit_cleanup_removes_old_roots_and_vfx() {
        let mut world = World::new();
        world.spawn((
            ProductionCreatureAssemblyRoot {
                stable_id: WorldEntityId(1),
                organism_id: OrganismId(1),
                display_only: true,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
        world.spawn((
            Fvr07ProductionGpuVfxMarker {
                kind: Fvr07ProductionVfxKind::SporeDrift,
                tile: None,
                stable_id: None,
                display_only: true,
                budget_state: "test",
                base_translation: Vec3::ZERO,
                base_scale: Vec3::ONE,
                phase: 0.0,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));

        despawn_fvr04_runtime_scene(&mut world);

        assert_eq!(
            world
                .query::<&ProductionCreatureAssemblyRoot>()
                .iter(&world)
                .count(),
            0
        );
        assert_eq!(
            world
                .query::<&Fvr07ProductionGpuVfxMarker>()
                .iter(&world)
                .count(),
            0
        );
    }

    #[test]
    fn production_presentation_schedule_orders_tick_projection_animation_and_readers() {
        let mut app = App::new();
        configure_production_voxel_presentation_schedule(&mut app);
        app.insert_resource(ProjectionScheduleOrder::default())
            .add_systems(
                Update,
                (
                    record_live_gpu_tick.in_set(ProductionVoxelPresentationSet::LiveGpuTick),
                    record_authoritative_projection
                        .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
                    record_procedural_animation
                        .in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
                    record_root_reader.in_set(ProductionVoxelPresentationSet::RootReaders),
                ),
            );

        app.update();

        assert_eq!(
            app.world().resource::<ProjectionScheduleOrder>().0,
            vec![
                "live-gpu-tick",
                "authoritative-projection",
                "procedural-animation",
                "root-reader",
            ]
        );
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn production_curated_reset_dispatch_orders_input_before_live_gpu_tick() {
        let mut app = App::new();
        app.add_message::<ProductionCuratedFounderResetCommand>()
            .insert_resource(ProductionCuratedFounderResetResultResource::default())
            .insert_resource(ProjectionScheduleOrder::default())
            .insert_resource(ResetInputFrames {
                frames: std::collections::VecDeque::from([
                    vec![ProductionCuratedFounderResetCommand::Attempt(
                        reset_test_intent(),
                    )],
                    vec![ProductionCuratedFounderResetCommand::Retry],
                    vec![
                        ProductionCuratedFounderResetCommand::Attempt(reset_test_intent()),
                        ProductionCuratedFounderResetCommand::Retry,
                    ],
                    vec![ProductionCuratedFounderResetCommand::Attempt(
                        reset_test_intent(),
                    )],
                    vec![ProductionCuratedFounderResetCommand::Retry],
                ]),
            })
            .insert_resource(BorrowedResetRuntimePort {
                calls: Vec::new(),
                attempt_results: std::collections::VecDeque::from([
                    Ok(runtime_evidence(
                        CuratedFounderPublicationStatus::ArchiveCommittedSaveConflict,
                        CuratedFounderSaveState::Conflict,
                        "proposed-digest",
                        3,
                    )),
                    Err(CuratedFounderResetRuntimeError::DurableRefresh {
                        evidence: runtime_evidence(
                            CuratedFounderPublicationStatus::Published,
                            CuratedFounderSaveState::Verified,
                            "refresh-proposed-digest",
                            4,
                        ),
                        error: crate::GameAppShellError::InvalidProductionFrontend {
                            message: "refresh failed".to_string(),
                        },
                    }),
                ]),
                retry_results: std::collections::VecDeque::from([
                    Ok(runtime_evidence(
                        CuratedFounderPublicationStatus::ArchiveCommittedSaveFailure,
                        CuratedFounderSaveState::Unknown,
                        "retry-proposed-digest",
                        3,
                    )),
                    Err(
                        CuratedFounderResetRuntimeError::DurableCheckpointNotification {
                            evidence: runtime_evidence(
                                CuratedFounderPublicationStatus::AlreadyApplied,
                                CuratedFounderSaveState::Verified,
                                "checkpoint-proposed-digest",
                                5,
                            ),
                            error: crate::GameAppShellError::InvalidProductionFrontend {
                                message: "checkpoint notification failed".to_string(),
                            },
                        },
                    ),
                ]),
            });
        configure_production_voxel_presentation_schedule(&mut app);
        app.add_systems(
            Update,
            (
                record_lineage_reset_input.in_set(ProductionVoxelPresentationSet::Input),
                dispatch_test_reset_commands
                    .in_set(ProductionVoxelPresentationSet::Input)
                    .after(record_lineage_reset_input)
                    .before(ProductionVoxelPresentationSet::LiveGpuTick),
                reset_test_live_gpu_tick.in_set(ProductionVoxelPresentationSet::LiveGpuTick),
            ),
        );

        app.update();
        assert_eq!(
            app.world().resource::<BorrowedResetRuntimePort>().calls,
            vec!["attempt"]
        );
        assert_eq!(
            app.world().resource::<ProjectionScheduleOrder>().0,
            vec!["lineage-input", "reset-dispatch", "live-gpu-tick"]
        );
        assert_eq!(
            app.world()
                .resource::<ProductionCuratedFounderResetResultResource>()
                .outcome,
            CuratedFounderResetDispatchResult::Conflict {
                expected_save_digest: "expected-digest".to_string(),
                actual_save_digest: "actual-digest".to_string(),
                proposed_save_digest: "proposed-digest".to_string(),
                archive_count: 3,
                save_state: CuratedFounderSaveState::Conflict,
                gpu_residency: CuratedFounderGpuResidencyState::Pending,
                retryable: true,
            }
        );

        app.update();
        assert_eq!(
            app.world().resource::<BorrowedResetRuntimePort>().calls,
            vec!["attempt", "retry"]
        );
        assert_eq!(
            app.world().resource::<ProjectionScheduleOrder>().0,
            vec![
                "lineage-input",
                "reset-dispatch",
                "live-gpu-tick",
                "lineage-input",
                "reset-dispatch",
                "live-gpu-tick",
            ]
        );
        assert_eq!(
            app.world()
                .resource::<ProductionCuratedFounderResetResultResource>()
                .outcome,
            CuratedFounderResetDispatchResult::Unknown {
                cause: "save publication state unknown".to_string(),
                proposed_save_digest: "retry-proposed-digest".to_string(),
                archive_count: 3,
                save_state: CuratedFounderSaveState::Unknown,
                gpu_residency: CuratedFounderGpuResidencyState::Pending,
                retryable: true,
            }
        );

        app.update();
        assert_eq!(
            app.world().resource::<BorrowedResetRuntimePort>().calls,
            vec!["attempt", "retry"]
        );
        assert_eq!(
            app.world()
                .resource::<ProductionCuratedFounderResetResultResource>()
                .outcome,
            CuratedFounderResetDispatchResult::PreCommitRejected {
                rejection: CuratedFounderResetDispatchRejection::MultipleCommands,
            }
        );
        assert_eq!(
            app.world().resource::<ProjectionScheduleOrder>().0,
            vec![
                "lineage-input",
                "reset-dispatch",
                "live-gpu-tick",
                "lineage-input",
                "reset-dispatch",
                "live-gpu-tick",
                "lineage-input",
                "reset-dispatch",
                "live-gpu-tick",
            ]
        );

        app.update();
        assert_eq!(
            app.world().resource::<BorrowedResetRuntimePort>().calls,
            vec!["attempt", "retry", "attempt"]
        );
        match &app
            .world()
            .resource::<ProductionCuratedFounderResetResultResource>()
            .outcome
        {
            CuratedFounderResetDispatchResult::Unknown {
                cause,
                proposed_save_digest,
                archive_count,
                save_state,
                gpu_residency,
                retryable,
            } => {
                assert!(cause.contains("durable publication refresh failed"));
                assert!(cause.contains("manual recovery is required"));
                assert_eq!(proposed_save_digest, "refresh-proposed-digest");
                assert_eq!(*archive_count, 4);
                assert_eq!(*save_state, CuratedFounderSaveState::Unknown);
                assert_eq!(*gpu_residency, CuratedFounderGpuResidencyState::Pending);
                assert!(!retryable);
            }
            other => panic!("durable refresh must not project as pre-commit: {other:?}"),
        }

        app.update();
        assert_eq!(
            app.world().resource::<BorrowedResetRuntimePort>().calls,
            vec!["attempt", "retry", "attempt", "retry"]
        );
        match &app
            .world()
            .resource::<ProductionCuratedFounderResetResultResource>()
            .outcome
        {
            CuratedFounderResetDispatchResult::Unknown {
                cause,
                proposed_save_digest,
                archive_count,
                save_state,
                gpu_residency,
                retryable,
            } => {
                assert!(cause.contains("durable checkpoint notification failed"));
                assert!(cause.contains("manual recovery is required"));
                assert_eq!(proposed_save_digest, "checkpoint-proposed-digest");
                assert_eq!(*archive_count, 5);
                assert_eq!(*save_state, CuratedFounderSaveState::Verified);
                assert_eq!(*gpu_residency, CuratedFounderGpuResidencyState::Pending);
                assert!(!retryable);
            }
            other => {
                panic!("durable checkpoint notification must not project as pre-commit: {other:?}")
            }
        }
    }

    fn presentation_frame(
        kind: WorldObjectKind,
        stable_id: WorldEntityId,
        organism_id: Option<OrganismId>,
        position: Vec3f,
    ) -> LiveBrainPresentationFrame {
        let world = HeadlessScenarioBuilder::new(13)
            .agent("agent", OrganismId(7), Vec3f::ZERO)
            .build()
            .expect("projection fixture world must build");
        let mut object = world
            .object_snapshots()
            .into_iter()
            .next()
            .expect("projection fixture must contain an agent");
        object.id = stable_id;
        object.kind = kind;
        object.organism_id = organism_id;
        object.position = position;
        LiveBrainPresentationFrame::try_new(Vec::new(), Tick::new(3), vec![object])
            .expect("projection fixture frame must be valid")
    }

    #[cfg(feature = "qualia-village-review")]
    #[derive(Clone, Copy)]
    enum ChimeRaySide {
        Near,
        Behind,
        NearButOutsideTheRay,
    }

    #[cfg(feature = "qualia-village-review")]
    fn chime_ray_case_surface() -> (
        alife_world::HeadlessWorld,
        alife_world::WorldTerrain,
        creature_grounding::RenderedTerrainSurface,
        Vec3f,
    ) {
        let mut world = alife_world::HeadlessWorld::new(1643);
        world.enable_island_for_new_game().unwrap();
        let terrain = world.terrain().unwrap().clone();
        let mut surface = creature_grounding::RenderedTerrainSurface::from_meshes(
            std::iter::empty::<&Mesh>(),
            1.0,
        );
        surface.set_surface(Some(terrain.surface().clone()));
        let (x, z) = (80.0, 251.5);
        let y = terrain.surface().height(x, z).unwrap();
        (world, terrain, surface, Vec3f::new(x, y, z))
    }

    #[cfg(feature = "qualia-village-review")]
    fn signed_settled_chime_depth_control(side: ChimeRaySide) {
        let (mut world, terrain, surface, ground) = chime_ray_case_surface();
        let chime = world
            .spawn_toy("player-activity-toy", ground, false)
            .unwrap();
        let table =
            live_food_projection::care_object_center(world.entity(chime).unwrap(), true, &surface);
        let camera =
            production_follow_camera_transform(Fvr03ProductionVoxelCameraMode::Orbit, 9.8, table);
        let direction = bevy::math::Dir3::new(camera.rotation * Vec3::NEG_Z).unwrap();
        let forward = *direction;
        let toward_eye = Vec3::new(-forward.x, 0.0, -forward.z).normalize();
        let eye_side = if matches!(side, ChimeRaySide::Behind) {
            -1.0
        } else {
            1.0
        };
        let seat = table + toward_eye * (eye_side * 1.12);
        let ball = world
            .spawn_toy(
                "signed-depth-control-ball",
                Vec3f::new(seat.x, 0.0, seat.z),
                true,
            )
            .unwrap();
        let ball_position = world.entity(ball).unwrap().position;
        assert_eq!(
            ball_position.y,
            terrain.surface().height(seat.x, seat.z).unwrap()
        );
        assert_ne!(ball, chime);
        // Keep the stock eye orientation. Translating the ray along itself
        // gives a local orthographic segment through both actual proxy volumes.
        let peer =
            live_food_projection::care_object_center(world.entity(ball).unwrap(), true, &surface);
        let through = (table + peer) * 0.5 + Vec3::Y * 0.06;
        let origin = through - forward * 6.0;
        let ray = bevy::math::Ray3d::new(origin, direction);
        let hit = terrain
            .surface()
            .ray_hit(
                Vec3f::new(origin.x, origin.y, origin.z),
                Vec3f::new(forward.x, forward.y, forward.z),
                20.0,
            )
            .unwrap();
        let aim = Vec3::new(hit.x, hit.y, hit.z);
        let miss = matches!(side, ChimeRaySide::NearButOutsideTheRay);
        if miss {
            // Move the same legitimate grounded Ball across, not behind, this ray.
            let across = Vec3::new(-toward_eye.z, 0.0, toward_eye.x);
            let sideways = seat + across * 0.82;
            world
                .editor_move_object(ball, Vec3f::new(sideways.x, 0.0, sideways.z))
                .unwrap();
            let p = live_food_projection::care_object_center(
                world.entity(ball).unwrap(),
                true,
                &surface,
            );
            assert!((p - origin).dot(forward) < (table - origin).dot(forward));
        }
        assert_eq!(
            god_hand::chime_body_pick_id(&world),
            Some(chime),
            "settled Chime is genuinely pickable"
        );
        let pick = |only, cap| {
            let mut originals = world.object_snapshots();
            if let Some(id) = only {
                originals.retain(|o| o.id == id);
            }
            let frame =
                LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), originals).unwrap();
            pick_live_object_body_with_chime(&frame, true, &surface, &ray, aim, cap)
        };
        let table_entry = pick(Some(chime), Some(chime)).unwrap().0;
        if miss {
            assert!(
                pick(Some(ball), None).is_none(),
                "nearer center alone is not a ray hit"
            );
            assert_eq!(pick(None, Some(chime)).unwrap().1, chime);
            assert!(pick(None, None).is_none());
        } else {
            // Each body must independently hit the *same* ray before comparing
            // them. Do not accidentally pass with a clipped or missing control.
            let peer_entry = pick(Some(ball), None).unwrap().0;
            if matches!(side, ChimeRaySide::Near) {
                assert!(peer_entry + 0.45 < table_entry, "actual foreground entry");
                assert_eq!(
                    pick(None, Some(chime)).unwrap().1,
                    ball,
                    "normal first depth wins"
                );
            } else {
                assert!(table_entry + 0.45 < peer_entry, "Ball is genuinely behind");
                assert_eq!(pick(None, Some(chime)).unwrap().1, chime);
            }
            assert_eq!(
                pick(None, None).unwrap().1,
                ball,
                "without exact capability only Ball participates"
            );
        }
    }

    #[cfg(feature = "qualia-village-review")]
    fn signed_raised_chime_rejects_ungrounded_fixture_intent() {
        let (mut world, terrain, surface, ground) = chime_ray_case_surface();
        let chime = world
            .spawn_toy("player-activity-toy", ground, false)
            .unwrap();
        world.begin_player_hold(chime).unwrap();
        let (x, y, z) = (ground.x, ground.y, ground.z);
        // The supplied Y is intentionally *not* a World placement. A terrain
        // spawn grounds ordinary Ball; only the one authoritative Hand holds a body.
        let ball = world
            .spawn_toy("former-false-foreground", Vec3f::new(x, y + 2.8, z), true)
            .unwrap();
        assert_eq!(world.entity(ball).unwrap().position, ground);
        let lifted = world.entity(chime).unwrap().position;
        assert!((lifted.y - y - 1.3).abs() < 0.001);
        let ray = bevy::math::Ray3d::new(Vec3::new(x, y + 5.0, z), bevy::math::Dir3::NEG_Y);
        let hit = terrain
            .surface()
            .ray_hit(Vec3f::new(x, y + 5.0, z), Vec3f::new(0.0, -1.0, 0.0), 10.0)
            .unwrap();
        let aim = Vec3::new(hit.x, hit.y, hit.z);
        let exact = god_hand::chime_body_pick_id(&world);
        assert_eq!(exact, Some(chime));
        let wrong = Some(WorldEntityId(ball.raw() + 33));
        let mut chime_only = world.object_snapshots();
        chime_only.retain(|o| o.id == chime);
        let isolated =
            LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), chime_only).unwrap();
        assert!(
            pick_live_object_body_with_chime(&isolated, true, &surface, &ray, aim, None).is_none()
        );
        assert!(
            pick_live_object_body_with_chime(&isolated, true, &surface, &ray, aim, wrong).is_none()
        );
        let real =
            LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), world.object_snapshots())
                .unwrap();
        let pick =
            |cap| pick_live_object_body_with_chime(&real, true, &surface, &ray, aim, cap).unwrap();
        let (chime_depth, raised_id, _, _) = pick(exact);
        let (ball_depth, ground_id, _, _) = pick(None);
        assert_eq!((raised_id, ground_id), (chime, ball));
        assert_eq!(pick(wrong).1, ball);
        assert!(
            chime_depth + 1.0 < ball_depth,
            "grounded Ball is actually behind the held Chime"
        );
    }

    #[test]
    fn authoritative_projection_preserves_fractional_xz_motion_and_root_state() {
        let stable_id = WorldEntityId(41);
        let organism_id = OrganismId(7);
        let frame = presentation_frame(
            WorldObjectKind::Agent,
            stable_id,
            Some(organism_id),
            Vec3f::new(1.6, 99.0, -2.6),
        );
        let rotation = Quat::from_rotation_x(0.4);
        let scale = Vec3::new(2.0, 3.0, 4.0);
        let mut transform = Transform {
            translation: Vec3::new(-8.0, 1.75, 9.0),
            rotation,
            scale,
        };

        assert!(project_authoritative_creature_root_transform(
            stable_id,
            organism_id,
            &mut transform,
            &frame,
        ));
        assert_eq!(transform.translation, Vec3::new(1.6, 1.75, -2.6));
        let moved = presentation_frame(
            WorldObjectKind::Agent,
            stable_id,
            Some(organism_id),
            Vec3f::new(1.6, 99.0, -2.5),
        );
        assert!(project_authoritative_creature_root_transform(
            stable_id,
            organism_id,
            &mut transform,
            &moved,
        ));
        assert_eq!(transform.translation, Vec3::new(1.6, 1.75, -2.5));
        assert_eq!(transform.rotation, rotation);
        assert_eq!(transform.scale, scale);
    }

    #[test]
    fn authoritative_projection_ignores_unmatched_ids_and_non_agents() {
        let stable_id = WorldEntityId(41);
        let organism_id = OrganismId(7);
        let original = Transform {
            translation: Vec3::new(4.0, 1.75, 5.0),
            rotation: Quat::from_rotation_z(0.2),
            scale: Vec3::splat(1.5),
        };

        let unmatched_frame = presentation_frame(
            WorldObjectKind::Agent,
            WorldEntityId(42),
            Some(organism_id),
            Vec3f::new(8.0, 0.0, 9.0),
        );
        let mut unmatched_transform = original;
        assert!(!project_authoritative_creature_root_transform(
            stable_id,
            organism_id,
            &mut unmatched_transform,
            &unmatched_frame,
        ));
        assert_eq!(unmatched_transform, original);

        let wrong_identity_frame = presentation_frame(
            WorldObjectKind::Agent,
            stable_id,
            Some(OrganismId(8)),
            Vec3f::new(8.0, 0.0, 9.0),
        );
        let mut wrong_identity_transform = original;
        assert!(!project_authoritative_creature_root_transform(
            stable_id,
            organism_id,
            &mut wrong_identity_transform,
            &wrong_identity_frame,
        ));
        assert_eq!(wrong_identity_transform, original);

        let non_agent_frame = presentation_frame(
            WorldObjectKind::Food,
            stable_id,
            None,
            Vec3f::new(-8.0, 0.0, -9.0),
        );
        let mut non_agent_transform = original;
        assert!(!project_authoritative_creature_root_transform(
            stable_id,
            organism_id,
            &mut non_agent_transform,
            &non_agent_frame,
        ));
        assert_eq!(non_agent_transform, original);
    }
    #[test]
    fn tab_and_shift_tab_cycle_creatures_and_key_n_jumps_to_urgent_needs() {
        use alife_core::{
            BiochemistryState, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity,
        };
        use alife_world::WorldOrganismRecord;

        let mut world = HeadlessScenarioBuilder::new(33)
            .agent("calm", OrganismId(1), Vec3f::ZERO)
            .agent("hungry", OrganismId(2), Vec3f::new(4.0, 0.0, 0.0))
            .agent("tired", OrganismId(3), Vec3f::new(8.0, 0.0, 0.0))
            .build()
            .unwrap();
        let calm_id = world.entity_id("calm").unwrap();
        let hungry_id = world.entity_id("hungry").unwrap();
        let tired_id = world.entity_id("tired").unwrap();

        let genome = CreatureGenome::early_mammal_founder(
            33,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();

        for (label, org_id, hunger, fatigue, energy) in [
            ("calm", OrganismId(1), 0.1, 0.1, 0.9),
            ("hungry", OrganismId(2), 0.92, 0.2, 0.25),
            ("tired", OrganismId(3), 0.2, 0.80, 0.8),
        ] {
            let entity = world.entity_id(label).unwrap();
            let mut chemistry =
                BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
            chemistry.homeostasis.drives.hunger = hunger;
            chemistry.homeostasis.drives.fatigue = fatigue;
            chemistry.body.set_energy(energy).unwrap();
            world
                .register_organism_record(
                    WorldOrganismRecord::new(
                        org_id,
                        entity,
                        genome.clone(),
                        phenotype.clone(),
                        chemistry,
                        Tick::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
        }

        let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();
        let refs: Vec<StableVoxelObjectRef> = [calm_id, hungry_id, tired_id]
            .into_iter()
            .map(|id| {
                let tile = VoxelTileCoord::new(id.raw() as i32, 0);
                StableVoxelObjectRef {
                    kind: StableVoxelRefKind::Creature,
                    stable_id: Some(id),
                    chunk: VoxelChunkCoord::for_tile(16, tile),
                    tile: Some(tile),
                }
            })
            .collect();

        assert_eq!(most_urgent_creature_index(&refs, None, Some(calm_id)), None);
        assert_eq!(
            most_urgent_creature_index(&[], Some(&frame.current), None),
            None
        );
        let mut invalid = frame.current.organism(hungry_id).unwrap().clone();
        invalid.object.consumed = true;
        assert_eq!(status_hud::urgent_need(&invalid), None);
        invalid.object.consumed = false;
        invalid.biochemistry.homeostasis.drives.hunger = f32::NAN;
        invalid.biochemistry.homeostasis.drives.fatigue = f32::NAN;
        invalid.biochemistry.homeostasis.drives.fear = f32::NAN;
        invalid.biochemistry.homeostasis.hormones.sleep_pressure = f32::NAN;
        invalid.biochemistry.body.energy = f32::NAN;
        assert_eq!(status_hud::urgent_need(&invalid), None);

        // KeyN jumps from a comfortable creature to the most distressed one (`hungry`),
        // then cycles across all warning-level creatures (`hungry` <-> `tired`).
        assert_eq!(
            most_urgent_creature_index(&refs, Some(&frame.current), Some(calm_id)),
            Some(1)
        );
        assert_eq!(
            most_urgent_creature_index(&refs, Some(&frame.current), Some(hungry_id)),
            Some(1)
        );
        assert_eq!(
            most_urgent_creature_index(&refs, Some(&frame.current), Some(tired_id)),
            Some(1)
        );

        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.insert_resource(Fvr03ProductionVoxelSelectionResource {
            selected: Some(refs[0]),
            hovered: None,
        });
        app.insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: false,
            target_stable_id: Some(calm_id),
        });
        app.insert_resource(frame);
        for (entity_id, org_id) in [(calm_id, 1), (hungry_id, 2), (tired_id, 3)] {
            app.world_mut().spawn((
                ProductionCreatureAssemblyRoot {
                    stable_id: entity_id,
                    organism_id: OrganismId(org_id),
                    display_only: true,
                },
                Fvr03ProductionVoxelCreatureMarker {
                    stable_id: entity_id,
                    tile: VoxelTileCoord::new(entity_id.raw() as i32, 0),
                },
            ));
        }
        app.add_systems(Update, handle_fvr04_camera_follow_input);

        // `KeyN` jumps to `hungry`.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyN);
        app.world_mut().run_schedule(Update);
        assert_eq!(
            app.world()
                .resource::<Fvr04ProductionCreatureFollowResource>()
                .target_stable_id,
            Some(hungry_id)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // `Tab` advances from `hungry` to `tired`.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        app.world_mut().run_schedule(Update);
        assert_eq!(
            app.world()
                .resource::<Fvr04ProductionCreatureFollowResource>()
                .target_stable_id,
            Some(tired_id)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // `Shift+Tab` cycles back from `tired` to `hungry`.
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::ShiftLeft);
            keys.press(KeyCode::Tab);
        }
        app.world_mut().run_schedule(Update);
        assert_eq!(
            app.world()
                .resource::<Fvr04ProductionCreatureFollowResource>()
                .target_stable_id,
            Some(hungry_id)
        );
    }
}

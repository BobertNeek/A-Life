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
use alife_world::{
    persistence::{CreatureSaveState, GpuRuntimeSaveState, PortableSaveFile},
    CreatureAppearanceGenome, PersistentVoxelWorldSnapshot, ProceduralTerrainMaterial, ProceduralTileCoord,
    ProceduralWorldConfig, StableVoxelObjectRef, StableVoxelRefKind, VoxelChunkCoord, VoxelTileCoord, WorldObjectKind,
    WorldOrganismPresentationRow, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA,
};
use bevy::{
    app::AppExit,
    asset::RenderAssetUsages,
    camera::{OrthographicProjection, ScalingMode},
    ecs::schedule::{IntoScheduleConfigs, SystemSet},
    mesh::Indices,
    prelude::{
        default, AlphaMode, App, Assets, BackgroundColor, ButtonInput, Camera, ChildOf, Children, Color, Commands,
        Component, Cuboid, DetectChanges, DetectChangesMut, DirectionalLight, Entity, EulerRot, GlobalTransform,
        Handle, Image, KeyCode, Local, Mesh, Mesh3d, MeshMaterial3d, MessageReader, MessageWriter, MouseButton, Name,
        Node, ParamSet, PositionType, Projection, Quat, Res, ResMut, Resource, StandardMaterial, Text, TextColor,
        TextFont, Time, Torus, Transform, Update, Val, Vec2, Vec3, Vec3Swizzles, Visibility, Window, With, Without,
        World,
    },
    render::{render_resource::PrimitiveTopology, view::screenshot::Screenshot},
    shape::InfinitePlane3d,
    window::{PrimaryWindow, WindowFocused},
};

use crate::bevy_shell::{LiveBrainPresentationFrame, LiveBrainPresentationFrameResource};
#[cfg(feature = "gpu-runtime")]
use crate::bevy_shell::{
    ProductionCuratedFounderResetCommand, ProductionCuratedFounderResetResultResource,
    ProductionGpuBrainAuthorityResource, ProductionGpuBrainRuntimeResource, ProductionGpuBrainTickScheduleResource,
};
#[cfg(feature = "gpu-runtime")]
use crate::gpu_live_runtime::CuratedFounderResetRuntimePort;
use crate::terrain_mesh::{build_production_terrain_meshes, TerrainMeshBuild};
use crate::{creature_root_pose, grounded_root_height, CreatureVisualBounds, LiveBrainTickSummary};
#[cfg(feature = "gpu-runtime")]
use crate::{ProductionConversationLineageUiState, RuntimePlaybackState};

mod camera_navigation;
#[cfg(feature = "gpu-runtime")]
pub(crate) use camera_navigation::{
    camera_navigation_only_between_ticks, drive_camera_between_ticks, is_camera_only_button, is_camera_only_key,
};
#[cfg(feature = "gpu-runtime")]
pub(crate) use ux_input::{system_chord, try_hud_input_between_ticks};
pub(crate) mod care_dock;
pub(crate) mod classical_soundtrack;
mod creature_grounding;
#[cfg(feature = "gpu-runtime")]
mod field_signs;
mod god_hand;
mod hud_skin;
#[cfg(feature = "production-voxel-frontend")]
mod shaper;
/// The Studio has its own camera and the Kiln has its own full-screen controls.
/// Blocking island input alone does not hide Bevy UI on the active camera.
fn station_open(_world: &World) -> bool {
    #[cfg(feature = "production-voxel-frontend")]
    {
        _world.get_resource::<hearthling::ferracotta::kiln::Kiln>().is_some_and(|w| w.active())
            || _world.get_resource::<bevy_ferracotta::StudioSession>().is_some_and(|s| s.is_open())
    }
    #[cfg(not(feature = "production-voxel-frontend"))]
    false
}

pub(crate) fn station_or_shaper_open(world: &World) -> bool {
    #[cfg(feature = "production-voxel-frontend")]
    if world.get_resource::<shaper::Tray>().is_some_and(|t| t.active()) {
        return true;
    }
    station_open(world)
}

fn ordinary_world_input(world: &World) -> bool {
    #[cfg(feature = "production-voxel-frontend")]
    if world.get_resource::<shaper::Tray>().is_some_and(|t| t.captured()) {
        return false;
    }
    !station_open(world)
}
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
#[cfg(all(test, feature = "production-voxel-frontend"))]
mod rig_review;
pub(crate) mod sanctuary_audio;
pub(crate) mod sanctuary_ink;
mod save_feedback;
pub(crate) mod settings_runtime;
#[cfg(feature = "gpu-runtime")]
pub(crate) mod spatial_audio;
pub(crate) mod status_hud;
mod terrain_water;
#[cfg(any(feature = "gpu-runtime", test))]
mod toy_play;
pub(crate) mod ui_kit;
mod ux_input;
#[cfg(feature = "gpu-runtime")]
mod wildlife;

use crate::{
    creature_visual_snapshot_from_parts_with_appearance,
    production_terrain::{ProductionTerrainSample, ProductionTerrainSampleMap},
    production_voxel_save_with_population,
    terrain_dressing::{
        create_terrain_dressing_library, plan_production_terrain_dressing, ProductionTerrainDressingSpawn,
        TerrainDressingLibrary, TerrainDressingTile,
    },
    terrain_lighting::{
        production_camera_extent, production_camera_transform, production_follow_camera_transform,
        production_shadow_cascade_count, production_shadow_maximum_distance, spawn_production_terrain_camera,
        PRODUCTION_SHADOW_MINIMUM_DISTANCE,
    },
    terrain_materials::{create_production_terrain_material_library, TerrainMaterialLibrary},
    terrain_water::install_animated_water_material,
    CreatureAnimationState, CreatureExpressionState, CreatureVisualSnapshot, Fvr05ProductionInspectorTab,
    Fvr05ProductionOverlayKind, Fvr05ProductionUxSettings, Fvr11ProductionTerrainLayer,
    Fvr11ProductionTerrainSceneResource, Fvr11TerrainSurfaceRole, GameAppShellError, ProductionFrontendProfileBudget,
    ProductionFrontendProfileId, ProductionSaveMetadata, ProductionVoxelLaunchSummary,
    FVR11_PRODUCTION_TERRAIN_VISUAL_VERSION, PRODUCTION_VOXEL_RENDERER_PROFILE,
};
pub(crate) use live_creature_projection::project_live_world_to_fvr04_creature_roots;
#[cfg(feature = "gpu-runtime")]
use performance_receipt::write_phase31_performance_receipt;
#[cfg(feature = "gpu-runtime")]
use phase31_performance_health::validate_phase31_performance_authority;
#[cfg(feature = "gpu-runtime")]
use phase31_slow_frame_ranking::{retain_ranked_slow_frame, RankedSlowFrame, PHASE31_SLOW_FRAME_THRESHOLD_NS};
use ui_kit::{set_text_if_changed, set_vis_if_changed, UiPointer};
use ux_input::handle_fvr05_production_ux_input;

pub(crate) fn set_input_focus(focus: &mut bevy::input_focus::InputFocus, target: Option<Entity>) {
    if focus.get() != target {
        match target {
            Some(entity) => focus.set(entity, bevy::input_focus::FocusCause::Navigated),
            None => focus.clear(),
        }
    }
}

/// Bevy creates a StandardMaterial under the /std sublabel of each glTF material.
/// Keep the handles alive for variants that are not attached to the default scene.
#[derive(bevy::ecs::system::SystemParam)]
struct GltfMaterials<'w, 's> {
    server: Option<Res<'w, bevy::asset::AssetServer>>,
    handles:
        Local<'s, std::collections::HashMap<bevy::asset::AssetId<bevy::gltf::GltfMaterial>, Handle<StandardMaterial>>>,
}

impl GltfMaterials<'_, '_> {
    fn standard(&mut self, material: &Handle<bevy::gltf::GltfMaterial>) -> &Handle<StandardMaterial> {
        self.handles.entry(material.id()).or_insert_with(|| {
            // A default handle is a placeholder with no file or sublabel to load.
            if *material == Handle::default() {
                return Handle::default();
            }
            let path = material.path().expect("loaded glTF material");
            let label = path.label().expect("glTF material label");
            self.server.as_ref().expect("glTF asset server").load(path.clone().with_label(format!("{label}/std")))
        })
    }
}

pub const FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA: &str = "alife.fvr03.production_voxel_renderer.v3";
pub const FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION: u16 = 3;
pub const FVR03_PERFORMANCE_ARTIFACT_DIR: &str = "target/artifacts/fvr03";
pub const FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA: &str = "alife.fvr04.production_creature_renderer.v1";
pub const FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA_VERSION: u16 = 1;
pub const FVR10_RENDERER_BACKEND_ID: &str = "fvr10-layered-grid-terrain+modular-heritable-creatures";
pub const FVR10_VISIBLE_SURFACE_VARIATION_VERSION: &str = "fvr10-visible-surface-variation-v1";
pub const FVR10_CUTE_BIPED_VISUAL_PROFILE: &str = "approved-hearthling-skinned-v2";
pub const FVR10_CUTE_BIPED_MATERIAL_VERSION: &str = "approved-blender-vertex-color-v2";

const QUALIA_VILLAGE_REVIEW: bool = cfg!(feature = "qualia-village-review");
const _: () = assert!(
    QUALIA_VILLAGE_REVIEW == alife_world::orchard::ORCHARD_COURT_REVIEW,
    "select qualia-village-review through alife_game_app so the safe input and World agree"
);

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
        !matches!(self, Self::Creature | Self::Selection)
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
            alpha_mode: if self.rgba[3] < 1.0 { AlphaMode::Blend } else { AlphaMode::Opaque },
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
        use ProductionFrontendProfileId::*;
        let budget = profile_id.budget();
        let draw_radius_chunks = budget.chunk_activation_radius;
        let resident_chunk_budget = budget.active_chunk_cap;
        let (tile_stride, production_dressing_cap, production_vfx_marker_cap, remesh_budget_chunks_per_frame) =
            match profile_id {
                MinimumSettings30x30 => (2, 64, 32, 4),
                MinSpecComfort1080p => (2, 224, 96, 8),
                Balanced1080p => (2, 288, 192, 12),
                HighSpecScaleUp => (2, 384, 320, 24),
                ResearchScale => (4, 160, 128, 8),
            };
        let visible_chunks = (usize::from(draw_radius_chunks) * 2 + 1).pow(2).min(usize::from(resident_chunk_budget));
        let sampled_per_chunk = usize::from(budget.chunk_tile_size).div_ceil(usize::from(tile_stride)).pow(2);
        Self {
            profile_id,
            target_fps: budget.target_fps,
            max_population: budget.maximum_profile_population,
            draw_radius_chunks,
            hot_radius_chunks: draw_radius_chunks.clamp(1, 3),
            resident_chunk_budget,
            tile_stride,
            estimated_tile_budget: visible_chunks.saturating_mul(sampled_per_chunk),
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
        use Fvr03ProductionVoxelMaterialKind::*;
        type MaterialSpec = (Fvr03ProductionVoxelMaterialKind, [f32; 4], f32, &'static str, &'static str, &'static str);
        const SPEC: &[MaterialSpec] = &[
            (
                SafeGrass,
                [0.18, 0.38, 0.20, 1.0],
                0.92,
                "grass-moss-top",
                "dirt-rooted-side",
                "fvr10-grass-moss-temperate-vertex-face",
            ),
            (
                Soil,
                [0.33, 0.25, 0.17, 1.0],
                0.96,
                "soil-loam-variegated",
                "soil-clay-side",
                "fvr10-soil-loam-warm-vertex-face",
            ),
            (
                Resource,
                [0.22, 0.46, 0.29, 1.0],
                0.74,
                "clover-food-leaf",
                "herb-root-side",
                "fvr10-resource-clover-vertex-face",
            ),
            (
                Hazard,
                [0.38, 0.16, 0.18, 1.0],
                0.72,
                "thorn-fungal-warning-top",
                "thorn-dirt-side",
                "fvr10-hazard-thorn-fungal-vertex-face",
            ),
            (
                Decay,
                [0.21, 0.16, 0.13, 1.0],
                0.88,
                "leaf-rot-duff-top",
                "dark-humus-side",
                "fvr10-decay-leaf-rot-vertex-face",
            ),
            (
                Stone,
                [0.40, 0.42, 0.38, 1.0],
                0.98,
                "lichen-rock-top",
                "fractured-stone-side",
                "fvr10-stone-lichen-vertex-face",
            ),
            (
                Water,
                [0.12, 0.25, 0.32, 0.82],
                0.34,
                "wet-reed-water-top",
                "dark-wet-bank-side",
                "fvr10-water-reed-bank-vertex-face",
            ),
            (
                Sand,
                [0.53, 0.47, 0.31, 1.0],
                0.90,
                "dry-sand-ripple-top",
                "dry-soil-side",
                "fvr10-sand-dry-soil-vertex-face",
            ),
            (
                Creature,
                [0.74, 0.62, 0.42, 1.0],
                0.66,
                "soft-biped-fur-top",
                "soft-biped-fur-side",
                "fvr10-creature-soft-biped",
            ),
            (
                Selection,
                [1.0, 0.86, 0.18, 0.90],
                0.48,
                "selection-hover-ring",
                "selection-hover-edge",
                "fvr10-selection-hover",
            ),
        ];
        SPEC.iter()
            .map(|&(kind, rgba, roughness, top_texture, side_texture, natural_variation_seed)| {
                Fvr03ProductionVoxelMaterialEntry {
                    kind,
                    label: kind.label(),
                    rgba,
                    roughness,
                    top_texture,
                    side_texture,
                    natural_variation_seed,
                    debug_primary_color: false,
                }
            })
            .collect()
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
        use ProductionFrontendProfileId::*;
        let budget = profile_id.budget();
        let lod = match (profile_id, requested_population) {
            (MinimumSettings30x30 | MinSpecComfort1080p, _) => Fvr04CreatureLod::CompactVoxel,
            (_, p) if p >= 250 => Fvr04CreatureLod::ImpostorVoxel,
            (_, p) if p >= 100 => Fvr04CreatureLod::CompactVoxel,
            _ => Fvr04CreatureLod::FullVoxel,
        };
        let max_world_labels = match profile_id {
            MinimumSettings30x30 => 2,
            MinSpecComfort1080p | ResearchScale => 4,
            Balanced1080p => 8,
            HighSpecScaleUp => 12,
        };
        Self {
            profile_id,
            requested_population,
            max_visible_creatures: budget.maximum_profile_population,
            lod,
            selected_hover_label_only: matches!(profile_id, MinimumSettings30x30 | MinSpecComfort1080p | ResearchScale),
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
    pub stable_id: WorldEntityId,
    pub organism_id: OrganismId,
    pub display_label: String,
    pub brain_class_id: Option<u16>,
    pub brain_neuron_count: Option<u32>,
    pub hunger: f32,
    pub body_energy: Option<f32>,
    pub praise_signal: f32,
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
    pub fn sample_for_stable_id(&self, stable_id: WorldEntityId) -> Option<&Fvr04CreatureExpressionSample> {
        self.stable_lookup_by_raw_id.get(&stable_id.raw()).and_then(|&i| self.expression_buffer.get(i))
    }

    pub fn panel_text(&self, selection: Option<StableVoxelObjectRef>) -> String {
        let Some(sel) = selection else { return "Creature\nselection: none".into() };
        if sel.kind != StableVoxelRefKind::Creature {
            return "Creature\nselection: terrain".into();
        }
        let Some(id) = sel.stable_id else { return "Creature\nselection: missing stable id".into() };
        let Some(s) = self.sample_for_stable_id(id) else {
            return format!("Creature\nstable: {}\nstate: unavailable", id.raw());
        };
        format!(
            "Creature {}\norg: {}\nPRESENTATION METADATA (launch/save)\nexpression/body: {} / {}\nhunger {:.2} fatigue {:.2} fear {:.2}\ndopamine {:.2} cortisol {:.2} repro {:.2}\nsleep {:.2} social {:.2}",
            s.stable_id.raw(), s.organism_id.raw(), s.expression.label(), s.animation.label(),
            s.hunger, s.fatigue, s.fear, s.dopamine, s.cortisol, s.reproductive_drive, s.sleep_pressure, s.social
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
    pub fn selection_position(&self, stable_id: WorldEntityId) -> Option<Vec3> {
        self.selection_positions_by_raw_id.get(&stable_id.raw()).copied()
    }
    pub fn contains_tile(&self, tile: VoxelTileCoord) -> bool {
        self.visible_tiles.contains(&tile) || self.visible_chunks.contains(&VoxelChunkCoord::for_tile(16, tile))
    }
    pub fn contains_chunk(&self, chunk: VoxelChunkCoord) -> bool {
        self.visible_chunks.contains(&chunk)
    }
    pub fn selection_label(&self, s: &StableVoxelObjectRef) -> String {
        let kind = match s.kind {
            StableVoxelRefKind::Chunk => "chunk",
            StableVoxelRefKind::Tile => "tile",
            StableVoxelRefKind::Creature => "creature",
            StableVoxelRefKind::Resource => "resource",
            StableVoxelRefKind::Hazard => "hazard",
        };
        let tile = s.tile.map_or_else(|| "tile none".into(), |t| format!("tile x={} z={}", t.x, t.z));
        format!("stable {kind} chunk x={} z={} {tile}", s.chunk.x, s.chunk.z)
    }
    fn tile_from_world_position(&self, pos: Vec3) -> Option<VoxelTileCoord> {
        let tile = VoxelTileCoord::new(pos.x.floor() as i32, pos.z.floor() as i32);
        self.contains_tile(tile).then_some(tile)
    }
    fn selectable_ref_at_tile(&self, tile: VoxelTileCoord) -> StableVoxelObjectRef {
        self.creature_refs_by_tile.get(&tile).copied().unwrap_or(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        })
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
        let Some(t) = selection.and_then(|s| s.tile).and_then(|t| self.tile_summaries_by_tile.get(&t)) else {
            return "Tile\nselection: none".into();
        };
        format!(
            "Tile\nx={} z={} | chunk {}:{}\nmaterial: {}\nheight {:.2}\nresource {:.2} | hazard {:.2}\nstable ref: {}",
            t.tile.x,
            t.tile.z,
            t.chunk.x,
            t.chunk.z,
            t.material.label(),
            t.height_units,
            t.resource_bias,
            t.hazard_pressure,
            self.selection_label(&t.stable_ref)
        )
    }
    fn world_panel_text(&self) -> String {
        let mats = self.material_counts.iter().map(|(k, c)| format!("{}={c}", k.label())).collect::<Vec<_>>().join(" ");
        format!(
            "World / Ecology\nstartup chunks visible {} resident {} dirty {}\nstartup tiles sampled {} | live creatures {}\nstartup mesher {} | quads {} | face reduction {:.2}x | configured remesh budget {}/frame, snapshot dirty {} estimated cached {} deferred {}\nmaterial atlas {}\nresource avg {:.2} | hazard avg {:.2}\nmaterials {mats}\nproduction polish: dressing {} vfx {} gpu_emitters {} budget {} display_only {}\ncore authority: world/action legality only",
            self.visible_chunk_count, self.resident_chunk_count, self.dirty_chunk_count,
            self.tile_mesh_count, self.creature_render_count, self.mesh_stats.mode.label(),
            self.mesh_stats.emitted_quads, self.mesh_stats.face_reduction_ratio,
            self.mesh_stats.remesh_budget_chunks_per_frame, self.mesh_stats.dirty_chunks,
            self.mesh_stats.cached_chunks, self.mesh_stats.skipped_chunks, self.mesh_stats.material_palette_version,
            self.average_resource_bias, self.average_hazard_pressure, self.production_dressing_count,
            self.production_vfx_marker_count, self.production_gpu_vfx_emitter_count,
            self.production_vfx_budget_state, self.production_visuals_display_only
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
    pub target_stable_id: Option<WorldEntityId>,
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

#[cfg(feature = "gpu-runtime")]
const PHASE31_PERFORMANCE_SCHEMA: &str = "alife.phase31.performance-baseline.v4";
#[cfg(feature = "gpu-runtime")]
const PHASE31_PERFORMANCE_SCHEMA_VERSION: u16 = 4;
#[cfg(feature = "gpu-runtime")]
const PHASE31_WARMUP_DURATION: Duration = Duration::from_secs(5);
#[cfg(feature = "gpu-runtime")]
const PHASE31_MEASUREMENT_DURATION: Duration = Duration::from_secs(60);
#[cfg(feature = "gpu-runtime")]
const PHASE31_BENCHMARK_DRAIN_TIMEOUT: Duration = Duration::from_secs(600);
#[cfg(feature = "gpu-runtime")]
const PHASE31_BENCHMARK_DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(50);
#[cfg(feature = "gpu-runtime")]
const PHASE31_PERSISTENCE_DRAIN_TIMEOUT: Duration = Duration::from_secs(20);
#[cfg(feature = "gpu-runtime")]
const PHASE31_PERFORMANCE_ARTIFACT_DIR: &str = "target/artifacts/phase31-performance";
#[cfg(feature = "gpu-runtime")]
const QUALIA_RENDER_PAID_DECISIONS_PER_STAGE: u64 = 4_096;

#[cfg(feature = "gpu-runtime")]
fn phase31_measurement_duration() -> Duration {
    std::env::var("ALIFE_PHASE31_MEASUREMENT_SECONDS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|s| (60..=600).contains(s))
        .map_or(PHASE31_MEASUREMENT_DURATION, Duration::from_secs)
}

#[cfg(feature = "gpu-runtime")]
fn phase31_lives(runtime: &crate::GpuLiveBrainRuntime) -> Vec<alife_core::PassiveLifeStatistics> {
    runtime
        .world()
        .organism_registry()
        .iter()
        .filter(|r| r.lifecycle().is_alive())
        .filter_map(|r| runtime.passive_life_statistics(r.organism_id()).cloned())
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
            profile: summary.profile_id.label().into(),
            population: summary.effective_population,
            resolution: [summary.resolution.0, summary.resolution.1],
            backend: summary.diagnostics.selected_backend.clone(),
            adapter: summary.diagnostics.adapter_name.clone().unwrap_or_else(|| "unavailable".into()),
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
        self.measurement_started_at.is_some_and(|s| {
            s.elapsed() < self.measurement_duration && self.artifact_path.is_none() && self.write_error.is_none()
        })
    }
    pub(crate) fn draining(&self) -> bool {
        self.measurement_started_at.is_some_and(|s| {
            s.elapsed() >= self.measurement_duration && self.artifact_path.is_none() && self.write_error.is_none()
        })
    }
    fn take_stage_elapsed_ns(&mut self) -> u64 {
        let now = Instant::now();
        self.stage_mark.replace(now).map_or(0, |s| u64::try_from(now.duration_since(s).as_nanos()).unwrap_or(u64::MAX))
    }
    pub(crate) fn record_gpu_sample(&mut self, sample: alife_gpu_backend::GpuNeuralTimingSample) {
        if self.measuring() {
            self.gpu_samples.push(sample);
        }
    }
    pub(crate) fn record_completed_tick(&mut self, elapsed: Duration, runtime: &crate::GpuLiveBrainRuntime) {
        self.completed_tick_ns.push(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
        let end_tick = runtime.world().tick().raw();
        let work = runtime.last_activity_work_receipts();
        let paid = work.len() as u64;
        let visits: u64 = work.iter().map(|r| r.counters.synapse_ops).sum();
        self.active_synapse_visits = self.active_synapse_visits.saturating_add(visits);
        if self.paid_work_stages.last().is_none_or(|s| s.paid_decisions + paid > QUALIA_RENDER_PAID_DECISIONS_PER_STAGE)
        {
            self.paid_work_stages.push(Phase31PaidWorkStage {
                opening_tick: end_tick.saturating_sub(1),
                end_tick,
                paid_decisions: 0,
                active_synapse_visits: 0,
            });
        }
        if let Some(s) = self.paid_work_stages.last_mut() {
            s.end_tick = end_tick;
            s.paid_decisions += paid;
            s.active_synapse_visits = s.active_synapse_visits.saturating_add(visits);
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
                .filter(|w| w.source_kind == alife_core::UtteranceSourceKind::Teacher)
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
    pub stable_id: WorldEntityId,
    pub tile: VoxelTileCoord,
}
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr04ProductionCreatureVisualMarker {
    pub stable_id: WorldEntityId,
    pub organism_id: OrganismId,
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
    pub stable_id: WorldEntityId,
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
    pub stable_id: WorldEntityId,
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
        if matches!(self, Self::DangerHazardParticles) {
            0.16
        } else {
            0.08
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
    pub stable_id: Option<WorldEntityId>,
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
    pub stable_id: Option<WorldEntityId>,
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
    returning_village: Option<std::sync::Arc<alife_world::Village>>,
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
    selected: Option<StableVoxelObjectRef>,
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
    stable_id: Option<WorldEntityId>,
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
            false
        } else {
            self.pending = true;
            true
        }
    }
    fn take(&mut self) -> bool {
        std::mem::replace(&mut self.pending, false)
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fvr07VfxSpawn {
    kind: Fvr07ProductionVfxKind,
    tile: Option<VoxelTileCoord>,
    stable_id: Option<WorldEntityId>,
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
    pub animation_speed: f32,
    pub debug_mode: bool,
    pub show_help: bool,
    pub ui_settings_path: PathBuf,
    pub source_save_path: PathBuf,
    pub asset_root: PathBuf,
    pub shared_asset_root: PathBuf,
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
    // Persist player intent, not a pause imposed by a temporary overlay.
    menu_saved_pause: Option<bool>,
    focus_suspended: bool,
    profile_recovery_pending: bool,
    pending_food_move: Option<WorldEntityId>,
    #[cfg(feature = "gpu-runtime")]
    last_manual_checkpoint_status: Option<crate::GpuManualCheckpointStatus>,
    // The runtime can still be publishing an older request when the next Save fails locally.
    #[cfg(feature = "gpu-runtime")]
    manual_save_rejected: bool,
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
        let mut last_action = "Ready: production voxel world loaded from validated save".to_owned();
        if let Some(notice) = &summary.ui_settings_load_error {
            last_action.push('\n');
            last_action.push_str(notice);
        }
        Self {
            settings,
            animation_speed: 0.0,
            debug_mode: summary.developer_overlay,
            show_help: false,
            ui_settings_path: summary.ui_settings_path.clone(),
            source_save_path: summary.save_path.clone(),
            asset_root: summary.asset_root.clone(),
            shared_asset_root: summary.shared_asset_root.clone(),
            profile_id: summary.profile_id,
            profile_budget: summary.profile_budget,
            population: summary.effective_population,
            resolution: summary.resolution,
            save_metadata: summary.save_metadata.clone(),
            selected_backend: summary.diagnostics.selected_backend.clone(),
            adapter_name: summary.diagnostics.adapter_name.clone().unwrap_or_else(|| "unavailable".into()),
            backend_api: summary.diagnostics.backend_api.clone().unwrap_or_else(|| "unknown".into()),
            graphics_backend: summary.diagnostics.graphics_backend.clone(),
            unavailable_reason: summary.diagnostics.unavailable_reason.clone().unwrap_or_else(|| "None".into()),
            renderer_profile: summary.renderer_profile.clone(),
            state_trace: summary.state_labels().join(">"),
            gpu_runtime_state: summary.gpu_runtime_state.clone(),
            last_action,
            last_error: None,
            menu_saved_pause: None,
            focus_suspended: false,
            profile_recovery_pending: summary.ui_settings_load_error.is_some(),
            pending_food_move: None,
            #[cfg(feature = "gpu-runtime")]
            last_manual_checkpoint_status: None,
            #[cfg(feature = "gpu-runtime")]
            manual_save_rejected: false,
        }
    }

    pub(in crate::production_voxel_renderer) fn fallback_asset_root(&self) -> &Path {
        if self.shared_asset_root.as_os_str().is_empty() {
            &self.asset_root
        } else {
            &self.shared_asset_root
        }
    }

    fn active_overlay(&self, kind: Fvr05ProductionOverlayKind) -> bool {
        self.debug_mode && self.settings.show_overlays && self.settings.enabled_overlays.contains(&kind)
    }

    fn toggle_overlay(&mut self, kind: Fvr05ProductionOverlayKind) {
        if let Some(i) = self.settings.enabled_overlays.iter().position(|o| *o == kind) {
            self.settings.enabled_overlays.remove(i);
            self.last_action = format!("Overlay hidden: {}", kind.label());
        } else {
            self.settings.enabled_overlays.push(kind);
            self.settings.enabled_overlays.sort();
            self.last_action = format!("Overlay shown: {}", kind.label());
        }
    }

    fn update_selection_snapshot(&mut self, selection: Option<StableVoxelObjectRef>, follow_enabled: bool) {
        self.settings.selected_stable_id = selection.and_then(|s| s.stable_id.map(WorldEntityId::raw));
        self.settings.follow_selection = follow_enabled;
    }

    fn write_runtime_save(&mut self, create_world: bool) {
        let target_path = PathBuf::from(if create_world {
            &self.settings.created_world_save_path
        } else {
            &self.settings.runtime_save_path
        });
        let result = (|| -> Result<PathBuf, GameAppShellError> {
            let save = PortableSaveFile::from_json_file(&self.source_save_path)?;
            let prod = production_voxel_save_with_population(save, &self.asset_root, self.profile_id, self.population)?
                .with_gpu_runtime_state(self.gpu_runtime_state.clone())?;
            if let Some(p) = target_path.parent() {
                fs::create_dir_all(p)?;
            }
            prod.to_json_file(&target_path)?;
            Ok(target_path)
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
                self.last_action = "Save failed".into();
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn write_gpu_runtime_save(&mut self, create_world: bool, runtime: &mut crate::GpuLiveBrainRuntime) {
        let target = PathBuf::from(if create_world {
            &self.settings.created_world_save_path
        } else {
            &self.settings.runtime_save_path
        });
        match runtime.request_manual_checkpoint(target.clone()) {
            Ok(_) => {
                self.manual_save_rejected = false;
                self.last_error = None;
                self.last_action = if create_world {
                    format!("Queued exact GPU world save: {}", target.display())
                } else {
                    format!("Queued exact GPU runtime save: {}", target.display())
                };
            }
            Err(error) => {
                self.manual_save_rejected = true;
                self.last_error = Some(error.to_string());
                self.last_action = "GPU checkpoint save failed; prior save retained".into();
            }
        }
        self.last_manual_checkpoint_status = Some(runtime.manual_checkpoint_status().clone());
    }

    #[cfg(feature = "gpu-runtime")]
    fn poll_gpu_runtime_save_status(
        &mut self,
        status: &crate::GpuManualCheckpointStatus,
    ) -> save_feedback::SaveStatusTransition {
        if self.last_manual_checkpoint_status.as_ref() == Some(status) {
            return save_feedback::SaveStatusTransition::None;
        }
        let transition = self.observe_gpu_runtime_save_status(status);
        self.last_manual_checkpoint_status = Some(status.clone());
        transition
    }

    #[cfg(feature = "gpu-runtime")]
    fn observe_gpu_runtime_save_status(
        &mut self,
        status: &crate::GpuManualCheckpointStatus,
    ) -> save_feedback::SaveStatusTransition {
        match status {
            crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick } => {
                self.gpu_runtime_state.last_safe_checkpoint.world_tick = *checkpoint_tick;
                self.gpu_runtime_state.last_safe_checkpoint.checkpoint_label =
                    format!("{}:GpuAuthoritative:checkpoint-tick={}", self.profile_id.label(), checkpoint_tick.raw());
                // Record what reached disk without reporting the newer edit as saved.
                if self.manual_save_rejected {
                    return save_feedback::SaveStatusTransition::None;
                }
                self.last_error = None;
                self.last_action = format!("Saved exact GPU checkpoint asynchronously: {}", destination.display());
                save_feedback::SaveStatusTransition::Complete
            }
            crate::GpuManualCheckpointStatus::Failed { destination, message } => {
                self.last_error = Some(message.clone());
                self.last_action =
                    format!("GPU checkpoint save failed; prior save retained: {}", destination.display());
                save_feedback::SaveStatusTransition::Failed
            }
            // The runtime can requeue an older request at a new tick after
            // flushing a sleep journal. Only submission can acknowledge Retry.
            crate::GpuManualCheckpointStatus::Queued { .. } if self.manual_save_rejected => {
                save_feedback::SaveStatusTransition::None
            }
            crate::GpuManualCheckpointStatus::Queued { .. } => save_feedback::SaveStatusTransition::Pending,
            crate::GpuManualCheckpointStatus::Idle => save_feedback::SaveStatusTransition::None,
        }
    }

    fn write_profile(&mut self, cleared_save: Option<&str>) -> Result<(), GameAppShellError> {
        let displayed = self.settings.paused;
        self.settings.paused = self.menu_saved_pause.unwrap_or(displayed && !self.focus_suspended);
        let result = self.settings.write_profile(&self.ui_settings_path, cleared_save);
        self.settings.paused = displayed;
        result?;
        self.profile_recovery_pending = false;
        Ok(())
    }

    fn persist_ui_settings(&mut self) {
        match self.write_profile(None) {
            Ok(()) => {
                self.last_error = None;
                self.last_action = format!("Saved UX settings: {}", self.ui_settings_path.display());
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                self.last_action = "UX settings save failed".into();
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    pub(crate) fn recover_speech_bindings(&mut self) -> Result<(), GameAppShellError> {
        // Check before allocating a new alias, even if no Save has happened yet.
        if self.profile_recovery_pending {
            self.settings.recover_speech_bindings(&self.ui_settings_path)?;
            self.profile_recovery_pending = false;
        }
        Ok(())
    }

    #[cfg(feature = "gpu-runtime")]
    pub(crate) fn persist_speech_word_bindings(&mut self, save_id: &str, bindings: &[alife_core::SurfaceTokenBinding]) {
        if save_id.trim().is_empty() || crate::speech_presentation::validate_persisted_novel_bindings(bindings).is_err()
        {
            return;
        }
        let changed = if bindings.is_empty() {
            self.settings.speech_word_bindings_by_save.remove(save_id).is_some()
        } else if self.settings.speech_word_bindings_by_save.get(save_id).is_some_and(|p| p.as_slice() == bindings) {
            false
        } else {
            self.settings.speech_word_bindings_by_save.insert(save_id.to_string(), bindings.to_vec());
            true
        };
        if changed && !self.ui_settings_path.as_os_str().is_empty() {
            if let Err(error) = self.write_profile(bindings.is_empty().then_some(save_id)) {
                self.last_error = Some(error.to_string());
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
        .get_non_send_mut::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| r.runtime.archive_birth_manifest(organism_id))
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
fn despawn_production_entity_hierarchy(world: &mut World, entity: Entity) {
    let children: Vec<_> = world.get::<Children>(entity).map(|c| c.iter().copied().collect()).unwrap_or_default();
    for child in children {
        despawn_production_entity_hierarchy(world, child);
    }
    let _ = world.despawn(entity);
}

#[cfg(feature = "gpu-runtime")]
fn despawn_fvr04_runtime_scene(world: &mut World) {
    #[cfg(feature = "production-voxel-frontend")]
    hearthling::ferracotta::clear_scene_cache(world);
    let roots: Vec<_> = world.query_filtered::<Entity, With<Fvr04ProductionRuntimeSceneRoot>>().iter(world).collect();
    for root in roots {
        if let Some(mut map) = world.get_resource_mut::<BevyEntityMap>() {
            map.remove_by_entity(root);
        }
        despawn_production_entity_hierarchy(world, root);
    }
    for mut vis in world.query_filtered::<&mut Visibility, With<Fvr04ProductionCreatureWorldLabel>>().iter_mut(world) {
        set_vis_if_changed(&mut vis, false);
    }
}

#[cfg(feature = "gpu-runtime")]
fn clear_production_load_focus(world: &mut World, arrival: Option<camera_navigation::Arrival>) {
    world.remove_resource::<camera_navigation::ReturnField>();
    spatial_audio::reset_after_load(world);
    if let Some(mut glide) = world.get_resource_mut::<menu::island_map::Glide>() {
        glide.cancel();
    }
    god_hand::clear_chime_hand_on_load(world);
    #[cfg(feature = "production-voxel-frontend")]
    if world.contains_resource::<shaper::Tray>() {
        world.insert_resource(shaper::Tray::default());
    }
    if let Some(mut s) = world.get_resource_mut::<Fvr03ProductionVoxelSelectionResource>() {
        s.hovered = None;
        s.selected = None;
    }
    if let Some(mut f) = world.get_resource_mut::<Fvr04ProductionCreatureFollowResource>() {
        f.enabled = false;
        f.target_stable_id = None;
    }
    if let Some(mut u) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
        u.settings.selected_stable_id = None;
        u.settings.follow_selection = false;
        u.pending_food_move = None;
    }
    if let Some(profile_id) = world.get_resource::<Fvr03ProductionVoxelSceneResource>().map(|s| s.profile_id) {
        let extent = production_camera_extent(profile_id);
        let distance = world
            .get_resource::<settings_runtime::PlayerSettingsState>()
            .map_or(1.0, |state| state.live_preview().gameplay.default_camera_distance.scale_factor());
        let mut cams = world.query_filtered::<(&mut Transform, &mut Projection, &Fvr03ProductionVoxelCamera), Without<ProductionCreatureAssemblyRoot>>();
        for (mut tf, mut proj, cam) in cams.iter_mut(world) {
            if let Some(target) = &arrival {
                let _ = target.frame(&mut tf, &mut proj, cam.mode, extent, distance);
                continue;
            }
            *tf = production_camera_transform(cam.mode, extent);
            if let Projection::Orthographic(o) = &mut *proj {
                o.scaling_mode = ScalingMode::FixedVertical { viewport_height: extent };
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn report_production_runtime_load_failure(world: &mut World, message: String) {
    if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
        ux.last_error = Some(message);
        ux.last_action = "Load failed; current world left unchanged".into();
    }
}

#[cfg(feature = "gpu-runtime")]
fn ensure_regular_save_pointer(path: &Path) -> Result<(), GameAppShellError> {
    let md = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    let reparse = {
        use std::os::windows::fs::MetadataExt;
        md.file_attributes() & 0x400 != 0
    };
    #[cfg(not(windows))]
    let reparse = false;
    if reparse || md.file_type().is_symlink() || !md.is_file() {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "Saved world pointer must be a regular file".into(),
        });
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
fn is_cross_world_load(explicit_slot: bool, save_path: &Path, active_runtime_save_path: &str) -> bool {
    explicit_slot
        && !crate::production_voxel_frontend::same_path_identity(save_path, Path::new(active_runtime_save_path))
}

#[cfg(feature = "gpu-runtime")]
fn apply_production_runtime_load(world: &mut World) {
    if !world.get_resource_mut::<ProductionRuntimeLoadRequest>().is_some_and(|mut r| r.take()) {
        return;
    }
    let available = menu::load_application_available(world);
    if !world.get_resource_mut::<menu::MenuState>().is_some_and(|mut m| m.begin_load_application(available)) {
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
                message: "FVR05 UX resource missing during runtime load".into(),
            })?
            .clone();
        let selection = world.get_resource::<menu::MenuState>().and_then(|m| m.slot_to_load.clone());
        let save_path = selection
            .as_ref()
            .map_or_else(|| PathBuf::from(&current_ux.settings.runtime_save_path), |target| target.path.clone());
        let explicit_slot = selection.is_some();
        let resolved_asset_root = crate::resolve_save_asset_root(&save_path, current_ux.fallback_asset_root());
        let (worker_path, asset_root) = (save_path.clone(), resolved_asset_root.clone());
        let (durable, loaded) = crate::bevy_shell::run_authoritative_command(world, move |_| {
            ensure_regular_save_pointer(&worker_path)?;
            let (durable, loaded) = crate::GpuDurableSaveManifest::open_loaded(worker_path, asset_root)?;
            durable.published_journal_len(&loaded)?;
            crate::GpuLiveBrainRuntime::verify_load_generation(
                &loaded,
                selection.as_ref().map(|target| &target.digest),
            )?;
            Ok((durable, loaded))
        })?;
        // Both quick loads and slot loads can follow a birth or a retirement.
        // The checkpoint owns the roster. The graphics profile still bounds it.
        let population = u16::try_from(loaded.save.creatures.len()).map_err(|_| {
            GameAppShellError::InvalidProductionFrontend { message: "Unsupported saved population".into() }
        })?;
        crate::production_voxel_frontend::validate_production_population_budget(current_ux.profile_id, population)?;
        let candidate_runtime_state =
            load_fvr04_runtime_state_from_save(&loaded.save, &resolved_asset_root, current_ux.profile_id, population)?;
        let loaded_save_id = loaded.save.save_id.clone();
        let loaded_seed = loaded.save.deterministic_seed;
        let loaded_tick = loaded.save.world.tick;
        let loaded_class = loaded.save.config.brain_class;
        let candidate_world = loaded.save.restore_headless_world()?;
        let loaded_utterances = candidate_world.audible_utterances();
        let candidate_frame =
            LiveBrainPresentationFrameResource::from_authoritative_world(&candidate_world).map_err(|e| {
                GameAppShellError::InvalidProductionFrontend {
                    message: format!("FVR04 presentation frame restore failed: {e:?}"),
                }
            })?;
        let (candidate_settings, mut settings_notice) =
            Fvr05ProductionUxSettings::load_or_recover(&current_ux.ui_settings_path, current_ux.settings.clone());
        let renderer_settings = Fvr03ProductionVoxelRendererSettings::for_profile(current_ux.profile_id);
        for (present, msg) in [
            (world.contains_resource::<Fvr04CreatureSpawnContext>(), "FVR04 spawn context missing during runtime load"),
            (world.contains_resource::<Fvr04RuntimeSceneAssets>(), "FVR04 scene assets missing during runtime load"),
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
                return Err(GameAppShellError::InvalidProductionFrontend { message: msg.into() });
            }
        }
        let candidate_scene =
            prepare_fvr04_runtime_scene_candidate(candidate_runtime_state, renderer_settings, &candidate_settings)?;
        let prepared_scene =
            world.resource_scope(|world, mut ctx| prepare_fvr04_runtime_scene(world, candidate_scene, &mut ctx))?;
        let arrival =
            camera_navigation::arrival_target(&prepared_scene, camera_navigation::carried_position(&loaded.save));
        let menu_open = world.get_resource::<menu::MenuState>().is_some_and(menu::is_open);
        let playback = if menu_open || candidate_settings.paused {
            RuntimePlaybackState::Paused
        } else {
            RuntimePlaybackState::Running
        };
        let mode = candidate_settings.playback_mode();
        let cross_world = is_cross_world_load(explicit_slot, &save_path, &current_ux.settings.runtime_save_path);
        let cross_world_launch = if cross_world {
            let launch = crate::AppShellLaunchConfig {
                fixture_root: resolved_asset_root.clone(),
                config_path: PathBuf::new(),
                asset_manifest_path: PathBuf::from(&current_ux.settings.asset_manifest_path),
                save_path: save_path.clone(),
                asset_root: resolved_asset_root.clone(),
                start_paused: true,
                brain_policy: alife_core::PolicyBackend::NeuralClosedLoopGpu,
            };
            let archive = crate::production_conversation_lineage_ui::lineage_root_for_save(
                &current_ux.ui_settings_path,
                &save_path,
            )?;
            Some((launch, archive, loaded.save.config.clone()))
        } else {
            None
        };
        // Reject a replacement made while the scene was being prepared, including
        // for a quick load that did not originate from a shelf selection.
        let generation = loaded.digest.clone();
        let (telemetry, lineage_root) = crate::bevy_shell::run_authoritative_command(world, move |runtime| {
            let staging = runtime.new_staging_like_live()?;
            if let Some((launch, archive, config)) = cross_world_launch {
                ensure_regular_save_pointer(&launch.save_path)?;
                let mut cand = crate::GpuLiveBrainRuntime::from_validated_launch_config_at(
                    staging,
                    &launch,
                    &config,
                    Some(&generation),
                )?;
                cand.attach_lineage_archive(
                    alife_archive::LineageLibraryConfig::profile_default(&archive),
                    alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
                )?;
                *runtime = cand;
            } else {
                runtime.replace_from_durable_save_at(staging, durable, Some(&generation))?;
            }
            let root = runtime.player_lineage_archive().map(|(library, _)| library.root().to_owned());
            Ok((runtime.authority_telemetry(), root))
        })?;
        world.insert_resource(ProductionGpuBrainAuthorityResource { telemetry });

        if let Some(mut m) = world.get_resource_mut::<menu::MenuState>() {
            m.note_loaded_pause(candidate_settings.paused);
        }
        world.insert_resource(candidate_frame);
        if let Some(mut t) = world.get_resource_mut::<field_signs::Trail>() {
            t.clear();
        }
        if let Some(mut d) = world.get_resource_mut::<care_dock::State>() {
            d.reset();
        }
        live_care_feedback::reset(world);
        save_feedback::reset(world);
        world.resource_mut::<ProductionGpuBrainTickScheduleResource>().reset_after_load(playback, mode);
        {
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            ux.menu_saved_pause = menu_open.then_some(candidate_settings.paused);
            ux.focus_suspended = false;
            ux.settings = candidate_settings;
            ux.profile_recovery_pending = settings_notice.is_some();
            if menu_open {
                ux.settings.paused = true;
            }
            ux.settings.selected_stable_id = None;
            ux.settings.follow_selection = false;
            ux.source_save_path = save_path.clone();
            ux.asset_root = resolved_asset_root;
            ux.population = population;
            ux.last_manual_checkpoint_status = None;
            ux.manual_save_rejected = false;
            ux.pending_food_move = None;
            ux.save_metadata.save_id = loaded_save_id.clone();
            ux.save_metadata.deterministic_seed = loaded_seed;
            ux.save_metadata.creature_count = usize::from(population);
            let label = format!("{}:GpuAuthoritative:checkpoint-tick={}", ux.profile_id.label(), loaded_tick.raw());
            ux.save_metadata.gpu_runtime_checkpoint_label = label.clone();
            let gpu = &mut ux.gpu_runtime_state;
            gpu.last_safe_checkpoint.save_id = loaded_save_id.clone();
            gpu.last_safe_checkpoint.world_tick = loaded_tick;
            gpu.last_safe_checkpoint.checkpoint_label = label;
            if let [bucket] = gpu.class_bucket_allocations.as_mut_slice() {
                bucket.max_creatures = population.max(1);
                bucket.brain_class = loaded_class;
            }
            if explicit_slot {
                ux.settings.runtime_save_path = save_path.to_string_lossy().into_owned();
                ux.settings.source_save_path = ux.settings.runtime_save_path.clone();
                if settings_notice.is_none() {
                    ux.persist_ui_settings();
                    settings_notice = ux.last_error.take();
                }
            }
            ux.last_error = None;
        }
        let saved_bindings =
            world.resource::<Fvr05ProductionUxStateResource>().settings.speech_word_bindings_by_save.clone();
        if let Some(mut conv) = world.get_resource_mut::<ProductionConversationLineageUiState>() {
            conv.reset_after_runtime_load(
                &loaded_save_id,
                &saved_bindings,
                &loaded_utterances,
                lineage_root.as_deref(),
            );
        }
        despawn_fvr04_runtime_scene(world);
        let assets = world.remove_resource::<Fvr04RuntimeSceneAssets>().expect("FVR04 scene assets validated");
        let (scene, creature_scene) = spawn_fvr04_runtime_scene_candidate(world, prepared_scene, &assets);
        world.insert_resource(assets);
        world.insert_resource(scene);
        world.insert_resource(creature_scene);
        clear_production_load_focus(world, arrival);
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.last_action = format!("Loaded authoritative production runtime: {}", save_path.display());
            if let Some(notice) = settings_notice {
                ux.last_action.push('\n');
                ux.last_action.push_str(&notice);
            }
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
        result.outcome = crate::gpu_live_runtime::CuratedFounderResetDispatchResult::PreCommitRejected {
            rejection: crate::gpu_live_runtime::CuratedFounderResetDispatchRejection::MultipleCommands,
        };
        return;
    }
    let runtime_result = match &commands[0] {
        ProductionCuratedFounderResetCommand::Attempt(intent) => runtime.dispatch_attempt(intent.clone()),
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
    let pending: Vec<_> = commands.read().cloned().collect();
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
    let save = PortableSaveFile::from_json_file(&summary.save_path)?;
    spawn_production_scene_from_save_inner(app, summary, save, true)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn spawn_production_scene_from_validated_save(
    app: &mut App,
    summary: &ProductionVoxelLaunchSummary,
    save: PortableSaveFile,
) -> Result<(), GameAppShellError> {
    spawn_production_scene_from_save_inner(app, summary, save, false)
}

fn spawn_production_scene_from_save_inner(
    app: &mut App,
    summary: &ProductionVoxelLaunchSummary,
    save: PortableSaveFile,
    validate_assets: bool,
) -> Result<(), GameAppShellError> {
    app.init_resource::<Assets<Image>>();
    if app.world().contains_resource::<bevy::asset::AssetServer>() {
        island::materials::install(app);
    }
    let settings = Fvr03ProductionVoxelRendererSettings::for_profile(summary.profile_id);
    let creature_settings =
        Fvr04ProductionCreatureRendererSettings::for_profile(summary.profile_id, summary.effective_population);
    let held = camera_navigation::carried_position(&save);
    let hand = save.world.player_hold.as_ref().map(|h| h.object_id);
    let runtime_state = load_fvr04_runtime_state_from_save_inner(
        save,
        validate_assets.then_some(summary.asset_root.as_path()),
        summary.profile_id,
        summary.effective_population,
    )?;
    let scene_assets = create_fvr04_runtime_scene_assets(app, &settings);
    let mut creature_spawn_context = Fvr04CreatureSpawnContext { settings: creature_settings };
    let mut candidate = prepare_fvr04_runtime_scene_candidate(runtime_state, settings.clone(), &summary.ui_settings)?;
    // Only a fresh launch can use the profile's portrait. Loading another
    // world through the menu deliberately clears the previous selection.
    if let Some(resident) = camera_navigation::returning_portrait(
        candidate.runtime_state.creatures.iter().map(|c| c.stable_ref),
        hand,
        summary.ui_settings.selected_stable_id.map(WorldEntityId),
    ) {
        candidate.selected = Some(resident);
    }
    let selected = candidate.selected;
    let prepared = prepare_fvr04_runtime_scene(app.world_mut(), candidate, &mut creature_spawn_context)?;
    let arrival = camera_navigation::arrival_target(&prepared, held);
    let (mut scene, creature_scene) = spawn_fvr04_runtime_scene_candidate(app.world_mut(), prepared, &scene_assets);
    spawn_production_terrain_camera(app, &settings);
    {
        let world = app.world_mut();
        let mode = match summary.player_settings.gameplay.default_camera_mode {
            crate::player_settings::CameraViewMode::Orbit => Fvr03ProductionVoxelCameraMode::Orbit,
            crate::player_settings::CameraViewMode::Isometric => Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
        };
        let dist_scale = summary.player_settings.gameplay.default_camera_distance.scale_factor();
        let extent = production_camera_extent(settings.profile_id);
        let is_v2 = world
            .get_resource::<creature_grounding::SelectedTerrain>()
            .filter(|t| island::is_v2(&t.0))
            .map(|t| t.0.clone());
        let mut return_field = None;
        for (mut tf, mut proj, mut cam) in
            world.query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>().iter_mut(world)
        {
            configure_camera_view_and_distance(
                &mut tf,
                &mut proj,
                &mut cam,
                mode,
                dist_scale,
                true,
                extent,
                is_v2.as_ref(),
            );
            if let Some(target) = &arrival {
                return_field = target.frame(&mut tf, &mut proj, mode, extent, dist_scale);
            }
        }
        if let Some(field) = return_field {
            world.insert_resource(field);
        }
    }
    graphics_capture::frame_review_camera(app.world_mut());
    if summary.record_performance {
        scene.performance_artifact_path = Some(write_fvr03_performance_artifact(&scene, None)?);
    }

    app.insert_resource(scene)
        .insert_resource(creature_scene)
        .insert_resource(creature_spawn_context)
        .insert_resource(scene_assets)
        .insert_resource(Fvr05ProductionUxStateResource::from_summary(summary))
        .insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: selected, selected })
        .insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: summary.player_settings.gameplay.auto_follow_selection
                && summary.ui_settings.follow_selection
                && hand.is_none_or(|id| selected.and_then(|s| s.stable_id) == Some(id)),
            target_stable_id: selected
                .and_then(|s| (s.kind == StableVoxelRefKind::Creature).then_some(s.stable_id).flatten()),
        });
    #[cfg(feature = "gpu-runtime")]
    app.insert_resource(ProductionRuntimeLoadRequest::default());
    configure_production_voxel_presentation_schedule(app);
    install_focus_pause(app);
    parchment::install_book_face(app);

    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            animate_fvr04_creatures,
            hearthling::animate,
            hearthling::update_models.after(hearthling::animate),
            creature_grounding::ground_creatures.after(hearthling::animate).after(animate_fvr04_creatures),
            sync_fvr11_creature_contact_shadows.after(creature_grounding::ground_creatures),
            sync_fvr04_creature_label.after(creature_grounding::ground_creatures),
        )
            .before(bevy::app::AnimationSystems)
            .before(sync_fvr04_camera_follow)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(bevy::prelude::PostUpdate, wildlife::present.before(bevy::transform::TransformSystems::Propagate));
    app.add_systems(
        bevy::prelude::PostUpdate,
        (hearthling::apply_inherited_proportions, hearthling::apply_head_direction)
            .after(bevy::app::AnimationSystems)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    graphics_capture::install(app);
    renderer_benchmark::install(app);
    #[cfg(feature = "gpu-runtime")]
    {
        toy_play::install(app);
        spatial_audio::install(app);
        app.init_resource::<field_signs::Trail>();
    }
    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            camera_navigation::pan_camera
                .run_if(|world: &World| !station_open(world))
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
            god_hand::inspect_skeleton,
            parchment::sync_tooltips,
        )
            .chain()
            .before(bevy::transform::TransformSystems::Propagate)
            .before(bevy::ui::UiSystems::Layout),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        bevy::prelude::PostUpdate,
        orchard::fx::frame_hand_focus.after(menu::island_map::glide).before(island::constrain_camera),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        (
            (field_signs::sample, field_signs::draw).chain(),
            orchard::sync_plants,
            wildlife::sync,
            live_food_projection::animate_lanterns,
            orchard::fx::project.after(orchard::sync_plants),
            orchard::fx::drift,
        )
            .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(Update, island_feedback::sync.in_set(ProductionVoxelPresentationSet::RootReaders));
    landmarks::install(app);
    groundlight::install(app);
    app.add_systems(
        Update,
        (project_live_world_to_fvr04_creature_roots, live_food_projection::sync_care_objects)
            .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
    )
    .add_systems(
        Update,
        (
            status_hud::collect_input.before(care_dock::collect_input),
            care_dock::collect_input.before(menu::handle_input),
            handle_fvr03_mouse_selection
                .run_if(ordinary_world_input)
                .before(god_hand::input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            god_hand::input
                .run_if(ordinary_world_input)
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
            handle_fvr05_production_ux_input.after(menu::handle_input),
        )
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(Update, landscape::reveal_creatures.in_set(ProductionVoxelPresentationSet::ProceduralAnimation))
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
        (sync_v0_player_control_strip, care_dock::sync, status_hud::sync, save_feedback::sync)
            .chain()
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
    #[cfg(feature = "production-voxel-frontend")]
    app.configure_sets(
        bevy::prelude::PostUpdate,
        bevy_ferracotta::FerracottaPresentation.before(sync_fvr04_camera_follow),
    );
    app.add_systems(
        bevy::prelude::PostUpdate,
        status_hud::frame_portrait.after(sync_fvr04_camera_follow).before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_systems(
        bevy::prelude::PostUpdate,
        status_hud::isolate_portrait.after(bevy::camera::visibility::VisibilitySystems::CheckVisibility),
    );
    #[cfg(not(feature = "vfx-hanabi"))]
    app.add_systems(Update, animate_fvr07_production_vfx.in_set(ProductionVoxelPresentationSet::ProceduralAnimation));
    #[cfg(feature = "gpu-runtime")]
    {
        app.add_systems(
            Update,
            god_hand::interrupt_pointer_on_exit
                .in_set(ProductionVoxelPresentationSet::Input)
                .before(status_hud::collect_input)
                .before(care_dock::collect_input)
                .before(handle_fvr03_mouse_selection)
                .before(god_hand::input),
        );
        app.add_systems(
            Update,
            god_hand::release_interrupted_lead
                .after(ProductionVoxelPresentationSet::Input)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
        app.add_systems(
            Update,
            apply_production_runtime_load
                .in_set(ProductionVoxelPresentationSet::Input)
                .after(handle_fvr05_production_ux_input)
                .after(dispatch_production_curated_founder_reset)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
        crate::install_production_conversation_lineage_ui(app, summary);
        app.add_systems(
            Update,
            dispatch_production_curated_founder_reset
                .in_set(ProductionVoxelPresentationSet::Input)
                .after(crate::production_conversation_lineage_ui::handle_production_conversation_lineage_input)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
    }
    if summary.record_performance && !summary.dry_run {
        #[cfg(feature = "gpu-runtime")]
        app.insert_resource(Phase31PerformanceMetricsResource::new(summary))
            .add_systems(Update, phase31_performance_frame_begin.before(ProductionVoxelPresentationSet::Input))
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
        app.insert_resource(Fvr03ProductionVoxelScreenshotResource {
            frame: 0,
            capture_after_frame: FVR03_VISUAL_CAPTURE_AFTER_FRAMES,
            measurement_sample_frames: 60,
            measurement_start_frame: 0,
            measurement_started_at: None,
            measurement_written: false,
            path: PathBuf::from(FVR03_PERFORMANCE_ARTIFACT_DIR)
                .join(format!("{}_runtime_screenshot.png", summary.profile_id.label())),
            product_screenshot_requested: false,
            fvr05_capture_index: 0,
            fvr05_next_capture_frame: 0,
            fvr05_sequence_complete: false,
            developer_overlay: summary.developer_overlay,
            failure_started: None,
        })
        .add_systems(Update, request_fvr03_recorded_screenshot.run_if(crate::bevy_shell::accepting_screenshots));
    }
    settings_runtime::install(app, summary);
    menu::install(app, summary);
    spawn_fvr05_production_ux_ui(app);
    spawn_v0_player_experience_ui(app);
    spawn_creature_focus_lantern(app);
    Ok(())
}

#[cfg(any(feature = "gpu-runtime", test))]
fn load_fvr04_runtime_state_from_save(
    save: &PortableSaveFile,
    asset_root: &Path,
    profile_id: ProductionFrontendProfileId,
    population: u16,
) -> Result<Fvr04RuntimeSceneState, GameAppShellError> {
    load_fvr04_runtime_state_from_save_inner(save.clone(), Some(asset_root), profile_id, population)
}

fn load_fvr04_runtime_state_from_save_inner(
    save: PortableSaveFile,
    asset_root: Option<&Path>,
    profile_id: ProductionFrontendProfileId,
    population: u16,
) -> Result<Fvr04RuntimeSceneState, GameAppShellError> {
    let prod = match asset_root {
        Some(root) => production_voxel_save_with_population(save, root, profile_id, population)?,
        None => crate::production_voxel_frontend::production_voxel_save_with_population_validated(
            save, profile_id, population,
        )?,
    };
    let snapshot = crate::saved_terrain_view(&prod)?;
    if snapshot.schema != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!("FVR04 expected FVR02 snapshot schema, got {}", snapshot.schema),
        });
    }
    let creatures = fvr04_creature_visual_records_from_save(&prod, &snapshot)?;
    // First Play owns the nursery view on a fresh (tick zero) Island.
    let returning_village = prod
        .world
        .island_life
        .as_ref()
        .filter(|_| prod.world.tick > Tick::ZERO)
        .and_then(|life| life.dressing.as_ref()?.village.clone());
    Ok(Fvr04RuntimeSceneState {
        returning_village,
        terrain: alife_world::WorldTerrain::restore(prod.world.terrain, prod.world.terrain_state.as_ref())?,
        snapshot,
        creatures,
    })
}

fn fvr04_creature_visual_records_from_save(
    save: &PortableSaveFile,
    snapshot: &PersistentVoxelWorldSnapshot,
) -> Result<Vec<Fvr04CreatureVisualRecord>, GameAppShellError> {
    let objects: BTreeMap<_, _> =
        save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).map(|o| (o.id.raw(), o)).collect();
    let creatures: BTreeMap<_, _> = save.creatures.iter().map(|c| (c.organism_id.raw(), c)).collect();
    let mut records = Vec::with_capacity(snapshot.creatures.len());
    for anchor in &snapshot.creatures {
        let obj = objects.get(&anchor.stable_id.raw()).ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
            message: format!("FVR04 voxel creature {} missing world object", anchor.stable_id.raw()),
        })?;
        let org_id = obj.organism_id.ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
            message: format!("FVR04 voxel creature {} missing organism_id", anchor.stable_id.raw()),
        })?;
        let creature = creatures.get(&org_id.raw()).ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
            message: format!("FVR04 organism {} missing creature save state", org_id.raw()),
        })?;
        let rendered = world_position_for_render(obj.position, save.world.terrain.is_some());
        let tile = VoxelTileCoord::new(rendered.x.floor() as i32, rendered.z.floor() as i32);
        let sleep_phase = fvr04_sleep_phase_from_creature_save(creature);
        let visual = creature_visual_snapshot_from_parts_with_appearance(
            org_id,
            anchor.stable_id,
            obj.position,
            None,
            None,
            &creature.mind.homeostasis,
            sleep_phase,
            None,
            creature.appearance,
        )?;
        records.push(Fvr04CreatureVisualRecord {
            stable_ref: StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(anchor.stable_id),
                chunk: VoxelChunkCoord::for_tile(16, tile),
                tile: Some(tile),
            },
            tile,
            display_label: obj.label.clone(),
            brain_class_id: Some(creature.brain_class.default_class_id().raw()),
            brain_neuron_count: creature.brain_class.neuron_count(),
            social_affinity: obj.social_affinity,
            reproductive_drive: creature.mind.homeostasis.drives.reproductive_drive,
            fast_memory_count: None,
            lifetime_memory_count: None,
            memory_record_count: Some(creature.mind.memory_record_count),
            concept_count: Some(creature.mind.concept_count),
            unresolved_gap_count: Some(creature.mind.unresolved_gap_count),
            lifetime_learning_enabled: Some(creature.learning.lifetime_learning_enabled),
            sleep_phase_raw: Some(sleep_phase.raw()),
            consolidation_state_raw: None,
            last_consolidated_tick: creature.learning.last_consolidated_tick.map(Tick::raw),
            topology_update_count: None,
            visual,
        });
    }
    records.sort_by_key(|r| r.visual.stable_id.raw());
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

fn fvr04_runtime_scene_selection(
    state: &Fvr04RuntimeSceneState,
    visible_tiles: &BTreeSet<VoxelTileCoord>,
) -> Option<StableVoxelObjectRef> {
    state
        .creatures
        .first()
        .map(|c| c.stable_ref)
        .or_else(|| visible_tiles.iter().copied().find_map(|t| state.snapshot.lookup_tile(t)))
        .or_else(|| state.snapshot.selection_refs.iter().copied().find(|r| r.tile.is_some()))
}

fn prepare_fvr04_runtime_scene_candidate(
    runtime_state: Fvr04RuntimeSceneState,
    settings: Fvr03ProductionVoxelRendererSettings,
    ux_settings: &Fvr05ProductionUxSettings,
) -> Result<Fvr04RuntimeSceneCandidate, GameAppShellError> {
    for c in &runtime_state.creatures {
        c.visual.validate()?;
    }
    let snapshot = &runtime_state.snapshot;
    let visible_chunks: BTreeSet<_> = snapshot.visible_chunks.iter().map(|c| c.coord).collect();
    let cfg = ProceduralWorldConfig {
        schema_version: alife_world::PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION,
        seed: snapshot.world_seed,
        chunk_tile_size: i32::from(snapshot.profile_budget.chunk_tile_size),
        activation_radius_chunks: i32::from(snapshot.profile_budget.activation_radius_chunks),
        max_active_chunks: usize::from(snapshot.profile_budget.active_chunk_cap),
        max_active_content_candidates: usize::from(snapshot.profile_budget.max_content_candidates),
        virtual_half_extent_chunks: snapshot.profile_budget.virtual_half_extent_chunks,
    };
    let (mut visible_tiles, mut tile_summaries_by_tile, mut material_counts, mut terrain_samples, mut tile_mesh_count) =
        (BTreeSet::new(), BTreeMap::new(), BTreeMap::new(), ProductionTerrainSampleMap::new(), 0_usize);
    for chunk in &snapshot.visible_chunks {
        tile_mesh_count = tile_mesh_count.saturating_add(prepare_fvr03_chunk_tiles(
            snapshot,
            cfg,
            &settings,
            chunk.coord,
            (&mut visible_tiles, &mut tile_summaries_by_tile),
            &mut material_counts,
            &mut terrain_samples,
        )?);
    }
    if let Some(terrain) = runtime_state.terrain.as_ref() {
        for s in terrain_samples.values_mut() {
            if let Some(h) = terrain.surface().height(s.center_x, s.center_z) {
                s.height = h;
            }
        }
        for s in tile_summaries_by_tile.values_mut() {
            if let Some(h) = terrain.surface().height(s.tile.x as f32, s.tile.z as f32) {
                s.height_units = h;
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
    let dressing_spawns = if runtime_state.terrain.is_some() {
        Vec::new()
    } else {
        let dressing_tiles: BTreeMap<_, _> = tile_summaries_by_tile
            .values()
            .map(|t| {
                (
                    t.tile,
                    TerrainDressingTile {
                        tile: t.tile,
                        material: t.material,
                        height: t.height_units,
                        resource_bias: t.resource_bias,
                        hazard_pressure: t.hazard_pressure,
                    },
                )
            })
            .collect();
        let occupied: BTreeSet<_> = runtime_state.creatures.iter().map(|c| c.tile).collect();
        plan_production_terrain_dressing(
            &dressing_tiles,
            &occupied,
            settings.production_dressing_cap,
            settings.tile_stride,
            settings.minimum_floor,
        )
    };
    let vfx_spawns =
        if runtime_state.terrain.is_some() { Vec::new() } else { fvr07_vfx_spawns(&settings, &tile_summaries_by_tile) };
    Ok(Fvr04RuntimeSceneCandidate {
        selected: fvr04_runtime_scene_selection(&runtime_state, &visible_tiles),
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
    for c in creatures {
        c.visual.validate()?;
    }
    let settings = context.settings.clone();
    let prepared = creatures
        .iter()
        .take(usize::from(settings.max_visible_creatures))
        .enumerate()
        .map(|(index, c)| {
            let v = &c.visual;
            let surface_height = tile_summaries.get(&c.tile).map_or(0.44, |t| t.height_units);
            let base_scale = hearthling::scale(v.appearance);
            let local_bounds = hearthling::LOCAL_BOUNDS;
            let base_height = grounded_root_height(
                surface_height,
                0.04,
                local_bounds,
                base_scale.to_array(),
                bevy::math::Mat3::IDENTITY.to_cols_array(),
            );
            let base_translation = Vec3::new(v.position.x, base_height, v.position.z);
            Fvr04PreparedCreature {
                record: c.clone(),
                root_transform: Transform::from_translation(base_translation).with_scale(base_scale),
                root_visual: Fvr04ProductionCreatureVisualMarker {
                    stable_id: v.stable_id,
                    organism_id: v.organism_id,
                    tile: c.tile,
                    expression: v.expression,
                    animation: v.animation,
                    lod: settings.lod,
                    base_translation,
                    local_offset: Vec3::ZERO,
                    base_scale,
                    local_bounds,
                    surface_height,
                    body_yaw: 0.0,
                    head_yaw: 0.0,
                    phase: (index as f32 * 0.37) + (v.stable_id.raw() % 17) as f32 * 0.11,
                },
            }
        })
        .collect();
    Ok(Fvr04PreparedCreatureBatch { settings, creatures: prepared })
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
    let contact_shadow_mesh = world.resource_mut::<Assets<Mesh>>().add(fvr04_contact_shadow_mesh());
    let contact_shadow_material = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::srgba(0.055, 0.075, 0.038, 0.24),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 1.0,
        cull_mode: None,
        unlit: true,
        ..default()
    });
    let height_for = |tile| candidate.tile_summaries_by_tile.get(&tile).map_or(0.0, |s| s.height_units) + 0.018;
    let mut contact_shadows: Vec<_> = creatures
        .creatures
        .iter()
        .map(|c| Fvr04PreparedContactShadow {
            tile: c.record.tile,
            translation: Vec3::new(
                c.root_transform.translation.x,
                height_for(c.record.tile),
                c.root_transform.translation.z,
            ),
            scale: 1.0,
            source_kind: "creature",
            stable_id: Some(c.record.visual.stable_id),
        })
        .collect();
    contact_shadows.extend(candidate.dressing_spawns.iter().filter(|s| s.scale.y >= 1.0).map(|s| {
        Fvr04PreparedContactShadow {
            tile: s.tile,
            translation: Vec3::new(s.translation.x, height_for(s.tile), s.translation.z),
            scale: 0.78,
            source_kind: "dressing",
            stable_id: None,
        }
    }));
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
        shadow_maps_enabled: lighting.directional_shadows,
        ..default()
    };
    let transform = Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -1.05, 0.62, -0.42));
    if lighting.directional_shadows {
        world.spawn((
            Name::new(format!("A-Life FVR11 warm {}-cascade directional sun", lighting.shadow_cascades)),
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
    let (Some(mesh), Some(material)) = (lighting.contact_shadow_mesh, lighting.contact_shadow_material) else { return };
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
    let mut positions = vec![[0.0, 0.0, 0.0]];
    let mut uvs = vec![[0.5, 0.5]];
    let mut indices = Vec::with_capacity((SEGMENTS * 3) as usize);
    for i in 0..SEGMENTS {
        let a = i as f32 * std::f32::consts::TAU / SEGMENTS as f32;
        positions.push([a.cos() * RADIUS, 0.0, a.sin() * RADIUS]);
        uvs.push([a.cos() * 0.5 + 0.5, a.sin() * 0.5 + 0.5]);
        indices.extend([0, i + 1, ((i + 1) % SEGMENTS) + 1]);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; (SEGMENTS + 1) as usize]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn prepare_fvr04_runtime_scene(
    world: &mut World,
    candidate: Fvr04RuntimeSceneCandidate,
    context: &mut Fvr04CreatureSpawnContext,
) -> Result<Fvr04PreparedRuntimeScene, GameAppShellError> {
    let creatures =
        prepare_fvr04_creature_batch(&candidate.runtime_state.creatures, &candidate.tile_summaries_by_tile, context)?;
    let lighting = prepare_fvr04_lighting(world, &candidate, &creatures);
    Ok(Fvr04PreparedRuntimeScene { candidate, creatures, lighting })
}

fn create_fvr04_runtime_scene_assets(
    app: &mut App,
    settings: &Fvr03ProductionVoxelRendererSettings,
) -> Fvr04RuntimeSceneAssets {
    let sel_mat = settings
        .material_palette()
        .into_iter()
        .find(|e| e.kind == Fvr03ProductionVoxelMaterialKind::Selection)
        .expect("selection material")
        .standard_material();
    let selection_material = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(sel_mat);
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
    let vfx_materials =
        if cfg!(feature = "vfx-hanabi") { BTreeMap::new() } else { fvr07_vfx_materials(app.world_mut()) };
    let overlay_materials = Fvr05ProductionOverlayKind::all()
        .iter()
        .copied()
        .map(|kind| {
            let h = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(fvr05_overlay_material(kind));
            (kind, h)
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
) -> (Fvr03ProductionVoxelSceneResource, Fvr04ProductionCreatureSceneResource) {
    let Fvr04PreparedRuntimeScene { candidate, creatures, lighting } = prepared;
    let Fvr04RuntimeSceneCandidate {
        runtime_state,
        selected,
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
    spawn_fvr04_prepared_lighting(world, lighting);
    if let Some(t) = runtime_state.terrain.as_ref() {
        world.insert_resource(creature_grounding::SelectedTerrain(t.clone()));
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
    world.insert_resource(Fvr11ProductionTerrainSceneResource {
        visual_version: FVR11_PRODUCTION_TERRAIN_VISUAL_VERSION,
        sample_count: terrain_samples.len(),
        top_layer_count: terrain_receipt.top_layer_count,
        cliff_layer_count: terrain_receipt.cliff_layer_count,
        transition_edge_count: terrain_receipt.transition_edge_count,
        water_layer_count: terrain_receipt.water_layer_count,
        confetti_detail_quad_count: terrain_receipt.confetti_detail_quad_count,
        display_only: true,
    });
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
    if let Some(sel) = selected {
        if let Some(tile) = sel.tile {
            world.spawn((
                Name::new(format!("A-Life FVR03 selected tile {}:{}", tile.x, tile.z)),
                Mesh3d(assets.selection_mesh.clone()),
                MeshMaterial3d(assets.selection_material.clone()),
                Transform::from_xyz(tile.x as f32 + 0.5, 1.45, tile.z as f32 + 0.5),
                Visibility::Visible,
                Fvr03ProductionVoxelSelectionMarker,
                crate::terrain_lighting::player_guide_layer(),
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
    let avg = |f: fn(&Fvr05ProductionTileSummary) -> f32| {
        if tile_summaries_by_tile.is_empty() {
            0.0
        } else {
            tile_summaries_by_tile.values().map(f).sum::<f32>() / tile_summaries_by_tile.len() as f32
        }
    };
    let scene = Fvr03ProductionVoxelSceneResource {
        schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
        schema_version: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION,
        snapshot_schema: snapshot.schema.clone(),
        profile_id: settings.profile_id,
        population: runtime_state.creatures.len().min(u16::MAX as usize) as u16,
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE.into(),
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
        estimated_resident_bytes: tile_mesh_count
            .saturating_mul(192)
            .saturating_add(snapshot.visible_chunks.len().saturating_mul(512))
            .saturating_add(128 * 1024),
        draw_radius_chunks: settings.draw_radius_chunks,
        target_fps: settings.target_fps,
        performance_artifact_path: None,
        material_counts,
        average_resource_bias: avg(|t| t.resource_bias),
        average_hazard_pressure: avg(|t| t.hazard_pressure),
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
        creature_refs_by_tile: runtime_state.creatures.iter().map(|c| (c.tile, c.stable_ref)).collect(),
        selection_positions_by_raw_id: runtime_state
            .creatures
            .iter()
            .map(|c| (c.visual.stable_id.raw(), Vec3::new(c.tile.x as f32 + 0.5, 1.52, c.tile.z as f32 + 0.5)))
            .collect(),
    };
    (scene, creature_scene)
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
    let size = i32::from(snapshot.profile_budget.chunk_tile_size);
    let (base_x, base_z, stride) = (chunk.x * size, chunk.z * size, usize::from(settings.tile_stride.max(1)));
    let mut count = 0_usize;
    for dz in (0..size).step_by(stride) {
        for dx in (0..size).step_by(stride) {
            let tile = VoxelTileCoord::new(base_x + dx, base_z + dz);
            let s = alife_world::sample_procedural_terrain_tile(procedural_config, ProceduralTileCoord::from(tile))?;
            let material = fvr03_material_kind(s.material, tile);
            let height = fvr03_tile_height(s.material, s.resource_bias, s.hazard_pressure, s.roughness);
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
                    resource_bias: s.resource_bias,
                    hazard_pressure: s.hazard_pressure,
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
                    height: (height * 4.0).round().max(1.0) / 4.0,
                    resource_bias: s.resource_bias,
                    hazard_pressure: s.hazard_pressure,
                    visual_bucket: fvr10_terrain_variation_bucket(material, tile, s.resource_bias, s.hazard_pressure),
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
            .filter(|l| matches!(l.role, Fvr11TerrainSurfaceRole::Top | Fvr11TerrainSurfaceRole::Water))
            .map(|l| &l.mesh),
        f32::from(settings.tile_stride.max(1)),
    ));
    let selected = world.get_resource::<creature_grounding::SelectedTerrain>().map(|t| t.0.surface().clone());
    world.resource_mut::<creature_grounding::RenderedTerrainSurface>().set_surface(selected);
    let terrain_stats = build.stats.clone();
    if !world.contains_resource::<creature_grounding::SelectedTerrain>() {
        landscape::spawn(world, terrain_samples, snapshot, f32::from(settings.tile_stride.max(1)));
    }
    let (mut top_layer_count, mut cliff_layer_count, mut water_layer_count) = (0, 0, 0);
    for layer in build.layers {
        match layer.role {
            Fvr11TerrainSurfaceRole::Top => top_layer_count += 1,
            Fvr11TerrainSurfaceRole::Cliff => cliff_layer_count += 1,
            Fvr11TerrainSurfaceRole::Water => water_layer_count += 1,
            Fvr11TerrainSurfaceRole::Transition => {}
        }
        let role_str = match layer.role {
            Fvr11TerrainSurfaceRole::Top => "top",
            Fvr11TerrainSurfaceRole::Cliff => "cliff",
            Fvr11TerrainSurfaceRole::Transition => "transition",
            Fvr11TerrainSurfaceRole::Water => "water",
        };
        let mesh_handle = world.resource_mut::<Assets<Mesh>>().add(layer.mesh);
        let mat_handle = materials.handle_for(layer.role, layer.material);
        let mut e = world.spawn((
            Name::new(format!("A-Life FVR11 terrain {role_str} {}", layer.material.label())),
            Mesh3d(mesh_handle),
            MeshMaterial3d(mat_handle),
            Transform::default(),
            Fvr11ProductionTerrainLayer {
                role: layer.role,
                material: layer.material,
                source_tile_count: layer.source_tile_count,
                display_only: true,
            },
            Fvr04ProductionRuntimeSceneRoot,
        ));
        if matches!(layer.role, Fvr11TerrainSurfaceRole::Top | Fvr11TerrainSurfaceRole::Water) {
            e.insert(Fvr03ProductionVoxelTerrainBatch {
                material: layer.material,
                tile_count: layer.source_tile_count,
            });
        }
    }
    let visible_voxels =
        terrain_samples.values().map(|t| (t.height.ceil() as usize).max(1)).sum::<usize>().max(tile_mesh_count);
    let naive_visible_faces = tile_mesh_count.saturating_mul(6);
    let emitted_quads = terrain_stats
        .top_quads
        .saturating_add(terrain_stats.cliff_quads)
        .saturating_add(terrain_stats.transition_edges)
        .saturating_add(terrain_stats.water_quads)
        .clamp(1, naive_visible_faces.max(1));
    let dirty_source = snapshot.dirty_regions.len();
    let dirty_chunks = dirty_source.min(settings.remesh_budget_chunks_per_frame);
    let variation_bucket_count =
        terrain_samples.values().map(|s| (s.material, s.visual_bucket)).collect::<BTreeSet<_>>().len();
    let version_sum = snapshot.visible_chunks.iter().fold(0_u64, |a, c| a.wrapping_add(c.dirty_generation));
    let coord_sum = snapshot
        .visible_chunks
        .iter()
        .fold(0_i64, |a, c| a.wrapping_add((i64::from(c.coord.x) << 32) ^ i64::from(c.coord.z)));
    Fvr11TerrainSpawnReceipt {
        mesh_stats: Fvr09TerrainMeshStats {
            mode: Fvr09MesherMode::LayeredGridQuads,
            visible_voxels,
            naive_visible_faces,
            emitted_quads,
            face_reduction_ratio: if emitted_quads == 0 {
                0.0
            } else {
                naive_visible_faces as f32 / emitted_quads as f32
            },
            remesh_time_micros: started.elapsed().as_micros(),
            dirty_chunks,
            cached_chunks: snapshot.visible_chunks.len().saturating_sub(dirty_chunks),
            skipped_chunks: dirty_source.saturating_sub(dirty_chunks),
            remesh_budget_chunks_per_frame: settings.remesh_budget_chunks_per_frame,
            material_palette_version: settings.material_palette_version,
            vertex_color_face_variation: true,
            top_side_color_separation: true,
            variation_bucket_count,
            cache_key: format!(
                "profile={};palette={};chunk_size={};stride={};chunks={};dirty_regions={};version_sum={};coord_sum={}",
                settings.profile_id.label(),
                settings.material_palette_version,
                snapshot.profile_budget.chunk_tile_size,
                settings.tile_stride,
                snapshot.visible_chunks.len(),
                dirty_source,
                version_sum,
                coord_sum
            ),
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
    for Fvr04OverlaySpawnPlan { kind, cells, visible } in plans {
        if visible && !cells.is_empty() {
            let mesh_handle = world.resource_mut::<Assets<Mesh>>().add(fvr05_batched_overlay_mesh(&cells));
            let mat_handle = materials.get(&kind).expect("overlay material").clone();
            world.spawn((
                Name::new(format!("A-Life FVR05 overlay {}", kind.label())),
                Mesh3d(mesh_handle),
                MeshMaterial3d(mat_handle),
                Transform::default(),
                Visibility::Visible,
                Fvr05ProductionOverlayBatch { kind, cell_count: cells.len() },
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
        cells_by_kind.insert(kind, cells);
    }
    world.insert_resource(Fvr05OverlayGeometryCache { cells_by_kind });
}

fn fvr05_overlay_cells(
    kind: Fvr05ProductionOverlayKind,
    settings: &Fvr03ProductionVoxelRendererSettings,
    tile_summaries: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
    visible_chunks: &BTreeSet<VoxelChunkCoord>,
    chunk_tile_size: u16,
) -> Vec<Fvr05OverlayCell> {
    let fp = f32::from(settings.tile_stride.max(1)) * 0.96;
    let tile_cell = |t: &Fvr05ProductionTileSummary, y_off: f32| Fvr05OverlayCell {
        center_x: t.tile.x as f32 + 0.5,
        center_z: t.tile.z as f32 + 0.5,
        y: t.height_units + y_off,
        footprint: fp,
    };
    match kind {
        Fvr05ProductionOverlayKind::Resources => {
            tile_summaries.values().filter(|t| t.resource_bias >= 0.38).map(|t| tile_cell(t, 0.055)).collect()
        }
        Fvr05ProductionOverlayKind::Danger => {
            tile_summaries.values().filter(|t| t.hazard_pressure >= 0.30).map(|t| tile_cell(t, 0.070)).collect()
        }
        Fvr05ProductionOverlayKind::ChunkBoundaries => {
            let sz = f32::from(chunk_tile_size);
            visible_chunks
                .iter()
                .map(|c| Fvr05OverlayCell {
                    center_x: c.x as f32 * sz + sz * 0.5,
                    center_z: c.z as f32 * sz + sz * 0.5,
                    y: 0.05,
                    footprint: sz * 0.94,
                })
                .collect()
        }
    }
}

fn fvr05_overlay_material(kind: Fvr05ProductionOverlayKind) -> StandardMaterial {
    let [r, g, b, a] = match kind {
        Fvr05ProductionOverlayKind::Resources => [0.40, 1.00, 0.76, 0.34],
        Fvr05ProductionOverlayKind::Danger => [1.00, 0.15, 0.18, 0.36],
        Fvr05ProductionOverlayKind::ChunkBoundaries => [1.00, 1.00, 1.00, 0.18],
    };
    StandardMaterial {
        base_color: Color::srgba(r, g, b, a),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.52,
        cull_mode: None,
        ..default()
    }
}

fn fvr05_batched_overlay_mesh(cells: &[Fvr05OverlayCell]) -> Mesh {
    let (mut pos, mut norm, mut uv, mut idx) = (
        Vec::with_capacity(cells.len() * 24),
        Vec::with_capacity(cells.len() * 24),
        Vec::with_capacity(cells.len() * 24),
        Vec::with_capacity(cells.len() * 36),
    );
    for c in cells {
        let (hx, hy, hz) = (c.footprint * 0.5, 0.0175, c.footprint * 0.5);
        let (x0, x1, y0, y1, z0, z1) =
            (c.center_x - hx, c.center_x + hx, c.y - hy, c.y + hy, c.center_z - hz, c.center_z + hz);
        for (n, fp) in [
            ([0.0, 1.0, 0.0], [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]),
            ([0.0, -1.0, 0.0], [[x0, y0, z1], [x1, y0, z1], [x1, y0, z0], [x0, y0, z0]]),
            ([1.0, 0.0, 0.0], [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]]),
            ([-1.0, 0.0, 0.0], [[x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1]]),
            ([0.0, 0.0, 1.0], [[x1, y0, z1], [x0, y0, z1], [x0, y1, z1], [x1, y1, z1]]),
            ([0.0, 0.0, -1.0], [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]),
        ] {
            let b = pos.len() as u32;
            pos.extend(fp);
            norm.extend([n; 4]);
            uv.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, norm);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    mesh.insert_indices(Indices::U32(idx));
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
    for s in &dressing_spawns {
        world.spawn((
            Name::new(format!("A-Life FVR07 production dressing {} {}:{}", s.kind.label(), s.tile.x, s.tile.z)),
            Mesh3d(dressing_library.mesh(s.kind)),
            MeshMaterial3d(dressing_library.material(s.kind)),
            Transform { translation: s.translation, rotation: Quat::from_rotation_y(s.yaw_radians), scale: s.scale },
            Fvr07ProductionVisualDressing { kind: s.kind, tile: s.tile, display_only: s.display_only },
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
    let vfx_marker_count = unit_mesh.as_ref().map_or(0, |mesh| {
        vfx_spawns
            .iter()
            .filter_map(|s| vfx_materials.get(&s.kind).map(|m| (s, m.clone())))
            .map(|(s, mat)| {
                world.spawn((
                    Name::new(format!("A-Life FVR07 display-only VFX {}", s.kind.label())),
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(mat),
                    Transform::from_translation(s.translation).with_scale(s.scale),
                    bevy::light::NotShadowCaster,
                    Fvr07ProductionGpuVfxMarker {
                        kind: s.kind,
                        tile: s.tile,
                        stable_id: s.stable_id,
                        display_only: true,
                        budget_state: settings.production_vfx_budget_state,
                        base_translation: s.translation,
                        base_scale: s.scale,
                        phase: s.phase,
                    },
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            })
            .count()
    });
    Fvr07ProductionPolishSummary {
        dressing_count: dressing_spawns.len(),
        vfx_marker_count,
        gpu_vfx_emitter_count: spawn_fvr07_hanabi_gpu_vfx_emitters(world, settings, &vfx_spawns),
        vfx_budget_state: settings.production_vfx_budget_state,
        display_only: true,
        uses_hanabi_gpu_particles: cfg!(feature = "vfx-hanabi"),
    }
}

fn fvr07_vfx_color(kind: Fvr07ProductionVfxKind) -> [f32; 4] {
    match kind {
        Fvr07ProductionVfxKind::SporeDrift => [0.62, 0.95, 0.70, 0.54],
        Fvr07ProductionVfxKind::DangerHazardParticles => [1.00, 0.10, 0.24, 0.68],
        Fvr07ProductionVfxKind::WaterDecayAmbient => [0.18, 0.70, 0.92, 0.48],
    }
}

fn fvr07_vfx_materials(world: &mut World) -> BTreeMap<Fvr07ProductionVfxKind, Handle<StandardMaterial>> {
    use Fvr07ProductionVfxKind::*;
    [SporeDrift, DangerHazardParticles, WaterDecayAmbient]
        .into_iter()
        .map(|kind| {
            let [r, g, b, a] = fvr07_vfx_color(kind);
            let h = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
                base_color: Color::srgba(r, g, b, a),
                alpha_mode: AlphaMode::Blend,
                perceptual_roughness: 0.42,
                cull_mode: None,
                unlit: true,
                ..default()
            });
            (kind, h)
        })
        .collect()
}

fn fvr07_tile_hash(tile: VoxelTileCoord) -> u32 {
    (tile.x as i64 as u64)
        .wrapping_mul(0x9E37_79B1_85EB_CA87)
        .wrapping_add((tile.z as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .rotate_left(17) as u32
}

fn fvr07_vfx_spawns(
    settings: &Fvr03ProductionVoxelRendererSettings,
    tiles: &BTreeMap<VoxelTileCoord, Fvr05ProductionTileSummary>,
) -> Vec<Fvr07VfxSpawn> {
    use Fvr03ProductionVoxelMaterialKind as Mat;
    use Fvr07ProductionVfxKind::*;
    let mut spawns = Vec::with_capacity(settings.production_vfx_marker_cap);
    let per_kind = (settings.production_vfx_marker_cap / 8).clamp(1, 12);
    let ps = if settings.minimum_floor { 0.96 } else { 1.08 };
    for (kind, y_off, base_scale) in [
        (SporeDrift, 0.72, Vec3::splat(0.36)),
        (DangerHazardParticles, 0.62, Vec3::new(0.46, 0.52, 0.46)),
        (WaterDecayAmbient, 0.34, Vec3::new(0.64, 0.07, 0.64)),
    ] {
        for tile in tiles
            .values()
            .filter(|t| match kind {
                SporeDrift => {
                    matches!(t.material, Mat::Decay | Mat::Resource) && fvr07_tile_hash(t.tile).is_multiple_of(3)
                }
                DangerHazardParticles => t.hazard_pressure >= 0.30 || matches!(t.material, Mat::Hazard | Mat::Decay),
                WaterDecayAmbient => matches!(t.material, Mat::Water | Mat::Decay),
            })
            .take(per_kind)
        {
            if spawns.len() >= settings.production_vfx_marker_cap {
                break;
            }
            spawns.push(Fvr07VfxSpawn {
                kind,
                tile: Some(tile.tile),
                stable_id: tile.stable_ref.stable_id,
                translation: Vec3::new(tile.tile.x as f32 + 0.5, tile.height_units + y_off, tile.tile.z as f32 + 0.5),
                scale: base_scale * ps,
                color: fvr07_vfx_color(kind),
                phase: (fvr07_tile_hash(tile.tile) % 10_000) as f32 / 10_000.0,
            });
        }
    }
    spawns
}

#[cfg(feature = "vfx-hanabi")]
fn spawn_fvr07_hanabi_gpu_vfx_emitters(
    world: &mut World,
    settings: &Fvr03ProductionVoxelRendererSettings,
    vfx_spawns: &[Fvr07VfxSpawn],
) -> usize {
    use bevy_hanabi::prelude::*;
    use ProductionFrontendProfileId::*;
    let (emitter_cap, capacity, rate, alpha_scale, particle_size) = match settings.profile_id {
        MinimumSettings30x30 => (2, 64, 2.5, 0.42, 0.085),
        MinSpecComfort1080p => (4, 128, 5.0, 0.45, 0.10),
        Balanced1080p => (6, 192, 8.0, 0.48, 0.11),
        HighSpecScaleUp => (8, 256, 12.0, 0.50, 0.12),
        ResearchScale => (4, 128, 4.0, 0.44, 0.095),
    };
    let mut effects = BTreeMap::new();
    let mut emitted = 0_usize;
    for spawn in vfx_spawns.iter().take(emitter_cap) {
        let effect = effects
            .entry(spawn.kind)
            .or_insert_with(|| {
                let w = ExprWriter::new();
                let mut grad = bevy_hanabi::Gradient::new();
                grad.add_key(
                    0.0,
                    bevy::prelude::Vec4::new(
                        spawn.color[0],
                        spawn.color[1],
                        spawn.color[2],
                        spawn.color[3] * alpha_scale,
                    ),
                );
                grad.add_key(
                    0.72,
                    bevy::prelude::Vec4::new(
                        spawn.color[0],
                        spawn.color[1],
                        spawn.color[2],
                        spawn.color[3] * alpha_scale * 0.62,
                    ),
                );
                grad.add_key(1.0, bevy::prelude::Vec4::splat(0.0));
                let center = w.lit(Vec3::ZERO).expr();
                let radius = w.lit(0.32).expr();
                let speed = w.lit(0.38).expr();
                let age = w.lit(0.0).expr();
                let lifetime = w.lit(1.85).expr();
                world.resource_mut::<Assets<EffectAsset>>().add(
                    EffectAsset::new(capacity, SpawnerSettings::rate(rate.into()), w.finish())
                        .with_name(format!("fvr07-{}", spawn.kind.label()))
                        .init(SetPositionSphereModifier { center, radius, dimension: ShapeDimension::Surface })
                        .init(SetVelocitySphereModifier { center, speed })
                        .init(SetAttributeModifier::new(Attribute::AGE, age))
                        .init(SetAttributeModifier::new(Attribute::LIFETIME, lifetime))
                        .render(ColorOverLifetimeModifier::new(grad))
                        .render(SizeOverLifetimeModifier {
                            gradient: bevy_hanabi::Gradient::constant(Vec3::splat(particle_size)),
                            screen_space_size: false,
                        }),
                )
            })
            .clone();
        world.spawn((
            Name::new(format!("A-Life FVR07 Hanabi GPU VFX {}", spawn.kind.label())),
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
        emitted += 1;
    }
    emitted
}

#[cfg(not(feature = "vfx-hanabi"))]
fn spawn_fvr07_hanabi_gpu_vfx_emitters(
    _: &mut World,
    _: &Fvr03ProductionVoxelRendererSettings,
    _: &[Fvr07VfxSpawn],
) -> usize {
    0
}

fn fvr10_terrain_variation_bucket(
    material: Fvr03ProductionVoxelMaterialKind,
    tile: VoxelTileCoord,
    resource_bias: f32,
    hazard_pressure: f32,
) -> u8 {
    let salt_a = material.label().bytes().fold(0_u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    let salt_b = ((resource_bias * 17.0) as u32) ^ ((hazard_pressure * 31.0) as u32);
    let mut hash = 0x811c9dc5_u32;
    for v in [tile.x as u32, tile.z as u32, salt_a, salt_b] {
        hash ^= v;
        hash = hash.wrapping_mul(0x0100_0193);
        hash ^= hash >> 13;
    }
    (hash % 5) as u8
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
        ProductionCreatureAssemblyRoot { stable_id, organism_id, display_only },
        Fvr04ProductionRuntimeSceneRoot,
    )
}

fn spawn_fvr04_prepared_creature_batch(
    world: &mut World,
    prepared: Fvr04PreparedCreatureBatch,
) -> Fvr04ProductionCreatureSceneResource {
    let Fvr04PreparedCreatureBatch { settings, creatures } = prepared;
    let mut expression_buffer = Vec::with_capacity(creatures.len());
    let (mut stable_lookup_by_raw_id, mut part_families, mut species_archetypes, mut mixed_assembly_count) =
        (BTreeMap::new(), BTreeSet::new(), BTreeSet::new(), 0_usize);
    for c in creatures {
        let v = &c.record.visual;
        species_archetypes.insert(v.appearance.species_archetype);
        let fams: BTreeSet<_> = v.appearance.part_sources.iter_slots().into_iter().map(|(_, f)| f).collect();
        mixed_assembly_count += usize::from(fams.len() > 1);
        part_families.extend(fams);
        let root = world
            .spawn(fvr04_creature_root_bundle(
                (v.stable_id, v.organism_id),
                c.record.tile,
                c.root_transform,
                c.root_visual,
                true,
            ))
            .id();
        world
            .resource_mut::<BevyEntityMap>()
            .bind(root, v.stable_id)
            .expect("validated creature root stable ID must bind");
        hearthling::spawn(world, root, v.appearance);
        stable_lookup_by_raw_id.insert(v.stable_id.raw(), expression_buffer.len());
        expression_buffer.push(Fvr04CreatureExpressionSample {
            stable_id: v.stable_id,
            organism_id: v.organism_id,
            display_label: c.record.display_label,
            brain_class_id: c.record.brain_class_id,
            brain_neuron_count: c.record.brain_neuron_count,
            hunger: v.cues.hunger.value,
            body_energy: None,
            praise_signal: 0.0,
            last_response: None,
            last_attempt_blocked: false,
            fatigue: v.cues.fatigue.value,
            fear: v.cues.fear.value,
            cortisol: v.endocrine.cortisol,
            dopamine: v.endocrine.dopamine,
            reproductive_drive: c.record.reproductive_drive,
            sleep_pressure: v.cues.sleep_pressure.value,
            social: ((c.record.social_affinity + 1.0) * 0.5).clamp(0.0, 1.0),
            fast_memory_count: c.record.fast_memory_count,
            lifetime_memory_count: c.record.lifetime_memory_count,
            memory_record_count: c.record.memory_record_count,
            concept_count: c.record.concept_count,
            unresolved_gap_count: c.record.unresolved_gap_count,
            lifetime_learning_enabled: c.record.lifetime_learning_enabled,
            sleep_phase_raw: c.record.sleep_phase_raw,
            consolidation_state_raw: c.record.consolidation_state_raw,
            last_consolidated_tick: c.record.last_consolidated_tick,
            topology_update_count: c.record.topology_update_count,
            expression: v.expression,
            animation: v.animation,
        });
    }
    let count = expression_buffer.len();
    Fvr04ProductionCreatureSceneResource {
        schema: FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA,
        schema_version: FVR04_PRODUCTION_CREATURE_RENDERER_SCHEMA_VERSION,
        requested_population: settings.requested_population,
        rendered_creature_count: count,
        material_bucket_count: 0,
        mesh_pool_count: 0,
        lod: settings.lod,
        stable_lookup_by_raw_id,
        expression_buffer_is_read_only_projection: true,
        visual_profile: FVR10_CUTE_BIPED_VISUAL_PROFILE,
        mesh_material_version: FVR10_CUTE_BIPED_MATERIAL_VERSION,
        species_archetype_count: species_archetypes.len(),
        creature_root_count: count,
        creature_part_entity_count: 0,
        creature_join_cover_count: 0,
        creature_part_family_count: part_families.len(),
        creature_mixed_assembly_count: mixed_assembly_count,
        creature_shared_mesh_handle_count: 0,
        production_visuals_display_only: true,
        expression_buffer,
    }
}

fn project_authoritative_creature_root_transform<'a>(
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    transform: &mut Transform,
    frame: &'a LiveBrainPresentationFrame,
) -> Option<&'a alife_world::WorldObject> {
    let object =
        frame.object(stable_id).filter(|o| o.kind == WorldObjectKind::Agent && o.organism_id == Some(organism_id))?;
    transform.translation.x = object.position.x;
    transform.translation.z = object.position.z;
    Some(object)
}

#[cfg(any(feature = "gpu-runtime", test))]
fn fvr04_live_creature_visual_record(
    frame: &LiveBrainPresentationFrame,
    appearance: CreatureAppearanceGenome,
    object: &alife_world::WorldObject,
    tile: VoxelTileCoord,
    chunk: VoxelChunkCoord,
) -> Option<Fvr04CreatureVisualRecord> {
    let org_id = object.organism_id?;
    let p = frame.organism(object.id)?;
    if p.organism_id != org_id
        || p.world_entity_id != object.id
        || p.object.kind != WorldObjectKind::Agent
        || p.object.organism_id != Some(org_id)
        || !p.lifecycle.is_alive()
    {
        return None;
    }
    let (action_kind, target_entity) = p.motor.as_ref().map_or((None, None), |m| (m.action_kind, m.target_entity));
    let target_pos = target_entity.and_then(|t| frame.object(t).map(|o| o.position));
    let visual = creature_visual_snapshot_from_parts_with_appearance(
        p.organism_id,
        p.world_entity_id,
        p.object.position,
        target_entity,
        target_pos,
        &p.biochemistry.homeostasis,
        p.sleep_phase,
        action_kind,
        appearance,
    )
    .ok()?;
    let cog = frame.cognitive_for_organism(org_id);
    Some(Fvr04CreatureVisualRecord {
        stable_ref: StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(p.world_entity_id),
            chunk,
            tile: Some(tile),
        },
        tile,
        display_label: p.object.label.clone(),
        brain_class_id: cog.and_then(|s| s.brain_class_id),
        brain_neuron_count: cog.and_then(|s| s.brain_neuron_count),
        social_affinity: p.object.social_affinity,
        reproductive_drive: p.biochemistry.homeostasis.drives.reproductive_drive,
        fast_memory_count: cog.and_then(|s| s.fast_memory_count),
        lifetime_memory_count: cog.and_then(|s| s.lifetime_memory_count),
        memory_record_count: cog
            .and_then(|s| s.fast_memory_count.zip(s.lifetime_memory_count).and_then(|(a, b)| a.checked_add(b))),
        concept_count: cog.and_then(|s| s.concept_count),
        unresolved_gap_count: cog.and_then(|s| s.unresolved_gap_count),
        lifetime_learning_enabled: cog.and_then(|s| s.learning_active),
        sleep_phase_raw: cog.and_then(|s| s.sleep_phase_raw),
        consolidation_state_raw: cog.and_then(|s| s.consolidation_state_raw),
        last_consolidated_tick: cog.and_then(|s| s.last_consolidated_tick),
        topology_update_count: cog.and_then(|s| s.topology_update_count),
        visual,
    })
}

#[cfg(any(feature = "gpu-runtime", test))]
fn append_fvr04_creature_scene_resource(
    scene: &mut Fvr04ProductionCreatureSceneResource,
    added: Fvr04ProductionCreatureSceneResource,
) {
    let offset = scene.expression_buffer.len();
    for (i, sample) in added.expression_buffer.into_iter().enumerate() {
        scene.stable_lookup_by_raw_id.insert(sample.stable_id.raw(), offset + i);
        scene.expression_buffer.push(sample);
    }
    scene.rendered_creature_count = scene.rendered_creature_count.saturating_add(added.rendered_creature_count);
    scene.creature_root_count = scene.creature_root_count.saturating_add(added.creature_root_count);
    scene.creature_part_entity_count =
        scene.creature_part_entity_count.saturating_add(added.creature_part_entity_count);
    scene.creature_join_cover_count = scene.creature_join_cover_count.saturating_add(added.creature_join_cover_count);
}

fn animate_fvr04_creatures(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut seconds: Local<f32>,
    mut creatures: bevy::prelude::Query<
        (&mut Transform, &Fvr04ProductionCreatureVisualMarker),
        Without<hearthling::HearthlingVisual>,
    >,
) {
    if ux.as_ref().is_some_and(|u| u.settings.paused) {
        return;
    }
    let speed = ux.as_ref().map_or(1.0, |u| u.animation_speed);
    *seconds += time.delta_secs().max(0.0) * speed.max(0.0);
    let blend = 1.0 - (-8.0 * time.delta_secs().min(0.05)).exp();
    for (mut tf, m) in &mut creatures {
        let rate = match m.animation {
            CreatureAnimationState::Idle => 1.7,
            CreatureAnimationState::Moving => 5.8,
            CreatureAnimationState::Inspecting | CreatureAnimationState::Curious => 2.7,
            CreatureAnimationState::Interacting | CreatureAnimationState::Signaling => 3.4,
            CreatureAnimationState::Resting => 0.9,
            CreatureAnimationState::Sleeping => 0.45,
            CreatureAnimationState::Hurt | CreatureAnimationState::Afraid => 8.0,
        };
        let pose =
            creature_root_pose(m.animation, (*seconds * rate + m.phase).sin(), (*seconds * 7.0 + m.phase * 1.7).sin());
        let rot = Quat::from_rotation_y(std::f32::consts::PI)
            * Quat::from_euler(EulerRot::XYZ, pose.rotation_xyz[0], pose.rotation_xyz[1], pose.rotation_xyz[2]);
        tf.rotation = tf.rotation.slerp(rot, blend);
        tf.scale = m.base_scale * Vec3::from_array(pose.scale);
    }
}

fn advance_fvr04_animation_phase(seconds: f32, dt: f32, speed: f32, paused: bool) -> f32 {
    if paused {
        seconds
    } else {
        seconds + dt.max(0.0) * speed.max(0.0)
    }
}

fn world_position_for_render(p: Vec3f, _terrain_bound: bool) -> Vec3 {
    Vec3::new(p.x, p.y, p.z)
}

fn sync_fvr11_creature_contact_shadows(
    mut commands: Commands,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        &Transform,
        (With<ProductionCreatureAssemblyRoot>, Without<crate::Fvr11ProductionContactShadow>),
    >,
    mut shadows: bevy::prelude::Query<(Entity, &mut Transform, &mut crate::Fvr11ProductionContactShadow)>,
) {
    let Some(frame) = frame else { return };
    for (entity, mut tf, mut shadow) in &mut shadows {
        let Some(id) = shadow.stable_id else { continue };
        let Some(obj) = frame.current.object(id).filter(|o| o.kind == WorldObjectKind::Agent) else {
            commands.entity(entity).despawn();
            continue;
        };
        let pos = world_position_for_render(obj.position, highlands.is_some());
        let tile = VoxelTileCoord::new(pos.x.floor() as i32, pos.z.floor() as i32);
        shadow.tile = tile;
        let pos = entity_map.bevy_entity(id).and_then(|r| roots.get(r).ok()).map_or(pos, |r| r.translation);
        tf.translation.x = pos.x;
        tf.translation.z = pos.z;
        if let Some(h) = highlands
            .as_deref()
            .and_then(|l| l.0.surface().height(pos.x, pos.z))
            .or_else(|| scene.tile_summaries_by_tile.get(&tile).map(|s| s.height_units))
        {
            tf.translation.y = h + 0.018;
        }
    }
}

#[cfg(not(feature = "vfx-hanabi"))]
fn animate_fvr07_production_vfx(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut seconds: Local<f32>,
    mut markers: bevy::prelude::Query<(&mut Transform, &Fvr07ProductionGpuVfxMarker, &bevy::prelude::ViewVisibility)>,
) {
    if ux.as_ref().is_some_and(|u| u.settings.paused) {
        return;
    }
    *seconds += time.delta_secs().max(0.0) * ux.as_ref().map_or(1.0, |u| u.animation_speed).max(0.0);
    for (mut tf, m, vis) in &mut markers {
        if !vis.get() {
            continue;
        }
        let wave = (*seconds * m.kind.pulse_speed() + m.phase).sin();
        let pulse = (1.0 + wave * 0.10).max(0.84);
        tf.translation = m.base_translation + Vec3::Y * (wave.abs() * m.kind.bob_height());
        tf.scale =
            Vec3::new(m.base_scale.x * pulse, m.base_scale.y * (1.0 + wave.abs() * 0.18), m.base_scale.z * pulse);
    }
}

fn selected_live_creature_object(
    selection: Option<StableVoxelObjectRef>,
    frame: Option<&LiveBrainPresentationFrameResource>,
) -> Option<(WorldEntityId, OrganismId, u64, Vec3f)> {
    let id = selection.filter(|s| s.kind == StableVoxelRefKind::Creature)?.stable_id?;
    let frame = frame?;
    let obj = frame.current.object(id).filter(|o| o.kind == WorldObjectKind::Agent)?;
    Some((id, obj.organism_id?, frame.current.authoritative_world_tick.raw(), obj.position))
}

fn fvr04_live_creature_inspector_text(
    selection: Option<StableVoxelObjectRef>,
    creatures: &Fvr04ProductionCreatureSceneResource,
    live_state: Option<(u64, Vec3f)>,
    frame: Option<&LiveBrainPresentationFrameResource>,
) -> String {
    let live_text = selection.filter(|s| s.kind == StableVoxelRefKind::Creature).and_then(|s| s.stable_id).map_or_else(
        || "LIVE AUTHORITATIVE WORLD\nstate: unavailable".into(),
        |id| match live_state {
            Some((tick, p)) => format!(
                "LIVE AUTHORITATIVE WORLD\nworld tick: {tick}\nworld position: x={:.2} y={:.2} z={:.2}",
                p.x, p.y, p.z
            ),
            None => format!("LIVE AUTHORITATIVE WORLD\nlive state: unavailable for selected stable {}", id.raw()),
        },
    );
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
    let (Some(id), Some(frame)) =
        (selection.filter(|s| s.kind == StableVoxelRefKind::Creature).and_then(|s| s.stable_id), frame)
    else {
        return "LEARNING EXPLANATION\nstate: unavailable".into();
    };
    let Some(cur) = frame.current.organism(id) else {
        return format!("LEARNING EXPLANATION\nstable {}: unavailable", id.raw());
    };
    let org = cur.organism_id;
    let cur_sum = frame.current.tick_summaries.iter().find(|s| s.organism_id == org);
    let prev = frame.previous.organism(id).filter(|r| r.organism_id == org);
    let prev_sum = prev.and_then(|_| frame.previous.tick_summaries.iter().find(|s| s.organism_id == org));
    let action_txt = |row: Option<&WorldOrganismPresentationRow>, sum: Option<&LiveBrainTickSummary>| {
        let act = sum
            .map(|s| (s.selected_action_kind, s.selected_action_id))
            .or_else(|| row.and_then(|r| r.motor.as_ref().map(|m| (m.action_kind, m.action_id))));
        match act {
            None => "unavailable".into(),
            Some((Some(k), Some(aid))) => format!("{k:?} (id {})", aid.raw()),
            Some((Some(k), None)) => format!("{k:?} (id unavailable)"),
            Some((None, Some(aid))) => format!("kind unavailable (id {})", aid.raw()),
            Some((None, None)) => "none".into(),
        }
    };
    let counts = |sum: Option<&LiveBrainTickSummary>| {
        sum.map_or_else(
            || "memory=unavailable learning=unavailable topology=unavailable".into(),
            |s| format!("memory={} learning={} topology={}", s.memory_updates, s.learning_updates, s.topology_updates),
        )
    };
    let outcome = match (prev.and_then(|r| r.outcome.as_ref()), cur.outcome.as_ref()) {
        (Some(p), Some(c)) if p.patch_sealed && c.patch_sealed => {
            if p.patch_success == c.patch_success
                && p.physical_contact == c.physical_contact
                && p.action_failure == c.action_failure
            {
                "unchanged"
            } else {
                "changed"
            }
        }
        _ => "unavailable",
    };
    let sleep = match cur.sleep_phase {
        alife_core::SleepPhase::Awake => "awake",
        alife_core::SleepPhase::EnteringSleep => "entering sleep",
        alife_core::SleepPhase::Consolidating => "consolidating",
        alife_core::SleepPhase::Waking => "waking",
        alife_core::SleepPhase::ForcedRecoverySleep => "recovery sleep",
    };
    format!(
        "LEARNING EXPLANATION\norganism {} | stable world {}\nbody heading: {:.0} deg | head offset: {:.0} deg\naction: previous {} -> current {}\nmeasured joint outcome: {outcome}\nsleep current: {sleep} | work units: {}\nupdates previous: {}\nupdates current: {}",
        org.raw(), id.raw(), cur.object.body_yaw.to_degrees(), cur.object.head_yaw.to_degrees(),
        action_txt(prev, prev_sum), action_txt(Some(cur), cur_sum), cur.sleep_work_units, counts(prev_sum), counts(cur_sum),
    )
}

fn spawn_creature_focus_lantern(app: &mut App) {
    let world = app.world_mut();
    let ring = world.resource_mut::<Assets<Mesh>>().add(bevy::shape::Annulus::new(0.43, 0.48));
    let mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::srgba(0.97, 0.82, 0.44, 0.48),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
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
        .with_children(|p| {
            p.spawn((
                Name::new("Creature focus ground ring"),
                Mesh3d(ring),
                MeshMaterial3d(mat),
                Transform::from_xyz(0.0, -1.50, 0.0).with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                Visibility::Inherited,
                bevy::light::NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                crate::terrain_lighting::player_guide_layer(),
            ));
        });
}

fn spawn_debug_panel(
    world: &mut World,
    name: &'static str,
    text: &'static str,
    size: f32,
    (fg, bg): (Color, Color),
    node: Node,
    marker: impl Component,
) {
    world.spawn((
        Name::new(name),
        Text::new(text),
        TextFont::from_font_size(size),
        TextColor(fg),
        node,
        BackgroundColor(bg),
        Visibility::Hidden,
        marker,
    ));
}

fn spawn_fvr05_production_ux_ui(app: &mut App) {
    let w = app.world_mut();
    let pad = |x, y| bevy::ui::UiRect::axes(Val::Px(x), Val::Px(y));
    spawn_debug_panel(
        w,
        "A-Life FVR05 top runtime bar",
        "A-Life",
        15.0,
        (Color::srgb(0.78, 0.98, 0.88), Color::srgba(0.010, 0.018, 0.018, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(0.0),
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            height: Val::Px(38.0),
            padding: pad(16.0, 8.0),
            ..default()
        },
        Fvr05ProductionTopRuntimeBar,
    );
    spawn_debug_panel(
        w,
        "A-Life FVR05 left production control rail",
        "Simulation",
        12.0,
        (Color::srgb(0.88, 0.94, 0.90), Color::srgba(0.015, 0.030, 0.032, 0.88)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(46.0),
            left: Val::Px(12.0),
            width: Val::Px(270.0),
            max_width: Val::Px(270.0),
            padding: pad(12.0, 12.0),
            ..default()
        },
        Fvr05ProductionLeftControlPanel,
    );
    spawn_debug_panel(
        w,
        "A-Life FVR05 right inspector panel",
        "Inspector",
        13.0,
        (Color::srgb(0.90, 0.98, 0.90), Color::srgba(0.012, 0.026, 0.028, 0.90)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(46.0),
            right: Val::Px(12.0),
            width: Val::Px(360.0),
            max_width: Val::Px(360.0),
            padding: pad(12.0, 12.0),
            ..default()
        },
        Fvr05ProductionRightInspectorPanel,
    );
    spawn_debug_panel(
        w,
        "A-Life FVR05 bottom overlay toolbar",
        "Overlays",
        12.0,
        (Color::srgb(0.86, 0.96, 0.92), Color::srgba(0.012, 0.024, 0.028, 0.88)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(300.0),
            right: Val::Px(280.0),
            bottom: Val::Px(42.0),
            min_height: Val::Px(86.0),
            padding: pad(12.0, 12.0),
            ..default()
        },
        Fvr05ProductionBottomOverlayToolbar,
    );
    spawn_debug_panel(
        w,
        "A-Life FVR05 footer status bar",
        "Status",
        13.0,
        (Color::srgb(0.76, 0.90, 0.92), Color::srgba(0.010, 0.018, 0.020, 0.92)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            bottom: Val::Px(0.0),
            height: Val::Px(34.0),
            padding: pad(16.0, 8.0),
            ..default()
        },
        Fvr05ProductionFooterStatusBar,
    );
}

fn spawn_v0_player_experience_ui(app: &mut App) {
    status_hud::spawn(app.world_mut());
    status_hud::spawn_portrait(app.world_mut());
    care_dock::spawn(app.world_mut());
    save_feedback::spawn(app.world_mut());
    app.world_mut().spawn((
        Name::new("A-Life explicit keyboard help"),
        Visibility::Hidden,
        Text::default(),
        TextFont::from_font_size(16.0),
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
    let auth_changed = authority.as_ref().is_some_and(|s| s.is_changed());
    #[cfg(not(feature = "gpu-runtime"))]
    let auth_changed = false;
    if !ux.is_changed()
        && !auth_changed
        && !settings.as_ref().is_some_and(|s| s.is_changed())
        && !menu_state.as_ref().is_some_and(|s| s.is_changed())
    {
        return;
    }
    if menu_state.as_deref().is_some_and(menu::is_captured) || !ux.debug_mode {
        for (_, mut vis) in &mut strips {
            set_vis_if_changed(&mut vis, false);
        }
        return;
    }
    use crate::player_settings::GameAction::*;
    let key = |a: crate::player_settings::GameAction| {
        settings.as_ref().map_or_else(
            || a.default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
            |s| s.first_key_label(a),
        )
    };
    let mut text = if ux.show_help {
        format!("{} Close help   •   Esc Menu   •   {} Pause   •   {} 1x   {} 2x   {} 4x   {} Max   •   {} Save   {} Load\nLeft drag Pan   •   Right drag Orbit   •   Alt + middle Orbit while building   •   Wheel Zoom   •   {} Isometric   {} Orbit   {} Reset\n{} Previous   {} Next   {} Urgent   {} Find   {} Follow   •   {} Family   {} Map   {} Garden   {} Photo   F12 Screenshot\n{} Feed   {} Move food   {} Pet   {} Play   {} Praise   {} Scold   {} Slap   {} Plant   {} Inspect\nRight hold Lead   •   Shift + right Pick up   •   {} Inventory / store   •   {} Talk   {} Narration   {} Translation   F2 Rename",
            key(ToggleHelp), key(PlayPause), key(Speed1x), key(Speed2x), key(Speed4x), key(SpeedMax), key(QuickSave), key(QuickLoad),
            key(CameraIsometric), key(CameraOrbit), key(CameraReset), key(PrevCreature), key(NextCreature), key(UrgentCreature),
            key(FindCreature), key(FollowToggle), key(OpenFamily), key(OpenMap), key(GardenSurvey), key(PhotoShutter),
            key(PlaceFood), key(MoveFood), key(Pet), key(OfferToy), key(Praise), key(Scold), key(Slap), key(GardenTool), key(Fieldglass),
            key(Inventory), key(OpenSpeech), key(SpeechNarration), key(SpeechTranslation))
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
    let sim_failed =
        authority.as_ref().is_some_and(|s| !s.telemetry.authoritative && s.telemetry.unavailable_reason.is_some());
    #[cfg(not(feature = "gpu-runtime"))]
    let sim_failed = false;
    if sim_failed {
        text.push_str("\nSimulation stopped. F3 for details.");
    } else if let Some(err) = ux.last_error.as_deref() {
        let msg = match err {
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
            "food move source unavailable" => "That food is no longer loose. Choose another food to move.",
            _ if ux.last_action.starts_with("Food move") => {
                "Food wasn't moved. Choose another ground tile; F3 has details."
            }
            _ if ux.last_action.starts_with("Food placement") => {
                "Food wasn't placed. Try another ground tile; F3 has details."
            }
            _ if ux.last_action.starts_with("Load") => {
                "The save couldn't be loaded. Your current world is unchanged. F3 has details."
            }
            _ if ux.last_action == "UX settings save failed" => "Settings couldn't be saved. F3 has details.",
            _ if ux.last_action == "Save failed" || ux.last_action.starts_with("GPU checkpoint save failed") => {
                "The world wasn't saved. Use Save to retry."
            }
            _ => "The last action couldn't finish. F3 has details.",
        };
        text.push('\n');
        text.push_str(msg);
    } else {
        let note = match ux.last_action.as_str() {
            "Food placed" => Some("\nFood placed."),
            "Food moved" => Some("\nFood moved."),
            "Food move cancelled" => Some("\nFood move cancelled."),
            a if a == care_dock::Action::Pet.queued_status() => Some("\nPet queued."),
            a if a == care_dock::Action::Praise.queued_status() => Some("\nPraise queued."),
            a if a == care_dock::Action::Scold.queued_status() => Some("\nScold queued."),
            a if a == care_dock::Action::Slap.queued_status() => Some("\nSlap queued."),
            a if a.starts_with("Plaything offered") => {
                Some("\nPlaything offered. The creature can investigate or ignore it.")
            }
            _ => None,
        };
        if let Some(n) = note {
            text.push_str(n);
        }
        if ux.settings.paused
            && [care_dock::Action::Pet, care_dock::Action::Praise, care_dock::Action::Scold, care_dock::Action::Slap]
                .into_iter()
                .any(|a| ux.last_action == a.queued_status())
        {
            text.push_str(" Resume play to deliver the stimulus.");
        }
        #[cfg(feature = "gpu-runtime")]
        match ux.last_manual_checkpoint_status.as_ref().filter(|_| !ux.manual_save_rejected) {
            Some(crate::GpuManualCheckpointStatus::Queued { .. }) => text.push_str(" | Saving..."),
            Some(crate::GpuManualCheckpointStatus::Complete { .. }) => text.push_str(" | Saved"),
            _ => {}
        }
    }
    if ux.pending_food_move.is_some() && !ux.debug_mode {
        text.push_str(&format!("\nClick ground, then press {} to move food. Esc cancels.", key(MoveFood)));
    }
    for (mut strip, mut vis) in &mut strips {
        set_text_if_changed(&mut strip, &text);
        vis.set_if_neq(if ux.show_help || ux.debug_mode { Visibility::Inherited } else { Visibility::Hidden });
    }
}

fn v0_selected_creature_text(s: &Fvr04CreatureExpressionSample) -> String {
    let trimmed = s.display_label.trim();
    let name = if trimmed.is_empty() || trimmed.starts_with("production-creature-") {
        format!("Creature #{}", s.stable_id.raw())
    } else {
        let words: Vec<_> = trimmed
            .split(['-', '_', ' '])
            .filter(|w| !w.is_empty())
            .map(|w| {
                let mut cs = w.chars();
                cs.next().map(|f| f.to_uppercase().collect::<String>() + cs.as_str()).unwrap_or_default()
            })
            .collect();
        if words.is_empty() {
            "Creature".into()
        } else {
            words.join(" ")
        }
    };
    let bar = |v: f32| {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            "unavailable".into()
        } else {
            let n = (v.clamp(0.0, 1.0) * 8.0).round() as usize;
            format!("[{}{}]", "=".repeat(n), "-".repeat(8 - n))
        }
    };
    let mut text = format!(
        "{name}\n{} | {}\n\nHunger drive  {}\nBody-energy reserve  {}\nFatigue drive  {}\nCalm (1-fear)  {}\nSleep pressure  {}\nPraise hormone  {}",
        s.animation.label(), s.expression.label(), bar(s.hunger), s.body_energy.map_or_else(|| "unavailable".into(), bar),
        bar(s.fatigue), bar(1.0 - s.fear), bar(s.sleep_pressure), bar(s.praise_signal),
    );
    if s.last_attempt_blocked {
        text.push_str("\nCurrent attempt blocked");
    }
    if let Some(r) = s.last_response {
        text.push_str("\n\nLast response: ");
        text.push_str(r);
    }
    text
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn v0_confirmed_creature_response(
    row: &alife_world::WorldOrganismPresentationRow,
    previous: Option<&alife_world::WorldOrganismPresentationRow>,
    target: Option<&alife_world::WorldObject>,
) -> Option<&'static str> {
    use alife_core::{ActionKind, PhysicalContactKind, ReferenceActionFailure};
    let outcome = row.outcome.as_ref().filter(|o| o.patch_sealed);
    if outcome.is_some_and(|o| o.physical_contact == Some(PhysicalContactKind::Consumed)) {
        return Some("Ate food");
    }
    if let Some(prev) = previous.filter(|p| p.organism_id == row.organism_id) {
        let (c, p) = (&row.biochemistry.homeostasis.hormones, &prev.biochemistry.homeostasis.hormones);
        if c.extension[0] > p.extension[0] + 0.01 {
            return Some("Praise signal rose");
        }
        if c.oxytocin > p.oxytocin + 0.01 {
            return Some("Comfort signal rose");
        }
    }
    if let Some(o) = outcome {
        if o.patch_success == Some(false)
            && (o.physical_contact == Some(PhysicalContactKind::Blocked)
                || o.action_failure == Some(ReferenceActionFailure::Blocked))
        {
            return Some("Attempt blocked");
        }
        if o.patch_success == Some(true)
            && target.is_some_and(|t| alife_world::is_player_plaything_label(&t.label))
            && row.motor.as_ref().and_then(|m| m.action_kind) == Some(ActionKind::Inspect)
        {
            return Some("Inspected plaything");
        }
    }
    None
}

// Window::cursor_position is already the end of the frame. Retain the
// button-down position even if a whole drag arrives in one batch.
fn left_press_position<'a>(
    events: impl Iterator<Item = &'a bevy::window::WindowEvent>,
    window: Entity,
) -> Option<Vec2> {
    left_button_position(events, window, true)
}

fn left_button_position<'a>(
    events: impl Iterator<Item = &'a bevy::window::WindowEvent>,
    window: Entity,
    down: bool,
) -> Option<Vec2> {
    use bevy::window::WindowEvent;
    let mut cursor = None;
    let mut found = false;
    for event in events {
        match event {
            WindowEvent::CursorMoved(m) if m.window == window => {
                if found {
                    return m.delta.map(|delta| m.position - delta);
                }
                cursor = Some(m.position);
            }
            WindowEvent::MouseButtonInput(b)
                if b.window == window && b.button == MouseButton::Left && b.state.is_pressed() == down =>
            {
                if cursor.is_some() {
                    return cursor;
                }
                found = true;
            }
            WindowEvent::CursorLeft(e) if e.window == window => cursor = None,
            _ => {}
        }
    }
    None
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RightPress {
    origin: Vec2,
    at: Vec2,
    lift: bool,
}

// ButtonInput holds the final modifier state. Undo only transitions after
// the edge, keeping the two Shift keys independent.
#[cfg(feature = "gpu-runtime")]
fn shift_at_button(
    events: &[&bevy::window::WindowEvent],
    window: Entity,
    button: MouseButton,
    pressed: bool,
    keys: &ButtonInput<KeyCode>,
) -> Option<bool> {
    use bevy::window::WindowEvent;
    let mut left = keys.pressed(KeyCode::ShiftLeft);
    let mut right = keys.pressed(KeyCode::ShiftRight);
    let mut sample = None;
    for event in events.iter().rev() {
        match event {
            WindowEvent::MouseButtonInput(b)
                if b.window == window && b.button == button && b.state.is_pressed() == pressed =>
            {
                // Match the edge used for picking. Left keeps the first
                // press in the frame, right keeps the most recent one.
                sample = Some(left || right);
                if button == MouseButton::Right {
                    break;
                }
            }
            WindowEvent::KeyboardInput(k) if k.window == window && !k.repeat => match k.key_code {
                KeyCode::ShiftLeft => left = !k.state.is_pressed(),
                KeyCode::ShiftRight => right = !k.state.is_pressed(),
                _ => {}
            },
            _ => {}
        }
    }
    sample
}

#[cfg(feature = "gpu-runtime")]
fn right_button_press(
    events: &[&bevy::window::WindowEvent],
    window: Entity,
    cursor: Vec2,
    keys: &ButtonInput<KeyCode>,
) -> Option<RightPress> {
    use bevy::window::WindowEvent;
    let lift = shift_at_button(events, window, MouseButton::Right, true, keys)?;
    // A move before the press gives us its exact position. Otherwise
    // rewind the first motion, failing closed if the delta is unknown.
    let mut position = events
        .iter()
        .find_map(|e| match e {
            WindowEvent::CursorMoved(m) if m.window == window => Some(m.delta.map(|d| m.position - d)),
            _ => None,
        })
        .unwrap_or(Some(cursor));
    let mut origin = None;
    let mut at = cursor;
    for event in events {
        match event {
            WindowEvent::CursorMoved(m) if m.window == window => position = Some(m.position),
            WindowEvent::CursorLeft(e) if e.window == window => return None,
            WindowEvent::WindowFocused(e) if e.window == window && !e.focused => return None,
            WindowEvent::MouseButtonInput(b) if b.window == window && b.button == MouseButton::Right => {
                if b.state.is_pressed() {
                    origin = position;
                    at = cursor;
                } else if origin.is_some() {
                    // Motion after button-up must not turn a tap into a drag.
                    at = position?;
                }
            }
            _ => {}
        }
    }
    Some(RightPress { origin: origin?, at, lift })
}

type PointerControls<'w, 's> = bevy::prelude::Query<
    'w,
    's,
    (
        &'static UiPointer,
        Option<(
            &'static bevy::ui::ComputedNode,
            &'static bevy::ui::UiGlobalTransform,
            &'static bevy::prelude::InheritedVisibility,
        )>,
        Option<&'static bevy::ui::CalculatedClip>,
    ),
>;

// Hover only describes the end of the frame. The Island HUD shares the
// game viewport, and its transforms already include UI scale and safe insets.
fn over_pointer_control(controls: &PointerControls, camera: &Camera, at: Vec2) -> bool {
    let mut point = at * camera.target_scaling_factor().unwrap_or(1.);
    if let Some(viewport) = camera.physical_viewport_rect() {
        if !viewport.as_rect().contains(point) {
            return false;
        }
        point -= viewport.min.as_vec2();
    }
    controls.iter().any(|(_, geometry, clip)| {
        geometry.is_some_and(|(node, pose, visible)| {
            visible.get()
                && !node.is_empty()
                && node.contains_point(*pose, point)
                && clip.is_none_or(|c| c.contains_point(point))
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_fvr03_mouse_selection(
    #[cfg(feature = "gpu-runtime")] (mouse, keys): (Res<ButtonInput<MouseButton>>, Option<Res<ButtonInput<KeyCode>>>),
    #[cfg(not(feature = "gpu-runtime"))] mouse: Res<ButtonInput<MouseButton>>,
    mut events: bevy::prelude::MessageReader<bevy::window::WindowEvent>,
    review: Option<Res<graphics_capture::ReviewPointer>>,
    dock: Option<Res<care_dock::State>>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    cameras: bevy::prelude::Query<(&Camera, &GlobalTransform, Option<&Projection>), With<Fvr03ProductionVoxelCamera>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    highland: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    mut hand: ResMut<god_hand::HandInteraction>,
    #[cfg(feature = "gpu-runtime")] mut beds: orchard::BedPicker,
    interactions: PointerControls,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<ProductionConversationLineageUiState>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
) {
    let blocked = interactions.iter().any(|(i, ..)| *i != UiPointer::None);
    #[cfg(feature = "gpu-runtime")]
    let blocked = blocked || conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts());
    let press = review.is_none() && mouse.just_pressed(MouseButton::Left);
    let press_at =
        if press { windows.single().ok().and_then(|(id, _)| left_press_position(events.read(), id)) } else { None };
    // Garden tools need ground hover, but own the click. A restored hold
    // can also own it before the hand adopts it later this frame.
    let ordinary = orchard::ordinary_hand(dock);
    #[cfg(feature = "gpu-runtime")]
    let carrying = runtime.as_ref().is_some_and(|r| r.runtime.world().player_held_object().is_some());
    #[cfg(feature = "gpu-runtime")]
    let ordinary = ordinary && !carrying;
    #[cfg(feature = "gpu-runtime")]
    let right_down = ordinary
        && review.is_none()
        && !press
        && !mouse.pressed(MouseButton::Left)
        && mouse.just_pressed(MouseButton::Right)
        && hand.held.is_none();
    #[cfg(not(feature = "gpu-runtime"))]
    let right_down = false;
    // Reject invalid origins before PostUpdate can start an orbit.
    hand.right_claimed = right_down;
    #[cfg(feature = "gpu-runtime")]
    let right = right_down
        .then(|| {
            let (id, window) = windows.single().ok()?;
            right_button_press(&events.read().collect::<Vec<_>>(), id, window.cursor_position()?, keys.as_deref()?)
        })
        .flatten();
    events.clear();
    let sample = (|| {
        let (_, window) = windows.single().ok()?;
        if blocked {
            return None;
        }
        let (camera, cam_tf, _projection) = cameras.single().ok()?;
        #[cfg(feature = "gpu-runtime")]
        let chime = || runtime.as_ref().and_then(|l| god_hand::chime_body_pick_id(l.runtime.world()));
        #[cfg(not(feature = "gpu-runtime"))]
        let chime = || None;
        let vp = camera_navigation::game_viewport(window, Some(camera));
        let cursor = match &review {
            Some(p) => vp.min + p.0 * vp.size(),
            #[cfg(feature = "gpu-runtime")]
            None if window.focused && right_down => right?.origin,
            None if window.focused => press_at.or_else(|| window.cursor_position())?,
            None => return None,
        };
        if !cursor.cmpge(vp.min).all() || !cursor.cmplt(vp.max).all() {
            return None;
        }
        if (press || right_down) && over_pointer_control(&interactions, camera, cursor) {
            return None;
        }
        #[cfg(feature = "gpu-runtime")]
        if let Some(p) = right {
            if !p.at.cmpge(vp.min).all()
                || !p.at.cmplt(vp.max).all()
                || camera_navigation::viewport_cursor(window, vp).is_none()
                || (p.at != p.origin && over_pointer_control(&interactions, camera, p.at))
            {
                return None;
            }
            hand.right_claimed = p.lift;
        }
        let ray = camera.viewport_to_world(cam_tf, cursor).ok()?;
        if let Some((point, target)) = sample_fvr03_world_pointer(
            &ray,
            Some(&*scene),
            highland.as_ref().map(|t| &t.0),
            frame.as_ref().map(|f| &f.current),
            &surface,
            chime,
        ) {
            // Resolve only the subject. The Hand and drag camera still need the exact terrain hit.
            #[cfg(feature = "gpu-runtime")]
            let target = if review.is_none() && !carrying && hand.held.is_none() && hand.leading.is_none() {
                beds.target(&ray, point, target)
            } else {
                target
            };
            return Some((Some(point), target, cursor));
        }
        // Only a real terrain miss can expose a silhouette. Reuse the
        // admitted ray and leave the hand without a walk or drop point.
        #[cfg(feature = "gpu-runtime")]
        if highland.is_some() && ordinary && review.is_none() && hand.held.is_none() {
            let Projection::Perspective(lens) = _projection? else { return None };
            let target =
                god_hand::picking::body_before_far_plane(&frame.as_ref()?.current, &surface, &ray, lens.far, chime())?;
            return Some((None, target, cursor));
        }
        None
    })();
    hand.ground = sample.and_then(|(p, _, _)| p);
    #[cfg(feature = "gpu-runtime")]
    {
        let creature =
            right.filter(|_| sample.is_some_and(|(_, target, _)| target.kind == StableVoxelRefKind::Creature));
        hand.right_claimed |= creature.is_some();
        hand.right_press = creature.filter(|p| p.lift || mouse.pressed(MouseButton::Right));
        if let (Some(press), Some((_, target, _)), Some(live)) = (right, sample, runtime.as_ref()) {
            if !press.lift
                && target.kind == StableVoxelRefKind::Resource
                && target.stable_id.is_some_and(|id| live.runtime.world().can_begin_player_hold(id))
            {
                hand.right_claimed = true;
                hand.right_press = Some(press);
            } else {
                toy_play::claim_roll(&mut hand, live.runtime.world(), target, press);
            }
        }
        // Pick the subject once, but aim a fast drag at its endpoint.
        if let Some(p) = hand.right_press.filter(|p| p.at != p.origin) {
            hand.ground = cameras.single().ok().and_then(|(camera, pose, _)| {
                let ray = camera.viewport_to_world(pose, p.at).ok()?;
                pointer_ground(&ray, highland.as_ref().map(|t| &t.0))
            });
        }
    }
    apply_fvr03_pointer_sample(
        &mut selection,
        &mut hand,
        sample.map(|(_, target, _)| target),
        sample.filter(|_| press && ordinary).map(|(_, _, cursor)| cursor),
    );
}

fn pointer_ground(ray: &bevy::shape::Ray3d, terrain: Option<&alife_world::WorldTerrain>) -> Option<Vec3> {
    Some(if let Some(terrain) = terrain {
        let h = terrain.surface().ray_hit(
            Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z),
            Vec3f::new(ray.direction.x, ray.direction.y, ray.direction.z),
            10_000.0,
        )?;
        Vec3::new(h.x, h.y, h.z)
    } else {
        ray.get_point(ray.intersect_plane(Vec3::ZERO, InfinitePlane3d::default())?)
    })
}

fn sample_fvr03_world_pointer(
    ray: &bevy::shape::Ray3d,
    scene: Option<&Fvr03ProductionVoxelSceneResource>,
    terrain: Option<&alife_world::WorldTerrain>,
    frame: Option<&LiveBrainPresentationFrame>,
    surface: &creature_grounding::RenderedTerrainSurface,
    chime: impl FnOnce() -> Option<WorldEntityId>,
) -> Option<(Vec3, StableVoxelObjectRef)> {
    let position = pointer_ground(ray, terrain)?;
    let tile = if terrain.is_some() {
        VoxelTileCoord::new(position.x.floor() as i32, position.z.floor() as i32)
    } else {
        scene?.tile_from_world_position(position)?
    };
    let selected = if frame.is_some() {
        StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        }
    } else {
        scene?.selectable_ref_at_tile(tile)
    };
    let chime = chime();
    if let Some((_, id, kind, p)) =
        frame.and_then(|f| pick_live_object_body_with_chime(f, terrain.is_some(), surface, ray, position, chime))
    {
        let t = VoxelTileCoord::new(p.x.floor() as i32, p.z.floor() as i32);
        return Some((
            position,
            StableVoxelObjectRef {
                kind: if kind == WorldObjectKind::Agent {
                    StableVoxelRefKind::Creature
                } else {
                    StableVoxelRefKind::Resource
                },
                stable_id: Some(id),
                chunk: VoxelChunkCoord::for_tile(16, t),
                tile: Some(t),
            },
        ));
    }
    if selected.kind == StableVoxelRefKind::Creature {
        return Some((position, selected));
    }
    let food = frame.and_then(|f| pick_live_food(f, terrain.is_some(), surface, ray, position));
    let target = food.map_or(selected, |(_, id, ground)| {
        let t = VoxelTileCoord::new(ground.x.floor() as i32, ground.z.floor() as i32);
        StableVoxelObjectRef {
            kind: StableVoxelRefKind::Resource,
            stable_id: Some(id),
            chunk: VoxelChunkCoord::for_tile(16, t),
            tile: Some(t),
        }
    });
    Some((position, target))
}

fn admitted_pick_sphere_entry(ray: &bevy::shape::Ray3d, center: Vec3, radius: f32) -> f64 {
    let dir = (*ray.direction).as_dvec3();
    let off = center.as_dvec3() - ray.origin.as_dvec3();
    let len2 = dir.length_squared();
    let mid = off.dot(dir) / len2;
    let perp2 = (off - dir * mid).length_squared();
    let r = f64::from(radius);
    (mid - ((r * r - perp2).max(0.0) / len2).sqrt()).max(0.0)
}

const CREATURE_PICK_BODY: &[(f32, f32)] = &[(0.35, 0.40), (0.90, 0.48), (1.35, 0.38)];

fn body_entry(ray: &bevy::shape::Ray3d, base: Vec3, samples: &[(f32, f32)], max_dist: f32) -> Option<f64> {
    samples
        .iter()
        .filter_map(|&(lift, r)| {
            let c = base + Vec3::Y * lift;
            let along = (c - ray.origin).dot(*ray.direction);
            (along >= 0.0 && along <= max_dist && (ray.origin + *ray.direction * along).distance_squared(c) <= r * r)
                .then(|| admitted_pick_sphere_entry(ray, c, r))
        })
        .min_by(f64::total_cmp)
}

fn pick_live_object_body_with_chime(
    frame: &LiveBrainPresentationFrame,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::shape::Ray3d,
    ground_hit: Vec3,
    chime: Option<WorldEntityId>,
) -> Option<(f64, WorldEntityId, WorldObjectKind, Vec3)> {
    pick_object_bodies(frame.objects(), terrain_bound, surface, ray, ground_hit, chime)
}

// Hover already has a nearest object. Test just that shape at the wall
// without copying it or manufacturing a second presentation frame.
fn pick_object_bodies<'a>(
    objects: impl Iterator<Item = &'a alife_world::WorldObject>,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::shape::Ray3d,
    ground_hit: Vec3,
    chime: Option<WorldEntityId>,
) -> Option<(f64, WorldEntityId, WorldObjectKind, Vec3)> {
    let max_dist = (ground_hit - ray.origin).length() + 0.5;
    objects
        .filter(|o| {
            !o.consumed
                && o.carried_by.is_none()
                && (matches!(
                    o.kind,
                    WorldObjectKind::Agent | WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::Token
                ) || (o.kind == WorldObjectKind::ActivityToy && chime == Some(o.id)))
        })
        .filter_map(|o| {
            let pos = world_position_for_render(o.position, terrain_bound);
            let chime_shape = [(0.0, o.radius)];
            let (base, samples): (Vec3, &[(f32, f32)]) = match o.kind {
                WorldObjectKind::ActivityToy => {
                    (live_food_projection::care_object_center(o, terrain_bound, surface), &chime_shape)
                }
                WorldObjectKind::Agent => (pos, CREATURE_PICK_BODY),
                WorldObjectKind::Food | WorldObjectKind::Ball => {
                    (live_food_projection::care_object_center(o, terrain_bound, surface), &[(0.0, 0.42)])
                }
                _ => (pos, &[(0.30, 0.42)]),
            };
            let nearest = body_entry(ray, base, samples, max_dist)?;
            Some((nearest, o.id, o.kind, pos))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
}

fn pick_live_food(
    frame: &LiveBrainPresentationFrame,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::shape::Ray3d,
    ground_hit: Vec3,
) -> Option<(f64, WorldEntityId, Vec3)> {
    let max_dist = (ground_hit - ray.origin).length() + 0.42;
    frame
        .objects()
        .filter(|o| o.kind == WorldObjectKind::Food && !o.consumed && o.carried_by.is_none())
        .filter_map(|o| {
            let c = live_food_projection::care_object_center(o, terrain_bound, surface);
            let along = (c - ray.origin).dot(*ray.direction);
            (along >= 0.0
                && along <= max_dist
                && (ray.origin + *ray.direction * along).distance_squared(c) <= 0.42_f32.powi(2))
            .then(|| (admitted_pick_sphere_entry(ray, c, 0.42), o.id, Vec3::new(c.x, 0.0, c.z)))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
}

fn apply_fvr03_pointer_sample(
    selection: &mut Fvr03ProductionVoxelSelectionResource,
    hand: &mut god_hand::HandInteraction,
    hovered: Option<StableVoxelObjectRef>,
    press: Option<Vec2>,
) {
    selection.hovered = hovered;
    let (Some(target), Some(cursor)) = (hovered, press) else { return };
    // A set-down click chooses a landing spot, not a new subject. Keep the
    // recipient selected even if the player has to try a second location.
    if hand.held.is_none() && hand.leading.is_none() && !hand.begin_ground_drag(target, cursor) {
        selection.selected = Some(target);
    }
}

// A focus change still matters while Studio or the Kiln owns player input.
fn install_focus_pause(app: &mut App) {
    app.add_systems(Update, handle_pause_on_focus_loss.before(ProductionVoxelPresentationSet::Input));
}

fn handle_pause_on_focus_loss(
    mut focus_events: MessageReader<WindowFocused>,
    primary: bevy::prelude::Query<Entity, With<bevy::window::PrimaryWindow>>,
    #[cfg(feature = "production-voxel-frontend")] mut kiln: Option<ResMut<hearthling::ferracotta::kiln::Kiln>>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    mut menu: Option<ResMut<menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")] mut schedule: Option<
        ResMut<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>,
    >,
) {
    let primary = primary.single().ok();
    let options = settings.as_deref().map(|s| &s.live_preview().gameplay);
    let enabled = options.map_or(ux.settings.pause_on_focus_loss, |s| s.pause_on_focus_loss);
    let auto_resume = options.is_none_or(|s| s.resume_on_focus_gain);
    for event in focus_events.read().filter(|e| primary.is_none_or(|id| id == e.window)) {
        if event.focused {
            if std::mem::take(&mut ux.focus_suspended) && !menu.as_deref().is_some_and(menu::is_open) {
                #[cfg(feature = "gpu-runtime")]
                if let Some(s) = schedule.as_deref_mut().filter(|s| s.is_paused()) {
                    s.toggle_playback();
                }
                ux.settings.paused = false;
                ux.last_action = "Resumed after returning to the island".into();
            }
        } else if enabled {
            if !auto_resume {
                if let Some(m) = menu.as_deref_mut() {
                    m.note_external_pause();
                }
                #[cfg(feature = "production-voxel-frontend")]
                if let Some(k) = kiln.as_deref_mut() {
                    k.note_external_pause();
                }
            }
            if !ux.settings.paused {
                ux.focus_suspended = auto_resume;
                ux.settings.paused = true;
                ux.last_action = "Paused while away".into();
            }
            #[cfg(feature = "gpu-runtime")]
            if let Some(s) = schedule.as_deref_mut() {
                s.pause();
            }
        }
    }
}

fn fvr05_next_profile(profile: ProductionFrontendProfileId) -> ProductionFrontendProfileId {
    let all = ProductionFrontendProfileId::all();
    all[(all.iter().position(|c| *c == profile).unwrap_or_default() + 1) % all.len()]
}

fn fvr05_overlay_key_pressed(keyboard: &ButtonInput<KeyCode>) -> Option<Fvr05ProductionOverlayKind> {
    if fvr05_overlay_modifier_pressed(keyboard) {
        for (k, o) in [
            (KeyCode::Digit1, Fvr05ProductionOverlayKind::Resources),
            (KeyCode::Digit2, Fvr05ProductionOverlayKind::Danger),
            (KeyCode::Digit3, Fvr05ProductionOverlayKind::ChunkBoundaries),
        ] {
            if keyboard.just_pressed(k) {
                return Some(o);
            }
        }
    }
    keyboard.just_pressed(KeyCode::KeyC).then_some(Fvr05ProductionOverlayKind::ChunkBoundaries)
}

fn fvr05_overlay_modifier_pressed(keyboard: &ButtonInput<KeyCode>) -> bool {
    keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight)
}

type Fvr05PanelVisibilityQueries<'w, 's> = (
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionTopRuntimeBar>>,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionLeftControlPanel>>,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionRightInspectorPanel>>,
    bevy::prelude::Query<'w, 's, &'static mut Visibility, With<Fvr05ProductionBottomOverlayToolbar>>,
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
    for mut v in &mut panels.p0() {
        set_vis_if_changed(&mut v, ux.debug_mode);
    }
    for mut v in &mut panels.p1() {
        set_vis_if_changed(&mut v, menu_chrome);
    }
    for mut v in &mut panels.p2() {
        set_vis_if_changed(&mut v, menu_chrome);
    }
    for mut v in &mut panels.p3() {
        set_vis_if_changed(&mut v, overlay_chrome);
    }
    for mut v in &mut panels.p4() {
        set_vis_if_changed(&mut v, menu_chrome || overlay_chrome);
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
    for (o, mut vis) in &mut overlays {
        spawned.insert(o.kind);
        set_vis_if_changed(&mut vis, ux.active_overlay(o.kind));
    }
    for &kind in Fvr05ProductionOverlayKind::all() {
        if !ux.active_overlay(kind) || spawned.contains(&kind) {
            continue;
        }
        let Some(cells) = cache.cells_by_kind.get(&kind).filter(|c| !c.is_empty()) else { continue };
        let mesh = meshes.add(fvr05_batched_overlay_mesh(cells));
        let mat = assets.overlay_materials.get(&kind).expect("overlay material").clone();
        commands.spawn((
            Name::new(format!("A-Life FVR05 overlay {}", kind.label())),
            Mesh3d(mesh),
            MeshMaterial3d(mat),
            Transform::default(),
            Visibility::Visible,
            Fvr05ProductionOverlayBatch { kind, cell_count: cells.len() },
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
    let text = format!(
        "A-Life | FPS: {:.1} | GPU: {} | {}",
        rate.fps,
        ux.adapter_name,
        if ux.settings.paused { "Paused" } else { "Running" }
    );
    for mut bar in &mut bars {
        set_text_if_changed(&mut bar, &text);
    }
}

fn sync_fvr05_left_control_panel(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut panels: bevy::prelude::Query<&mut Text, With<Fvr05ProductionLeftControlPanel>>,
) {
    if !ux.debug_mode
        || !(ux.settings.show_menu || ux.settings.show_settings)
        || (!ux.is_changed() && !scene.is_changed())
    {
        return;
    }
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
    let error = ux.last_error.as_deref().map_or_else(String::new, |e| format!("\nERROR\n{e}\n"));
    let text = format!(
        "SIMULATION ({})\nSpace/P play-pause: {}\nN step once | 1 1x | 2 Max | 3 Headless max\nHeadless closes the window; stop file path prints in launch log\nS save world + UX | L load\nM menu | G settings | H overlays\nTab inspector | Q next profile\nShift+1-3 or C terrain overlays\n\nQUICK CONTROLS\nfollow selection: {}\npause on focus loss: {}\noverlays: {}\n\nRUN MODE\n{}\n\nLIVE / STARTUP ESTIMATES\nlive creatures {}\nstartup chunks loaded {}\nstartup chunks resident {}\nstartup tiles sampled {}\nstartup mesher {} quads {} face reduction {:.2}x\nconfigured remesh budget {} snapshot dirty {} estimated cached {} deferred {}\nmaterial atlas {}\ncreature visual {}\nbackend {}\n{settings}LAST ACTION\n{}{error}",
        if ux.settings.show_menu { "open" } else { "closed" },
        if ux.settings.paused { "paused" } else { "running" },
        ux.settings.follow_selection, ux.settings.pause_on_focus_loss, ux.settings.show_overlays,
        ux.settings.playback_mode().label(), scene.creature_render_count, scene.visible_chunk_count,
        scene.resident_chunk_count, scene.tile_mesh_count, scene.mesh_stats.mode.label(),
        scene.mesh_stats.emitted_quads, scene.mesh_stats.face_reduction_ratio,
        scene.mesh_stats.remesh_budget_chunks_per_frame, scene.mesh_stats.dirty_chunks,
        scene.mesh_stats.cached_chunks, scene.mesh_stats.skipped_chunks,
        scene.mesh_stats.material_palette_version, FVR10_CUTE_BIPED_VISUAL_PROFILE, ux.selected_backend, ux.last_action
    );
    for mut panel in &mut panels {
        set_text_if_changed(&mut panel, &text);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_fvr05_right_inspector_panel(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<(&ProductionCreatureAssemblyRoot, &Fvr04ProductionCreatureVisualMarker)>,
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
        && !frame.as_ref().is_some_and(|f| f.is_changed())
        && !authority.as_ref().is_some_and(|a| a.is_changed())
    {
        return;
    }
    let tabs = Fvr05ProductionInspectorTab::all()
        .iter()
        .map(|t| if *t == ux.settings.active_inspector_tab { format!("[{}]", t.label()) } else { t.label().into() })
        .collect::<Vec<_>>()
        .join(" | ");
    let live_state =
        selected_live_creature_object(selection.selected, frame.as_deref()).and_then(|(id, org, tick, pos)| {
            entity_map
                .bevy_entity(id)
                .and_then(|e| roots.get(e).ok())
                .is_some_and(|(r, v)| r.stable_id == id && v.stable_id == id && v.organism_id == org)
                .then_some((tick, pos))
        });
    let body = match ux.settings.active_inspector_tab {
        Fvr05ProductionInspectorTab::Creature => {
            let row = live_state.and_then(|_| frame.as_ref()?.current.organism(selection.selected?.stable_id?));
            use alife_world::PresentationEvidence::Unknown;
            format!(
                "{}\n\nPRESENTATION DETAIL\n{}\n{}\n{}",
                fvr04_live_creature_inspector_text(selection.selected, &creatures, live_state, frame.as_deref()),
                selection
                    .selected
                    .and_then(|r| r.stable_id)
                    .and_then(|id| creatures.sample_for_stable_id(id))
                    .map(v0_selected_creature_text)
                    .unwrap_or_else(|| "unavailable".into()),
                status_hud::debug_care_line(row.map_or(&Unknown, |r| &r.last_player_care)),
                status_hud::debug_familiarity_line(row.map_or(&Unknown, |r| &r.familiarity)),
            )
        }
        Fvr05ProductionInspectorTab::Tile => scene.tile_panel_text(selection.selected.or(selection.hovered)),
        Fvr05ProductionInspectorTab::World => scene.world_panel_text(),
        Fvr05ProductionInspectorTab::GpuRuntime => authority.as_ref().map_or_else(
            || "GPU neural: unavailable\nFailure policy: stop learned actions".into(),
            |a| a.telemetry.overlay_text(),
        ),
    };
    let text = format!("{tabs}\n\n{body}");
    for mut panel in &mut panels {
        set_text_if_changed(&mut panel, &text);
    }
}

fn sync_fvr05_bottom_overlay_toolbar(
    ux: Res<Fvr05ProductionUxStateResource>,
    mut panels: bevy::prelude::Query<&mut Text, With<Fvr05ProductionBottomOverlayToolbar>>,
) {
    if !ux.debug_mode || !ux.settings.show_overlays || !ux.is_changed() {
        return;
    }
    let labels: Vec<_> = Fvr05ProductionOverlayKind::all()
        .iter()
        .map(|k| format!("{}={}", k.label(), if ux.settings.enabled_overlays.contains(k) { "on" } else { "off" }))
        .collect();
    let split = labels.len().min(7);
    let text = format!(
        "OVERLAYS\n{}\n{}\nkeys: Shift+1 terrain resources, Shift+2 terrain danger, Shift+3 or C chunk boundaries",
        labels[..split].join(" | "),
        labels[split..].join(" | ")
    );
    for mut panel in &mut panels {
        set_text_if_changed(&mut panel, &text);
    }
}

fn sync_fvr05_footer_status_bar(
    ux: Res<Fvr05ProductionUxStateResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut bars: bevy::prelude::Query<&mut Text, With<Fvr05ProductionFooterStatusBar>>,
) {
    if !ux.debug_mode
        || !(ux.settings.show_menu || ux.settings.show_settings || ux.settings.show_overlays)
        || (!ux.is_changed() && !scene.is_changed())
    {
        return;
    }
    let text = format!(
        "Select LMB | Camera O orbit / I iso / F follow | startup chunks {} | LOD {} | mesher {} {:.2}x | estimated resident bytes {} | backend {} | config {} | sim signature {}",
        scene.visible_chunk_count, scene.creature_lod.label(), scene.mesh_stats.mode.label(),
        scene.mesh_stats.face_reduction_ratio, scene.estimated_resident_bytes, ux.selected_backend,
        ux.ui_settings_path.display(), scene.stable_sim_signature()
    );
    for mut bar in &mut bars {
        set_text_if_changed(&mut bar, &text);
    }
}

fn camera_view_input_systems() -> bevy::ecs::schedule::ScheduleConfigs<bevy::ecs::system::ScheduleSystem> {
    (
        handle_fvr03_camera_mode_input
            .after(menu::handle_input)
            .after(handle_fvr05_production_ux_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::camera_keys_allowed),
        camera_navigation::zoom_camera
            .before(handle_fvr03_camera_mode_input)
            .after(menu::handle_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::world_input_allowed),
    )
        .into_configs()
}

#[allow(clippy::too_many_arguments)]
fn handle_fvr03_camera_mode_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut travel: camera_navigation::CameraTravel,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut cameras: bevy::prelude::Query<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
) {
    use crate::player_settings::{CameraViewMode, GameAction, GamepadAction};
    let idle = ButtonInput::default();
    let keyboard = ux_input::player_keys(&keyboard, &idle);
    let s_ref = settings.as_deref();
    let reset = settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::CameraReset)
        || gamepad_world.as_deref().is_some_and(|g| g.consumed_action(GamepadAction::ResetView));
    if reset {
        if let Some(mut f) = follow {
            f.enabled = false;
        }
        if let Some(mut u) = ux {
            u.debug_mode = false;
            u.settings.follow_selection = false;
            u.settings.show_menu = false;
            u.settings.show_settings = false;
            u.settings.show_overlays = false;
            u.last_action = "Recovered the player view".into();
        }
    }
    let next_mode = if settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::CameraOrbit) {
        Some(Fvr03ProductionVoxelCameraMode::Orbit)
    } else if settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::CameraIsometric) {
        Some(Fvr03ProductionVoxelCameraMode::OrthographicIsometric)
    } else if reset {
        Some(match s_ref.map(|s| s.live_preview().gameplay.default_camera_mode) {
            Some(CameraViewMode::Orbit) => Fvr03ProductionVoxelCameraMode::Orbit,
            _ => Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
        })
    } else {
        None
    };
    let Some(next_mode) = next_mode else { return };
    travel.interrupt();
    let extent = production_camera_extent(scene.profile_id);
    let dist_scale = s_ref.map_or(1.0, |s| s.live_preview().gameplay.default_camera_distance.scale_factor());
    let v2 = terrain.as_deref().filter(|t| island::is_v2(&t.0)).map(|t| &t.0);
    for (mut tf, mut proj, mut cam) in &mut cameras {
        configure_camera_view_and_distance(&mut tf, &mut proj, &mut cam, next_mode, dist_scale, reset, extent, v2);
    }
}

#[allow(clippy::too_many_arguments)]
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
                far: 2600.0,
                ..default()
            });
            return;
        }
        if matches!(&*projection, Projection::Perspective(_)) {
            *projection = Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical { viewport_height: extent },
                scale: if apply_distance { dist_scale } else { 1.0 },
                ..OrthographicProjection::default_3d()
            });
            *transform = production_follow_camera_transform(next_mode, extent, focus - Vec3::Y * 0.70);
            return;
        }
    }
    *transform = production_camera_transform(next_mode, extent);
    if let Projection::Orthographic(o) = &mut *projection {
        o.scaling_mode = ScalingMode::FixedVertical { viewport_height: extent };
        if apply_distance {
            o.scale = dist_scale;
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
        .filter_map(|(i, c)| {
            let id = c.stable_id?;
            let (_, score) = status_hud::urgent_need(frame.organism(id)?)?;
            Some((i, id, score))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.raw().cmp(&a.1.raw())))
        .map(|(i, _, _)| i)
}

#[allow(clippy::too_many_arguments)]
fn handle_fvr04_camera_follow_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut cameras: bevy::prelude::Query<&mut Projection, With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    dock: Option<ResMut<care_dock::State>>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    roots: bevy::prelude::Query<(&ProductionCreatureAssemblyRoot, &Fvr03ProductionVoxelCreatureMarker)>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    hud: Option<Res<status_hud::HudInput>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<crate::ProductionConversationLineageUiState>>,
) {
    #[cfg(feature = "gpu-runtime")]
    if conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts()) {
        return;
    }
    use crate::player_settings::{BindableKey, GameAction, GamepadAction};
    use status_hud::Control;
    let idle = ButtonInput::default();
    let keyboard = ux_input::player_keys(&keyboard, &idle);
    let (s_ref, gw) = (settings.as_deref(), gamepad_world.as_deref());
    let player_mode = ux.as_ref().is_none_or(|s| !s.debug_mode);
    let action = hud.as_ref().and_then(|i| i.action);
    let shift = fvr05_overlay_modifier_pressed(keyboard);
    let tab_bound = s_ref.is_none_or(|s| {
        let slot = s.live_preview().kbm.slot_for(GameAction::NextCreature);
        slot.primary == Some(BindableKey::Tab) || slot.secondary == Some(BindableKey::Tab)
    });
    let tab_cycle = player_mode && tab_bound && keyboard.just_pressed(KeyCode::Tab);
    let previous = settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::PrevCreature)
        || gw.is_some_and(|g| g.consumed_action(GamepadAction::PrevCreature))
        || (tab_cycle && shift);
    let next = settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::NextCreature)
        || gw.is_some_and(|g| g.consumed_action(GamepadAction::NextCreature))
        || (tab_cycle && !shift)
        || action == Some(Control::Next);
    let urgent = (player_mode
        && (settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::UrgentCreature)
            || action == Some(Control::Urgent)))
        || gw.is_some_and(|g| g.consumed_action(GamepadAction::UrgentCreature));
    let listener = match action {
        #[cfg(feature = "gpu-runtime")]
        Some(Control::FindListener(id, organism, _)) => {
            let (Some(dock), Some(frame), Some(speech)) = (dock.as_deref(), frame.as_deref(), conversation.as_deref())
            else {
                return;
            };
            if dock.tools_suspended || dock.confirmed_listener(&frame.current, speech.last_player_emission) != action {
                return;
            }
            Some((id, organism))
        }
        _ => None::<(WorldEntityId, OrganismId)>,
    };
    let recover = listener.is_some()
        || settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::FindCreature)
        || action == Some(Control::Find);
    let follow_toggle = settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::FollowToggle)
        || gw.is_some_and(|g| g.consumed_action(GamepadAction::FollowToggle))
        || action == Some(Control::Follow);
    if !previous && !next && !urgent && !recover && !follow_toggle {
        return;
    }

    let mut selected_creature = selection
        .selected
        .and_then(|s| (s.kind == StableVoxelRefKind::Creature).then_some(s.stable_id).flatten())
        .or(follow.target_stable_id);
    if previous || next || urgent || recover || selected_creature.is_none() {
        let mut creatures: Vec<_> = roots
            .iter()
            .filter(|(r, m)| {
                listener
                    .is_none_or(|(id, organism)| r.stable_id == id && r.organism_id == organism && m.stable_id == id)
            })
            .map(|(r, m)| StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(r.stable_id),
                tile: Some(m.tile),
                chunk: VoxelChunkCoord::for_tile(16, m.tile),
            })
            .collect();
        creatures.sort_unstable_by_key(|c| c.stable_id.map(WorldEntityId::raw));
        // A missing listener must never fall back to the portrait or first resident.
        if (urgent || listener.is_some()) && creatures.is_empty() {
            return;
        }
        if !creatures.is_empty() {
            let current = creatures.iter().position(|c| c.stable_id == selected_creature);
            let urgent_idx = if urgent {
                if let Some(id) = hud.as_ref().and_then(|i| i.urgent) {
                    creatures.iter().position(|c| c.stable_id == Some(id)).filter(|_| {
                        frame.as_ref().and_then(|f| f.current.organism(id)).and_then(status_hud::urgent_need).is_some()
                    })
                } else if hud.is_none() {
                    most_urgent_creature_index(&creatures, frame.as_ref().map(|f| &f.current), selected_creature)
                } else {
                    None
                }
            } else {
                None
            };
            if urgent && urgent_idx.is_none() {
                return;
            }
            let idx = urgent_idx.unwrap_or_else(|| match current {
                Some(i) if previous => (i + creatures.len() - 1) % creatures.len(),
                Some(i) if next => (i + 1) % creatures.len(),
                Some(i) => i,
                None if previous => creatures.len() - 1,
                None => 0,
            });
            selection.selected = Some(creatures[idx]);
            selected_creature = creatures[idx].stable_id;
        }
    }
    let auto_follow = s_ref.is_none_or(|s| s.live_preview().gameplay.auto_follow_selection);
    if let Some(id) = selected_creature {
        // Find is an explicit request for a close view. Cycling or following
        // alone must preserve the player's current zoom level.
        let close_view = recover && terrain.is_some_and(|t| island::is_v2(&t.0));
        if close_view {
            for mut projection in &mut cameras {
                camera_navigation::frame_creature(&mut projection);
            }
        }
        if let Some(mut dock) = dock {
            if close_view {
                dock.found_creature();
            }
            #[cfg(feature = "gpu-runtime")]
            if let (Some(_), Some(frame)) = (listener, frame.as_deref()) {
                dock.visited_listener(&frame.current);
            }
        }
        follow.enabled = if follow_toggle {
            follow.target_stable_id != Some(id) || !follow.enabled
        } else if recover || previous || next {
            true
        } else if urgent {
            auto_follow || follow.enabled
        } else {
            follow.enabled
        };
        follow.target_stable_id = Some(id);
    } else {
        follow.enabled = false;
        follow.target_stable_id = None;
    }
}

fn portrait_zoom(fov: f32) -> f32 {
    ((0.94 - fov) / (0.94 - 0.55)).clamp(0.0, 1.0)
}

fn field_portrait(
    field: Transform,
    body: Vec3,
    yaw: f32,
    framing: impl Into<portrait::Framing>,
    amount: f32,
) -> Transform {
    let portrait::Framing { size, reach } = framing.into();
    if amount <= 0.0 {
        return field;
    }
    let t = amount.clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    let start = field.translation - body - Vec3::Y * 0.70;
    let (radius, heading) = (start.x.hypot(start.z), start.z.atan2(start.x));
    let delta = yaw - heading;
    let (sin, cos) = (heading + delta.sin().atan2(delta.cos()) * t * t).sin_cos();
    let reach = radius * (reach / radius).powf(t);
    let slope = (start.y / radius) * (1.0 - t) + 0.11 * t;
    let focus = body + Vec3::Y * (0.70 * (1.0 - t) + 0.73 * size * t);
    Transform::from_translation(focus + Vec3::new(cos, slope, sin) * reach).looking_at(focus, Vec3::Y)
}

#[derive(Component)]
struct PortraitObstacle;

fn portrait_heading(
    field: Transform,
    body: Vec3,
    yaw: f32,
    framing: portrait::Framing,
    neighbours: &[Vec3],
    mut blocked: impl FnMut(Vec3, Vec3) -> bool,
) -> f32 {
    let size = framing.size;
    let face = body + Vec3::Y * (0.87 * size);
    // Pick a heading on entry only. A passing resident must not make a
    // stationary camera swing around, or change the player's selection.
    let mut best = (u8::MAX, yaw + 0.43);
    for offset in [0.43, -0.43, 0.0, 0.86, -0.86, 1.32, -1.32] {
        let angle = yaw + offset;
        let lens = field_portrait(field, body, angle, framing, 1.0);
        let eye = lens.translation - lens.forward() * 0.18;
        let samples = [0.0, -0.28, 0.28].map(|side| face + lens.right() * (side * size));
        if samples.iter().any(|&p| blocked(p, eye)) {
            continue;
        }
        if neighbours.is_empty() {
            return angle;
        }
        // The centre decides whom a click would reach. If a crowd leaves no
        // completely clear view, prefer that over two unobstructed edges.
        let mut cost = 0;
        for (p, weight) in samples.into_iter().zip([3, 1, 1]) {
            let Ok(dir) = bevy::prelude::Dir3::new(p - eye) else { continue };
            let ray = bevy::shape::Ray3d::new(eye, dir);
            let limit = p.distance(eye) + 0.5;
            let target = body_entry(&ray, body, CREATURE_PICK_BODY, limit).unwrap_or(f64::from(limit));
            if neighbours
                .iter()
                .any(|&other| body_entry(&ray, other, CREATURE_PICK_BODY, limit).is_some_and(|hit| hit < target))
            {
                cost += weight;
            }
        }
        if cost == 0 {
            return angle;
        }
        if cost < best.0 {
            best = (cost, angle);
        }
    }
    best.1
}

fn encounter_camera(field: Transform, body: Vec3, yaw: f32, amount: f32) -> Transform {
    let t = amount.clamp(0.0, 1.0);
    if t == 0.0 {
        return field;
    }
    let t = t * t * (3.0 - 2.0 * t);
    let focus = body + Vec3::Y * 0.70;
    let angle = yaw + 0.43;
    let portrait =
        Transform::from_translation(focus + Vec3::new(angle.cos(), 0.42, angle.sin())).looking_at(focus, Vec3::Y);
    let rotation = field.rotation.slerp(portrait.rotation, t);
    Transform { translation: focus + rotation * Vec3::Z * field.translation.distance(focus), rotation, ..field }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_fvr04_camera_follow(
    mut rays: bevy::picking::mesh_picking::ray_cast::MeshRayCast,
    obstacles: bevy::prelude::Query<(), With<PortraitObstacle>>,
    boulders: bevy::prelude::Query<(&GlobalTransform, &Mesh3d), With<portrait::Boulder>>,
    meshes: Res<Assets<Mesh>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    (follow, landing, mut commands): (
        Res<Fvr04ProductionCreatureFollowResource>,
        Option<Res<camera_navigation::ReturnField>>,
        Commands,
    ),
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        (&ProductionCreatureAssemblyRoot, &Transform, Option<&hearthling::HearthlingVisual>),
        Without<Fvr03ProductionVoxelCamera>,
    >,
    mut cameras: bevy::prelude::Query<
        (&mut Transform, &Fvr03ProductionVoxelCamera, Option<&Projection>),
        Without<ProductionCreatureAssemblyRoot>,
    >,
    #[cfg(feature = "production-voxel-frontend")] rigs: status_hud::PortraitRigs,
    mut portrait: Local<Option<portrait::Portrait>>,
    mut glide: Local<Option<(WorldEntityId, Transform, f32)>>,
) {
    let target = follow.target_stable_id.filter(|_| follow.enabled);
    if landing.as_ref().is_some_and(|view| Some(view.id) != target) {
        commands.remove_resource::<camera_navigation::ReturnField>();
    }
    let Some(id) = target else {
        *portrait = None;
        *glide = None;
        return;
    };
    let Some((body, framing)) = entity_map.bevy_entity(id).and_then(|entity| {
        let (root, tf, visual) = roots.get(entity).ok()?;
        let framing = portrait::Framing::from(visual.map_or(1.0, hearthling::HearthlingVisual::portrait_scale));
        #[cfg(feature = "production-voxel-frontend")]
        let framing = rigs.follow(entity, *tf, framing);
        (root.stable_id == id).then_some((tf.translation, framing))
    }) else {
        *portrait = None;
        *glide = None;
        return;
    };

    let size = framing.size;
    let allow_portrait = settings.as_deref().is_none_or(|s| {
        s.live_preview().gameplay.smooth_portrait_camera && !s.live_preview().accessibility.reduced_motion
    });
    let extent = production_camera_extent(scene.profile_id);
    for (mut transform, camera, projection) in &mut cameras {
        // A saved Follow should track from the same field as the opening
        // camera. Give it up on the first change of target or camera mode.
        let view = landing.as_ref().filter(|view| view.id == id);
        if view.is_some_and(|view| view.mode != camera.mode) {
            commands.remove_resource::<camera_navigation::ReturnField>();
        }
        let view = view.filter(|view| view.mode == camera.mode);
        let field = view.map(|view| view.at(body));
        let (field, amount, perspective) = match projection {
            Some(Projection::Perspective(p)) => {
                (field.unwrap_or_else(|| island::field_view(body)), portrait_zoom(p.fov), true)
            }
            _ => {
                let h = projection.map_or(extent, island::view_height);
                // A Close preset is still a field view until the player zooms in.
                let field_height = camera_navigation::FIELD_HEIGHT.min(view.map_or(extent, |v| v.height));
                (
                    field.unwrap_or_else(|| production_follow_camera_transform(camera.mode, extent, body)),
                    (field_height - h) / (field_height - camera_navigation::ENCOUNTER_HEIGHT),
                    false,
                )
            }
        };
        if !allow_portrait || portrait.as_ref().is_some_and(|p| p.id != id) {
            *portrait = None;
        }
        if allow_portrait && amount > 0.0 && portrait.is_none() {
            *portrait = frame
                .as_deref()
                .and_then(|f| f.current.object(id))
                .filter(|o| o.kind == WorldObjectKind::Agent && !o.consumed)
                .map(|o| {
                    use bevy::picking::mesh_picking::ray_cast::{MeshRayCastSettings, RayCastVisibility};
                    use bevy::prelude::{Dir3, Ray3d};
                    let heading = if perspective {
                        let neighbours: Vec<_> = roots
                            .iter()
                            .filter(|(root, pose, _)| {
                                root.stable_id != id
                                    && pose.translation.xz().distance_squared(body.xz()) <= (framing.reach + 1.).powi(2)
                                    && frame.as_ref().and_then(|f| f.current.object(root.stable_id)).is_some_and(
                                        |other| {
                                            other.kind == WorldObjectKind::Agent
                                                && !other.consumed
                                                && other.carried_by.is_none()
                                        },
                                    )
                            })
                            .map(|(_, pose, _)| pose.translation)
                            .collect();
                        let filter = |e| obstacles.contains(e);
                        let cfg = MeshRayCastSettings::default()
                            .with_visibility(RayCastVisibility::Visible)
                            .with_filter(&filter)
                            .always_early_exit();
                        portrait_heading(field, body, o.body_yaw, framing, &neighbours, |origin, end| {
                            if obstacles.is_empty() {
                                return false;
                            }
                            let d = end - origin;
                            Dir3::new(d).ok().is_some_and(|dir| {
                                rays.cast_ray(Ray3d::new(origin, dir), &cfg)
                                    .first()
                                    .is_some_and(|(_, h)| h.distance <= d.length())
                            })
                        })
                    } else {
                        o.body_yaw
                    };
                    portrait::Portrait { id, heading, shown: 0.0, turn: 0.0 }
                });
        }
        let mut next = field;
        if let Some(portrait::Portrait { heading: yaw, shown, turn, .. }) = portrait.as_mut() {
            if perspective {
                let blend = 1.0 - (-8.0 * time.delta_secs().min(0.1)).exp();
                *shown += (amount - *shown) * blend;
                if (*shown - amount).abs() < 0.001 {
                    *shown = amount;
                }
                next = field_portrait(field, body, *yaw, framing, *shown);
                if *shown > 0.5 {
                    let nearby = boulders.iter().filter_map(|(pose, mesh)| {
                        let range = 5.0 * size + 2.5 * pose.affine().matrix3.x_axis.length();
                        if (pose.translation() - body).length_squared() > range * range {
                            return None;
                        }
                        let verts = meshes.get(&mesh.0)?.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?.as_float3()?;
                        Some(verts.iter().map(move |v| pose.transform_point(Vec3::from(*v))))
                    });
                    let desired = portrait::clearance(next.translation - body, body, size, *turn, nearby);
                    next = portrait::steer(next, body, *shown, turn, desired, time.delta_secs());
                } else {
                    *turn = 0.0;
                }
            } else {
                *shown = amount;
                next = encounter_camera(field, body, *yaw, amount);
            }
            if *shown <= 0.0 && amount <= 0.0 {
                *portrait = None;
            }
        }
        if glide.as_ref().is_some_and(|(t, _, _)| *t != id) {
            *glide = None;
        }
        let (_, origin, elapsed) = glide.get_or_insert((id, *transform, 0.0));
        const GLIDE_SECONDS: f32 = 0.4;
        *elapsed = if ux.as_ref().is_some_and(|u| u.settings.preferences.reduced_motion) {
            GLIDE_SECONDS
        } else {
            (*elapsed + time.delta_secs()).min(GLIDE_SECONDS)
        };
        let t = *elapsed / GLIDE_SECONDS;
        let t = t * t * (3.0 - 2.0 * t);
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
        (&ProductionCreatureAssemblyRoot, &Fvr04ProductionCreatureVisualMarker, &Transform),
        Without<Fvr04ProductionCreatureWorldLabel>,
    >,
    mut lanterns: bevy::prelude::Query<(&mut Transform, &mut Visibility), With<Fvr04ProductionCreatureWorldLabel>>,
) {
    if settings.as_deref().is_some_and(|s| !s.live_preview().interface.show_focus_lantern) {
        for (_, mut vis) in &mut lanterns {
            set_vis_if_changed(&mut vis, false);
        }
        return;
    }
    let live_pos = |t: StableVoxelObjectRef| {
        let id = t.stable_id.filter(|_| t.kind == StableVoxelRefKind::Creature)?;
        let obj = frame.as_ref()?.current.object(id)?;
        let (r, v, pose) = roots.get(entity_map.bevy_entity(id)?).ok()?;
        (obj.kind == WorldObjectKind::Agent
            && !obj.consumed
            && obj.organism_id == Some(v.organism_id)
            && r.stable_id == id
            && v.stable_id == id)
            .then_some(pose.translation + Vec3::Y * 1.55)
    };
    let pos = selection.hovered.and_then(live_pos).or_else(|| selection.selected.and_then(live_pos));
    for (mut tf, mut vis) in &mut lanterns {
        if let Some(p) = pos {
            if tf.translation != p {
                tf.translation = p;
            }
            set_vis_if_changed(&mut vis, true);
        } else {
            set_vis_if_changed(&mut vis, false);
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
    let end = phase31_frame_snapshot(&runtime, &schedule, &presentation);
    if metrics.measurement_started_at.is_none()
        && metrics.launched_at.elapsed() >= PHASE31_WARMUP_DURATION
        && presentation.current.authoritative_world_tick > Tick::ZERO
    {
        metrics.measurement_started_at = Some(now);
        metrics.measurement_completed_at = None;
        metrics.measurement_start_world_tick = Some(presentation.current.authoritative_world_tick.raw());
        metrics.runtime_baseline = Some(runtime.runtime.performance_metrics());
        metrics.scheduler_baseline = Some(schedule.performance_counters());
        metrics.opening_lives = phase31_lives(&runtime.runtime);
        metrics.last_frame_at = now;
        metrics.frame_snapshot = Some(end);
        eprintln!("PHASE31_MEASUREMENT_BEGIN world_tick={}", presentation.current.authoritative_world_tick.raw());
    } else if metrics.measuring() {
        let frame_ns = u64::try_from(now.duration_since(metrics.last_frame_at).as_nanos()).unwrap_or(u64::MAX);
        metrics.frame_ns.push(frame_ns);
        if let Some(start) = metrics.frame_snapshot.replace(end) {
            let update_cpu = std::mem::take(&mut metrics.current_frame_update_cpu);
            if frame_ns > PHASE31_SLOW_FRAME_THRESHOLD_NS {
                metrics.slow_frame_count = metrics.slow_frame_count.saturating_add(1);
            }
            let sample = Phase31SlowFrameSample {
                frame_index: u64::try_from(metrics.frame_ns.len()).unwrap_or(u64::MAX),
                frame_duration_ns: frame_ns,
                world_tick_before: start.world_tick,
                world_tick_after: end.world_tick,
                world_ticks_completed: end.world_tick.saturating_sub(start.world_tick),
                world_objects_before: start.world_objects,
                world_objects_after: end.world_objects,
                organisms_before: start.organisms,
                organisms_after: end.organisms,
                checkpoint_before: start.checkpoint,
                checkpoint_after: end.checkpoint,
                scheduler_attempts: end.scheduler.scheduler_attempts.saturating_sub(start.scheduler.scheduler_attempts),
                scheduler_completed_ticks: end
                    .scheduler
                    .completed_ticks
                    .saturating_sub(start.scheduler.completed_ticks),
                checkpoint_publication_waits: end
                    .scheduler
                    .checkpoint_publication_waits
                    .saturating_sub(start.scheduler.checkpoint_publication_waits),
                checkpoint_failed_waits: end
                    .scheduler
                    .checkpoint_failed_waits
                    .saturating_sub(start.scheduler.checkpoint_failed_waits),
                deferred_catch_up_ticks: end
                    .scheduler
                    .deferred_catch_up_ticks
                    .saturating_sub(start.scheduler.deferred_catch_up_ticks),
                catch_up_ticks_dropped: end
                    .scheduler
                    .catch_up_ticks_dropped
                    .saturating_sub(start.scheduler.catch_up_ticks_dropped),
                scheduler_debt_micros_before: start.scheduler.deferred_debt_micros,
                scheduler_debt_micros_after: end.scheduler.deferred_debt_micros,
                update_cpu,
                renderer_present_and_uninstrumented_residual_ns: frame_ns.saturating_sub(update_cpu.total_ns()),
                runtime: end.runtime.delta_from(start.runtime),
            };
            retain_ranked_slow_frame(&mut metrics.slow_frames, sample);
        }
        metrics.last_frame_at = now;
    }
    if metrics.measurement_completed_at.is_none()
        && metrics.measurement_started_at.is_some_and(|s| now.duration_since(s) >= metrics.measurement_duration)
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
macro_rules! phase31_stage_hook {
    ($fn_name:ident, $total_field:ident, $frame_field:ident) => {
        fn $fn_name(mut metrics: ResMut<Phase31PerformanceMetricsResource>) {
            if metrics.measuring() {
                let elapsed = metrics.take_stage_elapsed_ns();
                metrics.$total_field = metrics.$total_field.saturating_add(elapsed);
                metrics.current_frame_update_cpu.$frame_field = elapsed;
            }
        }
    };
}
#[cfg(feature = "gpu-runtime")]
phase31_stage_hook!(phase31_performance_after_input, input_cpu_ns, input_ns);
#[cfg(feature = "gpu-runtime")]
phase31_stage_hook!(phase31_performance_after_live_gpu_tick, live_gpu_tick_cpu_ns, live_gpu_tick_ns);
#[cfg(feature = "gpu-runtime")]
phase31_stage_hook!(
    phase31_performance_after_authoritative_projection,
    authoritative_projection_cpu_ns,
    authoritative_projection_ns
);
#[cfg(feature = "gpu-runtime")]
phase31_stage_hook!(
    phase31_performance_after_procedural_animation,
    procedural_animation_cpu_ns,
    procedural_animation_ns
);

#[cfg(feature = "gpu-runtime")]
fn phase31_performance_after_ui(
    mut metrics: ResMut<Phase31PerformanceMetricsResource>,
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    schedule: Res<ProductionGpuBrainTickScheduleResource>,
    authority: Res<ProductionGpuBrainAuthorityResource>,
    presentation: Res<LiveBrainPresentationFrameResource>,
    mut exits: MessageWriter<AppExit>,
) {
    let (measuring, draining) = (metrics.measuring(), metrics.draining());
    if !measuring && !draining {
        if schedule.performance_failed() {
            let reason = authority.telemetry.unavailable_reason.as_deref().unwrap_or("production tick schedule failed");
            eprintln!("PHASE31_WARMUP_FAILED {reason}");
            metrics.write_error = Some(reason.into());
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
    let Some(started) = metrics.measurement_started_at.filter(|_| draining) else { return };
    if !runtime.runtime.persistence_terminal_for_shutdown() {
        if metrics
            .measurement_completed_at
            .is_some_and(|c| Instant::now().duration_since(c) >= PHASE31_BENCHMARK_DRAIN_TIMEOUT)
        {
            let diag = runtime.runtime.persistence_shutdown_diagnostics();
            eprintln!("PHASE31_PERSISTENCE_DRAIN_TIMEOUT {diag}");
            metrics.write_error = Some(diag);
            exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        } else {
            std::thread::sleep(PHASE31_BENCHMARK_DRAIN_POLL_INTERVAL);
        }
        return;
    }
    let failed = schedule.performance_failed() || runtime.runtime.persistence_failed_for_shutdown();
    match write_phase31_performance_receipt(
        &metrics,
        &runtime.runtime,
        schedule.performance_counters(),
        presentation.current.authoritative_world_tick.raw(),
        metrics.measurement_completed_at.unwrap_or_else(Instant::now).duration_since(started),
        failed,
        authority.telemetry.authoritative,
    ) {
        Ok(path) => {
            metrics.artifact_path = Some(path);
            exits.write(if failed { AppExit::Error(std::num::NonZeroU8::new(1).unwrap()) } else { AppExit::Success });
        }
        Err(error) => {
            eprintln!("PHASE31_PERFORMANCE_RECEIPT_ERROR error={error}; authority_reason={:?}; scheduler={:?}; persistence={}",
                authority.telemetry.unavailable_reason, schedule.performance_counters(), runtime.runtime.persistence_shutdown_diagnostics());
            metrics.write_error = Some(error.to_string());
            exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn duration_summary(samples: &[u64]) -> serde_json::Value {
    if samples.is_empty() {
        return serde_json::json!({ "count": 0, "total_ns": 0, "p50_ms": null, "p95_ms": null, "p99_ms": null, "max_ms": null, "hitches_over_100ms": 0 });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let pct = |n: usize| {
        sorted[sorted.len().saturating_mul(n).div_ceil(100).saturating_sub(1).min(sorted.len() - 1)] as f64
            / 1_000_000.0
    };
    serde_json::json!({
        "count": sorted.len(),
        "total_ns": sorted.iter().fold(0_u64, |t, v| t.saturating_add(*v)),
        "p50_ms": pct(50), "p95_ms": pct(95), "p99_ms": pct(99),
        "max_ms": *sorted.last().unwrap_or(&0) as f64 / 1_000_000.0,
        "hitches_over_100ms": sorted.iter().filter(|v| **v > 100_000_000).count()
    })
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn gpu_timestamp_ns(ticks: u64, period_ns_q24: u64) -> u64 {
    u64::try_from(u128::from(ticks).saturating_mul(u128::from(period_ns_q24)) >> 24).unwrap_or(u64::MAX)
}

#[cfg(feature = "gpu-runtime")]
fn file_blake3_hex(path: &Path) -> Result<String, GameAppShellError> {
    let mut file = fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0_u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

const FVR03_VISUAL_CAPTURE_AFTER_FRAMES: u32 = 8;
const FVR05_SCREENSHOT_SETTLE_FRAMES: u32 = 2;

#[allow(clippy::too_many_arguments)]
fn request_fvr03_recorded_screenshot(
    mut screenshots: graphics_capture::PrimaryWindowCapture,
    mut capture: ResMut<Fvr03ProductionVoxelScreenshotResource>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    presentation: Option<Res<LiveBrainPresentationFrameResource>>,
    mut ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    #[cfg(feature = "gpu-runtime")] mut conversation: Option<ResMut<ProductionConversationLineageUiState>>,
    #[cfg(feature = "gpu-runtime")] phase31: Option<Res<Phase31PerformanceMetricsResource>>,
    #[cfg(feature = "gpu-runtime")] mut runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    #[cfg(feature = "gpu-runtime")] mut schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    mut overlay_batches: bevy::prelude::Query<&mut Visibility, With<Fvr05ProductionOverlayBatch>>,
    mut exits: MessageWriter<AppExit>,
) {
    if let Some(started) = capture.failure_started {
        #[cfg(feature = "gpu-runtime")]
        {
            if let Some(s) = schedule.as_deref_mut() {
                s.pause();
            }
            if let Some(r) = runtime.as_deref_mut() {
                if let Err(e) = r.runtime.poll_persistence_for_shutdown() {
                    eprintln!("PRODUCTION_CAPTURE_PERSISTENCE_ERROR {e}");
                }
                if !r.runtime.persistence_terminal_for_shutdown()
                    && started.elapsed() < PHASE31_PERSISTENCE_DRAIN_TIMEOUT
                {
                    return;
                }
                if !r.runtime.persistence_terminal_for_shutdown() {
                    eprintln!("PRODUCTION_CAPTURE_DRAIN_TIMEOUT {}", r.runtime.persistence_shutdown_diagnostics());
                }
            }
        }
        #[cfg(not(feature = "gpu-runtime"))]
        let _ = started;
        exits.write(AppExit::Error(std::num::NonZeroU8::new(1).unwrap()));
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let legacy_lifetime = phase31.is_none();
    #[cfg(not(feature = "gpu-runtime"))]
    let legacy_lifetime = true;

    capture.frame = capture.frame.saturating_add(1);
    if capture.measurement_started_at.is_none() && capture.frame >= capture.capture_after_frame {
        capture.measurement_start_frame = capture.frame;
        capture.measurement_started_at = Some(Instant::now());
    }
    if !capture.measurement_written
        && capture.measurement_started_at.is_some()
        && capture.frame >= capture.measurement_start_frame.saturating_add(capture.measurement_sample_frames)
    {
        if let Some(started_at) = capture.measurement_started_at {
            let secs = started_at.elapsed().as_secs_f64().max(0.001);
            if let Err(e) = write_fvr03_performance_artifact(
                &scene,
                Some((f64::from(capture.measurement_sample_frames) / secs, capture.measurement_sample_frames, secs)),
            ) {
                capture.fail(e.to_string());
                return;
            }
        }
        capture.measurement_written = true;
    }
    let ready = capture.frame >= capture.capture_after_frame
        && (|| {
            let id = selection.selected.filter(|s| s.kind == StableVoxelRefKind::Creature)?.stable_id?;
            let cur = &presentation.as_deref()?.current;
            if cur.authoritative_world_tick == Tick::ZERO {
                return None;
            }
            let org = cur.organism(id)?.organism_id;
            (cur.cognitive_for_organism(org).is_some() && cur.tick_summaries.iter().any(|s| s.organism_id == org))
                .then_some(())
        })()
        .is_some();
    if !ready {
        return;
    }

    let ensure_dir = |capture: &mut Fvr03ProductionVoxelScreenshotResource| -> bool {
        if let Some(p) = capture.path.parent() {
            if let Err(e) = fs::create_dir_all(p) {
                capture.fail(format!("cannot create screenshot directory {}: {e}", p.display()));
                return false;
            }
        }
        true
    };
    if !capture.product_screenshot_requested {
        if !ensure_dir(&mut capture) {
            return;
        }
        if let Some(u) = ux.as_mut() {
            u.debug_mode = false;
            u.settings.show_menu = false;
            u.settings.show_settings = false;
            u.settings.show_overlays = false;
            u.last_action = "Capture-mode selection (non-input evidence); requested clean product screenshot".into();
        }
        for mut vis in &mut overlay_batches {
            set_vis_if_changed(&mut vis, false);
        }
        screenshots.request().observe(save_recorded_screenshot(capture.path.clone()));
        capture.product_screenshot_requested = true;
        capture.fvr05_next_capture_frame = capture.frame.saturating_add(FVR05_SCREENSHOT_SETTLE_FRAMES);
        if !capture.developer_overlay {
            capture.fvr05_capture_index = 4;
        }
        return;
    }
    if capture.fvr05_sequence_complete {
        if legacy_lifetime && capture.measurement_written && capture.frame >= capture.fvr05_next_capture_frame {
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
    if !ensure_dir(&mut capture) {
        return;
    }
    if let Some(u) = ux.as_mut() {
        let dev = capture.fvr05_capture_index < 4 || capture.developer_overlay;
        u.debug_mode = dev;
        u.settings.show_menu = dev;
        u.settings.show_settings = dev;
        u.settings.show_overlays = dev;
        u.settings.active_inspector_tab = tab;
        u.last_action = format!("Capture-mode selection (non-input evidence); requested {} tab", tab.label());
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(c) = conversation.as_mut() {
        match capture.fvr05_capture_index {
            4 => c.prepare_recorded_speech_capture(),
            5 => c.prepare_recorded_lineage_capture(),
            _ => c.clear_recorded_capture(),
        }
    }
    let parent = capture.path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let stem = capture.path.file_stem().and_then(|s| s.to_str()).unwrap_or("production_voxel");
    screenshots.request().observe(save_recorded_screenshot(parent.join(format!("{stem}_{suffix}.png"))));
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
        let res =
            screenshot.image.clone().try_into_dynamic().map_err(|e| e.to_string()).and_then(|img| {
                img.to_rgb8().save_with_format(&path, image::ImageFormat::Png).map_err(|e| e.to_string())
            });
        if let Err(e) = res {
            capture.fail(format!("cannot save screenshot {}: {e}", path.display()));
        }
    }
}

fn fvr05_screenshot_step(index: usize) -> Option<(&'static str, Fvr05ProductionInspectorTab)> {
    use Fvr05ProductionInspectorTab::*;
    match index {
        0 => Some(("fvr05_gpu_panel", GpuRuntime)),
        1 => Some(("fvr05_menu_settings_creature", Creature)),
        2 => Some(("fvr05_tile_inspector", Tile)),
        3 => Some(("fvr05_world_inspector", World)),
        4 => Some(("m14_player_speech", Creature)),
        5 => Some(("m14_lineage_library", Creature)),
        _ => None,
    }
}

fn fvr03_material_kind(material: ProceduralTerrainMaterial, tile: VoxelTileCoord) -> Fvr03ProductionVoxelMaterialKind {
    use Fvr03ProductionVoxelMaterialKind::*;
    match material {
        ProceduralTerrainMaterial::SafeGrass => SafeGrass,
        ProceduralTerrainMaterial::NeutralSoil => Soil,
        ProceduralTerrainMaterial::ResourceGrove => Resource,
        ProceduralTerrainMaterial::HazardPressure => {
            if (tile.x + tile.z).rem_euclid(3) == 0 {
                Decay
            } else {
                Hazard
            }
        }
        ProceduralTerrainMaterial::StoneRough => Stone,
        ProceduralTerrainMaterial::Water => Water,
        ProceduralTerrainMaterial::Sand => Sand,
    }
}

fn fvr03_tile_height(material: ProceduralTerrainMaterial, res: f32, haz: f32, rough: f32) -> f32 {
    match material {
        ProceduralTerrainMaterial::Water => 0.18,
        ProceduralTerrainMaterial::Sand => 0.24,
        ProceduralTerrainMaterial::SafeGrass => 0.44,
        ProceduralTerrainMaterial::NeutralSoil => 0.38,
        ProceduralTerrainMaterial::ResourceGrove => 0.64 + res * 0.18,
        ProceduralTerrainMaterial::HazardPressure => 0.72 + haz * 0.24,
        ProceduralTerrainMaterial::StoneRough => 0.82 + rough * 0.46,
    }
    .clamp(0.16, 1.28)
}

fn write_fvr03_performance_artifact(
    scene: &Fvr03ProductionVoxelSceneResource,
    measurement: Option<(f64, u32, f64)>,
) -> Result<PathBuf, GameAppShellError> {
    let root = PathBuf::from(FVR03_PERFORMANCE_ARTIFACT_DIR);
    fs::create_dir_all(&root)?;
    let path = root.join(format!("{}_renderer_diagnostics.json", scene.profile_id.label()));
    let (measured_fps, measured_frame_count, measured_seconds, status) = match measurement {
        Some((fps, frames, secs)) => (
            Some((fps * 100.0).round() / 100.0),
            Some(frames),
            Some((secs * 1000.0).round() / 1000.0),
            "measured-local-smoke-no-broad-claim",
        ),
        None => (None, None, None, "not-measured-no-performance-claim"),
    };
    let json = serde_json::json!({
        "schema": scene.schema, "profile": scene.profile_id.label(), "backend": scene.backend_id,
        "target_fps": scene.target_fps, "visible_chunks": scene.visible_chunk_count,
        "resident_chunks": scene.resident_chunk_count, "tile_mesh_count": scene.tile_mesh_count,
        "mesher_mode": scene.mesh_stats.mode.label(), "material_palette_version": scene.mesh_stats.material_palette_version,
        "visible_voxels": scene.mesh_stats.visible_voxels, "naive_visible_faces": scene.mesh_stats.naive_visible_faces,
        "emitted_quads": scene.mesh_stats.emitted_quads, "face_reduction_ratio": scene.mesh_stats.face_reduction_ratio,
        "remesh_time_micros": scene.mesh_stats.remesh_time_micros, "dirty_chunks": scene.mesh_stats.dirty_chunks,
        "cached_chunks": scene.mesh_stats.cached_chunks, "skipped_chunks": scene.mesh_stats.skipped_chunks,
        "remesh_budget_chunks_per_frame": scene.mesh_stats.remesh_budget_chunks_per_frame, "mesh_cache_key": scene.mesh_stats.cache_key,
        "creature_render_count": scene.creature_render_count, "creature_visual_profile": FVR10_CUTE_BIPED_VISUAL_PROFILE,
        "creature_mesh_material_version": FVR10_CUTE_BIPED_MATERIAL_VERSION, "creature_material_bucket_count": scene.creature_material_bucket_count,
        "creature_lod": scene.creature_lod.label(), "creature_root_count": scene.creature_root_count,
        "creature_part_entity_count": scene.creature_part_entity_count, "creature_join_cover_count": scene.creature_join_cover_count,
        "creature_part_family_count": scene.creature_part_family_count, "creature_mixed_assembly_count": scene.creature_mixed_assembly_count,
        "creature_shared_mesh_handle_count": scene.creature_shared_mesh_handle_count,
        "production_dressing_count": scene.production_dressing_count, "production_vfx_marker_count": scene.production_vfx_marker_count,
        "production_gpu_vfx_emitter_count": scene.production_gpu_vfx_emitter_count, "production_vfx_budget_state": scene.production_vfx_budget_state,
        "production_visuals_display_only": scene.production_visuals_display_only, "production_vfx_uses_hanabi_gpu_particles": scene.production_vfx_uses_hanabi_gpu_particles,
        "estimated_resident_bytes": scene.estimated_resident_bytes, "measured_fps": measured_fps,
        "measured_frame_count": measured_frame_count, "measured_seconds": measured_seconds, "performance_claim_status": status
    });
    fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&json)?))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{BiochemistryState, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
    use alife_world::{HeadlessScenarioBuilder, WorldOrganismRecord};

    #[cfg(windows)]
    #[test]
    fn profile_recovery_retries_a_locked_profile_on_save() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let path = root.path().join("profile.json");
        let mut ux = care_dock::tests::ux();
        ux.ui_settings_path = path.clone();
        ux.settings.source_save_path = "source.json".into();
        ux.settings.runtime_save_path = "runtime.json".into();
        ux.settings.created_world_save_path = "created.json".into();
        ux.settings.asset_manifest_path = "assets.json".into();
        ux.settings.validation_receipt = "ok".into();
        let learned =
            alife_core::SurfaceTokenBinding::try_new("glimmer", alife_core::LanguageTokenId::new(140).unwrap())
                .unwrap();
        let mut disk = ux.settings.clone();
        disk.speech_word_bindings_by_save.insert("world".into(), vec![learned.clone()]);
        disk.to_json_file(&path).unwrap();

        let lock = std::fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let (fallback, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, ux.settings);
        ux.settings = fallback;
        ux.profile_recovery_pending = notice.is_some();
        assert!(ux.settings.speech_word_bindings_by_save.is_empty());
        ux.persist_ui_settings();
        assert!(ux.last_error.is_some() && ux.profile_recovery_pending);
        drop(lock);
        #[cfg(feature = "gpu-runtime")]
        let mut speech = ux.clone();
        ux.settings.paused = true;
        ux.persist_ui_settings();
        assert!(ux.last_error.is_none() && !ux.profile_recovery_pending);
        assert_eq!(ux.settings.speech_word_bindings_by_save["world"], std::slice::from_ref(&learned));
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), ux.settings);

        #[cfg(feature = "gpu-runtime")]
        {
            // A novel word can also be the first write after the lock clears.
            speech.recover_speech_bindings().unwrap();
            assert_eq!(speech.settings.speech_word_bindings_by_save["world"], std::slice::from_ref(&learned));
            let new = alife_core::SurfaceTokenBinding::try_new("saffy", alife_core::LanguageTokenId::new(141).unwrap())
                .unwrap();
            speech.settings.speech_word_bindings_by_save.insert("other".into(), vec![learned.clone()]);
            speech.persist_speech_word_bindings("world", &[learned.clone(), new.clone()]);
            let written = Fvr05ProductionUxSettings::from_json_file(&path).unwrap();
            assert_eq!(written.speech_word_bindings_by_save["world"], [learned, new]);
            // The original window has already recovered. Saving it must still
            // pick up words written in a second, simultaneously open window.
            ux.persist_ui_settings();
            assert!(ux.last_error.is_none());
            assert_eq!(ux.settings.speech_word_bindings_by_save, written.speech_word_bindings_by_save);
            ux.persist_speech_word_bindings("world", &[]);
            let cleared = Fvr05ProductionUxSettings::from_json_file(&path).unwrap();
            assert!(!cleared.speech_word_bindings_by_save.contains_key("world"));
            assert_eq!(cleared.speech_word_bindings_by_save["other"], written.speech_word_bindings_by_save["other"]);
        }
    }

    #[test]
    fn finding_a_recipient_in_a_group_keeps_them_in_front_of_the_hand() {
        let body = Vec3::new(99.25, 9.84, 186.4);
        let field = island::field_view(body);
        let yaw = 0.9;
        let framing = portrait::Framing::from(0.88);
        let angle = |others: &[Vec3]| portrait_heading(field, body, yaw, framing, others, |_, _| false);
        let initial = angle(&[]);
        let axis = Vec3::new(initial.cos(), 0., initial.sin());
        let neighbour = body + axis;
        let in_front = |heading| {
            let eye = field_portrait(field, body, heading, framing, 1.).translation;
            let aim = body + Vec3::Y * 0.87 * framing.size;
            let ray = bevy::shape::Ray3d::new(eye, bevy::prelude::Dir3::new(aim - eye).unwrap());
            let depth = |base| body_entry(&ray, base, CREATURE_PICK_BODY, 6.);
            let target = depth(body).unwrap();
            depth(neighbour).is_none_or(|hit| hit >= target)
        };
        assert!(!in_front(initial), "the original view should pick the neighbour");
        assert!(in_front(angle(&[neighbour])));
        assert_eq!(angle(&[body - axis, body + axis * 7., neighbour + Vec3::Y * 4.]), initial);

        // Scenery takes priority even if the only open view is crowded.
        let only_open = portrait_heading(field, body, yaw, framing, &[neighbour], |_, eye| {
            (eye - body).xz().normalize().dot(axis.xz()) < 0.99
        });
        assert_eq!(only_open, initial);
    }

    #[test]
    fn portrait_camera_clears_posts_and_frames_every_age() {
        let body = Vec3::new(99.25, 9.84, 186.4);
        let field = island::field_view(body);
        let yaw = std::f32::consts::FRAC_PI_2;
        let post = body + Vec3::new(-0.8, 0.9, 2.1);
        let angle = portrait_heading(field, body, yaw, 1.0.into(), &[], |s, e| {
            let t = (post.z - s.z) / (e.z - s.z);
            (0.0..=1.0).contains(&t) && (s.lerp(e, t).x - post.x).abs() < 0.25
        });
        assert!(field_portrait(field, body, angle, 1.0, 1.0).translation.x > body.x);
        assert_eq!(portrait_heading(field, body, yaw, 1.0.into(), &[], |_, _| false), yaw + 0.43);

        assert_eq!(portrait_zoom(island::FIELD_FOV), 0.0);
        assert!((portrait_zoom(0.55) - 1.0).abs() < 1e-5);
        assert_eq!(field_portrait(field, body, 0.0, 1.0, 0.0), field);
        for size in [0.56, 0.86, 1.0] {
            for yaw in [0.0, 1.57, -2.7] {
                let mut prev_r = f32::INFINITY;
                for step in 0..=20 {
                    let pose = field_portrait(field, body, yaw, size, step as f32 / 20.0);
                    let r = pose.translation.distance(body);
                    assert!(r < prev_r && pose.right().y.abs() < 0.001);
                    prev_r = r;
                    if step == 20 {
                        for h in [0.0, 1.48] {
                            let off = body + Vec3::Y * (h * size) - pose.translation;
                            let depth = off.dot(*pose.forward());
                            assert!(depth > 0.0 && off.dot(*pose.up()).abs() < depth * 0.275_f32.tan());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn projection_schedule_order_and_load_cleanup_invariants() {
        // 1. Authoritative root projection
        let make_frame = |kind, id, org, pos| {
            let w = HeadlessScenarioBuilder::new(13).agent("a", OrganismId(7), Vec3f::ZERO).build().unwrap();
            let mut obj = w.object_snapshots().into_iter().next().unwrap();
            obj.id = id;
            obj.kind = kind;
            obj.organism_id = org;
            obj.position = pos;
            LiveBrainPresentationFrame::try_new(Vec::new(), Tick::new(3), vec![obj]).unwrap()
        };
        let (sid, oid) = (WorldEntityId(41), OrganismId(7));
        let mut tf = Transform {
            translation: Vec3::new(-8.0, 1.75, 9.0),
            rotation: Quat::from_rotation_x(0.4),
            scale: Vec3::new(2.0, 3.0, 4.0),
        };
        let orig_rot = tf.rotation;
        let orig_scale = tf.scale;
        assert!(project_authoritative_creature_root_transform(
            sid,
            oid,
            &mut tf,
            &make_frame(WorldObjectKind::Agent, sid, Some(oid), Vec3f::new(1.6, 99.0, -2.6))
        )
        .is_some());
        assert_eq!((tf.translation, tf.rotation, tf.scale), (Vec3::new(1.6, 1.75, -2.6), orig_rot, orig_scale));
        let snap = tf;
        assert!(project_authoritative_creature_root_transform(
            sid,
            oid,
            &mut tf,
            &make_frame(WorldObjectKind::Agent, WorldEntityId(42), Some(oid), Vec3f::ZERO)
        )
        .is_none());
        assert!(project_authoritative_creature_root_transform(
            sid,
            oid,
            &mut tf,
            &make_frame(WorldObjectKind::Agent, sid, Some(OrganismId(8)), Vec3f::ZERO)
        )
        .is_none());
        assert!(project_authoritative_creature_root_transform(
            sid,
            oid,
            &mut tf,
            &make_frame(WorldObjectKind::Food, sid, None, Vec3f::ZERO)
        )
        .is_none());
        assert_eq!(tf, snap);

        // 2. Schedule ordering
        #[derive(Resource, Default)]
        struct Order(Vec<&'static str>);
        let mut app = App::new();
        configure_production_voxel_presentation_schedule(&mut app);
        app.insert_resource(Order::default()).add_systems(
            Update,
            (
                (|mut o: ResMut<Order>| o.0.push("tick")).in_set(ProductionVoxelPresentationSet::LiveGpuTick),
                (|mut o: ResMut<Order>| o.0.push("proj"))
                    .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
                (|mut o: ResMut<Order>| o.0.push("anim")).in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
                (|mut o: ResMut<Order>| o.0.push("read")).in_set(ProductionVoxelPresentationSet::RootReaders),
            ),
        );
        app.update();
        assert_eq!(app.world().resource::<Order>().0, vec!["tick", "proj", "anim", "read"]);

        // 3. Load cleanup
        #[cfg(feature = "gpu-runtime")]
        {
            let mut w = World::new();
            w.spawn((
                ProductionCreatureAssemblyRoot {
                    stable_id: WorldEntityId(1),
                    organism_id: OrganismId(1),
                    display_only: true,
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            w.spawn((
                Fvr07ProductionGpuVfxMarker {
                    kind: Fvr07ProductionVfxKind::SporeDrift,
                    tile: None,
                    stable_id: None,
                    display_only: true,
                    budget_state: "t",
                    base_translation: Vec3::ZERO,
                    base_scale: Vec3::ONE,
                    phase: 0.0,
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            despawn_fvr04_runtime_scene(&mut w);
            assert_eq!(w.query::<&ProductionCreatureAssemblyRoot>().iter(&w).count(), 0);
            assert_eq!(w.query::<&Fvr07ProductionGpuVfxMarker>().iter(&w).count(), 0);
        }
    }

    #[test]
    fn creature_navigation_home_tab_cycling_and_urgent_jump() {
        let mut world = HeadlessScenarioBuilder::new(33)
            .agent("calm", OrganismId(1), Vec3f::ZERO)
            .agent("hungry", OrganismId(2), Vec3f::new(4.0, 0.0, 0.0))
            .agent("tired", OrganismId(3), Vec3f::new(8.0, 0.0, 0.0))
            .build()
            .unwrap();
        let (calm, hungry, tired) =
            (world.entity_id("calm").unwrap(), world.entity_id("hungry").unwrap(), world.entity_id("tired").unwrap());
        let genome = CreatureGenome::early_mammal_founder(
            33,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let pheno = genome.express().unwrap();
        for (id, org, h, f, e) in [(calm, 1, 0.1, 0.1, 0.9), (hungry, 2, 0.92, 0.2, 0.25), (tired, 3, 0.2, 0.80, 0.8)] {
            let mut chem = BiochemistryState::new_with_age(&pheno, Tick::ZERO, Tick::ZERO).unwrap();
            chem.homeostasis.drives.hunger = h;
            chem.homeostasis.drives.fatigue = f;
            chem.body.set_energy(e).unwrap();
            world
                .register_organism_record(
                    WorldOrganismRecord::new(OrganismId(org), id, genome.clone(), pheno.clone(), chem, Tick::ZERO)
                        .unwrap(),
                )
                .unwrap();
        }
        let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();

        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(Fvr03ProductionVoxelSelectionResource { selected: None, hovered: None })
            .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
            .add_systems(Update, handle_fvr04_camera_follow_input);
        for (id, org) in [(calm, 1), (hungry, 2), (tired, 3)] {
            app.world_mut().spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(org), display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile: VoxelTileCoord::new(id.raw() as i32, 0) },
            ));
        }
        // Without authoritative frame, N does not pick arbitrarily
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyN);
        app.world_mut().run_schedule(Update);
        assert!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected.is_none());
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();

        // Home recovers even when auto-follow is off
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.gameplay.auto_follow_selection = false;
        app.insert_resource(settings);
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Home);
        app.world_mut().run_schedule(Update);
        assert!(app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
        assert_eq!(app.world().resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id, Some(calm));
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
        app.world_mut().remove_resource::<settings_runtime::PlayerSettingsState>();

        // With frame: N jumps to hungry, Tab advances to tired, Shift+Tab goes back to hungry
        app.insert_resource(frame);
        for (shift, key, expected) in
            [(false, KeyCode::KeyN, hungry), (false, KeyCode::Tab, tired), (true, KeyCode::Tab, hungry)]
        {
            {
                let mut kb = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
                if shift {
                    kb.press(KeyCode::ShiftLeft);
                }
                kb.press(key);
            }
            app.world_mut().run_schedule(Update);
            assert_eq!(
                app.world().resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id,
                Some(expected)
            );
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
        }
        #[cfg(feature = "gpu-runtime")]
        {
            let w = app.world_mut();
            w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Tab);
            assert!(camera_navigation_only_between_ticks(w));
            drive_camera_between_ticks(w);
            assert_eq!(w.resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id, Some(tired));
            w.resource_mut::<ButtonInput<KeyCode>>().clear();
            w.run_schedule(Update);
            assert_eq!(w.resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id, Some(tired));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn production_curated_reset_dispatch_orders_input_before_live_gpu_tick() {
        use crate::curated_founder_staging::{
            CuratedFounderPublicationStatus as PubSt, CuratedFounderSaveState as SaveSt,
        };
        use crate::gpu_live_runtime::{
            CuratedFounderGpuResidencyState as ResSt, CuratedFounderResetDispatchRejection,
            CuratedFounderResetDispatchResult as DispRes, CuratedFounderResetRuntimeError as RtErr,
            CuratedFounderResetRuntimeEvidence as Ev, CuratedFounderResetRuntimeResult, LiveAgentResetIntent,
        };
        #[derive(Resource, Default)]
        struct Order(Vec<&'static str>);
        #[derive(Resource)]
        struct Port(std::collections::VecDeque<CuratedFounderResetRuntimeResult>, Vec<&'static str>);
        impl CuratedFounderResetRuntimePort for Port {
            fn dispatch_attempt(&mut self, _: LiveAgentResetIntent) -> CuratedFounderResetRuntimeResult {
                self.1.push("attempt");
                self.0.pop_front().unwrap()
            }
            fn dispatch_retry(&mut self) -> CuratedFounderResetRuntimeResult {
                self.1.push("retry");
                self.0.pop_front().unwrap()
            }
        }
        let ev = |status, save_state, proposed: &str, count| Ev {
            status,
            save_state,
            gpu_residency: ResSt::Pending,
            expected_save_digest: (status == PubSt::ArchiveCommittedSaveConflict).then(|| "exp".into()),
            actual_save_digest: (status == PubSt::ArchiveCommittedSaveConflict).then(|| "act".into()),
            proposed_save_digest: proposed.into(),
            cause: (status == PubSt::ArchiveCommittedSaveFailure).then(|| "unknown".into()),
            archive_count: count,
        };
        let intent = || LiveAgentResetIntent {
            final_agents: vec![crate::CuratedFounderAgentInput {
                world_entity_id: WorldEntityId(7),
                organism_id: Some(OrganismId(11)),
                final_population_slot: 0,
                legacy_genome_id: None,
            }],
        };
        let mut app = App::new();
        app.add_message::<ProductionCuratedFounderResetCommand>()
            .insert_resource(ProductionCuratedFounderResetResultResource::default())
            .insert_resource(Order::default())
            .insert_resource(Port(
                std::collections::VecDeque::from([
                    Ok(ev(PubSt::ArchiveCommittedSaveConflict, SaveSt::Conflict, "p1", 3)),
                    Err(RtErr::DurableRefresh {
                        evidence: ev(PubSt::Published, SaveSt::Verified, "p2", 4),
                        error: GameAppShellError::InvalidProductionFrontend { message: "refresh".into() },
                    }),
                ]),
                Vec::new(),
            ));
        configure_production_voxel_presentation_schedule(&mut app);
        app.add_systems(
            Update,
            (
                (|mut cmds: MessageReader<ProductionCuratedFounderResetCommand>,
                  mut p: ResMut<Port>,
                  mut r: ResMut<ProductionCuratedFounderResetResultResource>,
                  mut o: ResMut<Order>| {
                    let v: Vec<_> = cmds.read().cloned().collect();
                    if !v.is_empty() {
                        o.0.push("dispatch");
                        dispatch_production_curated_founder_reset_core(&v, &mut *p, &mut r);
                    }
                })
                .in_set(ProductionVoxelPresentationSet::Input)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
                (|mut o: ResMut<Order>| o.0.push("tick")).in_set(ProductionVoxelPresentationSet::LiveGpuTick),
            ),
        );

        app.world_mut().write_message(ProductionCuratedFounderResetCommand::Attempt(intent()));
        app.update();
        assert_eq!(app.world().resource::<Order>().0, vec!["dispatch", "tick"]);
        assert!(matches!(
            app.world().resource::<ProductionCuratedFounderResetResultResource>().outcome,
            DispRes::Conflict { retryable: true, .. }
        ));

        // Multiple commands in one frame rejected pre-commit
        app.world_mut().write_message(ProductionCuratedFounderResetCommand::Attempt(intent()));
        app.world_mut().write_message(ProductionCuratedFounderResetCommand::Retry);
        app.update();
        assert_eq!(
            app.world().resource::<ProductionCuratedFounderResetResultResource>().outcome,
            DispRes::PreCommitRejected { rejection: CuratedFounderResetDispatchRejection::MultipleCommands }
        );

        // Durable refresh error maps to non-retryable Unknown
        app.world_mut().write_message(ProductionCuratedFounderResetCommand::Retry);
        app.update();
        assert!(matches!(
            app.world().resource::<ProductionCuratedFounderResetResultResource>().outcome,
            DispRes::Unknown { retryable: false, archive_count: 4, .. }
        ));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn active_path_alias_is_not_cross_world_and_pointer_check_refuses_non_files() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let slots = scratch.path().join("world-slots");
        let world1 = slots.join("world-1").join("sanctuary.json");
        let world2 = slots.join("world-2").join("sanctuary.json");
        fs::create_dir_all(world1.parent().unwrap()).unwrap();
        fs::create_dir_all(world2.parent().unwrap()).unwrap();
        fs::write(&world1, b"{}").unwrap();
        fs::write(&world2, b"{}").unwrap();

        let dot_alias = scratch.path().join(".").join("world-slots").join("world-1").join("sanctuary.json");
        assert!(!is_cross_world_load(false, &world2, world1.to_str().unwrap()));
        assert!(is_cross_world_load(true, &world2, world1.to_str().unwrap()));
        assert!(!is_cross_world_load(true, &world1, dot_alias.to_str().unwrap()));
        #[cfg(windows)]
        {
            let canonical = fs::canonicalize(&world1).unwrap();
            let text = canonical.to_str().unwrap();
            let upper = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text).to_ascii_uppercase());
            assert!(!is_cross_world_load(true, &world1, canonical.to_str().unwrap()));
            assert!(!is_cross_world_load(true, &world1, upper.to_str().unwrap()));
            assert!(!is_cross_world_load(true, &upper, canonical.to_str().unwrap()));
        }

        assert!(ensure_regular_save_pointer(&world1).is_ok());
        assert!(ensure_regular_save_pointer(world1.parent().unwrap()).is_err());
        let link = slots.join("world-1").join("linked.json");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&world1, &link).unwrap();
            assert!(ensure_regular_save_pointer(&link).is_err());
        }
        #[cfg(windows)]
        match std::os::windows::fs::symlink_file(&world1, &link) {
            Ok(()) => assert!(ensure_regular_save_pointer(&link).is_err()),
            Err(err) => assert_eq!(err.raw_os_error(), Some(1314)),
        }
    }
}

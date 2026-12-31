//! Bevy terrain, creature, controls, and UI presentation of the live world.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use bevy::prelude::{NonSend, NonSendMut};

use crate::BevyEntityMap;
use alife_core::{OrganismId, Tick, Vec3f, WorldEntityId};
use alife_world::{
    persistence::{GpuRuntimeSaveState, PortableSaveFile},
    CreatureAppearanceGenome, PersistentVoxelWorldSnapshot, ProceduralTerrainMaterial, ProceduralTileCoord,
    ProceduralWorldConfig, StableVoxelObjectRef, StableVoxelRefKind, VoxelChunkCoord, VoxelTileCoord, WorldObjectKind,
    WorldOrganismPresentationRow, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA,
};
use bevy::{
    asset::RenderAssetUsages,
    camera::{OrthographicProjection, ScalingMode},
    ecs::schedule::{IntoScheduleConfigs, SystemSet},
    mesh::Indices,
    prelude::{
        default, AlphaMode, App, Assets, BackgroundColor, ButtonInput, Camera, ChildOf, Children, Color, Commands,
        Component, DetectChanges, DetectChangesMut, DirectionalLight, Entity, EulerRot, GlobalTransform, Handle, Image,
        KeyCode, Local, Mesh, Mesh3d, MeshMaterial3d, MessageReader, MouseButton, Name, Node, PositionType, Projection,
        Quat, Res, ResMut, Resource, StandardMaterial, Text, TextColor, TextFont, Time, Torus, Transform, Update, Val,
        Vec2, Vec3, Vec3Swizzles, Visibility, Window, With, Without, World,
    },
    render::{render_resource::PrimitiveTopology, view::screenshot::Screenshot},
    shape::InfinitePlane3d,
    window::{PrimaryWindow, WindowFocused},
};

use crate::bevy_shell::{BrainAuthority, BrainRuntime, BrainTickSchedule};
use crate::bevy_shell::{LiveBrainPresentationFrame, PresentationFrames};
use crate::terrain_mesh::{build_production_terrain_meshes, TerrainMeshLayer};
use crate::{creature_root_pose, grounded_root_height, CreatureVisualBounds, LiveBrainTickSummary};
use crate::{ConversationLineageUi, RuntimePlaybackState};

mod camera_navigation;
pub(crate) use camera_navigation::{
    camera_navigation_only_between_ticks, drive_camera_between_ticks, is_camera_only_button, is_camera_only_key,
};
pub(crate) use ux_input::{system_chord, try_hud_input_between_ticks};
pub(crate) mod care_dock;
pub(crate) mod classical_soundtrack;
mod creature_grounding;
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

fn overlay_modifier_pressed(keyboard: &ButtonInput<KeyCode>) -> bool {
    keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight)
}
mod graphics_capture;
mod groundlight;
mod hearthling;
mod island;
mod island_feedback;
mod landmarks;
mod live_care_feedback;
mod live_creature_projection;
mod live_food_projection;
mod live_sleep_feedback;
pub(crate) mod menu;
mod motion_clock;
mod orchard;
pub(crate) mod parchment;
mod parchment_glyphs;
mod portrait;
pub(crate) mod renderer_benchmark;
pub(crate) mod sanctuary_audio;
pub(crate) mod sanctuary_ink;
mod save_feedback;
pub(crate) mod settings_runtime;
pub(crate) mod spatial_audio;
pub(crate) mod status_hud;
mod terrain_water;
mod toy_play;
pub(crate) mod ui_kit;
mod ux_input;
mod wildlife;

use crate::{
    creature_visual_snapshot_from_parts_with_appearance,
    production_terrain::{ProductionTerrainSample, ProductionTerrainSampleMap},
    production_voxel_save_with_population,
    terrain_lighting::{
        production_camera_extent, production_camera_transform, production_follow_camera_transform,
        production_shadow_cascade_count, production_shadow_maximum_distance, spawn_production_terrain_camera,
        PRODUCTION_SHADOW_MINIMUM_DISTANCE,
    },
    terrain_materials::{create_production_terrain_material_library, TerrainMaterialLibrary},
    terrain_water::install_animated_water_material,
    CreatureAnimationState, CreatureExpressionState, CreatureVisualSnapshot, FrontendProfileId, GameAppShellError,
    PlaySettings, TerrainSurfaceRole, VoxelLaunchSummary,
};
pub(crate) use live_creature_projection::project_live_world_to_creature_roots;
use ui_kit::{set_text_if_changed, set_vis_if_changed, UiPointer};
use ux_input::handle_production_ux_input;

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
pub const FVR10_CUTE_BIPED_VISUAL_PROFILE: &str = "approved-hearthling-skinned-v2";

const QUALIA_VILLAGE_REVIEW: bool = cfg!(feature = "qualia-village-review");
const _: () = assert!(
    QUALIA_VILLAGE_REVIEW == alife_world::orchard::ORCHARD_COURT_REVIEW,
    "select qualia-village-review through alife_game_app so the safe input and World agree"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VoxelCameraMode {
    OrthographicIsometric,
    Orbit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VoxelMaterialKind {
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
impl VoxelMaterialKind {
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoxelRendererSettings {
    pub profile_id: FrontendProfileId,
    pub tile_stride: u16,
    pub shadow_quality: &'static str,
    pub minimum_floor: bool,
}

impl VoxelRendererSettings {
    pub fn for_profile(profile_id: FrontendProfileId) -> Self {
        let budget = profile_id.budget();
        Self {
            profile_id,
            tile_stride: if profile_id == FrontendProfileId::ResearchScale { 4 } else { 2 },
            shadow_quality: budget.shadow_quality,
            minimum_floor: budget.hard_floor,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CreatureLod {
    FullVoxel,
    CompactVoxel,
    ImpostorVoxel,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreatureRendererSettings {
    pub max_visible_creatures: u16,
    pub lod: CreatureLod,
}

impl CreatureRendererSettings {
    pub fn for_profile(profile_id: FrontendProfileId, requested_population: u16) -> Self {
        use FrontendProfileId::*;
        let lod = match (profile_id, requested_population) {
            (MinimumSettings30x30 | MinSpecComfort1080p, _) => CreatureLod::CompactVoxel,
            (_, p) if p >= 250 => CreatureLod::ImpostorVoxel,
            (_, p) if p >= 100 => CreatureLod::CompactVoxel,
            _ => CreatureLod::FullVoxel,
        };
        Self { max_visible_creatures: profile_id.budget().maximum_profile_population, lod }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreatureExpressionSample {
    pub stable_id: WorldEntityId,
    pub organism_id: OrganismId,
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct CreatureScene {
    pub rendered_creature_count: usize,
    pub expression_buffer: Vec<CreatureExpressionSample>,
    pub stable_lookup_by_raw_id: BTreeMap<u64, usize>,
    pub visual_profile: &'static str,
    pub creature_root_count: usize,
    pub creature_part_entity_count: usize,
    pub creature_join_cover_count: usize,
    pub production_visuals_display_only: bool,
}

impl CreatureScene {
    pub fn sample_for_stable_id(&self, stable_id: WorldEntityId) -> Option<&CreatureExpressionSample> {
        self.stable_lookup_by_raw_id.get(&stable_id.raw()).and_then(|&i| self.expression_buffer.get(i))
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct VoxelScene {
    pub schema: &'static str,
    pub snapshot_schema: String,
    pub profile_id: FrontendProfileId,
    pub population: u16,
    pub uses_internal_voxel_terrain_mesh: bool,
    pub visible_chunk_count: usize,
    pub resident_chunk_count: usize,
    pub tile_mesh_count: usize,
    pub creature_render_count: usize,
    pub selection_ref_count: usize,
    pub estimated_resident_bytes: usize,
    pub material_counts: BTreeMap<VoxelMaterialKind, usize>,
    visible_tiles: BTreeSet<VoxelTileCoord>,
    visible_chunks: BTreeSet<VoxelChunkCoord>,
    tile_heights: BTreeMap<VoxelTileCoord, f32>,
    creature_refs_by_tile: BTreeMap<VoxelTileCoord, StableVoxelObjectRef>,
}

impl VoxelScene {
    pub fn contains_tile(&self, tile: VoxelTileCoord) -> bool {
        self.visible_tiles.contains(&tile) || self.visible_chunks.contains(&VoxelChunkCoord::for_tile(16, tile))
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
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct VoxelSelection {
    pub hovered: Option<StableVoxelObjectRef>,
    pub selected: Option<StableVoxelObjectRef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Resource)]
pub struct CreatureFollow {
    pub enabled: bool,
    pub target_stable_id: Option<WorldEntityId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct VoxelCamera {
    pub mode: VoxelCameraMode,
}
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct VoxelCreatureMarker {
    pub stable_id: WorldEntityId,
    pub tile: VoxelTileCoord,
}
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct CreatureVisualMarker {
    pub stable_id: WorldEntityId,
    pub organism_id: OrganismId,
    pub tile: VoxelTileCoord,
    pub expression: CreatureExpressionState,
    pub animation: CreatureAnimationState,
    pub lod: CreatureLod,
    pub base_translation: Vec3,
    pub base_scale: Vec3,
    pub local_bounds: CreatureVisualBounds,
    pub surface_height: f32,
    pub body_yaw: f32,
    pub head_yaw: f32,
    pub phase: f32,
}
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct CreatureAssemblyRoot {
    pub stable_id: WorldEntityId,
    pub organism_id: OrganismId,
    pub display_only: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
struct RuntimeSceneRoot;
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PresentationSet {
    Input,
    LiveGpuTick,
    AuthoritativeProjection,
    ProceduralAnimation,
    RootReaders,
}
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct VoxelSelectionMarker;
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct CreatureWorldLabel;
#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct VoxelTerrainBatch {
    pub material: VoxelMaterialKind,
    pub tile_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub struct V0PlayerControlStrip;

#[derive(Debug, Clone, PartialEq)]
struct CreatureVisualRecord {
    stable_ref: StableVoxelObjectRef,
    tile: VoxelTileCoord,
    visual: CreatureVisualSnapshot,
}

#[derive(Debug, Resource)]
pub(crate) struct CreatureSpawnContext {
    settings: CreatureRendererSettings,
}
#[derive(Debug, Clone)]
struct RuntimeSceneState {
    returning_village: Option<std::sync::Arc<alife_world::Village>>,
    terrain: Option<alife_world::WorldTerrain>,
    snapshot: PersistentVoxelWorldSnapshot,
    creatures: Vec<CreatureVisualRecord>,
}
#[derive(Resource)]
struct RuntimeSceneAssets {
    selection_material: Handle<StandardMaterial>,
    terrain_materials: TerrainMaterialLibrary,
    selection_mesh: Handle<Mesh>,
}
struct RuntimeSceneCandidate {
    runtime_state: RuntimeSceneState,
    selected: Option<StableVoxelObjectRef>,
    settings: VoxelRendererSettings,
    visible_tiles: BTreeSet<VoxelTileCoord>,
    visible_chunks: BTreeSet<VoxelChunkCoord>,
    tile_heights: BTreeMap<VoxelTileCoord, f32>,
    material_counts: BTreeMap<VoxelMaterialKind, usize>,
    terrain_layers: Vec<TerrainMeshLayer>,
    tile_mesh_count: usize,
}
struct PreparedCreature {
    record: CreatureVisualRecord,
    root_transform: Transform,
    root_visual: CreatureVisualMarker,
}
struct PreparedCreatureBatch {
    creatures: Vec<PreparedCreature>,
}
struct PreparedLighting {
    shadow_cascades: usize,
    shadow_maximum_distance: f32,
    contact_shadow_mesh: Option<Handle<Mesh>>,
    contact_shadow_material: Option<Handle<StandardMaterial>>,
    contact_shadows: Vec<(VoxelTileCoord, Vec3, WorldEntityId)>,
}
struct PreparedRuntimeScene {
    candidate: RuntimeSceneCandidate,
    creatures: PreparedCreatureBatch,
    lighting: PreparedLighting,
}
#[derive(Debug, Default, Resource)]
struct ProductionRuntimeLoadRequest {
    pending: bool,
}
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

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct PlayState {
    pub settings: PlaySettings,
    pub animation_speed: f32,
    pub debug_mode: bool,
    pub show_help: bool,
    pub ui_settings_path: PathBuf,
    pub source_save_path: PathBuf,
    pub asset_root: PathBuf,
    pub shared_asset_root: PathBuf,
    pub profile_id: FrontendProfileId,
    pub population: u16,
    pub save_id: String,
    pub deterministic_seed: u64,
    pub gpu_runtime_state: Option<GpuRuntimeSaveState>,
    pub last_action: String,
    pub last_error: Option<String>,
    // Persist player intent, not a pause imposed by a temporary overlay.
    menu_saved_pause: Option<bool>,
    focus_suspended: bool,
    profile_recovery_pending: bool,
    pending_food_move: Option<WorldEntityId>,
    last_manual_checkpoint_status: Option<crate::GpuManualCheckpointStatus>,
    // The runtime can still be publishing an older request when the next Save fails locally.
    manual_save_rejected: bool,
}

impl PlayState {
    pub fn from_summary(summary: &VoxelLaunchSummary) -> Self {
        let mut settings = summary.ui_settings.clone();
        settings.show_menu = summary.developer_overlay;
        settings.show_settings = false;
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
            population: summary.effective_population,
            save_id: summary.save_metadata.save_id.clone(),
            deterministic_seed: summary.save_metadata.deterministic_seed,
            gpu_runtime_state: Some(summary.gpu_runtime_state.clone()),
            last_action,
            last_error: None,
            menu_saved_pause: None,
            focus_suspended: false,
            profile_recovery_pending: summary.ui_settings_load_error.is_some(),
            pending_food_move: None,
            last_manual_checkpoint_status: None,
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
            let mut prod =
                production_voxel_save_with_population(save, &self.asset_root, self.profile_id, self.population)?;
            if let Some(gpu) = &self.gpu_runtime_state {
                prod = prod.with_gpu_runtime_state(gpu.clone())?;
            }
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

    fn observe_gpu_runtime_save_status(
        &mut self,
        status: &crate::GpuManualCheckpointStatus,
    ) -> save_feedback::SaveStatusTransition {
        match status {
            crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick } => {
                if let Some(gpu) = &mut self.gpu_runtime_state {
                    gpu.last_safe_checkpoint.world_tick = *checkpoint_tick;
                    gpu.last_safe_checkpoint.checkpoint_label = format!(
                        "{}:GpuAuthoritative:checkpoint-tick={}",
                        self.profile_id.label(),
                        checkpoint_tick.raw()
                    );
                }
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

    pub(crate) fn recover_speech_bindings(&mut self) -> Result<(), GameAppShellError> {
        // Check before allocating a new alias, even if no Save has happened yet.
        if self.profile_recovery_pending {
            self.settings.recover_speech_bindings(&self.ui_settings_path)?;
            self.profile_recovery_pending = false;
        }
        Ok(())
    }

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

#[cfg(feature = "gpu-tests")]
pub fn production_archive_birth_manifest_for_test(
    app: &mut App,
    organism_id: OrganismId,
) -> Option<alife_core::Blake3Digest> {
    app.world_mut().get_non_send_mut::<BrainRuntime>().and_then(|r| r.runtime.archive_birth_manifest(organism_id))
}

fn configure_production_voxel_presentation_schedule(app: &mut App) {
    app.configure_sets(
        Update,
        (
            PresentationSet::Input,
            PresentationSet::LiveGpuTick,
            PresentationSet::AuthoritativeProjection,
            PresentationSet::ProceduralAnimation,
            PresentationSet::RootReaders,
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

fn despawn_runtime_scene(world: &mut World) {
    #[cfg(feature = "production-voxel-frontend")]
    hearthling::ferracotta::clear_scene_cache(world);
    let roots: Vec<_> = world.query_filtered::<Entity, With<RuntimeSceneRoot>>().iter(world).collect();
    for root in roots {
        if let Some(mut map) = world.get_resource_mut::<BevyEntityMap>() {
            map.remove_by_entity(root);
        }
        let _ = world.despawn(root);
    }
    for mut vis in world.query_filtered::<&mut Visibility, With<CreatureWorldLabel>>().iter_mut(world) {
        set_vis_if_changed(&mut vis, false);
    }
}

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
    if let Some(mut s) = world.get_resource_mut::<VoxelSelection>() {
        s.hovered = None;
        s.selected = None;
    }
    if let Some(mut f) = world.get_resource_mut::<CreatureFollow>() {
        f.enabled = false;
        f.target_stable_id = None;
    }
    if let Some(mut u) = world.get_resource_mut::<PlayState>() {
        u.settings.selected_stable_id = None;
        u.settings.follow_selection = false;
        u.pending_food_move = None;
    }
    if let Some(profile_id) = world.get_resource::<VoxelScene>().map(|s| s.profile_id) {
        let extent = production_camera_extent(profile_id);
        let distance = world
            .get_resource::<settings_runtime::PlayerSettingsState>()
            .map_or(1.0, |state| state.live_preview().gameplay.default_camera_distance.scale_factor());
        let mut cams =
            world.query_filtered::<(&mut Transform, &mut Projection, &VoxelCamera), Without<CreatureAssemblyRoot>>();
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

fn report_production_runtime_load_failure(world: &mut World, message: String) {
    if let Some(mut ux) = world.get_resource_mut::<PlayState>() {
        ux.last_error = Some(message);
        ux.last_action = "Load failed; current world left unchanged".into();
    }
}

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
        return Err(GameAppShellError::frontend("Saved world pointer must be a regular file"));
    }
    Ok(())
}

fn is_cross_world_load(explicit_slot: bool, save_path: &Path, active_runtime_save_path: &str) -> bool {
    explicit_slot
        && !crate::production_voxel_frontend::same_path_identity(save_path, Path::new(active_runtime_save_path))
}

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
            .get_resource::<PlayState>()
            .ok_or_else(|| GameAppShellError::frontend("FVR05 UX resource missing during runtime load"))?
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
        let population = u16::try_from(loaded.save.creatures.len())
            .map_err(|_| GameAppShellError::frontend("Unsupported saved population"))?;
        crate::production_voxel_frontend::validate_production_population_budget(current_ux.profile_id, population)?;
        let candidate_runtime_state =
            load_runtime_state_from_save(&loaded.save, &resolved_asset_root, current_ux.profile_id, population)?;
        let loaded_save_id = loaded.save.save_id.clone();
        let loaded_seed = loaded.save.deterministic_seed;
        let loaded_tick = loaded.save.world.tick;
        let loaded_class = loaded.save.config.brain_class;
        let candidate_world = loaded.save.restore_headless_world()?;
        let loaded_utterances = candidate_world.audible_utterances();
        let candidate_frame = PresentationFrames::from_authoritative_world(&candidate_world)
            .map_err(|e| GameAppShellError::frontend(format!("FVR04 presentation frame restore failed: {e:?}")))?;
        let (candidate_settings, mut settings_notice) =
            PlaySettings::load_or_recover(&current_ux.ui_settings_path, current_ux.settings.clone());
        let renderer_settings = VoxelRendererSettings::for_profile(current_ux.profile_id);
        for (present, msg) in [
            (world.contains_resource::<CreatureSpawnContext>(), "FVR04 spawn context missing during runtime load"),
            (world.contains_resource::<RuntimeSceneAssets>(), "FVR04 scene assets missing during runtime load"),
            (world.contains_resource::<BrainTickSchedule>(), "production GPU schedule missing during runtime load"),
            (world.contains_resource::<VoxelSelection>(), "FVR03 selection resource missing during runtime load"),
            (world.contains_resource::<CreatureFollow>(), "FVR04 follow resource missing during runtime load"),
        ] {
            alife_core::bail_if!(!present, GameAppShellError::frontend(msg));
        }
        let candidate_scene = prepare_runtime_scene_candidate(candidate_runtime_state, renderer_settings)?;
        let prepared_scene =
            world.resource_scope(|world, mut ctx| prepare_runtime_scene(world, candidate_scene, &mut ctx))?;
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
        world.insert_resource(BrainAuthority { telemetry });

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
        world.resource_mut::<BrainTickSchedule>().reset_after_load(playback, mode);
        {
            let mut ux = world.resource_mut::<PlayState>();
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
            ux.save_id = loaded_save_id.clone();
            ux.deterministic_seed = loaded_seed;
            let profile = ux.profile_id.label();
            if let Some(gpu) = &mut ux.gpu_runtime_state {
                gpu.last_safe_checkpoint.save_id = loaded_save_id.clone();
                gpu.last_safe_checkpoint.world_tick = loaded_tick;
                gpu.last_safe_checkpoint.checkpoint_label =
                    format!("{profile}:GpuAuthoritative:checkpoint-tick={}", loaded_tick.raw());
                if let [bucket] = gpu.class_bucket_allocations.as_mut_slice() {
                    bucket.max_creatures = population.max(1);
                    bucket.brain_class = loaded_class;
                }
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
        let saved_bindings = world.resource::<PlayState>().settings.speech_word_bindings_by_save.clone();
        if let Some(mut conv) = world.get_resource_mut::<ConversationLineageUi>() {
            conv.reset_after_runtime_load(
                &loaded_save_id,
                &saved_bindings,
                &loaded_utterances,
                lineage_root.as_deref(),
            );
        }
        despawn_runtime_scene(world);
        let assets = world.remove_resource::<RuntimeSceneAssets>().expect("FVR04 scene assets validated");
        let (scene, creature_scene) = spawn_runtime_scene_candidate(world, prepared_scene, &assets);
        world.insert_resource(assets);
        world.insert_resource(scene);
        world.insert_resource(creature_scene);
        clear_production_load_focus(world, arrival);
        if let Some(mut ux) = world.get_resource_mut::<PlayState>() {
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

pub fn spawn_production_voxel_scene(app: &mut App, summary: &VoxelLaunchSummary) -> Result<(), GameAppShellError> {
    let save = PortableSaveFile::from_json_file(&summary.save_path)?;
    spawn_production_scene_from_save_inner(app, summary, save, true)
}

pub(crate) fn spawn_production_scene_from_validated_save(
    app: &mut App,
    summary: &VoxelLaunchSummary,
    save: PortableSaveFile,
) -> Result<(), GameAppShellError> {
    spawn_production_scene_from_save_inner(app, summary, save, false)
}

fn spawn_production_scene_from_save_inner(
    app: &mut App,
    summary: &VoxelLaunchSummary,
    save: PortableSaveFile,
    validate_assets: bool,
) -> Result<(), GameAppShellError> {
    app.init_resource::<Assets<Image>>();
    if app.world().contains_resource::<bevy::asset::AssetServer>() {
        island::materials::install(app);
    }
    let settings = VoxelRendererSettings::for_profile(summary.profile_id);
    let creature_settings = CreatureRendererSettings::for_profile(summary.profile_id, summary.effective_population);
    let held = camera_navigation::carried_position(&save);
    let hand = save.world.player_hold.as_ref().map(|h| h.object_id);
    let runtime_state = load_runtime_state_from_save_inner(
        save,
        validate_assets.then_some(summary.asset_root.as_path()),
        summary.profile_id,
        summary.effective_population,
    )?;
    let scene_assets = create_runtime_scene_assets(app, &settings);
    let mut creature_spawn_context = CreatureSpawnContext { settings: creature_settings };
    let mut candidate = prepare_runtime_scene_candidate(runtime_state, settings.clone())?;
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
    let prepared = prepare_runtime_scene(app.world_mut(), candidate, &mut creature_spawn_context)?;
    let arrival = camera_navigation::arrival_target(&prepared, held);
    let (scene, creature_scene) = spawn_runtime_scene_candidate(app.world_mut(), prepared, &scene_assets);
    spawn_production_terrain_camera(app, &settings);
    {
        let world = app.world_mut();
        let mode = match summary.player_settings.gameplay.default_camera_mode {
            crate::player_settings::CameraViewMode::Orbit => VoxelCameraMode::Orbit,
            crate::player_settings::CameraViewMode::Isometric => VoxelCameraMode::OrthographicIsometric,
        };
        let dist_scale = summary.player_settings.gameplay.default_camera_distance.scale_factor();
        let extent = production_camera_extent(settings.profile_id);
        let is_v2 = world
            .get_resource::<creature_grounding::SelectedTerrain>()
            .filter(|t| island::is_v2(&t.0))
            .map(|t| t.0.clone());
        let mut return_field = None;
        for (mut tf, mut proj, mut cam) in
            world.query::<(&mut Transform, &mut Projection, &mut VoxelCamera)>().iter_mut(world)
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

    app.insert_resource(scene)
        .insert_resource(creature_scene)
        .insert_resource(creature_spawn_context)
        .insert_resource(scene_assets)
        .insert_resource(PlayState::from_summary(summary))
        .insert_resource(VoxelSelection { hovered: selected, selected })
        .insert_resource(CreatureFollow {
            enabled: summary.player_settings.gameplay.auto_follow_selection
                && summary.ui_settings.follow_selection
                && hand.is_none_or(|id| selected.and_then(|s| s.stable_id) == Some(id)),
            target_stable_id: selected
                .and_then(|s| (s.kind == StableVoxelRefKind::Creature).then_some(s.stable_id).flatten()),
        });
    app.insert_resource(ProductionRuntimeLoadRequest::default());
    configure_production_voxel_presentation_schedule(app);
    install_focus_pause(app);
    parchment::install_book_face(app);

    app.add_systems(
        bevy::prelude::PostUpdate,
        (
            animate_fvr04_creatures,
            hearthling::animate,
            creature_grounding::ground_creatures.after(hearthling::animate).after(animate_fvr04_creatures),
            sync_creature_contact_shadows.after(creature_grounding::ground_creatures),
            sync_creature_label.after(creature_grounding::ground_creatures),
        )
            .before(bevy::app::AnimationSystems)
            .before(sync_camera_follow)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_systems(bevy::prelude::PostUpdate, wildlife::present.before(bevy::transform::TransformSystems::Propagate));
    graphics_capture::install(app);
    renderer_benchmark::install(app);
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
            sync_camera_follow,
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
    app.add_systems(
        bevy::prelude::PostUpdate,
        orchard::fx::frame_hand_focus.after(menu::island_map::glide).before(island::constrain_camera),
    );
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
            .in_set(PresentationSet::AuthoritativeProjection),
    );
    app.add_systems(Update, island_feedback::sync.in_set(PresentationSet::RootReaders));
    landmarks::install(app);
    groundlight::install(app);
    app.add_systems(
        Update,
        (project_live_world_to_creature_roots, live_food_projection::sync_care_objects)
            .in_set(PresentationSet::AuthoritativeProjection),
    )
    .add_systems(
        Update,
        (
            status_hud::collect_input.before(care_dock::collect_input),
            care_dock::collect_input.before(menu::handle_input),
            handle_mouse_selection
                .run_if(ordinary_world_input)
                .before(god_hand::input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            god_hand::input
                .run_if(ordinary_world_input)
                .run_if(orchard::ordinary_hand)
                .before(handle_production_ux_input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
            camera_view_input_systems(),
            handle_camera_follow_input
                .after(god_hand::input)
                .before(handle_production_ux_input)
                .after(menu::handle_input)
                .run_if(menu::world_input_allowed)
                .run_if(status_hud::navigation_input_allowed),
            handle_production_ux_input.after(menu::handle_input),
        )
            .in_set(PresentationSet::Input),
    )
    .add_systems(
        Update,
        (god_hand::highlight, live_sleep_feedback::sync, live_care_feedback::sync).in_set(PresentationSet::RootReaders),
    )
    .add_systems(
        Update,
        (sync_v0_player_control_strip, care_dock::sync, status_hud::sync, save_feedback::sync)
            .chain()
            .in_set(PresentationSet::RootReaders),
    );
    #[cfg(feature = "production-voxel-frontend")]
    app.configure_sets(bevy::prelude::PostUpdate, bevy_ferracotta::FerracottaPresentation.before(sync_camera_follow));
    app.add_systems(
        bevy::prelude::PostUpdate,
        status_hud::frame_portrait.after(sync_camera_follow).before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_systems(
        bevy::prelude::PostUpdate,
        status_hud::isolate_portrait.after(bevy::camera::visibility::VisibilitySystems::CheckVisibility),
    );
    {
        app.add_systems(
            Update,
            god_hand::interrupt_pointer_on_exit
                .in_set(PresentationSet::Input)
                .before(status_hud::collect_input)
                .before(care_dock::collect_input)
                .before(handle_mouse_selection)
                .before(god_hand::input),
        );
        app.add_systems(
            Update,
            god_hand::release_interrupted_lead.after(PresentationSet::Input).before(PresentationSet::LiveGpuTick),
        );
        app.add_systems(
            Update,
            apply_production_runtime_load
                .in_set(PresentationSet::Input)
                .after(handle_production_ux_input)
                .before(PresentationSet::LiveGpuTick),
        );
        crate::install_production_conversation_lineage_ui(app, summary);
    }
    settings_runtime::install(app, summary);
    menu::install(app, summary);
    spawn_v0_player_experience_ui(app);
    spawn_creature_focus_lantern(app);
    Ok(())
}

fn load_runtime_state_from_save(
    save: &PortableSaveFile,
    asset_root: &Path,
    profile_id: FrontendProfileId,
    population: u16,
) -> Result<RuntimeSceneState, GameAppShellError> {
    load_runtime_state_from_save_inner(save.clone(), Some(asset_root), profile_id, population)
}

fn load_runtime_state_from_save_inner(
    save: PortableSaveFile,
    asset_root: Option<&Path>,
    profile_id: FrontendProfileId,
    population: u16,
) -> Result<RuntimeSceneState, GameAppShellError> {
    let prod = match asset_root {
        Some(root) => production_voxel_save_with_population(save, root, profile_id, population)?,
        None => crate::production_voxel_frontend::production_voxel_save_with_population_validated(
            save, profile_id, population,
        )?,
    };
    let snapshot = crate::saved_terrain_view(&prod)?;
    if snapshot.schema != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA {
        return Err(GameAppShellError::frontend(format!(
            "FVR04 expected FVR02 snapshot schema, got {}",
            snapshot.schema
        )));
    }
    let creatures = creature_visual_records_from_save(&prod, &snapshot)?;
    // First Play owns the nursery view on a fresh (tick zero) Island.
    let returning_village = prod
        .world
        .island_life
        .as_ref()
        .filter(|_| prod.world.tick > Tick::ZERO)
        .and_then(|life| life.dressing.as_ref()?.village.clone());
    Ok(RuntimeSceneState {
        returning_village,
        terrain: alife_world::WorldTerrain::restore(prod.world.terrain, prod.world.terrain_state.as_ref())?,
        snapshot,
        creatures,
    })
}

fn creature_visual_records_from_save(
    save: &PortableSaveFile,
    snapshot: &PersistentVoxelWorldSnapshot,
) -> Result<Vec<CreatureVisualRecord>, GameAppShellError> {
    let objects: BTreeMap<_, _> =
        save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).map(|o| (o.id.raw(), o)).collect();
    let creatures: BTreeMap<_, _> = save.creatures.iter().map(|c| (c.organism_id.raw(), c)).collect();
    let mut records = Vec::with_capacity(snapshot.creatures.len());
    for anchor in &snapshot.creatures {
        let obj = objects.get(&anchor.stable_id.raw()).ok_or_else(|| {
            GameAppShellError::frontend(format!("FVR04 voxel creature {} missing world object", anchor.stable_id.raw()))
        })?;
        let org_id = obj.organism_id.ok_or_else(|| {
            GameAppShellError::frontend(format!("FVR04 voxel creature {} missing organism_id", anchor.stable_id.raw()))
        })?;
        let creature = creatures.get(&org_id.raw()).ok_or_else(|| {
            GameAppShellError::frontend(format!("FVR04 organism {} missing creature save state", org_id.raw()))
        })?;
        let rendered = world_position_for_render(obj.position, save.world.terrain.is_some());
        let tile = VoxelTileCoord::new(rendered.x.floor() as i32, rendered.z.floor() as i32);
        let sleep_phase = creature.gpu_brain.as_ref().map_or(alife_core::SleepPhase::Awake, |brain| brain.sleep.phase);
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
        records.push(CreatureVisualRecord {
            stable_ref: StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(anchor.stable_id),
                chunk: VoxelChunkCoord::for_tile(16, tile),
                tile: Some(tile),
            },
            tile,
            visual,
        });
    }
    records.sort_by_key(|r| r.visual.stable_id.raw());
    Ok(records)
}

fn runtime_scene_selection(
    state: &RuntimeSceneState,
    visible_tiles: &BTreeSet<VoxelTileCoord>,
) -> Option<StableVoxelObjectRef> {
    state
        .creatures
        .first()
        .map(|c| c.stable_ref)
        .or_else(|| visible_tiles.iter().copied().find_map(|t| state.snapshot.lookup_tile(t)))
        .or_else(|| state.snapshot.selection_refs.iter().copied().find(|r| r.tile.is_some()))
}

fn prepare_runtime_scene_candidate(
    runtime_state: RuntimeSceneState,
    settings: VoxelRendererSettings,
) -> Result<RuntimeSceneCandidate, GameAppShellError> {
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
    let (mut visible_tiles, mut tile_heights, mut material_counts, mut terrain_samples, mut tile_mesh_count) =
        (BTreeSet::new(), BTreeMap::new(), BTreeMap::new(), ProductionTerrainSampleMap::new(), 0_usize);
    for chunk in &snapshot.visible_chunks {
        tile_mesh_count = tile_mesh_count.saturating_add(prepare_chunk_tiles(
            snapshot,
            cfg,
            &settings,
            chunk.coord,
            (&mut visible_tiles, &mut tile_heights),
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
        for (tile, height) in &mut tile_heights {
            if let Some(h) = terrain.surface().height(tile.x as f32, tile.z as f32) {
                *height = h;
            }
        }
    }
    let terrain_layers = if island::has_baked_art(runtime_state.terrain.as_ref()) {
        Vec::new()
    } else if let Some(terrain) = runtime_state.terrain.as_ref() {
        crate::terrain_mesh::build_heightfield_meshes(terrain.surface())
    } else {
        build_production_terrain_meshes(
            &terrain_samples,
            f32::from(settings.tile_stride.max(1)),
            crate::production_terrain::TerrainAtlasLayout::PRODUCTION,
        )
    };
    Ok(RuntimeSceneCandidate {
        selected: runtime_scene_selection(&runtime_state, &visible_tiles),
        runtime_state,
        settings,
        visible_tiles,
        visible_chunks,
        tile_heights,
        material_counts,
        terrain_layers,
        tile_mesh_count,
    })
}

fn prepare_creature_batch(
    creatures: &[CreatureVisualRecord],
    tile_heights: &BTreeMap<VoxelTileCoord, f32>,
    context: &CreatureSpawnContext,
) -> Result<PreparedCreatureBatch, GameAppShellError> {
    for c in creatures {
        c.visual.validate()?;
    }
    let settings = &context.settings;
    let prepared = creatures
        .iter()
        .take(usize::from(settings.max_visible_creatures))
        .enumerate()
        .map(|(index, c)| {
            let v = &c.visual;
            let surface_height = tile_heights.get(&c.tile).copied().unwrap_or(0.44);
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
            PreparedCreature {
                record: c.clone(),
                root_transform: Transform::from_translation(base_translation).with_scale(base_scale),
                root_visual: CreatureVisualMarker {
                    stable_id: v.stable_id,
                    organism_id: v.organism_id,
                    tile: c.tile,
                    expression: v.expression,
                    animation: v.animation,
                    lod: settings.lod,
                    base_translation,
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
    Ok(PreparedCreatureBatch { creatures: prepared })
}

fn prepare_lighting(
    world: &mut World,
    candidate: &RuntimeSceneCandidate,
    creatures: &PreparedCreatureBatch,
) -> PreparedLighting {
    let shadow_cascades = production_shadow_cascade_count(&candidate.settings);
    let shadow_maximum_distance = production_shadow_maximum_distance(&candidate.settings);
    if shadow_cascades > 0 {
        return PreparedLighting {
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
    let height_for = |tile| candidate.tile_heights.get(&tile).copied().unwrap_or(0.0) + 0.018;
    let contact_shadows = creatures
        .creatures
        .iter()
        .map(|c| {
            (
                c.record.tile,
                Vec3::new(c.root_transform.translation.x, height_for(c.record.tile), c.root_transform.translation.z),
                c.record.visual.stable_id,
            )
        })
        .collect();
    PreparedLighting {
        shadow_cascades,
        shadow_maximum_distance,
        contact_shadow_mesh: Some(contact_shadow_mesh),
        contact_shadow_material: Some(contact_shadow_material),
        contact_shadows,
    }
}

fn spawn_prepared_lighting(world: &mut World, lighting: PreparedLighting) {
    let directional_shadows = lighting.shadow_cascades > 0;
    let light = DirectionalLight {
        color: Color::srgb(1.0, 0.96, 0.88),
        illuminance: 8500.0,
        shadow_maps_enabled: directional_shadows,
        ..default()
    };
    let transform = Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -1.05, 0.62, -0.42));
    if directional_shadows {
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
            RuntimeSceneRoot,
        ));
        return;
    }
    world.spawn((
        Name::new("A-Life FVR11 minimum-profile warm directional sun"),
        light,
        crate::terrain_lighting::player_view_layers(),
        transform,
        RuntimeSceneRoot,
    ));
    let (Some(mesh), Some(material)) = (lighting.contact_shadow_mesh, lighting.contact_shadow_material) else { return };
    for (tile, translation, stable_id) in lighting.contact_shadows {
        world.spawn((
            Name::new(format!("A-Life FVR11 minimum contact shadow creature {}:{}", tile.x, tile.z)),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(translation),
            bevy::light::NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            crate::ContactShadow { tile, stable_id: Some(stable_id) },
            RuntimeSceneRoot,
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

fn prepare_runtime_scene(
    world: &mut World,
    candidate: RuntimeSceneCandidate,
    context: &mut CreatureSpawnContext,
) -> Result<PreparedRuntimeScene, GameAppShellError> {
    let creatures = prepare_creature_batch(&candidate.runtime_state.creatures, &candidate.tile_heights, context)?;
    let lighting = prepare_lighting(world, &candidate, &creatures);
    Ok(PreparedRuntimeScene { candidate, creatures, lighting })
}

fn create_runtime_scene_assets(app: &mut App, _settings: &VoxelRendererSettings) -> RuntimeSceneAssets {
    let sel_mat = StandardMaterial {
        base_color: Color::srgba(1.0, 0.86, 0.18, 0.90),
        perceptual_roughness: 0.48,
        metallic: 0.0,
        cull_mode: None,
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    };
    let selection_material = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(sel_mat);
    let terrain_materials = create_production_terrain_material_library(app);
    install_animated_water_material(app, terrain_materials.water.clone());
    let selection_mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(Torus::new(0.66, 0.68));
    RuntimeSceneAssets { selection_material, terrain_materials, selection_mesh }
}

fn spawn_runtime_scene_candidate(
    world: &mut World,
    prepared: PreparedRuntimeScene,
    assets: &RuntimeSceneAssets,
) -> (VoxelScene, CreatureScene) {
    let PreparedRuntimeScene { candidate, creatures, lighting } = prepared;
    let RuntimeSceneCandidate {
        runtime_state,
        selected,
        settings,
        visible_tiles,
        visible_chunks,
        tile_heights,
        material_counts,
        terrain_layers,
        tile_mesh_count,
    } = candidate;
    let snapshot = &runtime_state.snapshot;
    spawn_prepared_lighting(world, lighting);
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
    spawn_layered_terrain_meshes(
        world,
        &assets.terrain_materials,
        f32::from(settings.tile_stride.max(1)),
        terrain_layers,
    );
    let creature_scene = spawn_prepared_creature_batch(world, creatures);
    god_hand::spawn(world);
    if let Some(sel) = selected {
        if let Some(tile) = sel.tile {
            world.spawn((
                Name::new(format!("A-Life FVR03 selected tile {}:{}", tile.x, tile.z)),
                Mesh3d(assets.selection_mesh.clone()),
                MeshMaterial3d(assets.selection_material.clone()),
                Transform::from_xyz(tile.x as f32 + 0.5, 1.45, tile.z as f32 + 0.5),
                Visibility::Visible,
                VoxelSelectionMarker,
                crate::terrain_lighting::player_guide_layer(),
                RuntimeSceneRoot,
            ));
        }
    }
    let scene = VoxelScene {
        schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
        snapshot_schema: snapshot.schema.clone(),
        profile_id: settings.profile_id,
        population: runtime_state.creatures.len().min(u16::MAX as usize) as u16,
        uses_internal_voxel_terrain_mesh: true,
        visible_chunk_count: snapshot.visible_chunks.len(),
        resident_chunk_count: snapshot.visible_chunks.len(),
        tile_mesh_count,
        creature_render_count: creature_scene.rendered_creature_count,
        selection_ref_count: snapshot.selection_refs.len(),
        estimated_resident_bytes: tile_mesh_count
            .saturating_mul(192)
            .saturating_add(snapshot.visible_chunks.len().saturating_mul(512))
            .saturating_add(128 * 1024),
        material_counts,
        visible_tiles,
        visible_chunks,
        tile_heights,
        creature_refs_by_tile: runtime_state.creatures.iter().map(|c| (c.tile, c.stable_ref)).collect(),
    };
    (scene, creature_scene)
}

fn prepare_chunk_tiles(
    snapshot: &PersistentVoxelWorldSnapshot,
    procedural_config: ProceduralWorldConfig,
    settings: &VoxelRendererSettings,
    chunk: VoxelChunkCoord,
    (visible_tiles, tile_heights): (&mut BTreeSet<VoxelTileCoord>, &mut BTreeMap<VoxelTileCoord, f32>),
    material_counts: &mut BTreeMap<VoxelMaterialKind, usize>,
    terrain_samples: &mut ProductionTerrainSampleMap,
) -> Result<usize, GameAppShellError> {
    let size = i32::from(snapshot.profile_budget.chunk_tile_size);
    let (base_x, base_z, stride) = (chunk.x * size, chunk.z * size, usize::from(settings.tile_stride.max(1)));
    let mut count = 0_usize;
    for dz in (0..size).step_by(stride) {
        for dx in (0..size).step_by(stride) {
            let tile = VoxelTileCoord::new(base_x + dx, base_z + dz);
            let s = alife_world::sample_procedural_terrain_tile(procedural_config, ProceduralTileCoord::from(tile))?;
            let material = material_kind(s.material, tile);
            let height = tile_height(s.material, s.resource_bias, s.hazard_pressure, s.roughness);
            visible_tiles.insert(tile);
            *material_counts.entry(material).or_default() += 1;
            tile_heights.insert(tile, height);
            terrain_samples.insert(
                tile,
                ProductionTerrainSample {
                    tile,
                    material,
                    center_x: tile.x as f32 + 0.5,
                    center_z: tile.z as f32 + 0.5,
                    height: (height * 4.0).round().max(1.0) / 4.0,
                },
            );
            count = count.saturating_add(1);
        }
    }
    Ok(count)
}

fn spawn_layered_terrain_meshes(
    world: &mut World,
    materials: &TerrainMaterialLibrary,
    tile_stride: f32,
    layers: Vec<TerrainMeshLayer>,
) {
    world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
        layers
            .iter()
            .filter(|l| matches!(l.role, TerrainSurfaceRole::Top | TerrainSurfaceRole::Water))
            .map(|l| &l.mesh),
        tile_stride,
    ));
    let selected = world.get_resource::<creature_grounding::SelectedTerrain>().map(|t| t.0.surface().clone());
    world.resource_mut::<creature_grounding::RenderedTerrainSurface>().set_surface(selected);
    for layer in layers {
        let role_str = match layer.role {
            TerrainSurfaceRole::Top => "top",
            TerrainSurfaceRole::Cliff => "cliff",
            TerrainSurfaceRole::Transition => "transition",
            TerrainSurfaceRole::Water => "water",
        };
        let mesh_handle = world.resource_mut::<Assets<Mesh>>().add(layer.mesh);
        let mat_handle = materials.handle_for(layer.role, layer.material);
        let mut e = world.spawn((
            Name::new(format!("A-Life FVR11 terrain {role_str} {}", layer.material.label())),
            Mesh3d(mesh_handle),
            MeshMaterial3d(mat_handle),
            Transform::default(),
            RuntimeSceneRoot,
        ));
        if matches!(layer.role, TerrainSurfaceRole::Top | TerrainSurfaceRole::Water) {
            e.insert(VoxelTerrainBatch { material: layer.material, tile_count: layer.source_tile_count });
        }
    }
}

fn creature_root_bundle(
    (stable_id, organism_id): (WorldEntityId, OrganismId),
    tile: VoxelTileCoord,
    transform: Transform,
    mut visual: CreatureVisualMarker,
    display_only: bool,
) -> impl bevy::ecs::bundle::Bundle {
    visual.stable_id = stable_id;
    visual.organism_id = organism_id;
    visual.tile = tile;
    (
        Name::new(format!("A-Life creature stable {}", stable_id.raw())),
        transform,
        Visibility::Inherited,
        VoxelCreatureMarker { stable_id, tile },
        visual,
        CreatureAssemblyRoot { stable_id, organism_id, display_only },
        RuntimeSceneRoot,
    )
}

fn spawn_prepared_creature_batch(world: &mut World, prepared: PreparedCreatureBatch) -> CreatureScene {
    let mut expression_buffer = Vec::with_capacity(prepared.creatures.len());
    let mut stable_lookup_by_raw_id = BTreeMap::new();
    for c in prepared.creatures {
        let v = &c.record.visual;
        let root = world
            .spawn(creature_root_bundle(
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
        expression_buffer.push(CreatureExpressionSample { stable_id: v.stable_id, organism_id: v.organism_id });
    }
    let count = expression_buffer.len();
    CreatureScene {
        rendered_creature_count: count,
        stable_lookup_by_raw_id,
        visual_profile: FVR10_CUTE_BIPED_VISUAL_PROFILE,
        creature_root_count: count,
        creature_part_entity_count: 0,
        creature_join_cover_count: 0,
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

fn live_creature_visual_record(
    frame: &LiveBrainPresentationFrame,
    appearance: CreatureAppearanceGenome,
    object: &alife_world::WorldObject,
    tile: VoxelTileCoord,
    chunk: VoxelChunkCoord,
) -> Option<CreatureVisualRecord> {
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
    Some(CreatureVisualRecord {
        stable_ref: StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(p.world_entity_id),
            chunk,
            tile: Some(tile),
        },
        tile,
        visual,
    })
}

fn append_creature_scene_resource(scene: &mut CreatureScene, added: CreatureScene) {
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
    ux: Option<Res<PlayState>>,
    mut seconds: Local<f32>,
    mut creatures: bevy::prelude::Query<(&mut Transform, &CreatureVisualMarker), Without<hearthling::HearthlingVisual>>,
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

fn advance_animation_phase(seconds: f32, dt: f32, speed: f32, paused: bool) -> f32 {
    if paused {
        seconds
    } else {
        seconds + dt.max(0.0) * speed.max(0.0)
    }
}

fn world_position_for_render(p: Vec3f, _terrain_bound: bool) -> Vec3 {
    Vec3::new(p.x, p.y, p.z)
}

fn sync_creature_contact_shadows(
    mut commands: Commands,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<PresentationFrames>>,
    scene: Res<VoxelScene>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<&Transform, (With<CreatureAssemblyRoot>, Without<crate::ContactShadow>)>,
    mut shadows: bevy::prelude::Query<(Entity, &mut Transform, &mut crate::ContactShadow)>,
) {
    if shadows.is_empty() {
        return;
    }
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
            .or_else(|| scene.tile_heights.get(&tile).copied())
        {
            tf.translation.y = h + 0.018;
        }
    }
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
            CreatureWorldLabel,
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
    ux: Res<PlayState>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    menu_state: Option<Res<menu::MenuState>>,
    authority: Option<Res<BrainAuthority>>,
    mut strips: bevy::prelude::Query<(&mut Text, &mut Visibility), With<V0PlayerControlStrip>>,
) {
    let auth_changed = authority.as_ref().is_some_and(|s| s.is_changed());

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
    text.push_str(" | F3 Exit debug | 3 Headless max (closes window)");
    let sim_failed =
        authority.as_ref().is_some_and(|s| !s.telemetry.authoritative && s.telemetry.unavailable_reason.is_some());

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
        match ux.last_manual_checkpoint_status.as_ref().filter(|_| !ux.manual_save_rejected) {
            Some(crate::GpuManualCheckpointStatus::Queued { .. }) => text.push_str(" | Saving..."),
            Some(crate::GpuManualCheckpointStatus::Complete { .. }) => text.push_str(" | Saved"),
            _ => {}
        }
    }
    for (mut strip, mut vis) in &mut strips {
        set_text_if_changed(&mut strip, &text);
        set_vis_if_changed(&mut vis, true);
    }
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

#[derive(Clone, Copy, Debug, PartialEq)]
struct RightPress {
    origin: Vec2,
    at: Vec2,
    lift: bool,
}

// ButtonInput holds the final modifier state. Undo only transitions after
// the edge, keeping the two Shift keys independent.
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
fn handle_mouse_selection(
    (mouse, keys): (Res<ButtonInput<MouseButton>>, Option<Res<ButtonInput<KeyCode>>>),

    mut events: bevy::prelude::MessageReader<bevy::window::WindowEvent>,
    review: Option<Res<graphics_capture::ReviewPointer>>,
    dock: Option<Res<care_dock::State>>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    cameras: bevy::prelude::Query<(&Camera, &GlobalTransform, Option<&Projection>), With<VoxelCamera>>,
    scene: Res<VoxelScene>,
    mut selection: ResMut<VoxelSelection>,
    highland: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<PresentationFrames>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    mut hand: ResMut<god_hand::HandInteraction>,
    mut beds: orchard::BedPicker,
    interactions: PointerControls,
    conversation: Option<Res<ConversationLineageUi>>,
    runtime: Option<NonSend<BrainRuntime>>,
) {
    let blocked = interactions.iter().any(|(i, ..)| *i != UiPointer::None);
    let blocked = blocked || conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts());
    let press = review.is_none() && mouse.just_pressed(MouseButton::Left);
    let press_at =
        if press { windows.single().ok().and_then(|(id, _)| left_press_position(events.read(), id)) } else { None };
    // Garden tools need ground hover, but own the click. A restored hold
    // can also own it before the hand adopts it later this frame.
    let ordinary = orchard::ordinary_hand(dock);
    let carrying = runtime.as_ref().is_some_and(|r| r.runtime.world().player_held_object().is_some());
    let ordinary = ordinary && !carrying;
    let right_down = ordinary
        && review.is_none()
        && !press
        && !mouse.pressed(MouseButton::Left)
        && mouse.just_pressed(MouseButton::Right)
        && hand.held.is_none();

    // Reject invalid origins before PostUpdate can start an orbit.
    hand.right_claimed = right_down;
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
        let chime = || runtime.as_ref().and_then(|l| god_hand::chime_body_pick_id(l.runtime.world()));

        let vp = camera_navigation::game_viewport(window, Some(camera));
        let cursor = match &review {
            Some(p) => vp.min + p.0 * vp.size(),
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
        if let Some((point, target)) = sample_world_pointer(
            &ray,
            Some(&*scene),
            highland.as_ref().map(|t| &t.0),
            frame.as_ref().map(|f| &f.current),
            &surface,
            chime,
        ) {
            // Resolve only the subject. The Hand and drag camera still need the exact terrain hit.
            let target = if review.is_none() && !carrying && hand.held.is_none() && hand.leading.is_none() {
                beds.target(&ray, point, target)
            } else {
                target
            };
            return Some((Some(point), target, cursor));
        }
        // Only a real terrain miss can expose a silhouette. Reuse the
        // admitted ray and leave the hand without a walk or drop point.
        if highland.is_some() && ordinary && review.is_none() && hand.held.is_none() {
            let Projection::Perspective(lens) = _projection? else { return None };
            let target =
                god_hand::picking::body_before_far_plane(&frame.as_ref()?.current, &surface, &ray, lens.far, chime())?;
            return Some((None, target, cursor));
        }
        None
    })();
    hand.ground = sample.and_then(|(p, _, _)| p);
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
    apply_pointer_sample(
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

fn sample_world_pointer(
    ray: &bevy::shape::Ray3d,
    scene: Option<&VoxelScene>,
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
    Some((position, selected))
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

fn apply_pointer_sample(
    selection: &mut VoxelSelection,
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
    app.add_systems(Update, handle_pause_on_focus_loss.before(PresentationSet::Input));
}

fn handle_pause_on_focus_loss(
    mut focus_events: MessageReader<WindowFocused>,
    primary: bevy::prelude::Query<Entity, With<bevy::window::PrimaryWindow>>,
    #[cfg(feature = "production-voxel-frontend")] mut kiln: Option<ResMut<hearthling::ferracotta::kiln::Kiln>>,
    mut ux: ResMut<PlayState>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    mut menu: Option<ResMut<menu::MenuState>>,
    mut schedule: Option<ResMut<crate::bevy_shell::BrainTickSchedule>>,
) {
    let primary = primary.single().ok();
    let options = settings.as_deref().map(|s| &s.live_preview().gameplay);
    let enabled = options.map_or(ux.settings.pause_on_focus_loss, |s| s.pause_on_focus_loss);
    let auto_resume = options.is_none_or(|s| s.resume_on_focus_gain);
    for event in focus_events.read().filter(|e| primary.is_none_or(|id| id == e.window)) {
        if event.focused {
            if std::mem::take(&mut ux.focus_suspended) && !menu.as_deref().is_some_and(menu::is_open) {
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
            if let Some(s) = schedule.as_deref_mut() {
                s.pause();
            }
        }
    }
}

fn next_profile(profile: FrontendProfileId) -> FrontendProfileId {
    let all = FrontendProfileId::all();
    all[(all.iter().position(|c| *c == profile).unwrap_or_default() + 1) % all.len()]
}

fn camera_view_input_systems() -> bevy::ecs::schedule::ScheduleConfigs<bevy::ecs::system::ScheduleSystem> {
    (
        handle_camera_mode_input
            .after(menu::handle_input)
            .after(handle_production_ux_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::camera_keys_allowed),
        camera_navigation::zoom_camera
            .before(handle_camera_mode_input)
            .after(menu::handle_input)
            .run_if(menu::world_input_allowed)
            .run_if(care_dock::world_input_allowed),
    )
        .into_configs()
}

#[allow(clippy::too_many_arguments)]
fn handle_camera_mode_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut travel: camera_navigation::CameraTravel,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    follow: Option<ResMut<CreatureFollow>>,
    ux: Option<ResMut<PlayState>>,
    mut cameras: bevy::prelude::Query<(&mut Transform, &mut Projection, &mut VoxelCamera)>,
    scene: Res<VoxelScene>,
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
            u.last_action = "Recovered the player view".into();
        }
    }
    let next_mode = if settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::CameraOrbit) {
        Some(VoxelCameraMode::Orbit)
    } else if settings_runtime::is_action_just_pressed(s_ref, keyboard, GameAction::CameraIsometric) {
        Some(VoxelCameraMode::OrthographicIsometric)
    } else if reset {
        Some(match s_ref.map(|s| s.live_preview().gameplay.default_camera_mode) {
            Some(CameraViewMode::Orbit) => VoxelCameraMode::Orbit,
            _ => VoxelCameraMode::OrthographicIsometric,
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
    camera: &mut VoxelCamera,
    next_mode: VoxelCameraMode,
    dist_scale: f32,
    apply_distance: bool,
    extent: f32,
    v2_terrain: Option<&alife_world::WorldTerrain>,
) {
    camera.mode = next_mode;
    if let Some(terrain) = v2_terrain {
        let focus = island::focus_on_surface(transform, terrain.surface());
        if next_mode == VoxelCameraMode::Orbit {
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
fn handle_camera_follow_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut cameras: bevy::prelude::Query<&mut Projection, With<VoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    dock: Option<ResMut<care_dock::State>>,
    mut selection: ResMut<VoxelSelection>,
    mut follow: ResMut<CreatureFollow>,
    roots: bevy::prelude::Query<(&CreatureAssemblyRoot, &VoxelCreatureMarker)>,
    ux: Option<Res<PlayState>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<settings_runtime::GamepadWorldInput>>,
    hud: Option<Res<status_hud::HudInput>>,
    frame: Option<Res<PresentationFrames>>,
    conversation: Option<Res<crate::ConversationLineageUi>>,
) {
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
    let shift = overlay_modifier_pressed(keyboard);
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
fn sync_camera_follow(
    mut rays: bevy::picking::mesh_picking::ray_cast::MeshRayCast,
    obstacles: bevy::prelude::Query<(), With<PortraitObstacle>>,
    boulders: bevy::prelude::Query<(&GlobalTransform, &Mesh3d), With<portrait::Boulder>>,
    meshes: Res<Assets<Mesh>>,
    scene: Res<VoxelScene>,
    time: Res<Time>,
    ux: Option<Res<PlayState>>,
    (follow, landing, mut commands): (Res<CreatureFollow>, Option<Res<camera_navigation::ReturnField>>, Commands),
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<PresentationFrames>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        (&CreatureAssemblyRoot, &Transform, Option<&hearthling::HearthlingVisual>),
        Without<VoxelCamera>,
    >,
    mut cameras: bevy::prelude::Query<
        (&mut Transform, &VoxelCamera, Option<&Projection>),
        Without<CreatureAssemblyRoot>,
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

fn sync_creature_label(
    selection: Res<VoxelSelection>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<PresentationFrames>>,
    entity_map: Res<BevyEntityMap>,
    roots: bevy::prelude::Query<
        (&CreatureAssemblyRoot, &CreatureVisualMarker, &Transform),
        Without<CreatureWorldLabel>,
    >,
    mut lanterns: bevy::prelude::Query<(&mut Transform, &mut Visibility), With<CreatureWorldLabel>>,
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

pub(crate) fn gpu_timestamp_ns(ticks: u64, period_ns_q24: u64) -> u64 {
    u64::try_from(u128::from(ticks).saturating_mul(u128::from(period_ns_q24)) >> 24).unwrap_or(u64::MAX)
}

fn material_kind(material: ProceduralTerrainMaterial, tile: VoxelTileCoord) -> VoxelMaterialKind {
    use VoxelMaterialKind::*;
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

fn tile_height(material: ProceduralTerrainMaterial, res: f32, haz: f32, rough: f32) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use alife_world::HeadlessScenarioBuilder;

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
                (|mut o: ResMut<Order>| o.0.push("tick")).in_set(PresentationSet::LiveGpuTick),
                (|mut o: ResMut<Order>| o.0.push("proj")).in_set(PresentationSet::AuthoritativeProjection),
                (|mut o: ResMut<Order>| o.0.push("anim")).in_set(PresentationSet::ProceduralAnimation),
                (|mut o: ResMut<Order>| o.0.push("read")).in_set(PresentationSet::RootReaders),
            ),
        );
        app.update();
        assert_eq!(app.world().resource::<Order>().0, vec!["tick", "proj", "anim", "read"]);

        // 3. Load cleanup
        {
            let mut w = World::new();
            w.spawn((
                CreatureAssemblyRoot { stable_id: WorldEntityId(1), organism_id: OrganismId(1), display_only: true },
                RuntimeSceneRoot,
            ));
            despawn_runtime_scene(&mut w);
            assert_eq!(w.query::<&CreatureAssemblyRoot>().iter(&w).count(), 0);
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
        for (label, org, h, f, e) in
            [("calm", 1, 0.1, 0.1, 0.9), ("hungry", 2, 0.92, 0.2, 0.25), ("tired", 3, 0.2, 0.80, 0.8)]
        {
            crate::tests::register_founder_with(&mut world, OrganismId(org), label, 33, |chem| {
                chem.homeostasis.drives.hunger = h;
                chem.homeostasis.drives.fatigue = f;
                chem.body.set_energy(e).unwrap();
            });
        }
        let frame = PresentationFrames::from_authoritative_world(&world).unwrap();

        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(VoxelSelection { selected: None, hovered: None })
            .insert_resource(CreatureFollow { enabled: false, target_stable_id: None })
            .add_systems(Update, handle_camera_follow_input);
        for (id, org) in [(calm, 1), (hungry, 2), (tired, 3)] {
            app.world_mut().spawn((
                CreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(org), display_only: true },
                VoxelCreatureMarker { stable_id: id, tile: VoxelTileCoord::new(id.raw() as i32, 0) },
            ));
        }
        // Without authoritative frame, N does not pick arbitrarily
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyN);
        app.world_mut().run_schedule(Update);
        assert!(app.world().resource::<VoxelSelection>().selected.is_none());
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();

        // Home recovers even when auto-follow is off
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.gameplay.auto_follow_selection = false;
        app.insert_resource(settings);
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Home);
        app.world_mut().run_schedule(Update);
        assert!(app.world().resource::<CreatureFollow>().enabled);
        assert_eq!(app.world().resource::<CreatureFollow>().target_stable_id, Some(calm));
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
            assert_eq!(app.world().resource::<CreatureFollow>().target_stable_id, Some(expected));
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
        }
        {
            let w = app.world_mut();
            w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Tab);
            assert!(camera_navigation_only_between_ticks(w));
            drive_camera_between_ticks(w);
            assert_eq!(w.resource::<CreatureFollow>().target_stable_id, Some(tired));
            w.resource_mut::<ButtonInput<KeyCode>>().clear();
            w.run_schedule(Update);
            assert_eq!(w.resource::<CreatureFollow>().target_stable_id, Some(tired));
        }
    }
}

//! Production profiles, launch configuration, saved UI settings, and diagnostics.

use std::fs;

use crate::prelude::*;
use crate::*;

mod profile_words;

pub const PRODUCTION_VOXEL_COMMAND: &str = "production-voxel";
pub const PRODUCTION_VOXEL_WINDOW_TITLE: &str = "A-Life Voxel Frontend";
pub const PRODUCTION_VOXEL_RENDERER_PROFILE: &str = "internal-layered-grid";
pub const PRODUCTION_VOXEL_SCENARIO_ID: &str = "production-voxel";
pub const FVR01_RUNTIME_DIAGNOSTIC_LOG: &str = "target/artifacts/fvr01_production_voxel/runtime_prereq.log";
pub const FVR05_PRODUCTION_UX_SCHEMA: &str = "alife.fvr05.production_ux.v1";
pub const FVR05_PRODUCTION_UX_SCHEMA_VERSION: u16 = 1;
pub const FVR05_PRODUCTION_UX_SETTINGS_DIR: &str = "target/artifacts/fvr05";

const ADAPTIVE_THROTTLING_ORDER: &str = "association>lexicon>episodic-memory>working-memory>warm-cadence>sleep-only";

fn invalid(message: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.into() }
}

/// Only the profile's numbered sanctuary slots are player-owned save targets.
/// A copied fixture or a retired slot must keep using a separate runtime file.
pub(crate) fn managed_world_slot(profile: &Path, save: &Path) -> bool {
    let Some(folder) = save.parent() else { return false };
    save.file_name().is_some_and(|s| s == "sanctuary.json")
        && folder.parent() == Some(profile.join("world-slots").as_path())
        && folder
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("world-"))
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|index| index > 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Fvr05ProductionOverlayKind {
    Resources,
    Danger,
    ChunkBoundaries,
}

impl Fvr05ProductionOverlayKind {
    pub const fn all() -> &'static [Self; 3] {
        &[Self::Resources, Self::Danger, Self::ChunkBoundaries]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Resources => "Terrain resources (launch)",
            Self::Danger => "Terrain danger (launch)",
            Self::ChunkBoundaries => "Chunk boundaries",
        }
    }
    pub fn default_enabled_for_profile(_profile_id: ProductionFrontendProfileId) -> Vec<Self> {
        Self::all().to_vec()
    }
}

fn deserialize_enabled_overlays<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Fvr05ProductionOverlayKind>, D::Error> {
    Ok(Vec::<String>::deserialize(deserializer)?
        .into_iter()
        .filter_map(|name| match name.as_str() {
            "Resources" => Some(Fvr05ProductionOverlayKind::Resources),
            "Danger" => Some(Fvr05ProductionOverlayKind::Danger),
            "ChunkBoundaries" => Some(Fvr05ProductionOverlayKind::ChunkBoundaries),
            _ => None,
        })
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Fvr05ProductionInspectorTab {
    Creature,
    Tile,
    World,
    GpuRuntime,
}

impl Fvr05ProductionInspectorTab {
    pub const fn all() -> &'static [Self; 4] {
        &[Self::Creature, Self::Tile, Self::World, Self::GpuRuntime]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Creature => "Creature",
            Self::Tile => "Tile",
            Self::World => "World",
            Self::GpuRuntime => "GPU",
        }
    }
    pub fn next(self) -> Self {
        let all = Self::all();
        let idx = all.iter().position(|t| *t == self).unwrap_or_default();
        all[(idx + 1) % all.len()]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fvr05ProductionUxSettings {
    pub schema: String,
    pub schema_version: u16,
    pub selected_profile: ProductionFrontendProfileId,
    pub preferred_profile_for_next_launch: ProductionFrontendProfileId,
    pub active_inspector_tab: Fvr05ProductionInspectorTab,
    #[serde(deserialize_with = "deserialize_enabled_overlays")]
    pub enabled_overlays: Vec<Fvr05ProductionOverlayKind>,
    pub camera_mode: String,
    pub paused: bool,
    #[serde(default)]
    pub run_mode: Option<crate::ProductionRunMode>,
    pub simulation_speed: f32,
    pub follow_selection: bool,
    pub show_menu: bool,
    pub show_settings: bool,
    pub show_overlays: bool,
    pub pause_on_focus_loss: bool,
    #[serde(default)]
    pub preferences: ProductionPlayerPreferences,
    pub selected_stable_id: Option<u64>,
    pub source_save_path: String,
    pub runtime_save_path: String,
    pub created_world_save_path: String,
    pub asset_manifest_path: String,
    pub backend_descriptor: String,
    pub validation_receipt: String,
    /// Trusted novel word bindings (`129..=192`) scoped by authoritative `save_id`.
    #[serde(
        default,
        deserialize_with = "profile_words::strict",
        skip_serializing_if = "std::collections::BTreeMap::is_empty"
    )]
    pub speech_word_bindings_by_save: std::collections::BTreeMap<String, Vec<alife_core::SurfaceTokenBinding>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProductionPlayerPreferences {
    /// Master, ambience, creatures, and foley.
    pub volumes: [f32; 4],
    pub mute_on_unfocus: bool,
    pub high_contrast: bool,
    pub captions: bool,
    pub reduced_motion: bool,
}

impl Default for ProductionPlayerPreferences {
    fn default() -> Self {
        Self {
            volumes: [0.8, 0.65, 0.78, 0.70],
            mute_on_unfocus: false,
            high_contrast: false,
            captions: false,
            reduced_motion: false,
        }
    }
}

impl Fvr05ProductionUxSettings {
    pub fn playback_mode(&self) -> crate::ProductionRunMode {
        self.run_mode.unwrap_or(if self.simulation_speed > 1.0 {
            crate::ProductionRunMode::MaxSpeed
        } else {
            crate::ProductionRunMode::OneX
        })
    }

    pub fn default_for_launch(
        launch: &ProductionVoxelLaunchConfig,
        diagnostics: &ProductionRuntimeDiagnostics,
        save_metadata: &ProductionSaveMetadata,
    ) -> Self {
        let artifact_dir = launch.world_data_directory();
        let profile = launch.profile_id.label();
        let canonical = artifact_dir.join(format!("phase3-new-game-{}.json", save_metadata.deterministic_seed));
        let source = &launch.app_launch.save_path;
        let runtime_save = if *source == canonical || managed_world_slot(&artifact_dir, source) {
            source.clone()
        } else {
            let id = blake3::hash(save_metadata.save_id.as_bytes()).to_hex();
            artifact_dir.join(format!("{profile}_{}_{}_runtime_save.json", save_metadata.deterministic_seed, &id[..16]))
        };
        Self {
            schema: FVR05_PRODUCTION_UX_SCHEMA.to_string(),
            schema_version: FVR05_PRODUCTION_UX_SCHEMA_VERSION,
            selected_profile: launch.profile_id,
            preferred_profile_for_next_launch: launch.profile_id,
            active_inspector_tab: Fvr05ProductionInspectorTab::Creature,
            enabled_overlays: Fvr05ProductionOverlayKind::default_enabled_for_profile(launch.profile_id),
            camera_mode: "orthographic-isometric".to_string(),
            paused: false,
            run_mode: Some(launch.run_mode.unwrap_or_default()),
            simulation_speed: 1.0,
            follow_selection: true,
            show_menu: false,
            show_settings: false,
            show_overlays: false,
            pause_on_focus_loss: true,
            preferences: ProductionPlayerPreferences::default(),
            selected_stable_id: None,
            source_save_path: launch.app_launch.save_path.display().to_string(),
            runtime_save_path: runtime_save.display().to_string(),
            created_world_save_path: artifact_dir
                .join(format!("{profile}_created_world_save.json"))
                .display()
                .to_string(),
            asset_manifest_path: launch.app_launch.asset_manifest_path.display().to_string(),
            backend_descriptor: diagnostics.selected_backend.clone(),
            validation_receipt: format!(
                "save={} schema={} v{} profile={} chunks={} selections={}",
                save_metadata.save_id,
                save_metadata.save_schema,
                save_metadata.save_schema_version,
                save_metadata.selected_profile,
                save_metadata.voxel_visible_chunk_signatures,
                save_metadata.voxel_stable_selection_refs
            ),
            speech_word_bindings_by_save: std::collections::BTreeMap::new(),
        }
    }

    pub fn refresh_runtime_context(&mut self, default: &Self) {
        self.schema.clone_from(&default.schema);
        self.schema_version = default.schema_version;
        self.selected_profile = default.selected_profile;
        self.source_save_path.clone_from(&default.source_save_path);
        self.runtime_save_path.clone_from(&default.runtime_save_path);
        self.created_world_save_path.clone_from(&default.created_world_save_path);
        self.asset_manifest_path.clone_from(&default.asset_manifest_path);
        self.backend_descriptor.clone_from(&default.backend_descriptor);
        self.validation_receipt.clone_from(&default.validation_receipt);
    }

    pub fn validate(&self) -> Result<(), GameAppShellError> {
        let non_empty = [
            &self.camera_mode,
            &self.source_save_path,
            &self.runtime_save_path,
            &self.created_world_save_path,
            &self.asset_manifest_path,
            &self.backend_descriptor,
            &self.validation_receipt,
        ];
        if self.schema != FVR05_PRODUCTION_UX_SCHEMA
            || self.schema_version != FVR05_PRODUCTION_UX_SCHEMA_VERSION
            || !self.simulation_speed.is_finite()
            || !(0.10..=5.0).contains(&self.simulation_speed)
            || self.preferences.volumes.iter().any(|v| !(0.0..=1.0).contains(v))
            || non_empty.iter().any(|s| s.trim().is_empty())
            || self.speech_word_bindings_by_save.iter().any(|(save_id, bindings)| {
                save_id.trim().is_empty()
                    || crate::speech_presentation::validate_persisted_novel_bindings(bindings).is_err()
            })
        {
            return Err(invalid("invalid FVR05 production UX settings"));
        }
        Ok(())
    }

    pub fn from_json_str(text: &str) -> Result<Self, GameAppShellError> {
        let settings: Self = serde_json::from_str(text)?;
        settings.validate()?;
        Ok(settings)
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, GameAppShellError> {
        Self::from_json_str(&fs::read_to_string(path)?)
    }

    /// Preferences are optional. Only the admitted world supplies runtime paths
    /// and a failed read must not discard speech bindings held by the session.
    pub(crate) fn load_or_recover(path: &Path, mut fallback: Self) -> (Self, Option<String>) {
        let mut read = || -> Result<Self, GameAppShellError> {
            let text = fs::read_to_string(path)?;
            let mut settings = match Self::from_json_str(&text) {
                Ok(settings) => settings,
                Err(error) => {
                    fallback.merge_speech_bindings(&profile_words::recover(&text))?;
                    return Err(error);
                }
            };
            settings.refresh_runtime_context(&fallback);
            // Headless is a command for this session. Replaying it from a
            // profile on startup or Load would silently close the window.
            if settings.playback_mode() == ProductionRunMode::HeadlessMaxSpeed {
                settings.run_mode = Some(fallback.playback_mode());
            }
            settings.merge_speech_bindings(&fallback.speech_word_bindings_by_save)?;
            settings.validate()?;
            Ok(settings)
        };
        match read() {
            Ok(settings) => (settings, None),
            Err(GameAppShellError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => (fallback, None),
            Err(error) => (fallback, Some(format!("Could not read interface settings at {}: {error}", path.display()))),
        }
    }

    pub fn to_json_string_pretty(&self) -> Result<String, GameAppShellError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    // Never pick a winner for conflicting words or token IDs across sessions.
    fn merge_speech_bindings(&mut self, other: &profile_words::Dictionaries) -> Result<(), GameAppShellError> {
        if other.is_empty() || other == &self.speech_word_bindings_by_save {
            return Ok(());
        }
        let mut merged = self.speech_word_bindings_by_save.clone();
        for (id, words) in other {
            let target = merged.entry(id.clone()).or_default();
            for word in words {
                if !target.contains(word) {
                    target.push(word.clone());
                }
            }
            crate::speech_presentation::validate_persisted_novel_bindings(target).map_err(invalid)?;
        }
        self.speech_word_bindings_by_save = merged;
        Ok(())
    }

    fn prior_words(path: &Path, before_write: bool) -> Result<profile_words::Dictionaries, GameAppShellError> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Default::default()),
            Err(e) => return Err(e.into()),
        };
        let text = std::str::from_utf8(&bytes).ok();
        if let Some(prior) = text.and_then(|s| Self::from_json_str(s).ok()) {
            return Ok(prior.speech_word_bindings_by_save);
        }
        if before_write {
            preserve_invalid_profile(path, &bytes)?;
        }
        Ok(text.map(profile_words::recover).unwrap_or_default())
    }

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    pub(crate) fn recover_speech_bindings(&mut self, path: &Path) -> Result<(), GameAppShellError> {
        self.merge_speech_bindings(&Self::prior_words(path, false)?)
    }

    // Atomic replacement changes the profile's file identity. Hold a stable
    // sibling from the read through publication. The OS releases it on exit.
    fn lock_profile(path: &Path) -> Result<(fs::File, profile_words::Dictionaries), GameAppShellError> {
        if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_added_extension("lock"))?;
        match lock.try_lock() {
            Ok(()) => Ok((lock, Self::prior_words(path, true)?)),
            Err(fs::TryLockError::WouldBlock) => Err(invalid("Another session is saving this profile. Retry Save.")),
            Err(fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }

    #[cfg(any(feature = "bevy-app", test))]
    pub(crate) fn write_profile(&mut self, path: &Path, cleared_save: Option<&str>) -> Result<(), GameAppShellError> {
        self.validate()?;
        let (_lock, mut prior) = Self::lock_profile(path)?;
        if let Some(id) = cleared_save {
            prior.remove(id);
        }
        self.merge_speech_bindings(&prior)?;
        crate::player_settings::write_settings_atomic(path, &serde_json::to_string_pretty(self)?)
    }

    /// Explicitly replace the complete file. Live sessions use write_profile.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), GameAppShellError> {
        let json = self.to_json_string_pretty()?;
        let (_lock, _) = Self::lock_profile(path.as_ref())?;
        crate::player_settings::write_settings_atomic(path.as_ref(), &json)
    }
    pub fn overlay_labels(&self) -> Vec<&'static str> {
        self.enabled_overlays.iter().map(|o| o.label()).collect()
    }
}

// Preserve even non-UTF8 input. An occupied or partial backup from an earlier
// attempt is evidence of its own and must not block the next checkpoint.
fn preserve_invalid_profile(path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    use std::io::Write;
    let base = path.with_added_extension(format!("invalid-{}", blake3::hash(bytes)));
    let mut backup = base.clone();
    let mut suffix = 0u64;
    loop {
        match fs::File::create_new(&backup) {
            Ok(mut file) => {
                file.write_all(bytes)?;
                file.sync_all()?;
                return Ok(());
            }
            Err(e) => {
                let existing = fs::symlink_metadata(&backup);
                if existing.is_err() && e.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(e.into());
                }
                if existing.is_ok_and(|m| m.is_file()) && fs::read(&backup).is_ok_and(|prior| prior == bytes) {
                    return Ok(());
                }
                suffix += 1;
                backup = base.with_added_extension(suffix.to_string());
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProductionAppState {
    Boot,
    ValidateRuntime,
    LoadAssets,
    LoadOrCreateWorld,
    Running,
    Paused,
    Settings,
    Shutdown,
}

impl ProductionAppState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Boot => "Boot",
            Self::ValidateRuntime => "ValidateRuntime",
            Self::LoadAssets => "LoadAssets",
            Self::LoadOrCreateWorld => "LoadOrCreateWorld",
            Self::Running => "Running",
            Self::Paused => "Paused",
            Self::Settings => "Settings",
            Self::Shutdown => "Shutdown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionAppStateTrace {
    states: Vec<ProductionAppState>,
}

impl Default for ProductionAppStateTrace {
    fn default() -> Self {
        Self { states: vec![ProductionAppState::Boot] }
    }
}

impl ProductionAppStateTrace {
    pub fn states(&self) -> &[ProductionAppState] {
        &self.states
    }
    pub fn labels(&self) -> Vec<&'static str> {
        self.states.iter().map(|s| s.label()).collect()
    }
    pub fn current(&self) -> ProductionAppState {
        *self.states.last().expect("production state trace always starts at Boot")
    }
    pub fn transition(&mut self, to: ProductionAppState) -> Result<(), GameAppShellError> {
        use ProductionAppState as S;
        let from = self.current();
        let valid = matches!(
            (from, to),
            (S::Boot, S::ValidateRuntime)
                | (S::ValidateRuntime, S::LoadAssets)
                | (S::LoadAssets, S::LoadOrCreateWorld)
                | (S::LoadOrCreateWorld, S::Running)
                | (S::Running, S::Paused | S::Settings | S::Shutdown)
                | (S::Paused | S::Settings, S::Running | S::Shutdown)
        );
        if !valid {
            return Err(invalid(format!("invalid production state transition {from:?} -> {to:?}")));
        }
        self.states.push(to);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProductionFrontendProfileId {
    MinimumSettings30x30,
    #[default]
    MinSpecComfort1080p,
    Balanced1080p,
    HighSpecScaleUp,
    ResearchScale,
}

#[allow(clippy::too_many_arguments)]
const fn profile_budget(
    profile_id: ProductionFrontendProfileId,
    default_population: u16,
    maximum_profile_population: u16,
    target_fps: u16,
    target_frame_ms: f32,
    internal_render_scale_floor: f32,
    default_internal_render_scale: f32,
    chunk_activation_radius: u16,
    active_chunk_cap: u16,
    slots: [u16; 3],
    renderer_reserve_ms: f32,
    gpu_neural_budget_ms: f32,
    neural_heap_mb: u32,
    staging_readback_budget_kib: u32,
    vfx_budget: &'static str,
    shadow_quality: &'static str,
    label_density: &'static str,
    flags: [bool; 3],
) -> ProductionFrontendProfileBudget {
    ProductionFrontendProfileBudget {
        profile_id,
        default_population,
        maximum_profile_population,
        target_fps,
        target_frame_ms,
        output_resolution: (1920, 1080),
        internal_render_scale_floor,
        default_internal_render_scale,
        chunk_tile_size: 16,
        chunk_activation_radius,
        active_chunk_cap,
        hot_brain_slots: slots[0],
        warm_brain_slots: slots[1],
        cold_brain_slots: slots[2],
        renderer_reserve_ms,
        gpu_neural_budget_ms,
        neural_heap_mb,
        staging_readback_budget_kib,
        vfx_budget,
        shadow_quality,
        label_density,
        adaptive_throttling_order: ADAPTIVE_THROTTLING_ORDER,
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE,
        hard_floor: flags[0],
        comfort_default: flags[1],
        research_mode: flags[2],
    }
}

impl ProductionFrontendProfileId {
    pub const fn all() -> &'static [Self; 5] {
        &[
            Self::MinimumSettings30x30,
            Self::MinSpecComfort1080p,
            Self::Balanced1080p,
            Self::HighSpecScaleUp,
            Self::ResearchScale,
        ]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::MinimumSettings30x30 => "MinimumSettings30x30",
            Self::MinSpecComfort1080p => "MinSpecComfort1080p",
            Self::Balanced1080p => "Balanced1080p",
            Self::HighSpecScaleUp => "HighSpecScaleUp",
            Self::ResearchScale => "ResearchScale",
        }
    }
    pub fn parse(value: &str) -> Result<Self, GameAppShellError> {
        Self::all().iter().copied().find(|p| p.label() == value).ok_or_else(|| {
            invalid(format!("unknown production profile '{value}'. Known profiles: {}", Self::labels().join(", ")))
        })
    }
    pub fn labels() -> Vec<&'static str> {
        Self::all().iter().map(|p| p.label()).collect()
    }
    pub const fn budget(self) -> ProductionFrontendProfileBudget {
        match self {
            Self::MinimumSettings30x30 => profile_budget(
                self,
                30,
                30,
                30,
                33.3,
                0.67,
                0.80,
                2,
                128,
                [4, 12, 14],
                12.0,
                4.0,
                256,
                4,
                "conservative",
                "low",
                "selected-hover-only",
                [true, false, false],
            ),
            Self::MinSpecComfort1080p => profile_budget(
                self,
                30,
                50,
                60,
                16.7,
                1.0,
                1.0,
                4,
                256,
                [8, 16, 6],
                7.5,
                3.5,
                512,
                8,
                "medium",
                "stylized-medium",
                "compact",
                [false, true, false],
            ),
            Self::Balanced1080p => profile_budget(
                self,
                50,
                100,
                60,
                16.7,
                1.0,
                1.0,
                5,
                384,
                [12, 24, 14],
                7.0,
                4.5,
                768,
                16,
                "balanced",
                "medium",
                "compact-expanded",
                [false, false, false],
            ),
            Self::HighSpecScaleUp => profile_budget(
                self,
                100,
                500,
                60,
                16.7,
                1.0,
                1.0,
                8,
                768,
                [24, 64, 412],
                6.0,
                6.0,
                1536,
                32,
                "high",
                "high",
                "expanded",
                [false, false, false],
            ),
            Self::ResearchScale => profile_budget(
                self,
                250,
                500,
                30,
                33.3,
                0.67,
                1.0,
                10,
                1024,
                [32, 128, 340],
                4.0,
                10.0,
                2048,
                64,
                "adaptive-research",
                "adaptive",
                "sampled",
                [false, false, true],
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProductionFrontendProfileBudget {
    pub profile_id: ProductionFrontendProfileId,
    pub default_population: u16,
    pub maximum_profile_population: u16,
    pub target_fps: u16,
    pub target_frame_ms: f32,
    pub output_resolution: (u32, u32),
    pub internal_render_scale_floor: f32,
    pub default_internal_render_scale: f32,
    pub chunk_tile_size: u16,
    pub chunk_activation_radius: u16,
    pub active_chunk_cap: u16,
    pub hot_brain_slots: u16,
    pub warm_brain_slots: u16,
    pub cold_brain_slots: u16,
    pub renderer_reserve_ms: f32,
    pub gpu_neural_budget_ms: f32,
    pub neural_heap_mb: u32,
    pub staging_readback_budget_kib: u32,
    pub vfx_budget: &'static str,
    pub shadow_quality: &'static str,
    pub label_density: &'static str,
    pub adaptive_throttling_order: &'static str,
    pub renderer_profile: &'static str,
    pub hard_floor: bool,
    pub comfort_default: bool,
    pub research_mode: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProductionWorldSource {
    LoadExisting,
    /// Reopen a canonical Island in its own save directory, including its learned state.
    Resume {
        seed: u64,
    },
    NewGame {
        seed: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionVoxelLaunchConfig {
    pub manifest_path: PathBuf,
    pub scenario_id: Option<String>,
    pub app_launch: AppShellLaunchConfig,
    pub profile_id: ProductionFrontendProfileId,
    pub world_source: ProductionWorldSource,
    pub new_game_founder: crate::NewGameFounderSelection,
    pub disable_age_death: Option<bool>,
    pub population: Option<u16>,
    pub resolution: (u32, u32),
    pub gpu_mode: GraphicalBrainPolicyMode,
    pub require_gpu: bool,
    pub graphics_backend: String,
    pub smoke_seconds: Option<u32>,
    pub run_mode: Option<crate::ProductionRunMode>,
    pub dry_run: bool,
    pub record_performance: bool,
    pub developer_overlay: bool,
    pub ui_settings_path: Option<PathBuf>,
    pub use_saved_profile_preference: bool,
}

impl ProductionVoxelLaunchConfig {
    pub fn default_from_manifest(path: impl AsRef<Path>) -> Result<Self, GameAppShellError> {
        Self::from_manifest(path, None, ProductionFrontendProfileId::default())
    }

    pub fn from_manifest(
        path: impl AsRef<Path>,
        scenario_id: Option<&str>,
        profile_id: ProductionFrontendProfileId,
    ) -> Result<Self, GameAppShellError> {
        let manifest_path = path.as_ref().to_path_buf();
        let selection = select_environment_scenario(&manifest_path, scenario_id)?;
        let mut app_launch = selection.launch;
        app_launch.brain_policy = alife_core::PolicyBackend::NeuralClosedLoopGpu;
        Ok(Self {
            manifest_path,
            scenario_id: Some(selection.entry.id),
            app_launch,
            profile_id,
            world_source: ProductionWorldSource::LoadExisting,
            new_game_founder: crate::NewGameFounderSelection::default(),
            disable_age_death: None,
            population: None,
            resolution: profile_id.budget().output_resolution,
            gpu_mode: GraphicalBrainPolicyMode::GpuRequired,
            require_gpu: false,
            graphics_backend: if cfg!(windows) { "vulkan" } else { "auto" }.to_string(),
            smoke_seconds: None,
            run_mode: None,
            dry_run: false,
            record_performance: false,
            developer_overlay: false,
            ui_settings_path: None,
            use_saved_profile_preference: false,
        })
    }

    pub fn organ_aging_disabled_for_new_game(&self) -> bool {
        self.disable_age_death.unwrap_or_default()
    }

    pub fn effective_population(&self) -> u16 {
        self.population.unwrap_or_else(|| match self.world_source {
            ProductionWorldSource::LoadExisting | ProductionWorldSource::Resume { .. } => {
                self.profile_id.budget().default_population
            }
            ProductionWorldSource::NewGame { .. } => self.new_game_founder.default_population(),
        })
    }

    pub(crate) fn world_data_directory(&self) -> PathBuf {
        self.ui_settings_path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_else(|| fvr08_launch_artifact_dir(self, FVR05_PRODUCTION_UX_SETTINGS_DIR))
    }

    pub(crate) fn interface_settings_path(&self) -> PathBuf {
        self.ui_settings_path.clone().unwrap_or_else(|| {
            self.world_data_directory().join(format!("{}_production_ux_settings.json", self.profile_id.label()))
        })
    }

    fn island_path(&self, seed: u64) -> Result<PathBuf, GameAppShellError> {
        if seed == 0 {
            return Err(invalid("Island seed must be nonzero"));
        }
        Ok(self.world_data_directory().join(format!("phase3-new-game-{seed}.json")))
    }

    /// Select an exact save without replacing the scenario's config or GPU asset root.
    pub fn resume_island(&mut self, seed: u64) -> Result<(), GameAppShellError> {
        if self.world_source != ProductionWorldSource::LoadExisting || self.population.is_some() {
            return Err(invalid("resume requires an existing Island with its saved population"));
        }
        self.app_launch.save_path = self.island_path(seed)?;
        self.world_source = ProductionWorldSource::Resume { seed };
        Ok(())
    }

    pub(crate) fn validate_resume(&self, path: &Path, save: &PortableSaveFile) -> Result<(), GameAppShellError> {
        if let ProductionWorldSource::Resume { seed } = self.world_source {
            if path != self.island_path(seed)?
                || save.deterministic_seed != seed
                || save.save_id != format!("phase3-new-game-{seed}")
                || save.creatures.iter().any(|c| c.gpu_brain.as_ref().is_none_or(|b| b.exact_cognitive_state.is_none()))
            {
                return Err(invalid("Island resume requires the matching exact GPU checkpoint"));
            }
        }
        Ok(())
    }

    #[cfg(feature = "gpu-runtime")]
    pub(crate) fn canonical_new_game_save_path(&self) -> Result<PathBuf, GameAppShellError> {
        let ProductionWorldSource::NewGame { seed } = self.world_source else {
            return Err(invalid("canonical New Game save path requires the NewGame world source"));
        };
        self.island_path(seed)
    }

    pub fn effective_graphics_backend(&self) -> Result<String, GameAppShellError> {
        match self.graphics_backend.as_str() {
            "auto" if cfg!(windows) => Ok("vulkan".to_string()),
            "auto" | "existing" | "dx12" | "vulkan" => Ok(self.graphics_backend.clone()),
            other => Err(invalid(format!("unknown production --graphics-backend value: {other}"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionSaveMetadata {
    pub save_id: String,
    pub deterministic_seed: u64,
    pub selected_profile: String,
    pub profile_budget_version: u16,
    pub save_schema: String,
    pub save_schema_version: u16,
    pub config_schema: String,
    pub config_schema_version: u16,
    pub object_count: usize,
    pub creature_count: usize,
    pub asset_count: usize,
    pub voxel_backend_schema: Option<String>,
    pub voxel_visible_chunk_signatures: usize,
    pub voxel_materialized_chunks: usize,
    pub voxel_resource_hazard_refs: usize,
    pub voxel_stable_selection_refs: usize,
    pub voxel_dirty_region_count: usize,
    pub gpu_runtime_schema: Option<String>,
    pub gpu_runtime_selected_backend: String,
    pub gpu_runtime_unavailable_reason: Option<String>,
    pub gpu_runtime_no_active_bulk_readback: bool,
    pub gpu_runtime_compact_action_readback_bytes: u32,
    pub gpu_runtime_checkpoint_label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionRuntimeDiagnostics {
    pub requested_backend: String,
    pub selected_backend: String,
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub adapter_type: Option<String>,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
    pub unavailable_reason: Option<String>,
    pub renderer_profile: String,
    pub save_path: PathBuf,
    pub asset_manifest_path: PathBuf,
    pub graphics_backend: String,
    pub require_gpu: bool,
    pub unavailable_state_visible: bool,
    pub authoritative: bool,
    pub failure_stops_learned_actions: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProductionVoxelLaunchSummary {
    pub schema: &'static str,
    pub schema_version: u16,
    pub window_title: String,
    pub scenario_id: String,
    pub profile_id: ProductionFrontendProfileId,
    pub profile_budget: ProductionFrontendProfileBudget,
    pub effective_population: u16,
    pub resolution: (u32, u32),
    pub state_trace: Vec<ProductionAppState>,
    pub renderer_profile: String,
    pub save_path: PathBuf,
    pub config_path: PathBuf,
    pub asset_manifest_path: PathBuf,
    pub production_asset_manifest_path: PathBuf,
    pub production_asset_count: usize,
    pub production_asset_license_metadata_validated: bool,
    pub asset_root: PathBuf,
    pub diagnostics: ProductionRuntimeDiagnostics,
    pub save_metadata: ProductionSaveMetadata,
    pub real_save_loaded: bool,
    pub mock_data_source: bool,
    pub dry_run: bool,
    pub record_performance: bool,
    pub developer_overlay: bool,
    pub ui_settings_path: PathBuf,
    pub ui_settings: Fvr05ProductionUxSettings,
    pub ui_settings_load_error: Option<String>,
    pub player_settings_path: PathBuf,
    pub player_settings: PlayerSettings,
    pub player_settings_recovery_notice: Option<String>,
    pub gpu_runtime_state: GpuRuntimeSaveState,
}

impl ProductionVoxelLaunchSummary {
    pub fn state_labels(&self) -> Vec<&'static str> {
        self.state_trace.iter().map(|s| s.label()).collect()
    }
    pub fn signature_line(&self) -> String {
        format!(
            "{}:{}:{}:profile={}:population={}:states={}:backend={}:unavailable={:?}:gpu_state={}:checkpoint={}:save={}:assets={}:production_assets={}",
            self.schema,
            self.schema_version,
            self.scenario_id,
            self.profile_id.label(),
            self.effective_population,
            self.state_labels().join(">"),
            self.diagnostics.selected_backend,
            self.diagnostics.unavailable_reason,
            self.gpu_runtime_state.selected_backend_mode,
            self.gpu_runtime_state.last_safe_checkpoint.checkpoint_label,
            self.save_path.display(),
            self.asset_manifest_path.display(),
            self.production_asset_count,
        )
    }
}

pub fn fvr05_default_ui_settings_path(profile_id: ProductionFrontendProfileId) -> PathBuf {
    PathBuf::from(FVR05_PRODUCTION_UX_SETTINGS_DIR).join(format!("{}_production_ux_settings.json", profile_id.label()))
}

pub fn default_player_settings_path_for_launch(launch: &ProductionVoxelLaunchConfig) -> PathBuf {
    if let Some(ui_path) = launch.ui_settings_path.as_deref() {
        ui_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("config")
            .join("player_settings.json")
    } else {
        fvr08_launch_root(launch).join(PLAYER_SETTINGS_DEFAULT_REL_PATH)
    }
}

fn fvr08_launch_root(launch: &ProductionVoxelLaunchConfig) -> PathBuf {
    launch
        .manifest_path
        .ancestors()
        .nth(3)
        .map(Path::to_path_buf)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(ca12_workspace_root)
}

fn fvr08_launch_artifact_dir(launch: &ProductionVoxelLaunchConfig, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        fvr08_launch_root(launch).join(p)
    }
}

fn fvr06_gpu_runtime_save_state(
    launch: &ProductionVoxelLaunchConfig,
    runtime: &RuntimePrereqDiagnosticsSummary,
    config: &RuntimeConfig,
    save: &PortableSaveFile,
) -> Result<GpuRuntimeSaveState, GameAppShellError> {
    let b = launch.profile_id.budget();
    let population = launch_population(launch, save)?;
    let state = GpuRuntimeSaveState {
        schema: FVR06_GPU_RUNTIME_STATE_SCHEMA.to_string(),
        schema_version: FVR06_GPU_RUNTIME_STATE_SCHEMA_VERSION,
        requested_backend_mode: runtime.requested_backend.clone(),
        selected_backend_mode: runtime.selected_backend.clone(),
        adapter_identity: GpuRuntimeAdapterIdentity {
            adapter_name: runtime.adapter_name.clone(),
            backend_api: runtime.backend_api.clone(),
            adapter_type: runtime.adapter_type.clone(),
            driver: runtime.driver.clone(),
            driver_info: runtime.driver_info.clone(),
        },
        validation_profile: format!(
            "FVR06:{}:population={}:graphics={}:mode={}",
            launch.profile_id.label(),
            population,
            runtime.graphics_backend,
            runtime.requested_gpu_mode.label()
        ),
        brain_residency_slots: GpuRuntimeResidencySlots {
            hot_slots: b.hot_brain_slots,
            warm_slots: b.warm_brain_slots,
            cold_slots: b.cold_brain_slots,
        },
        class_bucket_allocations: vec![GpuRuntimeClassBucketAllocation {
            brain_class: config.brain_class,
            hot_slots: b.hot_brain_slots,
            warm_slots: b.warm_brain_slots,
            cold_slots: b.cold_brain_slots,
            max_creatures: population.max(1),
        }],
        active_profile_caps: GpuRuntimeActiveProfileCaps {
            target_fps: b.target_fps,
            target_frame_ms: b.target_frame_ms,
            renderer_reserve_ms: b.renderer_reserve_ms,
            gpu_neural_budget_ms: b.gpu_neural_budget_ms,
            neural_heap_mb: b.neural_heap_mb,
            staging_readback_budget_kib: b.staging_readback_budget_kib,
            chunk_activation_radius: b.chunk_activation_radius,
            active_chunk_cap: b.active_chunk_cap,
            vfx_budget: b.vfx_budget.to_string(),
            adaptive_throttling_order: b.adaptive_throttling_order.split('>').map(str::to_string).collect(),
        },
        shader_abi_versions: GpuRuntimeShaderAbiVersions {
            shader_manifest: vec!["closed_loop_plasticity:v1".to_string()],
            abi_manifest: ["p29_runtime:v1", "full_gpu_runtime:v1", "p34_save:v1", "fvr06_gpu_runtime_state:v1"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        },
        authority: GpuRuntimeAuthorityState {
            authoritative: runtime.authoritative,
            failure_stops_learned_actions: runtime.failure_stops_learned_actions,
            finite_rejections: 0,
        },
        last_safe_checkpoint: GpuRuntimeSafeCheckpoint {
            save_id: save.save_id.clone(),
            world_tick: save.world.tick,
            sealed_patch_boundary: true,
            checkpoint_label: format!(
                "{}:{}:tick={}",
                launch.profile_id.label(),
                runtime.selected_backend,
                save.world.tick.raw()
            ),
        },
        unavailable_reason: runtime.unavailable_reason.clone(),
        selected_scale_profile: launch.profile_id.label().to_string(),
        compact_action_readback_bytes_per_creature: 64,
        no_active_bulk_readback: true,
    };
    state.validate()?;
    Ok(state)
}

pub fn run_production_voxel_frontend_dry_run(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<ProductionVoxelLaunchSummary, GameAppShellError> {
    if !matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        return validate_production_voxel_save(launch);
    }
    #[cfg(feature = "gpu-runtime")]
    {
        let mut launch = resolve_saved_world_scale_profile(launch);
        launch.dry_run = true;
        let scratch = alife_storage::TemporaryDirectory::new()?;
        let (_, summary, _) = admit_production_new_game(&launch, Some(scratch.path()))?;
        Ok(summary)
    }
    #[cfg(not(feature = "gpu-runtime"))]
    Err(invalid("New Game dry runs require the gpu-runtime feature"))
}

/// Exercise the same founder, residency and exact-save checks for preview and play.
/// A preview reports the intended paths but keeps the world, assets and lineage in scratch.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn admit_production_new_game(
    launch: &ProductionVoxelLaunchConfig,
    scratch: Option<&Path>,
) -> Result<(ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, GpuLiveBrainRuntime), GameAppShellError> {
    let ProductionWorldSource::NewGame { seed } = launch.world_source else {
        return Err(invalid("New Game requires a seed"));
    };
    let population = launch.effective_population();
    validate_production_population_budget(launch.profile_id, population)?;
    let mut admitted = launch.clone();
    admitted.app_launch.save_path = launch.canonical_new_game_save_path()?;
    let assets = AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path)?;
    assets.validate_with_root(&launch.app_launch.asset_root)?;
    let mut request = CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population,
        disable_age_death: launch.organ_aging_disabled_for_new_game(),
        save_path: admitted.app_launch.save_path.clone(),
        asset_root: launch.app_launch.asset_root.clone(),
        config: crate::new_game_lifecycle::gpu_new_game_config(seed),
        assets,
    };
    if let Some(root) = scratch {
        crate::new_game_lifecycle::validate_new_game_destination(&request.save_path)?;
        request.save_path = root.join("preview.json");
        request.asset_root = root.join("world-assets");
        fs::create_dir(&request.asset_root)?;
        // Only manifest-validated relative inputs belong in a fresh world.
        for entry in &request.assets.entries {
            let source = launch.app_launch.asset_root.join(&entry.relative_path);
            let target = request.asset_root.join(&entry.relative_path);
            if source.try_exists()? && !target.try_exists()? {
                fs::create_dir_all(target.parent().ok_or_else(|| invalid("missing asset directory"))?)?;
                std::io::copy(&mut fs::File::open(source)?, &mut fs::File::create_new(target)?)?;
            }
        }
    } else {
        fs::create_dir_all(request.save_path.parent().ok_or_else(|| invalid("missing New Game save directory"))?)?;
    }
    let create = if launch.record_performance
        && launch.run_mode != Some(ProductionRunMode::HeadlessMaxSpeed)
        && population > alife_world::PHASE3_MAX_POPULATION
    {
        crate::new_game_lifecycle::create_rendered_performance_cohort_runtime
    } else {
        create_canonical_new_game_runtime_with_founder
    };
    let created = create(request, launch.new_game_founder.clone())?;
    let (summary, checked) = preflight_at(&admitted, &created.save_path, &created.asset_root)?;
    if checked != created.exact_save {
        return Err(invalid("production New Game preflight changed the exact canonical save"));
    }
    Ok((admitted, summary, created.runtime))
}

pub(crate) fn resolve_saved_world_scale_profile(launch: &ProductionVoxelLaunchConfig) -> ProductionVoxelLaunchConfig {
    let mut resolved = launch.clone();
    if !launch.use_saved_profile_preference {
        return resolved;
    }
    let Ok(raw) = fs::read_to_string(default_player_settings_path_for_launch(launch)) else {
        return resolved;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return resolved;
    };
    let ok = val.get("schema").and_then(serde_json::Value::as_str)
        == Some(crate::player_settings::PLAYER_SETTINGS_SCHEMA)
        && val.get("schema_version").and_then(serde_json::Value::as_u64)
            == Some(u64::from(crate::player_settings::PLAYER_SETTINGS_SCHEMA_VERSION));
    if !ok {
        return resolved;
    }
    if let Ok(parsed) = serde_json::from_value::<PlayerSettings>(val) {
        let next = parsed.graphics.world_scale_profile;
        if resolved.resolution == resolved.profile_id.budget().output_resolution {
            resolved.resolution = next.budget().output_resolution;
        }
        resolved.profile_id = next;
    }
    resolved
}

pub fn run_production_voxel_frontend_preflight(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<ProductionVoxelLaunchSummary, GameAppShellError> {
    preflight_with_save(launch).map(|(summary, _)| summary)
}

/// Keep the validated population with its launch metadata. The shell publishes
/// this exact snapshot instead of rereading and migrating the same world.
pub(crate) fn preflight_with_save(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile), GameAppShellError> {
    preflight_at(launch, &launch.app_launch.save_path, &launch.app_launch.asset_root)
}

fn preflight_at(
    launch: &ProductionVoxelLaunchConfig,
    save_path: &Path,
    asset_root: &Path,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile), GameAppShellError> {
    preflight_source(launch, asset_root, || {
        let save = PortableSaveFile::from_json_file(save_path)?;
        launch.validate_resume(save_path, &save)?;
        Ok(save)
    })
}

#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub(crate) fn preflight_confirmed_world(
    launch: &ProductionVoxelLaunchConfig,
    loaded: GpuLoadedSaveManifest,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile), GameAppShellError> {
    if launch.world_source != ProductionWorldSource::LoadExisting
        || !managed_world_slot(&launch.world_data_directory(), &launch.app_launch.save_path)
    {
        return Err(invalid("Recovery requires a confirmed managed World"));
    }
    preflight_source(launch, &launch.app_launch.asset_root, || Ok(loaded.into_save()))
}

fn preflight_source(
    launch: &ProductionVoxelLaunchConfig,
    asset_root: &Path,
    read_save: impl FnOnce() -> Result<PortableSaveFile, GameAppShellError>,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile), GameAppShellError> {
    let launch_storage = resolve_saved_world_scale_profile(launch);
    let launch = &launch_storage;
    if launch.record_performance && launch.run_mode == Some(crate::ProductionRunMode::HeadlessMaxSpeed) {
        return Err(invalid("graphical performance recording cannot run in headless mode"));
    }
    if !matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        if launch.disable_age_death.is_some() {
            return Err(invalid("age-death overrides require New Game; loading preserves the saved world rule"));
        }
        if launch.new_game_founder != crate::NewGameFounderSelection::default() {
            return Err(invalid("founder selection requires New Game; saved individuals keep their own genome"));
        }
    }
    let budget = launch.profile_id.budget();
    let save = read_save()?;
    let population = launch_population(launch, &save)?;
    if population == 0 && matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        return Err(invalid("production population must be nonzero"));
    }
    validate_production_population_budget(launch.profile_id, population)?;

    let mut trace = ProductionAppStateTrace::default();
    let graphics_backend = launch.effective_graphics_backend()?;
    if matches!(graphics_backend.as_str(), "dx12" | "vulkan") {
        std::env::set_var("WGPU_BACKEND", &graphics_backend);
    }
    let runtime = run_runtime_prereq_diagnostics(&RuntimePrereqDiagnosticsOptions::new(
        launch.gpu_mode,
        launch.require_gpu,
        graphics_backend.clone(),
        FVR01_RUNTIME_DIAGNOSTIC_LOG,
    ))?;
    trace.transition(ProductionAppState::ValidateRuntime)?;
    if runtime.would_block_launch {
        return Err(invalid(format!(
            "GPU is required but production preflight is unavailable: {:?}",
            runtime.unavailable_reason
        )));
    }

    RuntimeConfig::from_json_file(&launch.app_launch.config_path)?.validate()?;
    let manifest = AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path)?;
    manifest.validate_with_root(asset_root)?;
    let production_asset_manifest_path = production_asset_manifest_path_for_environment_manifest(&launch.manifest_path);
    let production_assets = validate_production_assets(&production_asset_manifest_path)?;
    trace.transition(ProductionAppState::LoadAssets)?;

    let (config, production_save, gpu_runtime_state) = match launch.world_source {
        ProductionWorldSource::LoadExisting | ProductionWorldSource::Resume { .. } => {
            let ps = production_voxel_save_with_population(save, asset_root, launch.profile_id, population)?;
            let cfg = ps.config.clone();
            let gs = fvr06_gpu_runtime_save_state(launch, &runtime, &cfg, &ps)?;
            let ps = ps.with_gpu_runtime_state(gs.clone())?;
            (cfg, ps, gs)
        }
        ProductionWorldSource::NewGame { seed } => {
            let founder_class = match &launch.new_game_founder {
                crate::NewGameFounderSelection::CertifiedStandard2048
                | crate::NewGameFounderSelection::CertifiedStandard2048Breed(_)
                | crate::NewGameFounderSelection::BuiltinStandard2048
                | crate::NewGameFounderSelection::N2048Candidate { .. }
                | crate::NewGameFounderSelection::N2048ExperimentalCandidate { .. } => {
                    alife_core::BrainScaleTier::Standard2048
                }
                #[cfg(feature = "gpu-runtime")]
                crate::NewGameFounderSelection::DurableLearnedFounder { manifest_path } => {
                    crate::founder_promotion::read(manifest_path)?.brain_scale_tier()?
                }
                _ => alife_core::BrainScaleTier::Nano512,
            };
            validate_exact_canonical_new_game_save(&save, seed, population, founder_class)?;
            let cfg = save.config.clone();
            let gs = fvr06_gpu_runtime_save_state(launch, &runtime, &cfg, &save)?;
            (cfg, save, gs)
        }
    };
    production_save.validate_with_asset_root(asset_root)?;
    let backend_state = production_save.require_voxel_backend()?;
    let voxel_backend_schema = Some(backend_state.schema.clone());
    let voxel_materialized_chunks = backend_state.materialized_chunk_count;
    let snapshot = saved_terrain_view(&production_save)?;
    let visible = visible_world_from_save(&production_save)?;
    trace.transition(ProductionAppState::LoadOrCreateWorld)?;
    trace.transition(ProductionAppState::Running)?;
    if launch.dry_run || launch.smoke_seconds.is_some() {
        trace.transition(ProductionAppState::Shutdown)?;
    }

    let diagnostics = ProductionRuntimeDiagnostics {
        requested_backend: runtime.requested_backend,
        selected_backend: runtime.selected_backend,
        adapter_name: runtime.adapter_name,
        backend_api: runtime.backend_api,
        adapter_type: runtime.adapter_type,
        driver: runtime.driver,
        driver_info: runtime.driver_info,
        unavailable_reason: runtime.unavailable_reason,
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE.to_string(),
        save_path: launch.app_launch.save_path.clone(),
        asset_manifest_path: launch.app_launch.asset_manifest_path.clone(),
        graphics_backend,
        require_gpu: launch.require_gpu,
        unavailable_state_visible: !runtime.authoritative,
        authoritative: runtime.authoritative,
        failure_stops_learned_actions: runtime.failure_stops_learned_actions,
    };
    let save_metadata = ProductionSaveMetadata {
        save_id: production_save.save_id.clone(),
        deterministic_seed: production_save.deterministic_seed,
        selected_profile: launch.profile_id.label().to_string(),
        profile_budget_version: FVR01_PROFILE_BUDGET_SCHEMA_VERSION,
        save_schema: production_save.schema.clone(),
        save_schema_version: production_save.schema_version,
        config_schema: config.schema,
        config_schema_version: config.schema_version,
        object_count: visible.object_count,
        creature_count: visible.kind_count(WorldObjectKind::Agent),
        asset_count: manifest.entries.len(),
        voxel_backend_schema,
        voxel_visible_chunk_signatures: snapshot.visible_chunks.len(),
        voxel_materialized_chunks,
        voxel_resource_hazard_refs: snapshot.resources_and_hazards.len(),
        voxel_stable_selection_refs: snapshot.selection_refs.len(),
        voxel_dirty_region_count: snapshot.dirty_regions.len(),
        gpu_runtime_schema: Some(gpu_runtime_state.schema.clone()),
        gpu_runtime_selected_backend: gpu_runtime_state.selected_backend_mode.clone(),
        gpu_runtime_unavailable_reason: gpu_runtime_state.unavailable_reason.clone(),
        gpu_runtime_no_active_bulk_readback: gpu_runtime_state.no_active_bulk_readback,
        gpu_runtime_compact_action_readback_bytes: gpu_runtime_state.compact_action_readback_bytes_per_creature,
        gpu_runtime_checkpoint_label: gpu_runtime_state.last_safe_checkpoint.checkpoint_label.clone(),
    };
    let default_ui = Fvr05ProductionUxSettings::default_for_launch(launch, &diagnostics, &save_metadata);
    let ui_settings_path = launch.interface_settings_path();
    let (mut ui_settings, ui_settings_load_error) =
        Fvr05ProductionUxSettings::load_or_recover(&ui_settings_path, default_ui);
    let player_settings_path = default_player_settings_path_for_launch(launch);
    let config_existed = player_settings_path.exists();
    let (mut player_settings, player_settings_recovery_notice) = PlayerSettings::load_or_recover(
        &player_settings_path,
        diagnostics.adapter_name.as_deref(),
        diagnostics.backend_api.as_deref(),
        diagnostics.adapter_type.as_deref(),
        launch.profile_id,
    );
    if !config_existed {
        player_settings.display.resolution = launch.resolution;
        player_settings.gameplay.pause_on_focus_loss = ui_settings.pause_on_focus_loss;
        if ui_settings.camera_mode == CameraViewMode::Orbit.runtime_label() {
            player_settings.gameplay.default_camera_mode = CameraViewMode::Orbit;
        }
    } else if launch.resolution != budget.output_resolution {
        player_settings.display.resolution = launch.resolution;
    }
    let effective_resolution = player_settings.display.resolution;
    ui_settings.pause_on_focus_loss = player_settings.gameplay.pause_on_focus_loss;
    ui_settings.camera_mode = player_settings.gameplay.default_camera_mode.runtime_label().to_string();
    ui_settings.preferred_profile_for_next_launch = player_settings.graphics.world_scale_profile;
    ui_settings.run_mode = Some(launch.run_mode.unwrap_or_else(|| {
        if config_existed {
            match player_settings.gameplay.default_speed {
                DefaultPlaybackSpeed::OneX => crate::ProductionRunMode::OneX,
                DefaultPlaybackSpeed::MaxSpeed => crate::ProductionRunMode::MaxSpeed,
            }
        } else {
            ui_settings.playback_mode()
        }
    }));
    ui_settings.simulation_speed = 1.0;

    let summary = ProductionVoxelLaunchSummary {
        schema: FVR01_PRODUCTION_FRONTEND_SCHEMA,
        schema_version: FVR01_PRODUCTION_FRONTEND_SCHEMA_VERSION,
        window_title: PRODUCTION_VOXEL_WINDOW_TITLE.to_string(),
        scenario_id: launch.scenario_id.clone().unwrap_or_else(|| PRODUCTION_VOXEL_SCENARIO_ID.to_string()),
        profile_id: launch.profile_id,
        profile_budget: budget,
        effective_population: population,
        resolution: effective_resolution,
        state_trace: trace.states().to_vec(),
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE.to_string(),
        save_path: launch.app_launch.save_path.clone(),
        config_path: launch.app_launch.config_path.clone(),
        asset_manifest_path: launch.app_launch.asset_manifest_path.clone(),
        production_asset_manifest_path,
        production_asset_count: production_assets.asset_count,
        production_asset_license_metadata_validated: true,
        asset_root: launch.app_launch.asset_root.clone(),
        diagnostics,
        save_metadata,
        real_save_loaded: true,
        mock_data_source: false,
        dry_run: launch.dry_run,
        record_performance: launch.record_performance,
        developer_overlay: launch.developer_overlay,
        ui_settings_path,
        ui_settings,
        ui_settings_load_error,
        player_settings_path,
        player_settings,
        player_settings_recovery_notice,
        gpu_runtime_state,
    };
    Ok((summary, production_save))
}

pub fn validate_production_voxel_save(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<ProductionVoxelLaunchSummary, GameAppShellError> {
    let mut launch = launch.clone();
    launch.dry_run = true;
    run_production_voxel_frontend_preflight(&launch)
}

pub(crate) fn validate_production_population_budget(
    profile: ProductionFrontendProfileId,
    population: u16,
) -> Result<(), GameAppShellError> {
    let maximum = profile.budget().maximum_profile_population;
    if population > maximum {
        return Err(invalid(format!(
            "profile {} allows up to {maximum} creatures in FVR01 plumbing, got {population}",
            profile.label(),
        )));
    }
    Ok(())
}

fn validate_exact_canonical_new_game_save(
    save: &PortableSaveFile,
    requested_seed: u64,
    requested_population: u16,
    founder_class: alife_core::BrainScaleTier,
) -> Result<(), GameAppShellError> {
    let pop = usize::from(requested_population);
    let org_count = save.world.organism_records.as_ref().map_or(0, Vec::len);
    let complete =
        save.creatures.iter().all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some()));
    if requested_seed == 0
        || save.deterministic_seed != requested_seed
        || save.config.deterministic_seed != requested_seed
        || save.config.brain_class != founder_class
        || !save.config.features.gpu_backend_enabled
        || pop == 0
        || org_count != pop
        || saved_residents(save) != pop
        || save.creatures.len() != pop
        || !complete
    {
        return Err(invalid("canonical New Game exact save failed seed, population, or GPU admission validation"));
    }
    Ok(())
}

pub(crate) fn production_voxel_save_with_population(
    mut save: PortableSaveFile,
    asset_root: &Path,
    profile_id: ProductionFrontendProfileId,
    target_population: u16,
) -> Result<PortableSaveFile, GameAppShellError> {
    save.validate_with_asset_root(asset_root)?;
    let agent_count = saved_residents(&save);
    if usize::from(target_population) != agent_count {
        return Err(invalid(format!(
            "production profile requests {target_population} organisms but the canonical save owns {agent_count}; population creation/removal belongs to organism lifecycle authority"
        )));
    }
    if save.world.organism_records.is_none() {
        return Err(invalid("production save is missing canonical organism records; frontend synthesis is prohibited"));
    }
    save.world.voxel_backend = None;
    let ps = save.with_migrated_voxel_backend(persistent_profile_id(profile_id))?;
    ps.validate_with_asset_root(asset_root)?;
    Ok(ps)
}

fn launch_population(launch: &ProductionVoxelLaunchConfig, save: &PortableSaveFile) -> Result<u16, GameAppShellError> {
    if !matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) && launch.population.is_none() {
        u16::try_from(saved_residents(save)).map_err(|_| invalid("saved population exceeds all production profiles"))
    } else {
        Ok(launch.effective_population())
    }
}

fn saved_residents(save: &PortableSaveFile) -> usize {
    save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).count()
}

fn persistent_profile_id(p: ProductionFrontendProfileId) -> PersistentVoxelProfileId {
    use PersistentVoxelProfileId as P;
    use ProductionFrontendProfileId as F;
    match p {
        F::MinimumSettings30x30 => P::MinimumSettings30x30,
        F::MinSpecComfort1080p => P::MinSpecComfort1080p,
        F::Balanced1080p => P::Balanced1080p,
        F::HighSpecScaleUp => P::HighSpecScaleUp,
        F::ResearchScale => P::ResearchScale,
    }
}

pub(crate) fn saved_terrain_view(
    save: &PortableSaveFile,
) -> Result<alife_world::PersistentVoxelWorldSnapshot, GameAppShellError> {
    let backend_state = save.require_voxel_backend()?;
    let backend = PersistentVoxelWorldBackend::from_save_state(backend_state.clone())?;
    let anchors = backend_state
        .creature_anchors
        .iter()
        .map(|a| CreatureWorldAnchor::new(a.stable_id, Vec3f::new(a.tile.x as f32, 0.0, a.tile.z as f32)))
        .collect::<Result<Vec<_>, _>>()?;
    let focus = save
        .world
        .ecology
        .orchard_beds
        .iter()
        .max_by_key(|b| (b.cycle_started.raw(), b.tile))
        .map(|b| b.tile)
        .or_else(|| backend_state.world_resource_refs.first().map(|r| r.tile))
        .unwrap_or(alife_world::VoxelTileCoord::new(0, 0));
    Ok(backend.snapshot_for_view(&anchors, Some(focus))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn production_fixture_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel")
    }

    struct Fvr05LaunchFixture(PathBuf);
    impl Drop for Fvr05LaunchFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fvr05_test_launch() -> (Fvr05LaunchFixture, ProductionVoxelLaunchConfig) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let fixture = Fvr05LaunchFixture(std::env::temp_dir().join(format!(
            "alife-fvr05-launch-{}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        )));
        let root = fixture.0.join("crates/alife_game_app");
        fs::create_dir_all(&root).unwrap();
        let mut launch = ProductionVoxelLaunchConfig::from_manifest(
            crate::default_environment_manifest_path(),
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        )
        .unwrap();
        launch.manifest_path = root.join("environment_manifest.json");
        launch.app_launch = AppShellLaunchConfig::from_p34_fixture_root(&root);
        launch.dry_run = true;
        (fixture, launch)
    }

    fn fvr05_test_diagnostics(launch: &ProductionVoxelLaunchConfig) -> ProductionRuntimeDiagnostics {
        ProductionRuntimeDiagnostics {
            requested_backend: "GpuAuthoritative".into(),
            selected_backend: "GpuAuthoritative".into(),
            adapter_name: Some("test-adapter".into()),
            backend_api: Some("test-api".into()),
            adapter_type: Some("test-discrete".into()),
            driver: Some("test-driver".into()),
            driver_info: Some("test-driver-info".into()),
            unavailable_reason: None,
            renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE.into(),
            save_path: launch.app_launch.save_path.clone(),
            asset_manifest_path: launch.app_launch.asset_manifest_path.clone(),
            graphics_backend: launch.graphics_backend.clone(),
            require_gpu: false,
            unavailable_state_visible: false,
            authoritative: true,
            failure_stops_learned_actions: true,
        }
    }

    fn fvr05_test_save_metadata() -> ProductionSaveMetadata {
        ProductionSaveMetadata {
            save_id: "unit-test-save".into(),
            deterministic_seed: 42,
            selected_profile: ProductionFrontendProfileId::MinSpecComfort1080p.label().into(),
            profile_budget_version: FVR01_PROFILE_BUDGET_SCHEMA_VERSION,
            save_schema: "alife.p34.save.v1".into(),
            save_schema_version: 1,
            config_schema: "alife.p34.runtime_config.v1".into(),
            config_schema_version: 1,
            object_count: 30,
            creature_count: 30,
            asset_count: 3,
            voxel_backend_schema: Some("alife.fvr02.persistent_voxel_world.v1".into()),
            voxel_visible_chunk_signatures: 25,
            voxel_materialized_chunks: 25,
            voxel_resource_hazard_refs: 12,
            voxel_stable_selection_refs: 30,
            voxel_dirty_region_count: 0,
            gpu_runtime_schema: Some(FVR06_GPU_RUNTIME_STATE_SCHEMA.into()),
            gpu_runtime_selected_backend: "GpuAuthoritative".into(),
            gpu_runtime_unavailable_reason: None,
            gpu_runtime_no_active_bulk_readback: true,
            gpu_runtime_compact_action_readback_bytes: 64,
            gpu_runtime_checkpoint_label: "MinSpecComfort1080p:GpuAuthoritative:tick=2".into(),
        }
    }

    #[test]
    fn fvr05_ux_settings_roundtrip_preserves_profile_and_migrates_old_options() {
        let (fixture, launch) = fvr05_test_launch();
        let settings = Fvr05ProductionUxSettings::default_for_launch(
            &launch,
            &fvr05_test_diagnostics(&launch),
            &fvr05_test_save_metadata(),
        );
        let json = settings.to_json_string_pretty().unwrap();
        let path = fixture.0.join("ux_settings_roundtrip.json");
        settings.to_json_file(&path).unwrap();
        let rt = Fvr05ProductionUxSettings::from_json_file(&path).unwrap();
        assert_eq!(rt.selected_profile, launch.profile_id);
        assert_eq!(rt.active_inspector_tab, Fvr05ProductionInspectorTab::Creature);
        assert!(rt.enabled_overlays.contains(&Fvr05ProductionOverlayKind::ChunkBoundaries));
        assert_eq!(rt.playback_mode(), crate::ProductionRunMode::OneX);
        let mut legacy: serde_json::Value = serde_json::from_str(&json).unwrap();
        legacy["enabled_overlays"] = serde_json::json!(["Resources", "Age", "Neural", "ChunkBoundaries"]);
        legacy.as_object_mut().unwrap().remove("run_mode");
        legacy["simulation_speed"] = serde_json::json!(3.0);
        let migrated = Fvr05ProductionUxSettings::from_json_str(&legacy.to_string()).unwrap();
        assert_eq!(
            migrated.enabled_overlays,
            vec![Fvr05ProductionOverlayKind::Resources, Fvr05ProductionOverlayKind::ChunkBoundaries]
        );
        assert_eq!(migrated.playback_mode(), crate::ProductionRunMode::MaxSpeed);
        for mode in [
            crate::ProductionRunMode::OneX,
            crate::ProductionRunMode::TwoX,
            crate::ProductionRunMode::FourX,
            crate::ProductionRunMode::MaxSpeed,
            crate::ProductionRunMode::HeadlessMaxSpeed,
        ] {
            let mut explicit = settings.clone();
            explicit.run_mode = Some(mode);
            assert_eq!(
                Fvr05ProductionUxSettings::from_json_str(&explicit.to_json_string_pretty().unwrap())
                    .unwrap()
                    .playback_mode(),
                mode
            );
        }
    }

    #[test]
    fn persisted_headless_mode_cannot_start_a_hidden_session() {
        let (fixture, mut launch) = fvr05_test_launch();
        launch.ui_settings_path = Some(fixture.0.join("profile.json"));
        let path = launch.interface_settings_path();
        assert!(!default_player_settings_path_for_launch(&launch).exists());
        let mut current = Fvr05ProductionUxSettings::default_for_launch(
            &launch,
            &fvr05_test_diagnostics(&launch),
            &fvr05_test_save_metadata(),
        );
        let mut persisted = current.clone();
        persisted.run_mode = Some(ProductionRunMode::HeadlessMaxSpeed);
        persisted.to_json_file(&path).unwrap();
        for mode in [ProductionRunMode::OneX, ProductionRunMode::TwoX, ProductionRunMode::HeadlessMaxSpeed] {
            current.run_mode = Some(mode);
            let (loaded, warning) = Fvr05ProductionUxSettings::load_or_recover(&path, current.clone());
            assert!(warning.is_none());
            assert_eq!(loaded.playback_mode(), mode);
        }
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(path).unwrap(), persisted);
    }

    fn profile_fixture() -> (Fvr05LaunchFixture, Fvr05ProductionUxSettings) {
        let (fixture, launch) = fvr05_test_launch();
        let settings = Fvr05ProductionUxSettings::default_for_launch(
            &launch,
            &fvr05_test_diagnostics(&launch),
            &fvr05_test_save_metadata(),
        );
        (fixture, settings)
    }

    fn word(surface: &str, id: u16) -> alife_core::SurfaceTokenBinding {
        alife_core::SurfaceTokenBinding::try_new(surface, alife_core::LanguageTokenId::new(id).unwrap()).unwrap()
    }

    #[test]
    fn recovered_profile_preserves_session_learning_and_malformed_evidence() {
        let (fixture, mut current) = profile_fixture();
        let path = fixture.0.join("profile.json");
        current.speech_word_bindings_by_save.insert("other-save".into(), vec![word("glimmer", 140)]);
        assert_eq!(Fvr05ProductionUxSettings::load_or_recover(&path, current.clone()), (current.clone(), None));
        let mut invalid = serde_json::to_value(&current).unwrap();
        invalid["simulation_speed"] = serde_json::json!(-1);
        for bytes in [b"{".to_vec(), vec![0xff], serde_json::to_vec(&invalid).unwrap()] {
            fs::write(&path, &bytes).unwrap();
            let (fallback, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, current.clone());
            assert_eq!(fallback, current);
            assert!(notice.unwrap().contains("profile.json"));
            assert_eq!(fs::read(&path).unwrap(), bytes);
            let backup = path.with_added_extension(format!("invalid-{}", blake3::hash(&bytes)));
            assert!(!backup.exists());
            fallback.to_json_file(&path).unwrap();
            assert_eq!(fs::read(&backup).unwrap(), bytes);
            assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), current);
        }
        let mut disk = current.clone();
        disk.paused = true;
        disk.runtime_save_path = "stale-world.json".into();
        disk.speech_word_bindings_by_save.clear();
        disk.to_json_file(&path).unwrap();
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), disk);
        let (refreshed, warning) = Fvr05ProductionUxSettings::load_or_recover(&path, current.clone());
        current.paused = true;
        assert_eq!(refreshed, current);
        assert!(warning.is_none());

        // A conflicting evidence file survives, and the next checkpoint
        // can still back up the damaged profile. Reuse an exact backup.
        let broken = b"bad profile";
        let backup = path.with_added_extension(format!("invalid-{}", blake3::hash(broken)));
        fs::write(&backup, b"keep").unwrap();
        for _ in 0..2 {
            fs::write(&path, broken).unwrap();
            current.to_json_file(&path).unwrap();
            assert_eq!(fs::read(&backup).unwrap(), b"keep");
            assert_eq!(fs::read(backup.with_added_extension("1")).unwrap(), broken);
            assert!(!backup.with_added_extension("2").exists());
            assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), current);
        }
    }

    #[test]
    fn profile_recovery_merges_only_compatible_words_and_keeps_live_paths() {
        let (fixture, mut current) = profile_fixture();
        let path = fixture.0.join("profile.json");
        let mut disk = current.clone();
        disk.runtime_save_path = "stale.json".into();
        disk.speech_word_bindings_by_save.insert("a".into(), vec![word("glimmer", 140)]);
        disk.speech_word_bindings_by_save.insert("b".into(), vec![word("saffy", 140)]);
        disk.to_json_file(&path).unwrap();
        let original = fs::read(&path).unwrap();
        for conflict in [word("glimmer", 141), word("saffy", 140)] {
            current.speech_word_bindings_by_save.insert("a".into(), vec![conflict]);
            let before = current.clone();
            assert!(current.write_profile(&path, None).is_err());
            assert_eq!(current, before);
            assert_eq!(fs::read(&path).unwrap(), original);
            let (loaded, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, current.clone());
            assert!(notice.is_some());
            assert_eq!(loaded, before);
        }
        current.speech_word_bindings_by_save.insert("a".into(), vec![word("glimmer", 140), word("saffy", 141)]);
        let (loaded, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, current.clone());
        assert!(notice.is_none());
        current.write_profile(&path, None).unwrap();
        assert_eq!(current, loaded);
        assert_eq!(current.speech_word_bindings_by_save["a"], [word("glimmer", 140), word("saffy", 141)]);
        assert_eq!(current.speech_word_bindings_by_save["b"], [word("saffy", 140)]);
        assert_ne!(current.runtime_save_path, disk.runtime_save_path);
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), current);
    }

    #[test]
    fn profile_recovery_stale_sessions_merge_under_the_same_nonblocking_lock() {
        let (fixture, mut a) = profile_fixture();
        let path = fixture.0.join("new/profile.json");
        a.to_json_file(&path).unwrap();
        let mut b = Fvr05ProductionUxSettings::from_json_file(&path).unwrap();
        b.speech_word_bindings_by_save.insert("world".into(), vec![word("glimmer", 140)]);
        b.write_profile(&path, None).unwrap();
        a.paused = true;
        let lock = fs::OpenOptions::new().read(true).write(true).open(path.with_added_extension("lock")).unwrap();
        lock.try_lock().unwrap();
        assert!(a.write_profile(&path, None).is_err());
        assert!(a.to_json_file(&path).is_err());
        assert!(a.speech_word_bindings_by_save.is_empty());
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), b);
        drop(lock);
        a.write_profile(&path, None).unwrap();
        assert!(a.paused);
        assert_eq!(a.speech_word_bindings_by_save, b.speech_word_bindings_by_save);
        assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), a);
    }

    #[test]
    fn profile_recovery_invalid_preferences_keep_words_on_cold_start_and_stale_save() {
        let (fixture, empty) = profile_fixture();
        let path = fixture.0.join("profile.json");
        let mut expected = empty.clone();
        expected.speech_word_bindings_by_save.insert("world".into(), vec![word("glimmer", 140)]);
        let mut damaged = serde_json::to_value(&expected).unwrap();
        damaged["runtime_save_path"] = serde_json::json!("stale.json");
        damaged["paused"] = serde_json::json!(true);
        for speed in [serde_json::json!(-1), serde_json::json!("broken")] {
            damaged["simulation_speed"] = speed;
            let bytes = serde_json::to_vec_pretty(&damaged).unwrap();
            fs::write(&path, &bytes).unwrap();
            let (loaded, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, empty.clone());
            assert!(notice.is_some());
            assert_eq!(loaded, expected);
            assert_eq!(fs::read(&path).unwrap(), bytes);
            let backup = path.with_added_extension(format!("invalid-{}", blake3::hash(&bytes)));
            assert!(!backup.exists());
            let mut conflict = empty.clone();
            conflict.speech_word_bindings_by_save.insert("world".into(), vec![word("saffy", 140)]);
            assert!(conflict.write_profile(&path, None).is_err());
            assert_eq!(fs::read(&path).unwrap(), bytes);
            // A second session never saw these words at startup.
            let mut stale = empty.clone();
            stale.write_profile(&path, None).unwrap();
            assert_eq!(stale, expected);
            assert_eq!(fs::read(&backup).unwrap(), bytes);
            assert_eq!(Fvr05ProductionUxSettings::from_json_file(&path).unwrap(), expected);
        }
    }

    #[test]
    fn profile_recovery_isolates_invalid_worlds_and_rejects_foreign_dictionaries() {
        let (fixture, empty) = profile_fixture();
        let path = fixture.0.join("profile.json");
        let mut profile = serde_json::to_value(&empty).unwrap();
        let mut expected = empty.clone();
        expected.speech_word_bindings_by_save.insert("ok".into(), vec![word("glimmer", 140)]);
        let check = |text: &str, wanted: &Fvr05ProductionUxSettings| {
            assert!(Fvr05ProductionUxSettings::from_json_str(text).is_err());
            fs::write(&path, text).unwrap();
            let (loaded, notice) = Fvr05ProductionUxSettings::load_or_recover(&path, empty.clone());
            assert!(notice.is_some());
            assert_eq!(&loaded, wanted);
        };
        profile["speech_word_bindings_by_save"] = serde_json::json!({
            "ok": [word("glimmer", 140)],
            "token": [word("saffy", 140), word("glimmer", 140)],
            "surface": [word("glimmer", 140), word("glimmer", 141)],
            "invalid": [word("glimmer", 128)],
            "malformed": "broken",
            " ": [word("saffy", 141)]
        });
        check(&profile.to_string(), &expected);
        profile["speech_word_bindings_by_save"] = serde_json::json!({
            "ok": [word("glimmer", 140)], "repeat": [word("saffy", 141)]
        });
        check(&profile.to_string().replace(r#""repeat":"#, r#""repeat":[],"repeat":"#), &expected);
        profile["schema_version"] = serde_json::json!(999);
        check(&profile.to_string(), &empty);
        profile["schema_version"] = serde_json::json!(FVR05_PRODUCTION_UX_SCHEMA_VERSION);
        profile["schema"] = serde_json::json!("foreign");
        check(&profile.to_string(), &empty);
    }

    #[test]
    fn a_saved_sanctuary_can_be_empty_without_synthesizing_or_deleting_residents() {
        let root = production_fixture_root();
        let mut empty = crate::tests::fixtures::current_scene_save(&root, 0);
        let tile = alife_world::VoxelTileCoord::new(79, 251);
        empty.world.ecology.orchard_beds.push(alife_world::orchard::OrchardBed {
            tile,
            cycle_started: empty.world.tick,
            watered: false,
            last_fruit: None,
            offered: false,
        });
        let occupied = crate::tests::fixtures::current_scene_save(&root, 1);
        let profile = ProductionFrontendProfileId::MinimumSettings30x30;
        let restored = production_voxel_save_with_population(empty.clone(), &root, profile, 0).unwrap();
        assert_eq!(restored.world.objects, empty.world.objects);
        assert!(restored.creatures.is_empty());
        let view = saved_terrain_view(&restored).unwrap();
        assert!(view.lookup_tile(tile).is_some() && view.creatures.is_empty());
        assert!(restored.require_voxel_backend().unwrap().creature_anchors.is_empty());
        let (fixture, mut launch) = fvr05_test_launch();
        let chosen = fixture.0.join("isolated-profile");
        launch.ui_settings_path = Some(chosen.join("settings.json"));
        let meta = fvr05_test_save_metadata();
        let s = Fvr05ProductionUxSettings::default_for_launch(&launch, &fvr05_test_diagnostics(&launch), &meta);
        assert!(Path::new(&s.runtime_save_path).starts_with(&chosen));
        let owned = chosen.join(format!("phase3-new-game-{}.json", meta.deterministic_seed));
        launch.app_launch.save_path = owned.clone();
        let s = Fvr05ProductionUxSettings::default_for_launch(&launch, &fvr05_test_diagnostics(&launch), &meta);
        assert_eq!(PathBuf::from(s.runtime_save_path), owned);
        let slot = chosen.join("world-slots/world-1/sanctuary.json");
        launch.app_launch.save_path = slot.clone();
        let settings = Fvr05ProductionUxSettings::default_for_launch(&launch, &fvr05_test_diagnostics(&launch), &meta);
        assert_eq!(Path::new(&settings.runtime_save_path), slot);
        assert!(!managed_world_slot(&chosen, &chosen.join("world-slots/retired-1/sanctuary.json")));
        assert!(!managed_world_slot(&chosen, &chosen.join("other/world-1/sanctuary.json")));
        launch.population = None;
        assert_eq!(launch_population(&launch, &empty).unwrap(), 0);
        assert_eq!(launch_population(&launch, &occupied).unwrap(), 1);
        launch.world_source = ProductionWorldSource::NewGame { seed: 1 };
        assert_ne!(launch_population(&launch, &empty).unwrap(), 0);
        assert!(production_voxel_save_with_population(occupied, &root, profile, 0).is_err());
        assert!(production_voxel_save_with_population(empty, &root, profile, 1).is_err());
    }
}

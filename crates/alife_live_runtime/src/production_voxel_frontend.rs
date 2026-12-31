//! Production profiles, launch configuration, saved UI settings, and diagnostics.

use crate::AppResult;
use std::fs;

use alife_world::{PersistentVoxelWorldSaveState, PersistentVoxelWorldSnapshot};

use crate::prelude::*;
use crate::*;

pub const PRODUCTION_VOXEL_COMMAND: &str = "production-voxel";
pub const PRODUCTION_VOXEL_WINDOW_TITLE: &str = "A-Life Voxel Frontend";
pub const PRODUCTION_VOXEL_RENDERER_PROFILE: &str = "internal-layered-grid";
pub const PRODUCTION_VOXEL_SCENARIO_ID: &str = "production-voxel";
pub const FVR01_RUNTIME_DIAGNOSTIC_LOG: &str = "target/artifacts/fvr01_production_voxel/runtime_prereq.log";
pub const FVR05_PRODUCTION_UX_SCHEMA: &str = "alife.fvr05.production_ux.v1";
pub const FVR05_PRODUCTION_UX_SCHEMA_VERSION: u16 = 1;
pub const FVR05_PRODUCTION_UX_SETTINGS_DIR: &str = "target/artifacts/fvr05";

const ADAPTIVE_THROTTLING_ORDER: &str = "association>lexicon>episodic-memory>working-memory>warm-cadence>sleep-only";

pub const MANAGED_WORLD_SLOT_COUNT: usize = 6;

fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn canonicalize_existing_prefix(path: &Path) -> PathBuf {
    let mut pending = Vec::new();
    let mut cursor = path;
    loop {
        match fs::symlink_metadata(cursor) {
            Ok(_) => {
                let mut base = fs::canonicalize(cursor).unwrap_or_else(|_| cursor.to_path_buf());
                for part in pending.into_iter().rev() {
                    base.push(part);
                }
                return base;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = cursor.file_name() else {
                    return path.to_path_buf();
                };
                let Some(parent) = cursor.parent() else {
                    return path.to_path_buf();
                };
                pending.push(name.to_os_string());
                cursor = parent;
            }
            Err(_) => return path.to_path_buf(),
        }
    }
}

#[cfg(windows)]
fn normalize_windows_path(path: &Path) -> PathBuf {
    use std::ffi::{OsStr, OsString};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::{Component, Prefix};
    fn lowercase_os(s: &OsStr) -> OsString {
        if let Some(text) = s.to_str() {
            OsString::from(text.to_lowercase())
        } else {
            let units: Vec<u16> =
                s.encode_wide().map(|u| if (b'A' as u16..=b'Z' as u16).contains(&u) { u + 32 } else { u }).collect();
            OsString::from_wide(&units)
        }
    }
    let mut out = OsString::new();
    let mut ends_with_sep = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => match prefix.kind() {
                Prefix::VerbatimDisk(drive) | Prefix::Disk(drive) => {
                    out.push(format!("{}:", (drive as char).to_ascii_lowercase()));
                    ends_with_sep = false;
                }
                Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
                    out.push(r"\\");
                    out.push(lowercase_os(server));
                    out.push(r"\");
                    out.push(lowercase_os(share));
                    ends_with_sep = false;
                }
                _ => {
                    out.push(lowercase_os(comp.as_os_str()));
                    ends_with_sep = false;
                }
            },
            Component::RootDir => {
                out.push(r"\");
                ends_with_sep = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.is_empty() && !ends_with_sep {
                    out.push(r"\");
                }
                out.push("..");
                ends_with_sep = false;
            }
            Component::Normal(part) => {
                if !out.is_empty() && !ends_with_sep {
                    out.push(r"\");
                }
                out.push(lowercase_os(part));
                ends_with_sep = false;
            }
        }
    }
    PathBuf::from(out)
}

fn normalize_path_identity(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut lexical = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => match lexical.components().next_back() {
                Some(std::path::Component::Normal(_)) => {
                    lexical.pop();
                }
                Some(std::path::Component::RootDir) => {}
                _ => lexical.push(comp.as_os_str()),
            },
            other => lexical.push(other.as_os_str()),
        }
    }
    // Canonicalize only the deepest existing parent prefix so OS path aliases
    // match without following a symlink on the final file itself.
    let resolved = if let Some(file_name) = lexical.file_name() {
        let parent = lexical.parent().unwrap_or_else(|| Path::new(""));
        canonicalize_existing_prefix(parent).join(file_name)
    } else {
        canonicalize_existing_prefix(&lexical)
    };
    #[cfg(windows)]
    {
        normalize_windows_path(&resolved)
    }
    #[cfg(not(windows))]
    {
        resolved
    }
}

pub fn same_path_identity(a: &Path, b: &Path) -> bool {
    a == b || normalize_path_identity(a) == normalize_path_identity(b)
}

fn leaf_eq(path: &Path, expected: &str) -> bool {
    path.file_name().and_then(|s| s.to_str()).is_some_and(|name| {
        if cfg!(windows) {
            name.eq_ignore_ascii_case(expected)
        } else {
            name == expected
        }
    })
}

fn managed_world_slot_index(folder: &Path) -> Option<usize> {
    let name = folder.file_name()?.to_str()?;
    let (prefix, digits) = name.split_at_checked("world-".len())?;
    let prefix_ok = if cfg!(windows) { prefix.eq_ignore_ascii_case("world-") } else { prefix == "world-" };
    if !prefix_ok || digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index = digits.parse::<usize>().ok()?;
    (1..=MANAGED_WORLD_SLOT_COUNT).contains(&index).then_some(index)
}

/// Only the profile's numbered sanctuary slots are player-owned save targets.
/// A copied fixture or a retired slot must keep using a separate runtime file.
pub fn managed_world_slot(profile: &Path, save: &Path) -> bool {
    let Some(folder) = save.parent() else { return false };
    let Some(slots_dir) = folder.parent() else { return false };
    if !leaf_eq(save, "sanctuary.json")
        || managed_world_slot_index(folder).is_none()
        || !leaf_eq(slots_dir, "world-slots")
        || !same_path_identity(slots_dir, &profile.join("world-slots"))
    {
        return false;
    }
    for (path, expect_dir) in [(slots_dir, true), (folder, true), (save, false)] {
        match fs::symlink_metadata(path) {
            Ok(m) if is_reparse_point(&m) || (expect_dir && !m.is_dir()) || (!expect_dir && !m.is_file()) => {
                return false;
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return false,
        }
    }
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaySettings {
    pub schema: String,
    pub schema_version: u16,
    pub selected_profile: FrontendProfileId,
    pub preferred_profile_for_next_launch: FrontendProfileId,
    pub camera_mode: String,
    pub paused: bool,
    #[serde(default)]
    pub run_mode: Option<crate::ProductionRunMode>,
    pub simulation_speed: f32,
    pub follow_selection: bool,
    pub show_menu: bool,
    pub show_settings: bool,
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
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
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

impl PlaySettings {
    pub fn playback_mode(&self) -> crate::ProductionRunMode {
        self.run_mode.unwrap_or(if self.simulation_speed > 1.0 {
            crate::ProductionRunMode::MaxSpeed
        } else {
            crate::ProductionRunMode::OneX
        })
    }

    pub fn default_for_launch(
        launch: &VoxelLaunchConfig,
        diagnostics: &ProductionRuntimeDiagnostics,
        save_metadata: &ProductionSaveMetadata,
    ) -> Self {
        let artifact_dir = launch.world_data_directory();
        let profile = launch.profile_id.label();
        let canonical = artifact_dir.join(format!("phase3-new-game-{}.json", save_metadata.deterministic_seed));
        let source = &launch.app_launch.save_path;
        let runtime_save = if same_path_identity(source, &canonical) || managed_world_slot(&artifact_dir, source) {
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
            camera_mode: "orthographic-isometric".to_string(),
            paused: false,
            run_mode: Some(launch.run_mode.unwrap_or_default()),
            simulation_speed: 1.0,
            follow_selection: true,
            show_menu: false,
            show_settings: false,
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
        // The profile is shared by several islands. Entity numbers are not.
        // Compare only strings here, never open a path supplied by settings.
        if self.source_save_path != default.source_save_path || self.runtime_save_path != default.runtime_save_path {
            self.selected_stable_id = None;
        }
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

    pub fn validate(&self) -> AppResult<()> {
        let non_empty = [
            &self.camera_mode,
            &self.source_save_path,
            &self.runtime_save_path,
            &self.created_world_save_path,
            &self.asset_manifest_path,
            &self.backend_descriptor,
            &self.validation_receipt,
        ];
        bail_if!(
            self.schema != FVR05_PRODUCTION_UX_SCHEMA
                || self.schema_version != FVR05_PRODUCTION_UX_SCHEMA_VERSION
                || !self.simulation_speed.is_finite()
                || !(0.10..=5.0).contains(&self.simulation_speed)
                || self.preferences.volumes.iter().any(|v| !(0.0..=1.0).contains(v))
                || non_empty.iter().any(|s| s.trim().is_empty())
                || self.speech_word_bindings_by_save.iter().any(|(save_id, bindings)| {
                    save_id.trim().is_empty()
                        || crate::speech_presentation::validate_persisted_novel_bindings(bindings).is_err()
                }),
            GameAppShellError::frontend("invalid FVR05 production UX settings")
        );
        Ok(())
    }

    pub fn from_json_str(text: &str) -> AppResult<Self> {
        let settings: Self = serde_json::from_str(text)?;
        settings.validate()?;
        Ok(settings)
    }
    pub fn from_json_file(path: impl AsRef<Path>) -> AppResult<Self> {
        Self::from_json_str(&fs::read_to_string(path)?)
    }

    /// Preferences are optional. Only the admitted world supplies runtime paths
    /// and a failed read must not discard speech bindings held by the session.
    pub fn load_or_recover(path: &Path, fallback: Self) -> (Self, Option<String>) {
        let read = || -> AppResult<Self> {
            let metadata = fs::symlink_metadata(path)?;
            if is_reparse_point(&metadata) || !metadata.is_file() {
                return Err(GameAppShellError::frontend("interface settings path must be a regular file"));
            }
            let mut settings = Self::from_json_str(&fs::read_to_string(path)?)?;
            settings.refresh_runtime_context(&fallback);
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

    pub fn to_json_string_pretty(&self) -> AppResult<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    fn merge_speech_bindings(
        &mut self,
        other: &std::collections::BTreeMap<String, Vec<alife_core::SurfaceTokenBinding>>,
    ) -> AppResult<()> {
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
            crate::speech_presentation::validate_persisted_novel_bindings(target)
                .map_err(GameAppShellError::frontend)?;
        }
        self.speech_word_bindings_by_save = merged;
        Ok(())
    }

    #[cfg(feature = "bevy-app")]
    fn read_prior_speech_bindings(
        path: &Path,
    ) -> AppResult<std::collections::BTreeMap<String, Vec<alife_core::SurfaceTokenBinding>>> {
        match fs::symlink_metadata(path) {
            Ok(m) if is_reparse_point(&m) || !m.is_file() => {
                return Err(GameAppShellError::frontend("interface settings path must be a regular file"));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Default::default()),
            Err(e) => return Err(e.into()),
        }
        match fs::read_to_string(path) {
            Ok(text) => Ok(Self::from_json_str(&text).map(|p| p.speech_word_bindings_by_save).unwrap_or_default()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Default::default()),
            Err(e) => Err(e.into()),
        }
    }

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    pub fn recover_speech_bindings(&mut self, path: &Path) -> AppResult<()> {
        self.merge_speech_bindings(&Self::read_prior_speech_bindings(path)?)
    }

    #[cfg(feature = "bevy-app")]
    pub fn write_profile(&mut self, path: &Path, cleared_save: Option<&str>) -> AppResult<()> {
        self.validate()?;
        let mut prior = Self::read_prior_speech_bindings(path)?;
        if let Some(id) = cleared_save {
            prior.remove(id);
        }
        let mut next = self.clone();
        next.merge_speech_bindings(&prior)?;
        let json = serde_json::to_string_pretty(&next)?;
        alife_storage::write_atomic(path, json.as_bytes())?;
        *self = next;
        Ok(())
    }

    /// Explicitly replace the complete file. Live sessions use write_profile.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> AppResult<()> {
        let json = self.to_json_string_pretty()?;
        alife_storage::write_atomic(path.as_ref(), json.as_bytes())?;
        Ok(())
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
    pub fn transition(&mut self, to: ProductionAppState) -> AppResult<()> {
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
        bail_if!(
            !valid,
            GameAppShellError::frontend(format!("invalid production state transition {from:?} -> {to:?}"))
        );
        self.states.push(to);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrontendProfileId {
    MinimumSettings30x30,
    #[default]
    MinSpecComfort1080p,
    Balanced1080p,
    HighSpecScaleUp,
    ResearchScale,
}

const fn profile_budget(
    profile_id: FrontendProfileId,
    counts: [u16; 5],
    slots: [u16; 3],
    timings: [f32; 5],
    mem: [u32; 2],
    labels: [&'static str; 3],
    flags: [bool; 3],
) -> FrontendProfileBudget {
    FrontendProfileBudget {
        profile_id,
        default_population: counts[0],
        maximum_profile_population: counts[1],
        target_fps: counts[2],
        target_frame_ms: timings[0],
        output_resolution: (1920, 1080),
        internal_render_scale_floor: timings[1],
        default_internal_render_scale: timings[2],
        chunk_tile_size: 16,
        chunk_activation_radius: counts[3],
        active_chunk_cap: counts[4],
        hot_brain_slots: slots[0],
        warm_brain_slots: slots[1],
        cold_brain_slots: slots[2],
        renderer_reserve_ms: timings[3],
        gpu_neural_budget_ms: timings[4],
        neural_heap_mb: mem[0],
        staging_readback_budget_kib: mem[1],
        vfx_budget: labels[0],
        shadow_quality: labels[1],
        label_density: labels[2],
        adaptive_throttling_order: ADAPTIVE_THROTTLING_ORDER,
        renderer_profile: PRODUCTION_VOXEL_RENDERER_PROFILE,
        hard_floor: flags[0],
        comfort_default: flags[1],
        research_mode: flags[2],
    }
}

impl FrontendProfileId {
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
    pub fn parse(value: &str) -> AppResult<Self> {
        Self::all().iter().copied().find(|p| p.label() == value).ok_or_else(|| {
            GameAppShellError::frontend(format!(
                "unknown production profile '{value}'. Known profiles: {}",
                Self::labels().join(", ")
            ))
        })
    }
    pub fn labels() -> Vec<&'static str> {
        Self::all().iter().map(|p| p.label()).collect()
    }
    pub const fn budget(self) -> FrontendProfileBudget {
        match self {
            Self::MinimumSettings30x30 => profile_budget(
                self,
                [30, 30, 30, 2, 128],
                [4, 12, 14],
                [33.3, 0.67, 0.80, 12.0, 4.0],
                [256, 4],
                ["conservative", "low", "selected-hover-only"],
                [true, false, false],
            ),
            Self::MinSpecComfort1080p => profile_budget(
                self,
                [30, 50, 60, 4, 256],
                [8, 16, 6],
                [16.7, 1.0, 1.0, 7.5, 3.5],
                [512, 8],
                ["medium", "stylized-medium", "compact"],
                [false, true, false],
            ),
            Self::Balanced1080p => profile_budget(
                self,
                [50, 100, 60, 5, 384],
                [12, 24, 14],
                [16.7, 1.0, 1.0, 7.0, 4.5],
                [768, 16],
                ["balanced", "medium", "compact-expanded"],
                [false, false, false],
            ),
            Self::HighSpecScaleUp => profile_budget(
                self,
                [100, 500, 60, 8, 768],
                [24, 64, 412],
                [16.7, 1.0, 1.0, 6.0, 6.0],
                [1536, 32],
                ["high", "high", "expanded"],
                [false, false, false],
            ),
            Self::ResearchScale => profile_budget(
                self,
                [250, 500, 30, 10, 1024],
                [32, 128, 340],
                [33.3, 0.67, 1.0, 4.0, 10.0],
                [2048, 64],
                ["adaptive-research", "adaptive", "sampled"],
                [false, false, true],
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontendProfileBudget {
    pub profile_id: FrontendProfileId,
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
pub struct VoxelLaunchConfig {
    pub manifest_path: PathBuf,
    pub scenario_id: Option<String>,
    pub app_launch: AppShellLaunchConfig,
    pub profile_id: FrontendProfileId,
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
    pub owned_world_asset_store: bool,
}

impl VoxelLaunchConfig {
    pub fn default_from_manifest(path: impl AsRef<Path>) -> AppResult<Self> {
        Self::from_manifest(path, None, FrontendProfileId::default())
    }

    pub fn from_manifest(
        path: impl AsRef<Path>,
        scenario_id: Option<&str>,
        profile_id: FrontendProfileId,
    ) -> AppResult<Self> {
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
            owned_world_asset_store: false,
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

    pub fn world_data_directory(&self) -> PathBuf {
        self.ui_settings_path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_else(|| fvr08_launch_artifact_dir(self, FVR05_PRODUCTION_UX_SETTINGS_DIR))
    }

    pub fn interface_settings_path(&self) -> PathBuf {
        self.ui_settings_path.clone().unwrap_or_else(|| {
            self.world_data_directory().join(format!("{}_production_ux_settings.json", self.profile_id.label()))
        })
    }

    fn island_path(&self, seed: u64) -> AppResult<PathBuf> {
        bail_if!(seed == 0, GameAppShellError::frontend("Island seed must be nonzero"));
        Ok(self.world_data_directory().join(format!("phase3-new-game-{seed}.json")))
    }

    /// Select an exact save without replacing the scenario's config or GPU asset root.
    pub fn resume_island(&mut self, seed: u64) -> AppResult<()> {
        if self.world_source != ProductionWorldSource::LoadExisting || self.population.is_some() {
            return Err(GameAppShellError::frontend("resume requires an existing Island with its saved population"));
        }
        self.app_launch.save_path = self.island_path(seed)?;
        self.world_source = ProductionWorldSource::Resume { seed };
        Ok(())
    }

    pub fn validate_resume(&self, path: &Path, save: &PortableSaveFile) -> AppResult<()> {
        if let ProductionWorldSource::Resume { seed } = self.world_source {
            if !same_path_identity(path, &self.island_path(seed)?) {
                return Err(GameAppShellError::frontend("Island resume requires the matching exact GPU checkpoint"));
            }
            Self::validate_island_checkpoint(seed, save)?;
        }
        Ok(())
    }

    pub fn validate_island_checkpoint(seed: u64, save: &PortableSaveFile) -> AppResult<()> {
        let Some(records) = save.world.organism_records.as_deref() else {
            return Err(GameAppShellError::frontend("Island resume requires the matching exact GPU checkpoint"));
        };
        let record_ids: std::collections::BTreeSet<u64> = records.iter().map(|r| r.organism_id().raw()).collect();
        let creature_ids: std::collections::BTreeSet<u64> =
            save.creatures.iter().map(|c| c.organism_id.raw()).collect();
        let has_exact_peer =
            save.creatures.iter().any(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some()));
        let creatures_complete = record_ids.len() == records.len()
            && creature_ids.len() == save.creatures.len()
            && creature_ids == record_ids
            && save.creatures.iter().all(|c| {
                if let Some(brain) = &c.gpu_brain {
                    brain.exact_cognitive_state.is_some()
                } else {
                    save.config.features.gpu_backend_enabled
                        && save.world.tick > Tick::ZERO
                        && has_exact_peer
                        && records.iter().any(|r| {
                            r.organism_id() == c.organism_id && is_unadmitted_birth_tick_newborn(save.world.tick, r)
                        })
                }
            });
        if save.deterministic_seed != seed || save.save_id != format!("phase3-new-game-{seed}") || !creatures_complete {
            return Err(GameAppShellError::frontend("Island resume requires the matching exact GPU checkpoint"));
        }
        Ok(())
    }

    #[cfg(feature = "gpu-runtime")]
    pub fn canonical_new_game_save_path(&self) -> AppResult<PathBuf> {
        let ProductionWorldSource::NewGame { seed } = self.world_source else {
            return Err(GameAppShellError::frontend("canonical New Game save path requires the NewGame world source"));
        };
        self.island_path(seed)
    }

    pub fn effective_graphics_backend(&self) -> AppResult<String> {
        match self.graphics_backend.as_str() {
            "auto" if cfg!(windows) => Ok("vulkan".to_string()),
            "auto" | "existing" | "dx12" | "vulkan" => Ok(self.graphics_backend.clone()),
            other => Err(GameAppShellError::frontend(format!("unknown production --graphics-backend value: {other}"))),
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
pub struct VoxelLaunchSummary {
    pub schema: &'static str,
    pub schema_version: u16,
    pub window_title: String,
    pub scenario_id: String,
    pub profile_id: FrontendProfileId,
    pub profile_budget: FrontendProfileBudget,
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
    pub shared_asset_root: PathBuf,
    pub diagnostics: ProductionRuntimeDiagnostics,
    pub save_metadata: ProductionSaveMetadata,
    pub real_save_loaded: bool,
    pub mock_data_source: bool,
    pub dry_run: bool,
    pub record_performance: bool,
    pub developer_overlay: bool,
    pub ui_settings_path: PathBuf,
    pub ui_settings: PlaySettings,
    pub ui_settings_load_error: Option<String>,
    pub player_settings_path: PathBuf,
    pub player_settings: PlayerSettings,
    pub player_settings_recovery_notice: Option<String>,
    pub gpu_runtime_state: GpuRuntimeSaveState,
}

impl VoxelLaunchSummary {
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

pub fn default_player_settings_path_for_launch(launch: &VoxelLaunchConfig) -> PathBuf {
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

fn fvr08_launch_root(launch: &VoxelLaunchConfig) -> PathBuf {
    launch
        .manifest_path
        .ancestors()
        .nth(3)
        .map(Path::to_path_buf)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(ca12_workspace_root)
}

fn fvr08_launch_artifact_dir(launch: &VoxelLaunchConfig, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        fvr08_launch_root(launch).join(p)
    }
}

fn fvr06_gpu_runtime_save_state(
    launch: &VoxelLaunchConfig,
    runtime: &RuntimePrereqDiagnosticsSummary,
    config: &RuntimeConfig,
    save: &PortableSaveFile,
) -> AppResult<GpuRuntimeSaveState> {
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

pub fn run_production_voxel_frontend_dry_run(launch: &VoxelLaunchConfig) -> AppResult<VoxelLaunchSummary> {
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
    Err(GameAppShellError::frontend("New Game dry runs require the gpu-runtime feature"))
}

/// Exercise the same founder, residency and exact-save checks for preview and play.
/// A preview reports the intended paths but keeps the world, assets and lineage in scratch.
#[cfg(feature = "gpu-runtime")]
pub fn admit_production_new_game(
    launch: &VoxelLaunchConfig,
    scratch: Option<&Path>,
) -> AppResult<(VoxelLaunchConfig, VoxelLaunchSummary, GpuLiveBrainRuntime)> {
    admit_production_new_game_with_save(launch, scratch)
        .map(|(admitted, summary, runtime, _)| (admitted, summary, runtime))
}

#[cfg(feature = "gpu-runtime")]
pub fn admit_production_new_game_with_save(
    launch: &VoxelLaunchConfig,
    scratch: Option<&Path>,
) -> AppResult<(VoxelLaunchConfig, VoxelLaunchSummary, GpuLiveBrainRuntime, PortableSaveFile)> {
    let ProductionWorldSource::NewGame { seed } = launch.world_source else {
        return Err(GameAppShellError::frontend("New Game requires a seed"));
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
    let mut owned_asset_root_created = None;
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
                fs::create_dir_all(
                    target.parent().ok_or_else(|| GameAppShellError::frontend("missing asset directory"))?,
                )?;
                std::io::copy(&mut fs::File::open(source)?, &mut fs::File::create_new(target)?)?;
            }
        }
    } else if launch.owned_world_asset_store {
        crate::new_game_lifecycle::validate_new_game_destination(&request.save_path)?;
        let owned = crate::initialize_owned_world_asset_root(
            &request.save_path,
            &launch.app_launch.asset_root,
            &request.assets,
        )?;
        request.asset_root = owned.clone();
        owned_asset_root_created = Some(owned);
    } else {
        fs::create_dir_all(
            request.save_path.parent().ok_or_else(|| GameAppShellError::frontend("missing New Game save directory"))?,
        )?;
    }
    let create = if launch.record_performance
        && launch.run_mode != Some(ProductionRunMode::HeadlessMaxSpeed)
        && population > alife_world::PHASE3_MAX_POPULATION
    {
        crate::new_game_lifecycle::create_rendered_performance_cohort_runtime
    } else {
        create_canonical_new_game_runtime_with_founder
    };
    // Only roll back the newly created owned `.assets` store if `create` fails
    // before committing `final_save_path` (or if rollback successfully removed
    // `final_save_path`). Never delete `.assets` while a committed save pointer
    // remains on disk.
    let final_save_path = request.save_path.clone();
    let created = match create(request, launch.new_game_founder.clone()) {
        Ok(created) => created,
        Err(error) => {
            if let Some(owned) = owned_asset_root_created {
                if !final_save_path.try_exists().unwrap_or(true) {
                    let _ = fs::remove_dir_all(owned);
                }
            }
            return Err(error);
        }
    };
    admit_created_production_new_game(admitted, created, scratch.is_some())
}

#[cfg(feature = "gpu-runtime")]
fn admit_created_production_new_game(
    admitted: VoxelLaunchConfig,
    created: crate::CanonicalNewGameLaunchResult,
    preview_scratch: bool,
) -> AppResult<(VoxelLaunchConfig, VoxelLaunchSummary, GpuLiveBrainRuntime, PortableSaveFile)> {
    check_save_pointer(&created.save_path)?;
    // The New Game branch only borrows the exact checkpoint for its checks.
    let (summary, save) = preflight_source_inner(&admitted, &created.asset_root, true, preview_scratch, || {
        admitted.validate_resume(&created.save_path, &created.exact_save)?;
        Ok(created.exact_save)
    })?;
    Ok((admitted, summary, created.runtime, save))
}

pub fn resolve_saved_world_scale_profile(launch: &VoxelLaunchConfig) -> VoxelLaunchConfig {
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

pub fn run_production_voxel_frontend_preflight(launch: &VoxelLaunchConfig) -> AppResult<VoxelLaunchSummary> {
    preflight_with_save(launch).map(|(summary, _)| summary)
}

/// Keep the validated population with its launch metadata. The shell publishes
/// this exact snapshot instead of rereading and migrating the same world.
pub fn preflight_with_save(launch: &VoxelLaunchConfig) -> AppResult<(VoxelLaunchSummary, PortableSaveFile)> {
    preflight_at(launch, &launch.app_launch.save_path, &launch.app_launch.asset_root)
}

fn is_unadmitted_birth_tick_newborn(world_tick: Tick, record: &alife_world::WorldOrganismRecord) -> bool {
    record.lifecycle().is_alive()
        && record.birth_tick() == world_tick
        && record.biochemistry().development.age_ticks == Tick::ZERO
        && *record.cognitive_work() == alife_core::CognitiveWorkReceipt::zero()
        && record.sleep_cycle_id() == 0
}

fn check_save_pointer(save_path: &Path) -> AppResult<()> {
    let metadata = fs::symlink_metadata(save_path)?;
    if is_reparse_point(&metadata) || !metadata.is_file() {
        return Err(GameAppShellError::frontend("saved world pointer must be a regular file"));
    }
    Ok(())
}

fn read_verified_save(save_path: &Path, asset_root: &Path) -> AppResult<PortableSaveFile> {
    check_save_pointer(save_path)?;
    #[cfg(feature = "gpu-runtime")]
    {
        let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(save_path, asset_root)?;
        manifest.published_journal_len(&loaded)?;
        Ok(loaded.into_save())
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let _ = asset_root;
        Ok(PortableSaveFile::from_json_file(save_path)?)
    }
}

#[cfg(feature = "gpu-runtime")]
fn resume_pointer_mismatch_error(launch: &VoxelLaunchConfig, save_path: &Path) -> Option<GameAppShellError> {
    let ProductionWorldSource::Resume { seed } = launch.world_source else {
        return None;
    };
    let md = fs::symlink_metadata(save_path).ok()?;
    if is_reparse_point(&md) || !md.is_file() {
        return None;
    }
    #[derive(Deserialize)]
    struct ResumeHeader {
        save_id: String,
        deterministic_seed: u64,
    }
    let header: ResumeHeader = serde_json::from_slice(&fs::read(save_path).ok()?).ok()?;
    let expected_path = launch.island_path(seed).ok()?;
    if !same_path_identity(save_path, &expected_path)
        || header.deterministic_seed != seed
        || header.save_id != format!("phase3-new-game-{seed}")
    {
        return Some(GameAppShellError::frontend("Island resume requires the matching exact GPU checkpoint"));
    }
    None
}

fn preflight_at(
    launch: &VoxelLaunchConfig,
    save_path: &Path,
    asset_root: &Path,
) -> AppResult<(VoxelLaunchSummary, PortableSaveFile)> {
    #[cfg(feature = "gpu-runtime")]
    let resolved_asset_root = crate::resolve_save_asset_root(save_path, asset_root);
    #[cfg(not(feature = "gpu-runtime"))]
    let resolved_asset_root = asset_root.to_path_buf();
    preflight_source_inner(launch, &resolved_asset_root, cfg!(feature = "gpu-runtime"), false, || {
        let save = match read_verified_save(save_path, &resolved_asset_root) {
            Ok(save) => save,
            Err(error) => {
                #[cfg(feature = "gpu-runtime")]
                if let Some(mismatch) = resume_pointer_mismatch_error(launch, save_path) {
                    return Err(mismatch);
                }
                return Err(error);
            }
        };
        launch.validate_resume(save_path, &save)?;
        Ok(save)
    })
}

#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub struct VerifiedResume {
    pub durable: GpuDurableSaveManifest,
    pub loaded: GpuLoadedSaveManifest,
    pub proof: Option<GpuVerifiedManifestProof>,
}

#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub fn open_verified_resume(launch: &VoxelLaunchConfig, asset_root: &Path) -> AppResult<VerifiedResume> {
    if !matches!(launch.world_source, ProductionWorldSource::Resume { .. }) {
        return Err(GameAppShellError::frontend("Resume admission requires a launcher Island"));
    }
    let path = &launch.app_launch.save_path;
    // Capture the proof from the same reads that validate the generation and its
    // journal (including the legacy sibling). Never reopen to construct a card.
    let (durable, loaded, proof) = check_save_pointer(path)
        .and_then(|()| GpuDurableSaveManifest::open_verified_with_proof(path, asset_root).map_err(Into::into))
        .map_err(|error| resume_pointer_mismatch_error(launch, path).unwrap_or(error))?;
    launch.validate_resume(path, &loaded.save)?;
    Ok(VerifiedResume { durable, loaded, proof })
}

/// Opens and validates a Resume target once through the durable manifest so
/// preflight, GPU restore, and scene spawning reuse the same validated save.
#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub fn preflight_resume_with_durable(
    launch: &VoxelLaunchConfig,
) -> AppResult<(VoxelLaunchSummary, PortableSaveFile, VerifiedResume)> {
    let resolved_asset_root =
        crate::resolve_save_asset_root(&launch.app_launch.save_path, &launch.app_launch.asset_root);
    let mut opened = None;
    let (summary, production_save) = preflight_source_inner(launch, &resolved_asset_root, true, false, || {
        let resume = open_verified_resume(launch, &resolved_asset_root)?;
        let save = resume.loaded.save.clone();
        opened = Some(resume);
        Ok(save)
    })?;
    let resume = opened.ok_or_else(|| GameAppShellError::frontend("Resume preflight did not load a durable save"))?;
    Ok((summary, production_save, resume))
}

/// Set `save_already_validated` only for the exact save verified with its asset root
/// by durable open or New Game publication. Renderer inputs use independent validation.
fn preflight_source_inner(
    launch: &VoxelLaunchConfig,
    asset_root: &Path,
    save_already_validated: bool,
    preview_scratch: bool,
    read_save: impl FnOnce() -> AppResult<PortableSaveFile>,
) -> AppResult<(VoxelLaunchSummary, PortableSaveFile)> {
    let launch_storage = resolve_saved_world_scale_profile(launch);
    let launch = &launch_storage;
    if launch.record_performance && launch.run_mode == Some(crate::ProductionRunMode::HeadlessMaxSpeed) {
        return Err(GameAppShellError::frontend("graphical performance recording cannot run in headless mode"));
    }
    if !matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        if launch.disable_age_death.is_some() {
            return Err(GameAppShellError::frontend(
                "age-death overrides require New Game; loading preserves the saved world rule",
            ));
        }
        if launch.new_game_founder != crate::NewGameFounderSelection::default() {
            return Err(GameAppShellError::frontend(
                "founder selection requires New Game; saved individuals keep their own genome",
            ));
        }
    }
    let budget = launch.profile_id.budget();
    let save = read_save()?;
    let population = launch_population(launch, &save)?;
    if population == 0 && matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        return Err(GameAppShellError::frontend("production population must be nonzero"));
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
        return Err(GameAppShellError::frontend(format!(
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
            // Durable open checked this exact input, including its original voxel state.
            let ps = if save_already_validated {
                migrate_verified_population(save, launch.profile_id, population)?
            } else {
                production_voxel_save_with_population(save, asset_root, launch.profile_id, population)?
            };
            let cfg = ps.config.clone();
            let gs = fvr06_gpu_runtime_save_state(launch, &runtime, &cfg, &ps)?;
            // This setter validates the new runtime and its checkpoint anchor.
            let ps = ps.into_gpu_runtime_state(gs.clone())?;
            (cfg, ps, gs)
        }
        ProductionWorldSource::NewGame { seed } => {
            let founder_class = match &launch.new_game_founder {
                crate::NewGameFounderSelection::CertifiedStandard2048
                | crate::NewGameFounderSelection::CertifiedStandard2048Breed(_)
                | crate::NewGameFounderSelection::BuiltinStandard2048
                | crate::NewGameFounderSelection::N2048Candidate { .. } => alife_core::BrainScaleTier::Standard2048,
                #[cfg(feature = "gpu-runtime")]
                crate::NewGameFounderSelection::DurableLearnedFounder { manifest_path } => {
                    crate::founder_promotion::read(manifest_path)?.brain_scale_tier()?
                }
                _ => alife_core::BrainScaleTier::Nano512,
            };
            validate_exact_canonical_new_game_save(&save, seed, population, founder_class)?;
            let cfg = save.config.clone();
            let gs = fvr06_gpu_runtime_save_state(launch, &runtime, &cfg, &save)?;
            if !save_already_validated {
                save.validate_with_asset_root(asset_root)?;
            }
            (cfg, save, gs)
        }
    };
    let (backend_state, snapshot) = saved_terrain_view_with_state(&production_save)?;
    let voxel_backend_schema = Some(backend_state.schema.clone());
    let voxel_materialized_chunks = backend_state.materialized_chunk_count;
    let object_count = restored_visible_object_count(&production_save)?;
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
        object_count,
        creature_count: saved_residents(&production_save),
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
    let ResolvedLaunchSettings {
        effective_resolution,
        ui_settings_path,
        ui_settings,
        ui_settings_load_error,
        player_settings_path,
        player_settings,
        player_settings_recovery_notice,
    } = resolve_launch_settings(launch, &budget, &diagnostics, &save_metadata);

    let summary = VoxelLaunchSummary {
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
        asset_root: if preview_scratch { launch.app_launch.asset_root.clone() } else { asset_root.to_path_buf() },
        shared_asset_root: launch.app_launch.asset_root.clone(),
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

struct ResolvedLaunchSettings {
    effective_resolution: (u32, u32),
    ui_settings_path: PathBuf,
    ui_settings: PlaySettings,
    ui_settings_load_error: Option<String>,
    player_settings_path: PathBuf,
    player_settings: PlayerSettings,
    player_settings_recovery_notice: Option<String>,
}

fn resolve_launch_settings(
    launch: &VoxelLaunchConfig,
    budget: &FrontendProfileBudget,
    diagnostics: &ProductionRuntimeDiagnostics,
    save_metadata: &ProductionSaveMetadata,
) -> ResolvedLaunchSettings {
    let default_ui = PlaySettings::default_for_launch(launch, diagnostics, save_metadata);
    let ui_settings_path = launch.interface_settings_path();
    let (mut ui_settings, ui_settings_load_error) = PlaySettings::load_or_recover(&ui_settings_path, default_ui);
    if matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) {
        ui_settings.selected_stable_id = None;
    }
    let player_settings_path = default_player_settings_path_for_launch(launch);
    let config_existed = player_settings_path.exists();
    let (mut player_settings, player_settings_recovery_notice) = PlayerSettings::load_or_recover(
        &player_settings_path,
        diagnostics.adapter_name.as_deref(),
        diagnostics.backend_api.as_deref(),
        diagnostics.adapter_type.as_deref(),
        launch.profile_id,
    );
    let player_settings_loaded = config_existed
        && !player_settings_recovery_notice.as_deref().is_some_and(|notice| notice.contains("restored safe defaults"));
    if !player_settings_loaded {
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
    if player_settings_loaded {
        ui_settings.preferred_profile_for_next_launch = player_settings.graphics.world_scale_profile;
    }
    ui_settings.run_mode = Some(launch.run_mode.unwrap_or_else(|| {
        if player_settings_loaded {
            match player_settings.gameplay.default_speed {
                DefaultPlaybackSpeed::OneX => crate::ProductionRunMode::OneX,
                DefaultPlaybackSpeed::MaxSpeed => crate::ProductionRunMode::MaxSpeed,
            }
        } else {
            ui_settings.playback_mode()
        }
    }));
    ui_settings.simulation_speed = 1.0;
    ResolvedLaunchSettings {
        effective_resolution,
        ui_settings_path,
        ui_settings,
        ui_settings_load_error,
        player_settings_path,
        player_settings,
        player_settings_recovery_notice,
    }
}

pub fn validate_production_voxel_save(launch: &VoxelLaunchConfig) -> AppResult<VoxelLaunchSummary> {
    let mut launch = launch.clone();
    launch.dry_run = true;
    run_production_voxel_frontend_preflight(&launch)
}

pub fn validate_production_population_budget(profile: FrontendProfileId, population: u16) -> AppResult<()> {
    let maximum = profile.budget().maximum_profile_population;
    if population > maximum {
        return Err(GameAppShellError::frontend(format!(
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
) -> AppResult<()> {
    let pop = usize::from(requested_population);
    let org_count = save.world.organism_records.as_ref().map_or(0, Vec::len);
    let complete =
        save.creatures.iter().all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some()));
    bail_if!(
        requested_seed == 0
            || save.deterministic_seed != requested_seed
            || save.config.deterministic_seed != requested_seed
            || save.config.brain_class != founder_class
            || !save.config.features.gpu_backend_enabled
            || pop == 0
            || org_count != pop
            || saved_residents(save) != pop
            || save.creatures.len() != pop
            || !complete,
        GameAppShellError::frontend(
            "canonical New Game exact save failed seed, population, or GPU admission validation"
        )
    );
    Ok(())
}

pub fn production_voxel_save_with_population(
    save: PortableSaveFile,
    asset_root: &Path,
    profile_id: FrontendProfileId,
    target_population: u16,
) -> AppResult<PortableSaveFile> {
    production_voxel_save_with_population_checked(save, Some(asset_root), profile_id, target_population)
}

#[cfg(any(feature = "bevy-app", test))]
pub fn production_voxel_save_with_population_validated(
    save: PortableSaveFile,
    profile_id: FrontendProfileId,
    target_population: u16,
) -> AppResult<PortableSaveFile> {
    production_voxel_save_with_population_checked(save, None, profile_id, target_population)
}

fn production_voxel_save_with_population_checked(
    save: PortableSaveFile,
    asset_root: Option<&Path>,
    profile_id: FrontendProfileId,
    target_population: u16,
) -> AppResult<PortableSaveFile> {
    match asset_root {
        Some(root) => save.validate_with_asset_root(root)?,
        None => save.validate_in_memory_contract()?,
    }
    migrate_verified_population(save, profile_id, target_population)
}

/// Requires a fully validated source. Rebuild even same-profile voxel snapshots
/// from the current objects, then validate the projected save before GPU admission.
fn migrate_verified_population(
    mut save: PortableSaveFile,
    profile_id: FrontendProfileId,
    target_population: u16,
) -> AppResult<PortableSaveFile> {
    let agent_count = saved_residents(&save);
    if usize::from(target_population) != agent_count {
        return Err(GameAppShellError::frontend(format!(
            "production profile requests {target_population} organisms but the canonical save owns {agent_count}; population creation/removal belongs to organism lifecycle authority"
        )));
    }
    let Some(records) = save.world.organism_records.as_deref() else {
        return Err(GameAppShellError::frontend(
            "production save is missing canonical organism records; frontend synthesis is prohibited",
        ));
    };
    if save.creatures.len() != records.len() {
        return Err(GameAppShellError::frontend(format!(
            "production save creature summary count ({}) disagrees with canonical organism record count ({})",
            save.creatures.len(),
            records.len()
        )));
    }
    save.world.voxel_backend = None;
    let ps = save.into_migrated_voxel_backend(persistent_profile_id(profile_id))?;
    // Voxel backend migration does not touch manifest entries or on-disk assets.
    ps.validate_in_memory_contract()?;
    Ok(ps)
}

fn launch_population(launch: &VoxelLaunchConfig, save: &PortableSaveFile) -> AppResult<u16> {
    if !matches!(launch.world_source, ProductionWorldSource::NewGame { .. }) && launch.population.is_none() {
        u16::try_from(saved_residents(save))
            .map_err(|_| GameAppShellError::frontend("saved population exceeds all production profiles"))
    } else {
        Ok(launch.effective_population())
    }
}

fn saved_residents(save: &PortableSaveFile) -> usize {
    save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).count()
}

fn persistent_profile_id(p: FrontendProfileId) -> PersistentVoxelProfileId {
    use FrontendProfileId as F;
    use PersistentVoxelProfileId as P;
    match p {
        F::MinimumSettings30x30 => P::MinimumSettings30x30,
        F::MinSpecComfort1080p => P::MinSpecComfort1080p,
        F::Balanced1080p => P::Balanced1080p,
        F::HighSpecScaleUp => P::HighSpecScaleUp,
        F::ResearchScale => P::ResearchScale,
    }
}

#[cfg(any(feature = "bevy-app", test))]
pub fn saved_terrain_view(save: &PortableSaveFile) -> AppResult<PersistentVoxelWorldSnapshot> {
    saved_terrain_view_with_state(save).map(|(_, snapshot)| snapshot)
}

fn saved_terrain_view_with_state(
    save: &PortableSaveFile,
) -> AppResult<(&PersistentVoxelWorldSaveState, PersistentVoxelWorldSnapshot)> {
    let backend = PersistentVoxelWorldBackend::view_from_save(save)?;
    let backend_state = backend.state();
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
    Ok((backend_state, backend.snapshot_for_view(&anchors, Some(focus))?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn production_fixture_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel")
    }

    #[cfg(feature = "gpu-runtime")]
    fn copy_manifest_assets(src_root: &Path, dst_root: &Path, assets: &AssetManifest) {
        for entry in &assets.entries {
            let (src, dst) = (src_root.join(&entry.relative_path), dst_root.join(&entry.relative_path));
            if src.exists() && !dst.exists() {
                fs::create_dir_all(dst.parent().unwrap()).unwrap();
                fs::copy(src, dst).unwrap();
            }
        }
    }

    #[test]
    fn ux_settings_roundtrip_preserves_profile_and_modes() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path().join("crates/alife_game_app");
        fs::create_dir_all(&root).unwrap();
        let mut launch = VoxelLaunchConfig::from_manifest(
            crate::default_environment_manifest_path(),
            None,
            FrontendProfileId::MinSpecComfort1080p,
        )
        .unwrap();
        launch.manifest_path = root.join("environment_manifest.json");
        launch.app_launch = AppShellLaunchConfig::from_p34_fixture_root(&root);
        launch.dry_run = true;
        let diag = ProductionRuntimeDiagnostics {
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
        };
        let meta = ProductionSaveMetadata {
            save_id: "unit-test-save".into(),
            deterministic_seed: 42,
            selected_profile: launch.profile_id.label().into(),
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
        };
        let settings = PlaySettings::default_for_launch(&launch, &diag, &meta);
        let path = scratch.path().join("ux_settings_roundtrip.json");
        settings.to_json_file(&path).unwrap();
        let rt = PlaySettings::from_json_file(&path).unwrap();
        assert_eq!((rt.selected_profile, rt.playback_mode()), (launch.profile_id, crate::ProductionRunMode::OneX));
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
                PlaySettings::from_json_str(&explicit.to_json_string_pretty().unwrap()).unwrap().playback_mode(),
                mode
            );
        }
    }

    #[test]
    fn saved_terrain_view_matches_owned_snapshot_with_residents_and_edits() {
        use alife_world::{VoxelBiomeId, VoxelTerrainMaterialId, VoxelTileEdit};
        let mut save = crate::test_fixtures::current_scene_save(&production_fixture_root(), 2);
        let mut owned =
            PersistentVoxelWorldBackend::from_world_save(&save.world, PersistentVoxelProfileId::MinimumSettings30x30)
                .unwrap();
        let initial = owned.to_save_state().unwrap();
        let anchors: Vec<_> = initial
            .creature_anchors
            .iter()
            .map(|a| CreatureWorldAnchor::new(a.stable_id, Vec3f::new(a.tile.x as f32, 0.0, a.tile.z as f32)).unwrap())
            .collect();
        owned
            .apply_tile_edit(VoxelTileEdit {
                tile: initial.creature_anchors[0].tile,
                material: VoxelTerrainMaterialId::CultivatedResource,
                biome: VoxelBiomeId::ResourceGrove,
                elevation_delta: 2,
                resource_bias_override: Some(0.95),
                hazard_pressure_override: Some(0.0),
                author_stable_id: None,
                reason: "garden".into(),
            })
            .unwrap();
        save.world.voxel_backend = Some(owned.to_save_state().unwrap());
        let view = saved_terrain_view(&save).unwrap();
        assert!(
            view == owned.snapshot_for_anchors(&anchors).unwrap()
                && view.creatures == initial.creature_anchors
                && view.dirty_regions.len() == 1
        );
        assert!(view.visible_chunks.iter().any(|c| c.saved_edit_count == 1));

        let profile = FrontendProfileId::MinimumSettings30x30;
        let expected =
            PersistentVoxelWorldBackend::from_save_state(initial).unwrap().snapshot_for_anchors(&anchors).unwrap();
        save.world.voxel_backend.as_mut().unwrap().creature_anchors.clear();
        let projected = production_voxel_save_with_population_validated(save.clone(), profile, 2).unwrap();
        assert_eq!(saved_terrain_view(&projected).unwrap(), expected);
        save.world.voxel_backend.as_mut().unwrap().saved_edits[0].reason.clear();
        assert!(matches!(
            production_voxel_save_with_population_validated(save, profile, 2),
            Err(GameAppShellError::Persistence(PersistenceError::Contract(_)))
        ));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn damaged_authority_artifact_or_journal_is_rejected_by_read_verified_save() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let asset_root = scratch.path().join("assets_root");
        fs::create_dir_all(&asset_root).unwrap();
        let save = crate::test_fixtures::current_scene_save(&root, 1);
        copy_manifest_assets(&root, &asset_root, &save.assets);
        let save_path = scratch.path().join("sanctuary.json");
        GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &save).unwrap();
        assert_eq!(read_verified_save(&save_path, &asset_root).unwrap(), save);

        for artifact in [&save_path, &save_path.with_file_name(".sanctuary.json.sleep-journal-v2.json")] {
            let orig = fs::read(artifact).unwrap();
            let mut bad = orig.clone();
            bad[0] ^= 1;
            fs::write(artifact, &bad).unwrap();
            assert!(read_verified_save(&save_path, &asset_root).is_err());
            fs::write(artifact, &orig).unwrap();
            assert_eq!(read_verified_save(&save_path, &asset_root).unwrap(), save);
        }

        let legacy_path = scratch.path().join("legacy.json");
        save.to_json_file(&legacy_path).unwrap();
        assert_eq!(read_verified_save(&legacy_path, &asset_root).unwrap(), save);
        fs::write(scratch.path().join(".legacy.json.sleep-journal-v2.json"), b"{corrupt journal").unwrap();
        assert!(read_verified_save(&legacy_path, &asset_root).is_err());
        assert!(read_verified_save(scratch.path(), &asset_root).is_err());
        #[cfg(unix)]
        {
            let link = scratch.path().join("linked.json");
            std::os::unix::fs::symlink(&save_path, &link).unwrap();
            assert!(read_verified_save(&link, &asset_root).is_err());
        }
    }

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    #[test]
    fn resume_preserves_the_durable_generation_and_refreshes_stale_same_profile_voxels() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let profile = FrontendProfileId::Balanced1080p;
        let mut launch =
            VoxelLaunchConfig::from_manifest(crate::default_environment_manifest_path(), None, profile).unwrap();
        launch.ui_settings_path = Some(scratch.path().join("profile.json"));
        launch.dry_run = true;
        let mut empty = crate::test_fixtures::current_scene_save(&root, 0);
        let seed = empty.deterministic_seed;
        empty.save_id = format!("phase3-new-game-{seed}");
        launch.resume_island(seed).unwrap();
        let path = &launch.app_launch.save_path;
        let manifest = AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        let owned = crate::initialize_owned_world_asset_root(path, &launch.app_launch.asset_root, &manifest).unwrap();
        copy_manifest_assets(&root, &owned, &empty.assets);
        let occupied = crate::test_fixtures::current_scene_save(&root, 1);
        empty.world.voxel_backend =
            production_voxel_save_with_population(occupied, &root, profile, 1).unwrap().world.voxel_backend;
        assert_eq!(empty.require_voxel_backend().unwrap().creature_anchors.len(), 1);
        empty.validate_with_asset_root(&owned).unwrap();
        for legacy in [true, false] {
            if legacy {
                empty.to_json_file(path).unwrap();
            } else {
                GpuDurableSaveManifest::publish_snapshot(path, &owned, &empty).unwrap();
            }
            let (summary, scene, resume) = preflight_resume_with_durable(&launch).unwrap();
            assert!(
                resume.proof.is_some()
                    && summary.asset_root == owned
                    && resume.loaded.save == empty
                    && summary.effective_population == 0
            );
            assert!(
                scene.gpu_runtime.as_ref() == Some(&summary.gpu_runtime_state)
                    && scene.require_voxel_backend().unwrap().creature_anchors.is_empty()
            );
            scene.validate_with_asset_root(&owned).unwrap();
            let replay =
                production_voxel_save_with_population_validated(resume.loaded.save.clone(), profile, 0).unwrap();
            assert_eq!(scene.world, replay.world);
        }
        empty.world.voxel_backend.as_mut().unwrap().world_seed ^= 1;
        fs::write(path, serde_json::to_vec(&empty).unwrap()).unwrap();
        assert!(preflight_resume_with_durable(&launch).is_err());
    }
}

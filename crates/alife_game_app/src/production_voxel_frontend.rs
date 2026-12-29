//! Production profiles, launch configuration, saved UI settings, and diagnostics.

use std::fs;

use alife_world::{PersistentVoxelWorldSaveState, PersistentVoxelWorldSnapshot};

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

pub(crate) const MANAGED_WORLD_SLOT_COUNT: usize = 6;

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

pub(crate) fn same_path_identity(a: &Path, b: &Path) -> bool {
    a == b || normalize_path_identity(a) == normalize_path_identity(b)
}

fn managed_world_slot_index(folder: &Path) -> Option<usize> {
    let name = folder.file_name()?.to_str()?;
    let digits = {
        #[cfg(windows)]
        {
            let (prefix, rest) = name.split_at_checked("world-".len())?;
            if !prefix.eq_ignore_ascii_case("world-") {
                return None;
            }
            rest
        }
        #[cfg(not(windows))]
        {
            name.strip_prefix("world-")?
        }
    };
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index = digits.parse::<usize>().ok()?;
    (1..=MANAGED_WORLD_SLOT_COUNT).contains(&index).then_some(index)
}

/// Only the profile's numbered sanctuary slots are player-owned save targets.
/// A copied fixture or a retired slot must keep using a separate runtime file.
pub(crate) fn managed_world_slot(profile: &Path, save: &Path) -> bool {
    let file_ok = save.file_name().is_some_and(|s| {
        #[cfg(windows)]
        {
            s.to_str().is_some_and(|name| name.eq_ignore_ascii_case("sanctuary.json"))
        }
        #[cfg(not(windows))]
        {
            s == "sanctuary.json"
        }
    });
    if !file_ok {
        return false;
    }
    let Some(folder) = save.parent() else { return false };
    if managed_world_slot_index(folder).is_none() {
        return false;
    }
    let Some(slots_dir) = folder.parent() else { return false };
    let slots_leaf_ok = slots_dir.file_name().is_some_and(|s| {
        #[cfg(windows)]
        {
            s.to_str().is_some_and(|name| name.eq_ignore_ascii_case("world-slots"))
        }
        #[cfg(not(windows))]
        {
            s == "world-slots"
        }
    });
    if !slots_leaf_ok || !same_path_identity(slots_dir, &profile.join("world-slots")) {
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
            let metadata = fs::symlink_metadata(path)?;
            if is_reparse_point(&metadata) || !metadata.is_file() {
                return Err(invalid("interface settings path must be a regular file"));
            }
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

    fn read_prior_profile(path: &Path) -> Result<(profile_words::Dictionaries, Option<Vec<u8>>), GameAppShellError> {
        match fs::symlink_metadata(path) {
            Ok(m) if is_reparse_point(&m) || !m.is_file() => {
                return Err(invalid("interface settings path must be a regular file"));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Default::default(), None)),
            Err(e) => return Err(e.into()),
        }
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Default::default(), None)),
            Err(e) => return Err(e.into()),
        };
        let text = std::str::from_utf8(&bytes).ok();
        if let Some(prior) = text.and_then(|s| Self::from_json_str(s).ok()) {
            return Ok((prior.speech_word_bindings_by_save, None));
        }
        Ok((text.map(profile_words::recover).unwrap_or_default(), Some(bytes)))
    }

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    pub(crate) fn recover_speech_bindings(&mut self, path: &Path) -> Result<(), GameAppShellError> {
        self.merge_speech_bindings(&Self::read_prior_profile(path)?.0)
    }

    // Atomic replacement changes the profile's file identity. Hold a stable
    // sibling from the read through publication. The OS releases it on exit.
    fn lock_profile(
        path: &Path,
    ) -> Result<(fs::File, profile_words::Dictionaries, Option<Vec<u8>>), GameAppShellError> {
        if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let lock_path = path.with_added_extension("lock");
        match fs::symlink_metadata(&lock_path) {
            Ok(m) if is_reparse_point(&m) || !m.is_file() => {
                return Err(invalid("interface settings lock path must be a regular file"));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let lock = fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lock_path)?;
        match lock.try_lock() {
            Ok(()) => {
                let (words, invalid_bytes) = Self::read_prior_profile(path)?;
                Ok((lock, words, invalid_bytes))
            }
            Err(fs::TryLockError::WouldBlock) => Err(invalid("Another session is saving this profile. Retry Save.")),
            Err(fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }

    #[cfg(any(feature = "bevy-app", test))]
    pub(crate) fn write_profile(&mut self, path: &Path, cleared_save: Option<&str>) -> Result<(), GameAppShellError> {
        self.validate()?;
        let (_lock, mut prior, invalid_bytes) = Self::lock_profile(path)?;
        if let Some(id) = cleared_save {
            prior.remove(id);
        }
        let mut next = self.clone();
        next.merge_speech_bindings(&prior)?;
        let json = serde_json::to_string_pretty(&next)?;
        if let Some(bytes) = invalid_bytes {
            preserve_invalid_profile(path, &bytes)?;
        }
        alife_storage::write_atomic(path, json.as_bytes())?;
        *self = next;
        Ok(())
    }

    /// Explicitly replace the complete file. Live sessions use write_profile.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), GameAppShellError> {
        let path = path.as_ref();
        let json = self.to_json_string_pretty()?;
        let (_lock, _, invalid_bytes) = Self::lock_profile(path)?;
        if let Some(bytes) = invalid_bytes {
            preserve_invalid_profile(path, &bytes)?;
        }
        alife_storage::write_atomic(path, json.as_bytes())?;
        Ok(())
    }
    pub fn overlay_labels(&self) -> Vec<&'static str> {
        self.enabled_overlays.iter().map(|o| o.label()).collect()
    }
}

// Preserve even non-UTF8 input. An occupied or partial backup from an earlier
// attempt is evidence of its own and must not block the next checkpoint.
fn preserve_invalid_profile(path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    let base = path.with_added_extension(format!("invalid-{}", blake3::hash(bytes)));
    let mut backup = base.clone();
    let mut suffix = 0u64;
    loop {
        match fs::symlink_metadata(&backup) {
            Ok(m) => {
                if m.is_file() && !is_reparse_point(&m) && fs::read(&backup).is_ok_and(|prior| prior == bytes) {
                    return Ok(());
                }
                suffix += 1;
                backup = base.with_added_extension(suffix.to_string());
                continue;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        match alife_storage::write_new_atomic(&backup, bytes) {
            Ok(()) => return Ok(()),
            Err(e) => {
                let existing = fs::symlink_metadata(&backup);
                if existing.is_err() && e.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(e.into());
                }
                if existing.is_ok_and(|m| m.is_file() && !is_reparse_point(&m))
                    && fs::read(&backup).is_ok_and(|prior| prior == bytes)
                {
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
    pub owned_world_asset_store: bool,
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
            if !same_path_identity(path, &self.island_path(seed)?) {
                return Err(invalid("Island resume requires the matching exact GPU checkpoint"));
            }
            Self::validate_island_checkpoint(seed, save)?;
        }
        Ok(())
    }

    pub(crate) fn validate_island_checkpoint(seed: u64, save: &PortableSaveFile) -> Result<(), GameAppShellError> {
        let Some(records) = save.world.organism_records.as_deref() else {
            return Err(invalid("Island resume requires the matching exact GPU checkpoint"));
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
            return Err(invalid("Island resume requires the matching exact GPU checkpoint"));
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
    pub shared_asset_root: PathBuf,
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
    admit_production_new_game_with_save(launch, scratch)
        .map(|(admitted, summary, runtime, _)| (admitted, summary, runtime))
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn admit_production_new_game_with_save(
    launch: &ProductionVoxelLaunchConfig,
    scratch: Option<&Path>,
) -> Result<
    (ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, GpuLiveBrainRuntime, PortableSaveFile),
    GameAppShellError,
> {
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
                fs::create_dir_all(target.parent().ok_or_else(|| invalid("missing asset directory"))?)?;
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
    admitted: ProductionVoxelLaunchConfig,
    created: crate::CanonicalNewGameLaunchResult,
    preview_scratch: bool,
) -> Result<
    (ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, GpuLiveBrainRuntime, PortableSaveFile),
    GameAppShellError,
> {
    // `create` already reopened the final renamed save via
    // `rebind_durable_checkpoint_boundary`, validating on-disk assets and
    // journal against `created.exact_save`. Keep pointer metadata and resume
    // checks without rereading the save JSON or rehashing unchanged assets.
    let metadata = fs::symlink_metadata(&created.save_path)?;
    if is_reparse_point(&metadata) || !metadata.is_file() {
        return Err(invalid("saved world pointer must be a regular file"));
    }
    // The New Game branch only borrows the exact checkpoint for its checks.
    let (summary, save) = preflight_source_inner(&admitted, &created.asset_root, true, preview_scratch, || {
        admitted.validate_resume(&created.save_path, &created.exact_save)?;
        Ok(created.exact_save)
    })?;
    Ok((admitted, summary, created.runtime, save))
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

fn is_unadmitted_birth_tick_newborn(world_tick: Tick, record: &alife_world::WorldOrganismRecord) -> bool {
    record.lifecycle().is_alive()
        && record.birth_tick() == world_tick
        && record.biochemistry().development.age_ticks == Tick::ZERO
        && *record.cognitive_work() == alife_core::CognitiveWorkReceipt::zero()
        && record.sleep_cycle_id() == 0
}

fn check_save_pointer(save_path: &Path) -> Result<(), GameAppShellError> {
    let metadata = fs::symlink_metadata(save_path)?;
    if is_reparse_point(&metadata) || !metadata.is_file() {
        return Err(invalid("saved world pointer must be a regular file"));
    }
    Ok(())
}

fn read_verified_save(save_path: &Path, asset_root: &Path) -> Result<PortableSaveFile, GameAppShellError> {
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
fn resume_pointer_mismatch_error(launch: &ProductionVoxelLaunchConfig, save_path: &Path) -> Option<GameAppShellError> {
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
        return Some(invalid("Island resume requires the matching exact GPU checkpoint"));
    }
    None
}

fn preflight_at(
    launch: &ProductionVoxelLaunchConfig,
    save_path: &Path,
    asset_root: &Path,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile), GameAppShellError> {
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
pub(crate) struct VerifiedResume {
    pub(crate) durable: GpuDurableSaveManifest,
    pub(crate) loaded: GpuLoadedSaveManifest,
    pub(crate) proof: Option<GpuVerifiedManifestProof>,
}

#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub(crate) fn open_verified_resume(
    launch: &ProductionVoxelLaunchConfig,
    asset_root: &Path,
) -> Result<VerifiedResume, GameAppShellError> {
    if !matches!(launch.world_source, ProductionWorldSource::Resume { .. }) {
        return Err(invalid("Resume admission requires a launcher Island"));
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
pub(crate) fn preflight_resume_with_durable(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<(ProductionVoxelLaunchSummary, PortableSaveFile, VerifiedResume), GameAppShellError> {
    let resolved_asset_root =
        crate::resolve_save_asset_root(&launch.app_launch.save_path, &launch.app_launch.asset_root);
    let mut opened = None;
    let (summary, production_save) = preflight_source_inner(launch, &resolved_asset_root, true, false, || {
        let resume = open_verified_resume(launch, &resolved_asset_root)?;
        let save = resume.loaded.save.clone();
        opened = Some(resume);
        Ok(save)
    })?;
    let resume = opened.ok_or_else(|| invalid("Resume preflight did not load a durable save"))?;
    Ok((summary, production_save, resume))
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
    let resolved_asset_root =
        crate::resolve_save_asset_root(&launch.app_launch.save_path, &launch.app_launch.asset_root);
    preflight_source_inner(launch, &resolved_asset_root, true, false, || Ok(loaded.into_save()))
}

/// Set `save_already_validated` only for the exact save verified with its asset root
/// by durable open or New Game publication. Renderer inputs use independent validation.
fn preflight_source_inner(
    launch: &ProductionVoxelLaunchConfig,
    asset_root: &Path,
    save_already_validated: bool,
    preview_scratch: bool,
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
    ui_settings: Fvr05ProductionUxSettings,
    ui_settings_load_error: Option<String>,
    player_settings_path: PathBuf,
    player_settings: PlayerSettings,
    player_settings_recovery_notice: Option<String>,
}

fn resolve_launch_settings(
    launch: &ProductionVoxelLaunchConfig,
    budget: &ProductionFrontendProfileBudget,
    diagnostics: &ProductionRuntimeDiagnostics,
    save_metadata: &ProductionSaveMetadata,
) -> ResolvedLaunchSettings {
    let default_ui = Fvr05ProductionUxSettings::default_for_launch(launch, diagnostics, save_metadata);
    let ui_settings_path = launch.interface_settings_path();
    let (mut ui_settings, ui_settings_load_error) =
        Fvr05ProductionUxSettings::load_or_recover(&ui_settings_path, default_ui);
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
    save: PortableSaveFile,
    asset_root: &Path,
    profile_id: ProductionFrontendProfileId,
    target_population: u16,
) -> Result<PortableSaveFile, GameAppShellError> {
    production_voxel_save_with_population_checked(save, Some(asset_root), profile_id, target_population)
}

#[cfg(any(feature = "bevy-app", test))]
pub(crate) fn production_voxel_save_with_population_validated(
    save: PortableSaveFile,
    profile_id: ProductionFrontendProfileId,
    target_population: u16,
) -> Result<PortableSaveFile, GameAppShellError> {
    production_voxel_save_with_population_checked(save, None, profile_id, target_population)
}

fn production_voxel_save_with_population_checked(
    save: PortableSaveFile,
    asset_root: Option<&Path>,
    profile_id: ProductionFrontendProfileId,
    target_population: u16,
) -> Result<PortableSaveFile, GameAppShellError> {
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
    profile_id: ProductionFrontendProfileId,
    target_population: u16,
) -> Result<PortableSaveFile, GameAppShellError> {
    let agent_count = saved_residents(&save);
    if usize::from(target_population) != agent_count {
        return Err(invalid(format!(
            "production profile requests {target_population} organisms but the canonical save owns {agent_count}; population creation/removal belongs to organism lifecycle authority"
        )));
    }
    let Some(records) = save.world.organism_records.as_deref() else {
        return Err(invalid("production save is missing canonical organism records; frontend synthesis is prohibited"));
    };
    if save.creatures.len() != records.len() {
        return Err(invalid(format!(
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

#[cfg(any(feature = "bevy-app", test))]
pub(crate) fn saved_terrain_view(save: &PortableSaveFile) -> Result<PersistentVoxelWorldSnapshot, GameAppShellError> {
    saved_terrain_view_with_state(save).map(|(_, snapshot)| snapshot)
}

fn saved_terrain_view_with_state(
    save: &PortableSaveFile,
) -> Result<(&PersistentVoxelWorldSaveState, PersistentVoxelWorldSnapshot), GameAppShellError> {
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
    fn remembered_portrait_belongs_only_to_the_same_reopened_island() {
        let (fixture, mut launch) = fvr05_test_launch();
        launch.ui_settings_path = Some(fixture.0.join("profile.json"));
        let path = launch.interface_settings_path();
        let diag = fvr05_test_diagnostics(&launch);
        let meta = fvr05_test_save_metadata();
        let mut profile = Fvr05ProductionUxSettings::default_for_launch(&launch, &diag, &meta);
        profile.selected_stable_id = Some(1530);
        profile.to_json_file(&path).unwrap();
        let portrait = |launch: &ProductionVoxelLaunchConfig| {
            let settings = resolve_launch_settings(launch, &launch.profile_id.budget(), &diag, &meta);
            assert!(settings.ui_settings_load_error.is_none());
            settings.ui_settings.selected_stable_id
        };
        assert_eq!(portrait(&launch), Some(1530));
        launch.world_source = ProductionWorldSource::NewGame { seed: meta.deterministic_seed };
        assert_eq!(portrait(&launch), None);
        launch.world_source = ProductionWorldSource::LoadExisting;
        for other_source in [true, false] {
            let mut other = profile.clone();
            if other_source {
                other.source_save_path = "another-island.json".into();
            } else {
                other.runtime_save_path = "another-runtime.json".into();
            }
            other.to_json_file(&path).unwrap();
            assert_eq!(portrait(&launch), None);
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
    fn saved_terrain_view_matches_owned_snapshot_with_residents_and_edits() {
        use alife_world::{VoxelBiomeId, VoxelTerrainMaterialId, VoxelTileEdit};

        let mut save = crate::tests::fixtures::current_scene_save(&production_fixture_root(), 2);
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
        assert_eq!(view, owned.snapshot_for_anchors(&anchors).unwrap());
        assert_eq!(view.creatures, initial.creature_anchors);
        assert_eq!(view.dirty_regions.len(), 1);
        assert!(view.visible_chunks.iter().any(|chunk| chunk.saved_edit_count == 1));

        // Renderer admission must still rebuild a valid but stale same-profile projection.
        let profile = ProductionFrontendProfileId::MinimumSettings30x30;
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

    #[test]
    fn saved_terrain_view_tracks_empty_focus_and_rejects_damaged_state() {
        use alife_world::VoxelTileCoord;

        let mut save = crate::tests::fixtures::current_scene_save(&production_fixture_root(), 0);
        let profile = PersistentVoxelProfileId::MinimumSettings30x30;
        let mut state =
            PersistentVoxelWorldBackend::from_world_save(&save.world, profile).unwrap().to_save_state().unwrap();
        let resource = VoxelTileCoord::new(-100, 150);
        state.world_resource_refs[0].tile = resource;
        state.world_resource_refs[0].chunk = alife_world::VoxelChunkCoord::for_tile(16, resource);
        let owned = PersistentVoxelWorldBackend::from_save_state(state.clone()).unwrap();
        save.world.voxel_backend = Some(state);
        let check = |save: &PortableSaveFile, focus| {
            let view = saved_terrain_view(save).unwrap();
            assert_eq!(view, owned.snapshot_for_view(&[], Some(focus)).unwrap());
            assert!(view.creatures.is_empty() && view.lookup_tile(focus).is_some());
        };
        check(&save, resource);
        let orchard = VoxelTileCoord::new(79, 251);
        for tile in [orchard, VoxelTileCoord::new(12, 34)] {
            save.world.ecology.orchard_beds.push(alife_world::orchard::OrchardBed {
                tile,
                cycle_started: save.world.tick,
                watered: false,
                last_fruit: None,
                offered: false,
            });
        }
        check(&save, orchard);
        save.world.ecology.orchard_beds.clear();
        save.world.voxel_backend.as_mut().unwrap().world_resource_refs.clear();
        check(&save, VoxelTileCoord::new(0, 0));
        save.world.voxel_backend.as_mut().unwrap().materialized_chunk_count += 1;
        assert!(matches!(
            saved_terrain_view(&save),
            Err(GameAppShellError::Persistence(PersistenceError::Contract(_)))
        ));
        save.world.voxel_backend = None;
        assert!(matches!(
            saved_terrain_view(&save),
            Err(GameAppShellError::Persistence(PersistenceError::MigrationUnsupported { .. }))
        ));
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

    #[test]
    fn managed_world_slot_and_default_launch_preserve_path_variants_and_reject_invalid_slots() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let profile = scratch.path().join("PlayerProfile");
        let slots = profile.join("world-slots");
        for n in 1..=MANAGED_WORLD_SLOT_COUNT {
            let folder = slots.join(format!("world-{n}"));
            fs::create_dir_all(&folder).unwrap();
            let save = folder.join("sanctuary.json");
            fs::write(&save, b"{}").unwrap();
            assert!(managed_world_slot(&profile, &save), "slot {n} must be recognized");
        }
        // Equivalent normalized path spellings must stay bound to the managed slot
        // and canonical Island instead of silently forking a separate runtime save.
        let slot1 = slots.join("world-1").join("sanctuary.json");
        let dot_variant = profile.join(".").join("world-slots").join("world-1").join("sanctuary.json");
        assert!(managed_world_slot(&profile, &dot_variant));
        #[cfg(windows)]
        {
            let canonical_slot = fs::canonicalize(&slot1).unwrap();
            let text = canonical_slot.to_str().unwrap();
            let ordinary_lower = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text).to_ascii_lowercase());
            let ordinary_upper = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text).to_ascii_uppercase());
            let canonical_profile = fs::canonicalize(&profile).unwrap();
            assert!(managed_world_slot(&canonical_profile, &ordinary_lower));
            assert!(managed_world_slot(&canonical_profile, &ordinary_upper));
            assert!(managed_world_slot(&profile, &canonical_slot));
        }
        for rejected in [
            slots.join("world-0").join("sanctuary.json"),
            slots.join("world-01").join("sanctuary.json"),
            slots.join("world-+1").join("sanctuary.json"),
            slots.join("world-7").join("sanctuary.json"),
            slots.join("world-8").join("sanctuary.json"),
            slots.join("retired-1").join("sanctuary.json"),
            slots.join("world-2").join("..").join("world-1").join("sanctuary.json"),
            slots.join("world-1").join("other.json"),
        ] {
            assert!(!managed_world_slot(&profile, &rejected), "invalid slot accepted: {}", rejected.display());
        }
        #[cfg(unix)]
        {
            let linked_dir = slots.join("world-4");
            fs::remove_dir_all(&linked_dir).unwrap();
            std::os::unix::fs::symlink(slots.join("world-2"), &linked_dir).unwrap();
            assert!(!managed_world_slot(&profile, &linked_dir.join("sanctuary.json")));

            let linked_file = slots.join("world-5").join("sanctuary.json");
            fs::remove_file(&linked_file).unwrap();
            std::os::unix::fs::symlink(&slot1, &linked_file).unwrap();
            assert!(!managed_world_slot(&profile, &linked_file));
        }

        let (_fixture, mut launch) = fvr05_test_launch();
        launch.ui_settings_path = Some(profile.join("settings.json"));
        let meta = fvr05_test_save_metadata();
        let canonical_island = profile.join(format!("phase3-new-game-{}.json", meta.deterministic_seed));
        fs::write(&canonical_island, b"{}").unwrap();
        let island_dot_variant = profile.join(".").join(format!("phase3-new-game-{}.json", meta.deterministic_seed));
        launch.app_launch.save_path = island_dot_variant.clone();
        let settings = Fvr05ProductionUxSettings::default_for_launch(&launch, &fvr05_test_diagnostics(&launch), &meta);
        assert_eq!(PathBuf::from(settings.runtime_save_path), island_dot_variant);
        launch.app_launch.save_path = dot_variant.clone();
        let settings = Fvr05ProductionUxSettings::default_for_launch(&launch, &fvr05_test_diagnostics(&launch), &meta);
        assert_eq!(PathBuf::from(settings.runtime_save_path), dot_variant);
    }

    #[test]
    fn write_profile_is_transactional_on_conflict_and_budget_failures() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let path = scratch.path().join("profile.json");
        let (_fixture, empty) = profile_fixture();
        let mut expected = empty.clone();
        expected.speech_word_bindings_by_save.insert("world".into(), vec![word("glimmer", 140)]);
        let mut damaged = serde_json::to_value(&expected).unwrap();
        damaged["simulation_speed"] = serde_json::json!(-1);
        let damaged_bytes = serde_json::to_vec_pretty(&damaged).unwrap();
        fs::write(&path, &damaged_bytes).unwrap();
        let backup = path.with_added_extension(format!("invalid-{}", blake3::hash(&damaged_bytes)));

        // A rejected merge conflict must leave both profile.json and .invalid-* untouched.
        let mut conflict = empty.clone();
        conflict.speech_word_bindings_by_save.insert("world".into(), vec![word("saffy", 140)]);
        let before_conflict = conflict.clone();
        assert!(conflict.write_profile(&path, None).is_err());
        assert_eq!(conflict, before_conflict);
        assert_eq!(fs::read(&path).unwrap(), damaged_bytes);
        assert!(!backup.exists());

        // Write a valid profile, then tighten the output budget so the next
        // atomic replacement fails during staging without mutating `self` or disk.
        let valid = expected.clone();
        valid.to_json_file(&path).unwrap();
        let original_bytes = fs::read(&path).unwrap();
        let tight = alife_storage::TemporaryDirectory::new().unwrap();
        let tight_path = tight.path().join("profile.json");
        fs::write(&tight_path, &original_bytes).unwrap();
        let budget = alife_storage::OutputBudget::register(tight.path(), original_bytes.len() as u64 + 64).unwrap();
        let mut stale = empty.clone();
        stale.paused = true;
        let before_stale = stale.clone();
        let err = stale.write_profile(&tight_path, None).unwrap_err();
        assert!(matches!(err, GameAppShellError::Io(ref io) if io.kind() == std::io::ErrorKind::StorageFull));
        assert_eq!(stale, before_stale);
        assert_eq!(fs::read(&tight_path).unwrap(), original_bytes);
        assert_eq!(budget.usage().unwrap().used, original_bytes.len() as u64);
        assert!(fs::read_dir(tight.path()).unwrap().all(|entry| {
            let name = entry.unwrap().file_name();
            !name.to_string_lossy().contains(".alife-atomic-")
        }));

        #[cfg(unix)]
        {
            let link_dir = alife_storage::TemporaryDirectory::new().unwrap();
            let target = link_dir.path().join("real.json");
            valid.to_json_file(&target).unwrap();
            let link = link_dir.path().join("profile.json");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let (recovered, notice) = Fvr05ProductionUxSettings::load_or_recover(&link, empty.clone());
            assert_eq!(recovered, empty);
            assert!(notice.is_some());
            let mut candidate = empty.clone();
            assert!(candidate.write_profile(&link, None).is_err());
            assert_eq!(Fvr05ProductionUxSettings::from_json_file(&target).unwrap(), valid);
        }
    }

    #[test]
    fn corrupted_player_settings_preserves_valid_interface_settings() {
        let (_fixture, mut launch) = fvr05_test_launch();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let ui_path = scratch.path().join("profile.json");
        launch.ui_settings_path = Some(ui_path.clone());
        let diag = fvr05_test_diagnostics(&launch);
        let meta = fvr05_test_save_metadata();
        let mut saved_ui = Fvr05ProductionUxSettings::default_for_launch(&launch, &diag, &meta);
        saved_ui.pause_on_focus_loss = false;
        saved_ui.camera_mode = CameraViewMode::Orbit.runtime_label().to_string();
        saved_ui.run_mode = Some(ProductionRunMode::FourX);
        saved_ui.preferred_profile_for_next_launch = ProductionFrontendProfileId::Balanced1080p;
        saved_ui.to_json_file(&ui_path).unwrap();

        let player_path = default_player_settings_path_for_launch(&launch);
        fs::create_dir_all(player_path.parent().unwrap()).unwrap();
        fs::write(&player_path, b"{truncated settings").unwrap();

        let resolved = resolve_launch_settings(&launch, &launch.profile_id.budget(), &diag, &meta);
        assert!(resolved.ui_settings_load_error.is_none());
        assert!(resolved
            .player_settings_recovery_notice
            .as_deref()
            .is_some_and(|n| n.contains("restored safe defaults")));
        assert!(!resolved.ui_settings.pause_on_focus_loss);
        assert_eq!(resolved.ui_settings.camera_mode, CameraViewMode::Orbit.runtime_label());
        assert_eq!(resolved.ui_settings.run_mode, Some(ProductionRunMode::FourX));
        assert_eq!(resolved.ui_settings.preferred_profile_for_next_launch, ProductionFrontendProfileId::Balanced1080p);
        assert!(!resolved.player_settings.gameplay.pause_on_focus_loss);
        assert_eq!(resolved.player_settings.gameplay.default_camera_mode, CameraViewMode::Orbit);
    }

    #[test]
    fn held_resident_newborn_archive_identity_and_corrupted_creatures_checks() {
        let root = production_fixture_root();
        let profile = ProductionFrontendProfileId::MinimumSettings30x30;
        let mut save = crate::tests::fixtures::current_scene_save(&root, 1);
        let mut world = save.restore_headless_world().unwrap();
        let (organism_id, entity_id) = world.organism_entity_ids()[0];
        let birth_digest = alife_core::Blake3Digest::from_bytes([0x42; 32]);
        let mut record = world.organism_registry().get(organism_id).unwrap().clone();
        record.link_birth_manifest(birth_digest).unwrap();
        assert!(is_unadmitted_birth_tick_newborn(world.tick(), &record));
        world.replace_organism_record_exact(record).unwrap();
        world.begin_player_hold(entity_id).unwrap();
        assert_eq!(world.player_held_object(), Some(entity_id));
        save.replace_headless_world_snapshot(&world).unwrap();

        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let saved_path = scratch.path().join("held-newborn.json");
        save.to_json_file(&saved_path).unwrap();
        let reloaded = read_verified_save(&saved_path, &root).unwrap();
        let migrated = production_voxel_save_with_population(reloaded, &root, profile, 1).unwrap();
        assert_eq!(migrated.world.player_hold, save.world.player_hold);
        let visible = visible_world_from_save(&migrated).unwrap();
        assert_eq!(restored_visible_object_count(&migrated).unwrap(), visible.object_count);
        assert_eq!(saved_residents(&migrated), visible.kind_count(WorldObjectKind::Agent));
        assert_eq!(visible.kind_count(WorldObjectKind::Agent), 1);
        let restored_world = migrated.restore_headless_world().unwrap();
        assert_eq!(restored_world.player_held_object(), Some(entity_id));
        assert_eq!(
            restored_world.organism_registry().get(organism_id).unwrap().archive().birth_manifest_digest(),
            Some(birth_digest)
        );

        // Once a resident ages past its birth tick, it is no longer eligible as an
        // unadmitted birth-tick newborn awaiting first GPU checkpoint admission.
        let mut aged = restored_world;
        aged.release_player_hold().unwrap();
        aged.try_advance_tick().unwrap();
        let aged_record = aged.organism_registry().get(organism_id).unwrap();
        assert!(!is_unadmitted_birth_tick_newborn(aged.tick(), aged_record));

        // Corrupt player_hold must be rejected on restore/visible projection.
        let mut bad_hold = migrated.clone();
        bad_hold.world.player_hold.as_mut().unwrap().object_id = WorldEntityId(999_999);
        assert!(restored_visible_object_count(&bad_hold).is_err());
        assert!(visible_world_from_save(&bad_hold).is_err());

        // Stripping creature summaries while canonical organism records remain
        // must fail both population validation and Island resume validation.
        let mut stripped = migrated.clone();
        stripped.creatures.clear();
        stripped.world.habitats = Default::default();
        assert!(production_voxel_save_with_population(stripped.clone(), &root, profile, 1).is_err());

        let (_fixture, mut launch) = fvr05_test_launch();
        launch.ui_settings_path = Some(scratch.path().join("profile.json"));
        let seed = migrated.deterministic_seed;
        launch.resume_island(seed).unwrap();
        let island_path = launch.app_launch.save_path.clone();
        let mut resume_stripped = stripped;
        resume_stripped.save_id = format!("phase3-new-game-{seed}");
        assert!(launch.validate_resume(&island_path, &resume_stripped).is_err());

        // Non-GPU save without any exact GPU peer must be rejected on Resume.
        let mut non_gpu = migrated;
        non_gpu.save_id = format!("phase3-new-game-{seed}");
        assert!(launch.validate_resume(&island_path, &non_gpu).is_err());

        // Empty canonical sanctuary accepts equivalent normalized Resume path spellings.
        let mut empty = crate::tests::fixtures::current_scene_save(&root, 0);
        empty.save_id = format!("phase3-new-game-{seed}");
        let island_dot = scratch.path().join(".").join(format!("phase3-new-game-{seed}.json"));
        launch.validate_resume(&island_dot, &empty).unwrap();
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn damaged_authority_artifact_or_journal_is_rejected_by_read_verified_save() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let asset_root = scratch.path().join("assets_root");
        fs::create_dir_all(&asset_root).unwrap();
        let save = crate::tests::fixtures::current_scene_save(&root, 1);
        for entry in &save.assets.entries {
            let source = root.join(&entry.relative_path);
            let target = asset_root.join(&entry.relative_path);
            if source.exists() && !target.exists() {
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::copy(&source, &target).unwrap();
            }
        }
        let save_path = scratch.path().join("sanctuary.json");
        GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &save).unwrap();
        assert_eq!(read_verified_save(&save_path, &asset_root).unwrap(), save);

        let header: serde_json::Value = serde_json::from_slice(&fs::read(&save_path).unwrap()).unwrap();
        let save_artifact =
            scratch.path().join(header["gpu_checkpoint_authority"]["save"]["file_name"].as_str().unwrap());
        let journal_artifact =
            scratch.path().join(header["gpu_checkpoint_authority"]["journal"]["file_name"].as_str().unwrap());

        // Bit-flip the backing save artifact while keeping the public compatibility
        // JSON readable: read_verified_save must reject instead of falling back.
        let orig_save_bytes = fs::read(&save_artifact).unwrap();
        let mut bad_save_bytes = orig_save_bytes.clone();
        bad_save_bytes[0] ^= 1;
        fs::write(&save_artifact, &bad_save_bytes).unwrap();
        assert_eq!(PortableSaveFile::from_json_file(&save_path).unwrap(), save);
        assert!(read_verified_save(&save_path, &asset_root).is_err());
        fs::write(&save_artifact, &orig_save_bytes).unwrap();
        assert_eq!(read_verified_save(&save_path, &asset_root).unwrap(), save);

        // Bit-flip the authority sleep journal artifact: must also be rejected.
        let orig_journal_bytes = fs::read(&journal_artifact).unwrap();
        let mut bad_journal_bytes = orig_journal_bytes.clone();
        bad_journal_bytes[0] ^= 1;
        fs::write(&journal_artifact, &bad_journal_bytes).unwrap();
        assert!(read_verified_save(&save_path, &asset_root).is_err());
        fs::write(&journal_artifact, &orig_journal_bytes).unwrap();

        // A legacy direct save with a corrupted sidecar sleep journal must be rejected.
        let legacy_path = scratch.path().join("legacy.json");
        save.to_json_file(&legacy_path).unwrap();
        assert_eq!(read_verified_save(&legacy_path, &asset_root).unwrap(), save);
        fs::write(scratch.path().join(".legacy.json.sleep-journal-v2.json"), b"{corrupt journal").unwrap();
        assert!(read_verified_save(&legacy_path, &asset_root).is_err());

        // Non-file pointers (directories, symlinks) must never be accepted.
        assert!(read_verified_save(scratch.path(), &asset_root).is_err());
        #[cfg(unix)]
        {
            let link = scratch.path().join("linked.json");
            std::os::unix::fs::symlink(&save_path, &link).unwrap();
            assert!(read_verified_save(&link, &asset_root).is_err());
        }
    }

    #[test]
    fn production_voxel_save_with_population_matches_validated_path_and_checks_assets() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let asset_root = scratch.path().join("assets_root");
        fs::create_dir_all(&asset_root).unwrap();
        let save = crate::tests::fixtures::current_scene_save(&root, 1);
        for entry in &save.assets.entries {
            let source = root.join(&entry.relative_path);
            let target = asset_root.join(&entry.relative_path);
            if source.exists() && !target.exists() {
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::copy(&source, &target).unwrap();
            }
        }
        let profile = ProductionFrontendProfileId::Balanced1080p;
        let full = production_voxel_save_with_population(save.clone(), &asset_root, profile, 1).unwrap();
        let fast = production_voxel_save_with_population_validated(save.clone(), profile, 1).unwrap();
        assert_eq!(full, fast);
        assert!(production_voxel_save_with_population(save.clone(), &asset_root, profile, 2).is_err());
        assert!(production_voxel_save_with_population_validated(save.clone(), profile, 2).is_err());

        if let Some(entry) = save.assets.entries.first() {
            let target = asset_root.join(&entry.relative_path);
            let mut bytes = fs::read(&target).unwrap();
            bytes.push(b'!');
            fs::write(&target, bytes).unwrap();
            assert!(production_voxel_save_with_population(save, &asset_root, profile, 1).is_err());
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn owned_store_destination_validation_wrong_seed_and_preview_scratch_summary() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let mut launch = ProductionVoxelLaunchConfig::from_manifest(
            crate::default_environment_manifest_path(),
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        )
        .unwrap();
        launch.ui_settings_path = Some(scratch.path().join("profile.json"));
        launch.dry_run = true;

        // 1) Open18 #5B: validate_new_game_destination rejects preexisting `.<stem>.assets`
        // unconditionally (including non-owned New Game and dry-run checks).
        let fresh_save = scratch.path().join("phase3-new-game-77.json");
        let stray_owned = crate::owned_world_asset_root(&fresh_save).unwrap();
        fs::create_dir(&stray_owned).unwrap();
        assert!(crate::new_game_lifecycle::validate_new_game_destination(&fresh_save).is_err());
        fs::remove_dir(stray_owned).unwrap();
        crate::new_game_lifecycle::validate_new_game_destination(&fresh_save).unwrap();

        // 2) Wrong-seed copy of an owned save (without `.assets` beside it) reports the
        // expected resume mismatch diagnostic instead of a raw missing-asset error.
        let mut save = crate::tests::fixtures::current_scene_save(&root, 1);
        let seed = save.deterministic_seed;
        let wrong_seed = seed.saturating_add(1);
        save.save_id = format!("phase3-new-game-{seed}");
        let src_save = scratch.path().join(format!("phase3-new-game-{seed}.json"));
        let static_manifest = AssetManifest::from_json_file(root.join("tiny_asset_manifest.json")).unwrap();
        let src_owned = crate::initialize_owned_world_asset_root(&src_save, &root, &static_manifest).unwrap();
        for entry in &save.assets.entries {
            let src = root.join(&entry.relative_path);
            let dst = src_owned.join(&entry.relative_path);
            if src.exists() && !dst.exists() {
                fs::create_dir_all(dst.parent().unwrap()).unwrap();
                fs::copy(src, dst).unwrap();
            }
        }
        GpuDurableSaveManifest::publish_snapshot(&src_save, &src_owned, &save).unwrap();

        let wrong_copy = scratch.path().join(format!("phase3-new-game-{wrong_seed}.json"));
        fs::copy(&src_save, &wrong_copy).unwrap();
        let mut resume_launch = launch.clone();
        resume_launch.resume_island(wrong_seed).unwrap();
        let err = preflight_at(&resume_launch, &wrong_copy, &root).expect_err("wrong-seed copy must fail");
        assert!(err.to_string().contains("matching exact GPU checkpoint"), "{err}");

        // 3) Open18 #5C: dry_run with preview_scratch=false reports the real owned asset_root.
        let mut owned_launch = launch;
        owned_launch.world_source = ProductionWorldSource::LoadExisting;
        owned_launch.app_launch.save_path = src_save.clone();
        owned_launch.dry_run = true;
        let (summary, _) = preflight_at(&owned_launch, &src_save, &root).unwrap();
        assert_eq!(summary.asset_root, src_owned);
        assert_eq!(summary.shared_asset_root, owned_launch.app_launch.asset_root);
    }

    #[test]
    fn preflight_flags_precede_input_and_population_budget_precedes_diagnostics() {
        let (_fixture, mut launch) = fvr05_test_launch();
        let root = production_fixture_root();
        launch.disable_age_death = Some(true);
        let error = preflight_source_inner(&launch, &root, false, false, || panic!("unexpected read")).unwrap_err();
        assert!(error.to_string().contains("age-death overrides require New Game"), "{error}");

        launch.disable_age_death = None;
        launch.population = Some(launch.profile_id.budget().maximum_profile_population + 1);
        launch.graphics_backend = "invalid".into();
        let save = crate::tests::fixtures::current_scene_save(&root, 0);
        let error = preflight_source_inner(&launch, &root, false, false, || Ok(save)).unwrap_err();
        assert!(error.to_string().contains("allows up to"), "{error}");
    }

    #[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
    #[test]
    fn resume_preserves_the_durable_generation_and_refreshes_stale_same_profile_voxels() {
        let root = production_fixture_root();
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let profile = ProductionFrontendProfileId::Balanced1080p;
        let mut launch =
            ProductionVoxelLaunchConfig::from_manifest(crate::default_environment_manifest_path(), None, profile)
                .unwrap();
        launch.ui_settings_path = Some(scratch.path().join("profile.json"));
        launch.dry_run = true;
        let mut empty = crate::tests::fixtures::current_scene_save(&root, 0);
        let seed = empty.deterministic_seed;
        empty.save_id = format!("phase3-new-game-{seed}");
        launch.resume_island(seed).unwrap();
        let path = &launch.app_launch.save_path;
        let manifest = AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        let owned = crate::initialize_owned_world_asset_root(path, &launch.app_launch.asset_root, &manifest).unwrap();
        for entry in &empty.assets.entries {
            let src = root.join(&entry.relative_path);
            let dst = owned.join(&entry.relative_path);
            if src.exists() && !dst.exists() {
                fs::create_dir_all(dst.parent().unwrap()).unwrap();
                fs::copy(src, dst).unwrap();
            }
        }
        // A snapshot can preserve old anchors even though the last resident has gone.
        let occupied = crate::tests::fixtures::current_scene_save(&root, 1);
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
            assert!(resume.proof.is_some());
            let loaded = resume.loaded;
            assert_eq!(summary.asset_root, owned);
            assert_eq!(loaded.save, empty);
            assert_eq!(summary.effective_population, 0);
            assert_eq!(scene.gpu_runtime.as_ref(), Some(&summary.gpu_runtime_state));
            assert!(scene.require_voxel_backend().unwrap().creature_anchors.is_empty());
            scene.validate_with_asset_root(&owned).unwrap();
            let replay = production_voxel_save_with_population_validated(loaded.save.clone(), profile, 0).unwrap();
            assert_eq!(scene.world, replay.world);
        }

        // Reject invalid original state before a fresh projection could hide it.
        empty.world.voxel_backend.as_mut().unwrap().world_seed ^= 1;
        fs::write(path, serde_json::to_vec(&empty).unwrap()).unwrap();
        assert!(preflight_resume_with_durable(&launch).is_err());
    }
}

//! Player-owned slot catalog and parchment sanctuary screens (Worlds / NewWorld / ConfirmDelete).
use super::*;
use crate::production_voxel_frontend::same_path_identity;
use bevy::ecs::relationship::RelatedSpawner;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::tasks::{block_on, poll_once, IoTaskPool, Task};
use bevy::ui::{ScrollPosition, UiGlobalTransform};
use std::time::{SystemTime, UNIX_EPOCH};

const SLOT_COUNT: usize = 6;
const CAMEOS: [Color; 6] = [
    Color::srgb_u8(221, 182, 129),
    Color::srgb_u8(163, 182, 148),
    Color::srgb_u8(215, 158, 139),
    Color::srgb_u8(183, 169, 143),
    Color::srgb_u8(191, 175, 191),
    Color::srgb_u8(225, 193, 142),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::production_voxel_renderer) enum Control {
    Seed,
    Shuffle,
    Fewer,
    More,
    Founder,
    Lifespan,
    Create,
    Load(usize),
    Delete(usize),
    Remove,
    ScrollUp,
    ScrollDown,
}

struct Slot {
    name: String,
    target: SelectedSave,
    managed: bool,
    day: u64,
    residents: Vec<(alife_core::OrganismId, String)>,
    plate: Option<image::DynamicImage>,
}

#[derive(Default)]
struct Catalog {
    slots: Vec<Slot>,
    unavailable: Vec<String>,
    newest: Option<(PathBuf, bool)>,
    active_unavailable: bool,
}

#[cfg(feature = "gpu-runtime")]
const MAX_VERIFIED_SAVES: usize = SLOT_COUNT + 2;

#[cfg(feature = "gpu-runtime")]
#[derive(Clone)]
struct VerifiedSummary {
    seed: u64,
    tick: u64,
    digest: crate::GpuSaveManifestDigest,
    day: u64,
    residents: Vec<(alife_core::OrganismId, String)>,
}

#[cfg(feature = "gpu-runtime")]
impl VerifiedSummary {
    fn from_loaded(loaded: &crate::GpuLoadedSaveManifest) -> Self {
        let (day, residents) = slot_details(&loaded.save);
        let (seed, tick) = (loaded.save.deterministic_seed, loaded.save.world.tick.raw());
        Self { seed, tick, digest: loaded.digest.clone(), day, residents }
    }

    fn into_slot(self, path: &Path, managed: bool, name: String) -> Slot {
        let target = selected_save(path, &name, self.seed, self.tick, self.day, self.residents.len(), self.digest);
        Slot { name, target, managed, day: self.day, residents: self.residents, plate: None }
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone)]
pub(crate) struct VerifiedEntry {
    launcher_seed: Option<u64>,
    proof: crate::GpuVerifiedManifestProof,
    summary: VerifiedSummary,
}

#[cfg(feature = "gpu-runtime")]
impl VerifiedEntry {
    pub(crate) fn take_from_resume(resume: &mut crate::production_voxel_frontend::VerifiedResume) -> Option<Self> {
        let proof = resume.proof.take()?;
        let summary = VerifiedSummary::from_loaded(&resume.loaded);
        Some(Self { launcher_seed: Some(summary.seed), proof, summary })
    }

    pub(crate) fn install(self, app: &mut App) {
        // Seed only the cache. The first scan still ranks all paths and must
        // revalidate this proof and launcher seed before offering Continue.
        app.world_mut().resource_mut::<Shelf>().verified.upsert(self);
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Default)]
struct VerifiedSaves {
    entries: Vec<VerifiedEntry>,
    #[cfg(test)]
    fast_hits: usize,
    #[cfg(test)]
    cold_verifications: usize,
}

#[cfg(feature = "gpu-runtime")]
impl VerifiedSaves {
    fn card(
        &mut self,
        path: &Path,
        managed: bool,
        assets: &Path,
        name: String,
        launcher_seed: Option<u64>,
    ) -> Option<Slot> {
        if ensure_regular_save_pointer(path).is_err() {
            self.evict(path);
            return None;
        }
        let resolved_assets = crate::resolve_save_asset_root(path, assets);
        if let Some(index) =
            self.find_revalidated(path, &resolved_assets).filter(|&i| self.entries[i].launcher_seed == launcher_seed)
        {
            let entry = self.entries.remove(index);
            let summary = entry.summary.clone();
            self.entries.push(entry);
            #[cfg(test)]
            {
                self.fast_hits += 1;
            }
            return Some(summary.into_slot(path, managed, name));
        }
        #[cfg(test)]
        {
            self.cold_verifications += 1;
        }
        let Ok((_, loaded, proof)) = crate::GpuDurableSaveManifest::open_verified_with_proof(path, resolved_assets)
        else {
            self.evict(path);
            return None;
        };
        if launcher_seed.is_some_and(|seed| {
            crate::ProductionVoxelLaunchConfig::validate_island_checkpoint(seed, &loaded.save).is_err()
        }) {
            self.evict(path);
            return None;
        }
        let summary = VerifiedSummary::from_loaded(&loaded);
        if let Some(proof) = proof {
            self.upsert(VerifiedEntry { proof, launcher_seed, summary: summary.clone() });
        } else {
            self.evict(path);
        }
        Some(summary.into_slot(path, managed, name))
    }

    fn find_revalidated(&self, path: &Path, assets: &Path) -> Option<usize> {
        let canonical_save = fs::canonicalize(path).ok()?;
        let canonical_assets = fs::canonicalize(assets).ok()?;
        let index = self
            .entries
            .iter()
            .position(|e| e.proof.save_path() == canonical_save && e.proof.asset_root() == canonical_assets)?;
        self.entries[index].proof.revalidate(path, assets).then_some(index)
    }

    fn upsert(&mut self, entry: VerifiedEntry) {
        self.entries.retain(|existing| existing.proof.save_path() != entry.proof.save_path());
        self.entries.push(entry);
        if self.entries.len() > MAX_VERIFIED_SAVES {
            self.entries.remove(0);
        }
    }

    fn evict(&mut self, path: &Path) {
        self.entries.retain(|entry| !same_path_identity(entry.proof.save_path(), path));
    }
}

struct ScanResult {
    catalog: Catalog,
    #[cfg(feature = "gpu-runtime")]
    verified: VerifiedSaves,
}

enum ShelfChange {
    #[cfg(feature = "gpu-runtime")]
    Created(SelectedSave),
    Retired(PathBuf),
}

fn slot_name(path: &Path, managed: bool, current: bool) -> String {
    if !managed && !current {
        return "Launcher Island".to_owned();
    }
    if managed {
        if let Some(n) =
            path.parent().and_then(Path::file_name).and_then(|s| s.to_str()).and_then(|s| s.strip_prefix("world-"))
        {
            return format!("World {n}");
        }
    }
    "Current Island".to_owned()
}
impl Slot {
    fn description(&self) -> String {
        format!("{} · Day {} · {} living Hearthlings", self.name, self.day, self.residents.len())
    }
}

#[derive(Resource)]
pub(super) struct Shelf {
    root: Option<Entity>,
    layout: Option<(MenuLayout, Option<Vec2>)>,
    scroll_y: f32,
    wheel: MessageCursor<MouseWheel>,
    last_focus: Option<usize>,
    screen: Screen,
    dirty: bool,
    catalog: Catalog,
    // The launcher already chose a profile and seed (including explicit --resume-seed).
    // Loading a numbered World replaces both UX save paths, but not this choice.
    launcher: Option<(PathBuf, u64)>,
    #[cfg(feature = "gpu-runtime")]
    verified: VerifiedSaves,
    scan: Option<Task<ScanResult>>,
    continue_pending: bool,
    #[cfg(feature = "gpu-runtime")]
    last_completed: Option<(PathBuf, alife_core::Tick)>,
    cameo: Option<Handle<Image>>,
    operation: Option<Task<Result<ShelfChange, String>>>,
    delete: Option<(PathBuf, String)>,
    seed: String,
    pub(super) edit_seed: bool,
    population: u16,
    founder: usize,
    #[cfg(feature = "gpu-runtime")]
    breeds: Vec<crate::founder_promotion::BreedChoice>,
    #[cfg(not(feature = "gpu-runtime"))]
    breeds: Vec<(String, PathBuf)>,
    ageless: bool,
    keys: MessageCursor<KeyboardInput>,
    last_error: Option<String>,
    #[cfg(all(test, feature = "gpu-runtime"))]
    scans_started: usize,
}

impl Default for Shelf {
    fn default() -> Self {
        Self {
            root: None,
            layout: None,
            scroll_y: 0.,
            wheel: default(),
            last_focus: None,
            screen: Screen::Closed,
            dirty: true,
            catalog: Catalog::default(),
            launcher: None,
            #[cfg(feature = "gpu-runtime")]
            verified: VerifiedSaves::default(),
            scan: None,
            continue_pending: false,
            #[cfg(feature = "gpu-runtime")]
            last_completed: None,
            cameo: None,
            operation: None,
            delete: None,
            seed: random_seed(),
            edit_seed: false,
            population: crate::NewGameFounderSelection::default().default_population(),
            founder: 0,
            breeds: Vec::new(),
            ageless: false,
            keys: MessageCursor::default(),
            last_error: None,
            #[cfg(all(test, feature = "gpu-runtime"))]
            scans_started: 0,
        }
    }
}
impl Shelf {
    pub(super) fn available(&self, action: Action) -> bool {
        action != Action::Continue || (!self.continue_pending && self.catalog.newest.is_some())
    }
}

fn stamp() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64
}
fn random_seed() -> String {
    (1 + stamp() % 999_999_999_999).to_string()
}
pub(super) fn directory(ux: &Fvr05ProductionUxStateResource) -> PathBuf {
    ux.ui_settings_path.with_file_name("world-slots")
}

fn slot_dir(root: &Path, index: usize) -> PathBuf {
    root.join(format!("world-{}", index + 1))
}

fn is_reparse_or_symlink(md: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if md.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    md.file_type().is_symlink()
}

fn is_plain_directory(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| !is_reparse_or_symlink(&md) && md.is_dir())
}

/// The startup picker and in-game shelf share the same managed directories.
/// The caller still has to verify the final file and its generation.
pub(crate) fn recovery_world_paths(root: &Path) -> Vec<(usize, PathBuf)> {
    let mut paths = Vec::new();
    if is_plain_directory(root) {
        for i in 0..SLOT_COUNT {
            let folder = slot_dir(root, i);
            if is_plain_directory(&folder) {
                paths.push((i + 1, folder.join("sanctuary.json")));
            }
        }
    }
    paths
}

#[cfg(all(test, feature = "gpu-runtime"))]
fn catalog(root: &Path, current: &Path, assets: &Path, screen: Screen, previous: Option<(PathBuf, bool)>) -> Catalog {
    catalog_with_verified(root, current, assets, screen, previous, None, &mut VerifiedSaves::default())
}

fn catalog_with_verified(
    root: &Path,
    current: &Path,
    assets: &Path,
    screen: Screen,
    previous: Option<(PathBuf, bool)>,
    launcher: Option<&(PathBuf, u64)>,
    #[cfg(feature = "gpu-runtime")] verified: &mut VerifiedSaves,
) -> Catalog {
    let main = screen == Screen::Main;
    let mut paths: Vec<_> = recovery_world_paths(root).into_iter().map(|(_, path)| (path, true)).collect();
    let launcher = launcher.filter(|(path, _)| path.parent() == root.parent());
    // A linked or missing slot must not come back as an unmanaged Island.
    if !(0..SLOT_COUNT).any(|i| same_path_identity(&slot_dir(root, i).join("sanctuary.json"), current)) {
        paths.push((current.to_path_buf(), false));
    } else if let Some((path, _)) = launcher {
        let profile = root.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if is_plain_directory(profile) {
            paths.push((path.clone(), false));
        }
    }
    // Rank the current Island even with a full shelf. A file we cannot stat
    // has unknown recency, so require an explicit choice instead of skipping it.
    let mut candidates: Vec<_> = paths
        .into_iter()
        .filter_map(|(path, managed)| {
            let modified = match fs::symlink_metadata(&path).and_then(|m| m.modified()) {
                Ok(time) => Some(std::cmp::Reverse(time)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
                Err(_) => None,
            };
            Some((path, managed, modified))
        })
        .collect();
    candidates.sort_by_key(|(path, _, modified)| (*modified, !same_path_identity(path, current)));
    let mut result = Catalog {
        active_unavailable: !candidates.iter().any(|(path, _, _)| same_path_identity(path, current)),
        ..default()
    };
    // A previously offered save can disappear between opening Main and
    // pressing Continue. Its absence is different from an unused slot.
    if let Some((path, managed)) =
        previous.filter(|(path, _)| !candidates.iter().any(|(p, _, _)| same_path_identity(p, path)))
    {
        result.unavailable.push(slot_name(&path, managed, same_path_identity(&path, current)));
        if main {
            result.newest = Some((path, managed));
            return result;
        }
    }
    // Rank first, then verify just that file for Continue. Older saves
    // require an explicit choice from the shelf.
    for (path, managed, modified) in candidates.into_iter().take(if main { 1 } else { SLOT_COUNT + 1 }) {
        let is_current = same_path_identity(&path, current);
        let name = slot_name(&path, managed, is_current);
        let launcher_seed = launcher.filter(|(p, _)| !managed && same_path_identity(p, &path)).map(|(_, seed)| *seed);
        let slot = if main && modified.is_none() {
            None
        } else {
            #[cfg(feature = "gpu-runtime")]
            {
                verified.card(&path, managed, assets, name.clone(), launcher_seed)
            }
            #[cfg(not(feature = "gpu-runtime"))]
            {
                card(&path, managed, name.clone(), launcher_seed)
            }
        };
        if let Some(slot) = slot {
            result.slots.push(slot);
        } else {
            result.active_unavailable |= is_current;
            result.unavailable.push(name);
        }
        if main {
            result.newest = Some((path, managed));
        }
    }
    if matches!(screen, Screen::Worlds | Screen::NewWorld) {
        for slot in &mut result.slots {
            slot.plate = slot.target.path.parent().and_then(field_camera::latest_near_save);
        }
    }
    result
}

#[cfg(feature = "gpu-runtime")]
fn ensure_regular_save_pointer(path: &Path) -> Result<(), crate::GpuRuntimeError> {
    let md = fs::symlink_metadata(path)?;
    if is_reparse_or_symlink(&md) || !md.is_file() {
        return Err(crate::GpuRuntimeError::InvalidProductionFrontend {
            message: "Saved world pointer must be a regular file".into(),
        });
    }
    Ok(())
}

#[cfg(feature = "gpu-runtime")]
fn verified_manifest(path: &Path, assets: &Path) -> Result<crate::GpuLoadedSaveManifest, crate::GpuRuntimeError> {
    ensure_regular_save_pointer(path)?;
    let (manifest, loaded) = crate::GpuDurableSaveManifest::open_loaded(path, assets)?;
    // Generation pointers validate their journal on open. Direct saves
    // still need their separate journal checked before offering a card.
    manifest.published_journal_len(&loaded)?;
    Ok(loaded)
}

#[cfg(feature = "gpu-runtime")]
pub(super) enum OpeningSave {
    Verified,
    Damaged,
    Unreadable(std::io::Error),
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn recheck_opening(ux: &Fvr05ProductionUxStateResource) -> Task<OpeningSave> {
    let path = PathBuf::from(&ux.settings.runtime_save_path);
    let assets = crate::resolve_save_asset_root(&path, ux.fallback_asset_root());
    IoTaskPool::get().spawn(async move {
        use crate::GpuRuntimeError::{Io, Persistence};
        use alife_world::persistence::PersistenceError;
        match verified_manifest(&path, &assets) {
            Ok(_) => OpeningSave::Verified,
            Err(Io(e) | Persistence(PersistenceError::Io(e))) if e.kind() != std::io::ErrorKind::NotFound => {
                OpeningSave::Unreadable(e)
            }
            Err(_) => OpeningSave::Damaged,
        }
    })
}

fn selected_save(
    path: &Path,
    name: &str,
    seed: u64,
    tick: u64,
    day: u64,
    residents: usize,
    #[cfg(feature = "gpu-runtime")] digest: crate::GpuSaveManifestDigest,
) -> SelectedSave {
    let noun = if residents == 1 { "creature" } else { "creatures" };
    SelectedSave {
        path: path.to_owned(),
        prompt: format!(
            "Load {name}?\nDay {day} · {residents} {noun}\nSeed {seed}\nTick {tick}\nUnsaved changes will be lost."
        ),
        #[cfg(feature = "gpu-runtime")]
        digest,
    }
}

fn slot_details(save: &PortableSaveFile) -> (u64, Vec<(alife_core::OrganismId, String)>) {
    let residents = save
        .world
        .organism_records
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter(|r| r.lifecycle().is_alive())
        .map(|r| {
            let lbl = save
                .world
                .objects
                .iter()
                .find(|o| o.id == r.world_entity_id())
                .map_or("Hearthling", |o| o.label.as_str());
            (r.organism_id(), lbl.to_string())
        })
        .collect();
    (save.world.island_climate.map_or(1, |c| c.day), residents)
}

#[cfg(feature = "gpu-runtime")]
fn verified_save(path: &Path, managed: bool, assets: &Path) -> Result<SelectedSave, String> {
    let loaded = verified_manifest(path, assets).map_err(|e| e.to_string())?;
    let save = VerifiedSummary::from_loaded(&loaded);
    let name = slot_name(path, managed, true);
    Ok(selected_save(path, &name, save.seed, save.tick, save.day, save.residents.len(), save.digest))
}

#[cfg(not(feature = "gpu-runtime"))]
fn card(path: &Path, managed: bool, name: String, launcher_seed: Option<u64>) -> Option<Slot> {
    let md = fs::symlink_metadata(path).ok()?;
    if is_reparse_or_symlink(&md) || !md.is_file() {
        return None;
    }
    let save = PortableSaveFile::from_json_file(path).ok()?;
    if let Some(seed) = launcher_seed {
        crate::ProductionVoxelLaunchConfig::validate_island_checkpoint(seed, &save).ok()?;
    }
    let (day, residents) = slot_details(&save);
    let target = selected_save(path, &name, save.deterministic_seed, save.world.tick.raw(), day, residents.len());
    Some(Slot { name, target, managed, day, residents, plate: None })
}

fn request_scan(shelf: &mut Shelf, world: &World, screen: Screen) {
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let (root, current, source) =
        (directory(ux), PathBuf::from(&ux.settings.runtime_save_path), ux.source_save_path.clone());
    if shelf.launcher.is_none() {
        let seed = ux.save_metadata.deterministic_seed;
        let id = format!("phase3-new-game-{seed}");
        if seed != 0
            && ux.save_metadata.save_id == id
            && source == current
            && source == root.with_file_name(format!("{id}.json"))
        {
            shelf.launcher = Some((source.clone(), seed));
        }
    }
    let launcher = shelf.launcher.clone();
    let assets = ux.fallback_asset_root().to_path_buf();
    let previous = world.resource::<MenuState>().offered_save.clone();
    #[cfg(feature = "gpu-runtime")]
    let mut verified = shelf.verified.clone();
    if shelf.screen != Screen::Main || screen != Screen::Main {
        shelf.catalog = Catalog::default();
    }
    shelf.dirty = true;
    #[cfg(all(test, feature = "gpu-runtime"))]
    {
        shelf.scans_started += 1;
    }
    // Only the caller requesting Continue can authorize this particular scan.
    shelf.continue_pending = false;
    shelf.scan = Some(IoTaskPool::get().spawn(async move {
        let current = if matches!(fs::symlink_metadata(&current), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            source
        } else {
            current
        };
        let catalog = catalog_with_verified(
            &root,
            &current,
            &assets,
            screen,
            previous,
            launcher.as_ref(),
            #[cfg(feature = "gpu-runtime")]
            &mut verified,
        );
        ScanResult {
            catalog,
            #[cfg(feature = "gpu-runtime")]
            verified,
        }
    }));
}

#[derive(Component)]
pub(super) struct SettingSelected(pub(super) bool);

struct Controls<'a> {
    screen: Screen,
    rows: &'a mut Vec<(Action, &'static str)>,
}
type ChildrenSpawner<'a> = RelatedSpawner<'a, ChildOf>;

fn row() -> Node {
    Node { align_items: AlignItems::Center, column_gap: Val::Px(10.0), ..default() }
}
fn group() -> AccessibilityNode {
    AccessibilityNode(accesskit::Node::new(Role::Group))
}
fn column() -> Node {
    Node { flex_direction: FlexDirection::Column, row_gap: Val::Px(9.0), flex_shrink: 0., ..default() }
}

#[derive(Component)]
struct ShelfViewport;
#[derive(Component)]
struct ShelfFooter;
#[derive(Component)]
struct WorldCard;

impl Controls<'_> {
    fn button(
        &mut self,
        parent: &mut ChildrenSpawner<'_>,
        action: Action,
        label: &'static str,
        display: &str,
        selected: bool,
    ) {
        let index = self.rows.len();
        self.rows.push((action, label));
        let mut node = button_node();
        node.width = Val::Auto;
        node.min_width = Val::Px(58.0);
        node.flex_shrink = 1.0;
        node.flex_grow = 1.0;
        node.height = Val::Auto;
        node.min_height = Val::Px(36.0);
        node.padding = UiRect::axes(Val::Px(6.0), Val::Px(4.0));
        parent
            .spawn((
                MenuButton { screen: self.screen, action, index },
                SettingSelected(selected),
                UiPointer::None,
                FocusPolicy::Block,
                accessible(Role::Button, label),
                node,
                BackgroundColor(paper::WELL),
                BorderColor::all(paper::STONE),
            ))
            .with_children(|b| {
                b.spawn((paper::text(display, 15.0), TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter)));
            });
    }
}

// Queued can become Complete between two menu inputs. Observe the actual
// accepted request after UX dispatch, including repeat writes at one tick.
#[cfg(feature = "gpu-runtime")]
pub(super) fn observe_queued_save(world: &mut World) {
    if world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some_and(|owner| {
        matches!(owner.runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Queued { .. })
    }) {
        if let Some(mut shelf) = world.get_resource_mut::<Shelf>() {
            shelf.last_completed = None;
        }
    }
}

// Play enters the world already in memory. The launcher's first checkpoint
// can make Continue available even before the player has met a resident.
fn play_hint(world: &World) -> String {
    let fallback = || main_hint(Action::Play).unwrap().to_owned();
    let Some(frame) = world.get_resource::<LiveBrainPresentationFrameResource>() else {
        return fallback();
    };
    if frame.current.authoritative_world_tick.raw() != 0 {
        return island::atmosphere::world_climate(world)
            .map_or_else(|| "Resume this island".to_owned(), |climate| format!("Resume day {}", climate.day));
    }
    let residents = frame
        .current
        .organisms()
        .filter(|row| status_hud::valid_row(row.world_entity_id, row.organism_id, row))
        .count();
    match residents {
        0 => fallback(),
        1 => "Meet 1 creature".to_owned(),
        n => format!("Meet {n} creatures"),
    }
}

fn main_heading(world: &mut World, shelf: &Shelf) {
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let current = Path::new(&ux.settings.runtime_save_path);
    let root = directory(ux);
    let heading = if let Some(name) = shelf.catalog.unavailable.first() {
        format!("{name} save unavailable.\nChoose a save in Worlds.")
    } else if let Some(i) =
        (0..SLOT_COUNT).find(|&i| same_path_identity(&slot_dir(&root, i).join("sanctuary.json"), current))
    {
        format!("Sanctuary · World {}", i + 1)
    } else {
        "Sanctuary".to_owned()
    };
    // Continue rechecks recency on click. Only name a numbered world after verification.
    let hint = if shelf.scan.is_some() {
        "Checking saves…".to_owned()
    } else if !shelf.catalog.unavailable.is_empty() {
        "Retry latest save".to_owned()
    } else if let Some(slot) = shelf.catalog.slots.first() {
        match (slot.managed, same_path_identity(&slot.target.path, current)) {
            (true, true) => format!("Reload · {}", slot.name),
            (true, false) => format!("Latest · {}", slot.name),
            (false, true) => "Reload last save".to_owned(),
            (false, false) => "Load latest save".to_owned(),
        }
    } else {
        "No saves yet".to_owned()
    };
    let play = play_hint(world);
    let description = |action| match action {
        Action::Play => Some(play.as_str()),
        Action::Continue => Some(hint.as_str()),
        _ => None,
    };
    set_save_heading(world, Screen::Main, &heading);
    for (marker, mut text) in world.query::<(&MainHint, &mut Text)>().iter_mut(world) {
        if let Some(next) = description(marker.0).filter(|next| text.0 != *next) {
            text.0 = next.to_owned();
        }
    }
    for (button, mut node) in world.query::<(&MenuButton, &mut AccessibilityNode)>().iter_mut(world) {
        if button.screen == Screen::Main {
            if let Some(next) = description(button.action) {
                node.set_description(next);
            }
        }
    }
}

pub(super) fn prepare_for_input(world: &mut World) {
    // A press or navigation chord belongs to the rows the player saw. Keep
    // resize and save invalidation here, but insert new cards after input.
    let cards = matches!(world.resource::<MenuState>().screen, Screen::Worlds | Screen::NewWorld);
    refresh(world, !cards);
}

pub(super) fn prepare(world: &mut World) {
    // Resolve Continue only in the pass followed by input and dispatch.
    let poll_scan = !world.resource::<Shelf>().continue_pending;
    refresh(world, poll_scan);
}

fn refresh(world: &mut World, poll_scan: bool) {
    let screen = world.resource::<MenuState>().screen;
    world.resource_scope(|world, mut shelf: Mut<Shelf>| {
        let entering = shelf.screen != screen;
        let current_err = world.resource::<Fvr05ProductionUxStateResource>().last_error.clone();
        let new_error = current_err != shelf.last_error;
        if new_error {
            shelf.last_error = current_err;
            if matches!(screen, Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete) {
                shelf.dirty = true;
            }
        }
        #[cfg(feature = "gpu-runtime")]
        let saved = {
            // Menu input runs before the UX status observer. Consult the owner
            // directly so a completed write can supersede an in-flight scan.
            let status = world
                .get_non_send::<ProductionGpuBrainRuntimeResource>()
                .map(|owner| owner.runtime.manual_checkpoint_status())
                .or_else(|| world.resource::<Fvr05ProductionUxStateResource>().last_manual_checkpoint_status.as_ref());
            if let Some(crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick }) = status {
                let changed =
                    shelf.last_completed.as_ref().is_none_or(|(p, t)| p != destination || t != checkpoint_tick);
                if changed {
                    shelf.last_completed = Some((destination.clone(), *checkpoint_tick));
                }
                changed
            } else {
                shelf.last_completed = None;
                false
            }
        };
        #[cfg(not(feature = "gpu-runtime"))]
        let saved = false;
        if saved {
            world.resource_mut::<MenuState>().offered_save = None;
        }
        if (entering || saved) && matches!(screen, Screen::Worlds | Screen::Main | Screen::NewWorld | Screen::Recovery)
        {
            request_scan(&mut shelf, world, screen);
        } else if entering {
            shelf.scan = None;
            shelf.continue_pending = false;
        }
        #[cfg(feature = "gpu-runtime")]
        if entering && screen == Screen::NewWorld {
            let root = breeds_directory(world.resource());
            shelf.breeds = crate::founder_promotion::choices(&root);
            shelf.founder = shelf.founder.min(founder_choice_count(&shelf) - 1);
        }
        let scan = shelf.scan.as_mut().filter(|_| poll_scan).and_then(|t| block_on(poll_once(t)));
        let scanned = scan.is_some();
        if let Some(scan) = scan {
            let catalog = scan.catalog;
            #[cfg(feature = "gpu-runtime")]
            {
                shelf.verified = scan.verified;
            }
            // A sharing violation can hide a healthy save. Main only checks
            // the newest slot, so Back alone cannot clear this uncertainty.
            #[cfg(feature = "gpu-runtime")]
            if catalog.active_unavailable {
                if let Some(opening) = &mut world.resource_mut::<MenuState>().opening_world {
                    opening.recheck_save = true;
                }
            }
            if screen == Screen::Main {
                world.resource_mut::<MenuState>().offered_save = catalog.newest.clone();
            }
            shelf.scan = None;
            shelf.catalog = catalog;
            shelf.dirty = true;
        }
        // Rebuild before reading presses or access requests. A previous frame's
        // entity must never activate a card that moved under it during resize.
        let layout = matches!(screen, Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete).then(|| {
            let size = ui_layout_size(world);
            let window = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next().map(Window::size);
            (menu_layout(world, size), window)
        });
        let resized = shelf.layout != layout;
        if !entering && !shelf.dirty && !resized {
            return;
        }
        shelf.layout = layout;
        if entering || scanned || new_error || saved {
            shelf.scroll_y = 0.;
            shelf.last_focus = Some(world.resource::<MenuState>().selected);
        } else if resized {
            shelf.last_focus = None;
        }
        shelf.screen = screen;
        shelf.dirty = false;
        if let Some(root) = shelf.root.take() {
            world.despawn(root);
        }

        if screen == Screen::Main {
            main_heading(world, &shelf);
        } else if screen == Screen::ConfirmLoad {
            let prompt = world.resource::<MenuState>().slot_to_load.as_ref().map(|target| target.prompt.clone());
            set_save_heading(world, screen, prompt.as_deref().unwrap_or(LOAD_WARNING));
        } else if screen == Screen::Recovery {
            if shelf.scan.is_some() {
                set_save_heading(world, screen, RECOVERY_NOTICE);
            } else {
                let mut text = if shelf.catalog.slots.is_empty() {
                    "No verified saves".to_owned()
                } else {
                    let names: Vec<_> = shelf.catalog.slots.iter().map(|s| s.name.as_str()).collect();
                    format!("Verified saves\n{}", names.join(", "))
                };
                if !shelf.catalog.unavailable.is_empty() {
                    text.push_str(&format!("\nUnavailable\n{}", shelf.catalog.unavailable.join(", ")));
                }
                text.push_str("\n\nReopen the game to load a saved world.");
                set_save_heading(world, screen, &text);
            }
        }

        let mut rows = Vec::new();
        if let Some((layout, _)) = &shelf.layout {
            let safe = layout.size * (layout.safe_pct * 0.01);
            let runtime_save_path =
                world.resource::<Fvr05ProductionUxStateResource>().settings.runtime_save_path.clone();
            let plates: Vec<_> = if matches!(screen, Screen::Worlds | Screen::NewWorld) {
                let mut images = world.resource_mut::<Assets<Image>>();
                if shelf.cameo.is_none() {
                    shelf.cameo = Some(
                        images.add(
                            Image::from_buffer(
                                include_bytes!("../../../../../assets/ui/kinship/cameo.png"),
                                bevy::image::ImageType::Extension("png"),
                                bevy::image::CompressedImageFormats::NONE,
                                true,
                                bevy::image::ImageSampler::linear(),
                                RenderAssetUsages::RENDER_WORLD,
                            )
                            .expect("embedded Hearthling cameo"),
                        ),
                    );
                }
                shelf
                    .catalog
                    .slots
                    .iter()
                    .map(|s| {
                        s.plate
                            .clone()
                            .map(|p| images.add(Image::from_dynamic(p, true, RenderAssetUsages::RENDER_WORLD)))
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let title = match screen {
                Screen::NewWorld => "New Sanctuary",
                Screen::ConfirmDelete => "Delete World",
                _ => "Worlds",
            };
            let compact = safe.y < 500. || safe.x < 700.;
            let padding = if compact { 6. } else { 16. };
            let gap = if compact { 6. } else { 12. };
            let width = safe.x.floor().min(match screen {
                Screen::NewWorld if shelf.catalog.slots.len() > 4 => 1100.,
                Screen::NewWorld => 874.,
                Screen::Worlds => 710.,
                _ => 455.,
            });
            let inner = width - 2. * (padding + 2.);
            let panel = Node {
                width: Val::Px(width),
                max_height: Val::Px(safe.y.floor()),
                padding: UiRect::all(Val::Px(padding)),
                row_gap: Val::Px(gap),
                ..panel_node()
            };

            let root = world
                .spawn((
                    MenuRoot(screen),
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                    BackgroundColor(Color::srgba_u8(46, 35, 26, 95)),
                    GlobalZIndex(101),
                ))
                .with_children(|root| {
                    root.spawn((
                        MenuPanel(screen),
                        accessible(Role::Dialog, title),
                        panel,
                        BackgroundColor(paper::PAPER.with_alpha(1.0)),
                        BorderColor::all(paper::WALNUT),
                    ))
                    .with_children(|panel| {
                        panel.spawn((
                            paper::text(title, if compact { 20. } else { 28. }),
                            TextLayout::justify(Justify::Center),
                            Node { flex_shrink: 0., ..default() },
                        ));
                        let mut controls = Controls { screen, rows: &mut rows };
                        panel
                            .spawn((
                                ShelfViewport,
                                ScrollPosition(Vec2::new(0., shelf.scroll_y)),
                                Node {
                                    min_height: Val::Px(0.),
                                    flex_direction: FlexDirection::Column,
                                    overflow: Overflow::scroll_y(),
                                    ..default()
                                },
                                group(),
                            ))
                            .with_children(|view| {
                                view.spawn((Node { width: Val::Px(inner), ..column() }, group())).with_children(
                                    |body| {
                                        mount_body(
                                            body,
                                            &mut controls,
                                            &shelf,
                                            &runtime_save_path,
                                            &plates,
                                            inner,
                                            compact,
                                        );
                                    },
                                );
                            });
                        panel.spawn((ShelfFooter, Node { flex_shrink: 0., ..row() }, group())).with_children(
                            |footer| {
                                if screen == Screen::Worlds {
                                    controls.button(footer, Action::NewWorld, "New", "New", false);
                                }
                                controls.button(footer, Action::Back, "Back", "Back", false);
                            },
                        );
                    });
                })
                .id();
            shelf.root = Some(root);
        }
        let mut menu = world.resource_mut::<MenuState>();
        let old = menu.sanctuary_rows.get(menu.selected).map(|r| r.0);
        let displaced_slot = !entering
            && (saved || scanned)
            && matches!(old, Some(Action::Sanctuary(Control::Load(_) | Control::Delete(_))));
        let warning =
            (entering || scanned || new_error) && (!shelf.catalog.unavailable.is_empty() || shelf.last_error.is_some());
        if displaced_slot || warning {
            // Keep warnings visible. Repeated confirm must never choose a different save.
            menu.selected = rows.iter().position(|(action, _)| *action == Action::Back).unwrap_or_default();
        } else if !rows.is_empty() {
            // Cards can appear ahead of both the inline form and the footer.
            menu.selected = if !entering && old.is_some() {
                rows.iter().position(|r| Some(r.0) == old).unwrap_or(rows.len() - 1)
            } else {
                menu.selected.min(rows.len() - 1)
            };
        }
        menu.sanctuary_rows = rows;
    });
}

fn founder_choice_count(shelf: &Shelf) -> usize {
    shelf.breeds.len() + 5
}

fn founder_display_label(shelf: &Shelf) -> String {
    match shelf.founder {
        0 => "Certified · N2048 (Rival Clans)".into(),
        1 => "Certified · N2048 (Hearthkin)".into(),
        2 => "Certified · N2048 (Bramblekin)".into(),
        3 => "Built-in · N2048".into(),
        4 => "Built-in · N512".into(),
        i => {
            #[cfg(feature = "gpu-runtime")]
            {
                shelf.breeds.get(i - 5).map_or_else(
                    || "Certified · N2048 (Rival Clans)".into(),
                    |b| format!("Promoted {} · {}", b.name, b.badge),
                )
            }
            #[cfg(not(feature = "gpu-runtime"))]
            {
                shelf
                    .breeds
                    .get(i - 5)
                    .map_or_else(|| "Certified · N2048 (Rival Clans)".into(), |(n, _)| format!("Promoted {n}"))
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn selected_founder(shelf: &Shelf) -> (crate::NewGameFounderSelection, alife_core::BrainScaleTier) {
    match shelf.founder {
        0 => (crate::NewGameFounderSelection::CertifiedStandard2048, alife_core::BrainScaleTier::Standard2048),
        1 => (
            crate::NewGameFounderSelection::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Hearthkin),
            alife_core::BrainScaleTier::Standard2048,
        ),
        2 => (
            crate::NewGameFounderSelection::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Bramblekin),
            alife_core::BrainScaleTier::Standard2048,
        ),
        3 => (crate::NewGameFounderSelection::BuiltinStandard2048, alife_core::BrainScaleTier::Standard2048),
        4 => (crate::NewGameFounderSelection::BuiltinNano512, alife_core::BrainScaleTier::Nano512),
        i => shelf.breeds.get(i - 5).map_or(
            (crate::NewGameFounderSelection::CertifiedStandard2048, alife_core::BrainScaleTier::Standard2048),
            |b| (crate::NewGameFounderSelection::DurableLearnedFounder { manifest_path: b.path.clone() }, b.tier),
        ),
    }
}

fn mount_body(
    body: &mut ChildrenSpawner<'_>,
    controls: &mut Controls,
    shelf: &Shelf,
    runtime_save_path: &str,
    plates: &[Option<Handle<Image>>],
    inner: f32,
    compact: bool,
) {
    let screen = controls.screen;
    let unavailable = (!shelf.catalog.unavailable.is_empty() && screen != Screen::ConfirmDelete).then(|| {
        format!(
            "Couldn’t open {}. Save data may be missing or damaged. Choose another world or go back.",
            shelf.catalog.unavailable.join(", ")
        )
    });
    for err in
        [unavailable.as_deref(), shelf.last_error.as_deref()].into_iter().flatten().filter(|m| !m.trim().is_empty())
    {
        body.spawn((
            Node { padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)), ..paper::border(1.5, 6.0) },
            BackgroundColor(paper::CORAL.with_alpha(0.18)),
            BorderColor::all(paper::CORAL),
            paper::label(Role::Alert, err),
        ))
        .with_children(|b| {
            b.spawn((paper::text(err, 14.0), TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter)));
        });
    }
    match screen {
        Screen::NewWorld => {
            let form = (inner * 0.44).clamp(304., 365.);
            let grid = inner - form - 10.;
            let stacked = grid < 188.;
            body.spawn((if stacked { column() } else { Node { align_items: AlignItems::Start, ..row() } }, group()))
                .with_children(|split| {
                    let width = if stacked { inner } else { grid };
                    split.spawn((Node { width: Val::Px(width), ..column() }, group())).with_children(|w| {
                        w.spawn(paper::text("Worlds", if compact { 16. } else { 20. }));
                        mount_worlds(w, controls, shelf, runtime_save_path, plates, width, compact);
                    });
                    split
                        .spawn((Node { width: Val::Px(if stacked { inner } else { form }), ..column() }, group()))
                        .with_children(|n| mount_new(n, controls, shelf));
                });
        }
        Screen::Worlds => mount_worlds(body, controls, shelf, runtime_save_path, plates, inner, compact),
        Screen::ConfirmDelete => {
            if let Some((_, desc)) = &shelf.delete {
                body.spawn(paper::text(desc.clone(), 17.0));
            }
            controls.button(body, Action::Sanctuary(Control::Remove), "Delete", "Delete", false);
        }
        _ => {}
    }
}

fn mount_new(panel: &mut ChildrenSpawner<'_>, controls: &mut Controls, shelf: &Shelf) {
    panel.spawn(paper::text("Seed", 15.0));
    panel.spawn((row(), group())).with_children(|r| {
        controls.button(r, Action::Sanctuary(Control::Seed), "Seed", &shelf.seed, shelf.edit_seed);
        controls.button(r, Action::Sanctuary(Control::Shuffle), "Randomize", "Roll", false);
    });
    panel.spawn(paper::text("Founders", 15.0));
    panel.spawn((row(), group())).with_children(|r| {
        controls.button(r, Action::Sanctuary(Control::Fewer), "Fewer", "−", false);
        r.spawn(paper::text(shelf.population.to_string(), 19.0));
        controls.button(r, Action::Sanctuary(Control::More), "More", "+", false);
    });
    panel.spawn(paper::text("Founder Line", 15.0));
    controls.button(
        panel,
        Action::Sanctuary(Control::Founder),
        "Founder Line",
        &founder_display_label(shelf),
        shelf.founder != 0,
    );
    controls.button(
        panel,
        Action::Sanctuary(Control::Lifespan),
        "Lifespan",
        if shelf.ageless { "Ageless" } else { "Natural Lifespan" },
        shelf.ageless,
    );
    if shelf.operation.is_some() {
        panel.spawn(paper::text("Creating", 16.0));
    } else {
        controls.button(panel, Action::Sanctuary(Control::Create), "Create", "Create", false);
    }
}

fn mount_worlds(
    panel: &mut ChildrenSpawner<'_>,
    controls: &mut Controls,
    shelf: &Shelf,
    runtime_save_path: &str,
    plates: &[Option<Handle<Image>>],
    width: f32,
    compact: bool,
) {
    // Six 22px cameos and five 5px gaps fit even the narrowest 188px card.
    let columns = ((width + 10.) / 198.).floor().clamp(1., 3.);
    let card_width = ((width + 10.) / columns - 10.).floor().min(250.);
    let photo_width = (card_width - 16.).min(if compact { 96. } else { 192. });
    panel
        .spawn((
            Node { flex_wrap: FlexWrap::Wrap, row_gap: Val::Px(10.0), align_items: AlignItems::Stretch, ..row() },
            group(),
        ))
        .with_children(|grid| {
            for (idx, slot) in shelf.catalog.slots.iter().enumerate() {
                let mut cl = group();
                cl.set_label(slot.description());
                grid.spawn((
                    WorldCard,
                    Node {
                        width: Val::Px(card_width),
                        padding: UiRect::all(Val::Px(if compact { 4. } else { 7. })),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(if compact { 3. } else { 6. }),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(8.0)),
                        ..default()
                    },
                    BackgroundColor(paper::WELL),
                    cl,
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|card| {
                    if let Some(photo) = &plates[idx] {
                        card.spawn((
                            ImageNode::new(photo.clone()),
                            Node {
                                width: Val::Px(photo_width),
                                height: Val::Px(photo_width * 9. / 16.),
                                align_self: AlignSelf::Center,
                                ..default()
                            },
                        ));
                    }
                    card.spawn((
                        paper::text(format!("{}\nDay {} · {} Living", slot.name, slot.day, slot.residents.len()), 14.0),
                        TextLayout::justify(Justify::Center),
                    ));
                    card.spawn((
                        Node { column_gap: Val::Px(5.), justify_content: JustifyContent::Center, ..row() },
                        group(),
                    ))
                    .with_children(|cameos| {
                        let img = shelf.cameo.as_ref().expect("slot cameo is loaded");
                        for (id, name) in slot.residents.iter().take(6) {
                            let mut lbl = accesskit::Node::new(Role::Image);
                            lbl.set_label(name.as_str());
                            cameos
                                .spawn((
                                    Node {
                                        width: Val::Px(22.0),
                                        height: Val::Px(22.0),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        border_radius: BorderRadius::all(Val::Percent(50.0)),
                                        ..default()
                                    },
                                    BackgroundColor(CAMEOS[id.raw() as usize % CAMEOS.len()]),
                                    AccessibilityNode(lbl),
                                ))
                                .with_child((
                                    ImageNode::new(img.clone()).with_color(paper::INK),
                                    Node { width: Val::Px(16.0), height: Val::Px(16.0), ..default() },
                                ));
                        }
                    });
                    card.spawn((Node { margin: UiRect::top(Val::Auto), ..row() }, group())).with_children(|btns| {
                        controls.button(btns, Action::Sanctuary(Control::Load(idx)), "Load", "Load", false);
                        if slot.managed && !same_path_identity(&slot.target.path, Path::new(runtime_save_path)) {
                            controls.button(btns, Action::Sanctuary(Control::Delete(idx)), "Delete", "Delete", false);
                        }
                    });
                });
            }
        });
    if shelf.catalog.slots.is_empty() {
        let hint = if shelf.scan.is_some() {
            "Opening"
        } else if shelf.catalog.unavailable.is_empty() {
            "Empty Shelf"
        } else {
            "No verified saves"
        };
        panel.spawn(paper::text(hint, 16.0));
    }
}

// The footer stays outside the clip. Append its scroll commands only after
// Bevy has measured the actual text, images and any recovery notices.
fn scroll(world: &mut World, shelf: &mut Shelf, focused: bool, pending: Option<Action>) {
    let screen = shelf.screen;
    let Some((view, node, transform)) =
        world.query_filtered::<(Entity, &ComputedNode, &UiGlobalTransform), With<ShelfViewport>>().iter(world).next()
    else {
        return;
    };
    let units = node.inverse_scale_factor();
    let height = node.size().y * units;
    let center = transform.translation.y;
    let wide = node.size().x * units >= 420.;
    if height <= 0. {
        return;
    }
    let limit = ((node.content_size().y - node.size().y) * units).max(0.);
    if limit <= 0.5 {
        shelf.scroll_y = 0.;
        return;
    }
    let down = Action::Sanctuary(Control::ScrollDown);
    let up = Action::Sanctuary(Control::ScrollUp);
    if world.resource::<MenuState>().rows().last().is_none_or(|r| r.0 != down) {
        let footer = world.query_filtered::<Entity, With<ShelfFooter>>().single(world).unwrap();
        world.resource_scope(|world, mut menu: Mut<MenuState>| {
            let mut controls = Controls { screen, rows: &mut menu.sanctuary_rows };
            world.entity_mut(footer).with_children(|footer| {
                controls.button(footer, up, "Scroll up", if wide { "Scroll up" } else { "Up" }, false);
                controls.button(footer, down, "Scroll down", if wide { "Scroll down" } else { "Down" }, false);
            });
        });
    }
    let window = world.query_filtered::<Entity, With<PrimaryWindow>>().iter(world).next();
    let wheel = world.get_resource::<Messages<MouseWheel>>().map_or(0., |messages| {
        shelf
            .wheel
            .read(messages)
            .filter(|e| e.y.is_finite() && window.is_none_or(|w| w == e.window))
            .map(|e| {
                -e.y * match e.unit {
                    MouseScrollUnit::Line => 42.,
                    MouseScrollUnit::Pixel => units,
                }
            })
            .sum::<f32>()
    });
    let menu = world.resource::<MenuState>();
    let selected = menu.selected;
    let step = (height - 40.).max(12.);
    let mut offset = shelf.scroll_y.clamp(0., limit);
    if pending == Some(up) || pending == Some(down) {
        offset += if pending == Some(up) { -step } else { step };
    } else if focused && !menu.release_gate && !menu.busy() && pending.is_none() && wheel != 0. {
        // Leave keyboard confirmation on a visible command, never a hidden save.
        let index = menu.rows().len() - if wheel > 0. { 1 } else { 2 };
        world.resource_mut::<MenuState>().selected = index;
        offset += wheel;
    } else if shelf.last_focus != Some(selected) {
        // Keep the identifying caption and thumbnail with the focused action
        // whenever the whole card fits. Footer focus must not move the shelf.
        if let Some((button, parent)) = world
            .query::<(Entity, &MenuButton, &ChildOf)>()
            .iter(world)
            .find_map(|(e, b, p)| (b.screen == screen && b.index == selected).then_some((e, p.parent())))
            .filter(|(_, p)| world.get::<ShelfFooter>(*p).is_none())
        {
            let target = world
                .get::<ChildOf>(parent)
                .map(ChildOf::parent)
                .filter(|e| {
                    world.get::<WorldCard>(*e).is_some()
                        && world.get::<ComputedNode>(*e).unwrap().size().y * units <= height
                })
                .unwrap_or(button);
            let y = (world.get::<UiGlobalTransform>(target).unwrap().translation.y - center) * units;
            let room = ((height - world.get::<ComputedNode>(target).unwrap().size().y * units) * 0.5 - 2.).max(0.);
            offset += y - y.clamp(-room, room);
        }
    }
    shelf.last_focus = Some(world.resource::<MenuState>().selected);
    shelf.scroll_y = offset.clamp(0., limit);
    world.get_mut::<ScrollPosition>(view).unwrap().0.y = shelf.scroll_y;
}

fn update_seed(world: &mut World, shelf: &mut Shelf, before: Screen, focused: bool, shortcuts: MenuShortcuts) {
    let menu = world.resource::<MenuState>();
    let selected = menu.rows().get(menu.selected).map(|r| r.0);
    if shelf.edit_seed
        && (menu.screen != Screen::NewWorld
            || selected != Some(Action::Sanctuary(Control::Seed))
            || menu.pending.is_some_and(|a| a != Action::Sanctuary(Control::Seed)))
    {
        shelf.edit_seed = false;
        shelf.dirty = true;
    }
    let editing = focused
        && before == Screen::NewWorld
        && shelf.edit_seed
        && !menu.release_gate
        && !menu.busy()
        && menu.pending.is_none();
    let window = editing.then(|| world.query_filtered::<Entity, With<PrimaryWindow>>().iter(world).next()).flatten();
    if let Some(messages) = world.get_resource::<Messages<KeyboardInput>>() {
        for input in shelf.keys.read(messages) {
            if !editing || input.state != ButtonState::Pressed || window.is_some_and(|id| input.window != id) {
                continue;
            }
            let len = shelf.seed.len();
            if input.key_code == KeyCode::Backspace {
                shelf.seed.pop();
            } else if let Some(text) = &input.text {
                shelf.seed.extend(text.chars().filter(char::is_ascii_digit).take(20 - len));
            }
            shelf.dirty |= shelf.seed.len() != len;
        }
    }
    if editing && shortcuts.gp_up != shortcuts.gp_down {
        let cur = shelf.seed.parse::<u64>().unwrap_or(1);
        let next = if shortcuts.gp_up { cur.saturating_add(1) } else { cur.saturating_sub(1) }.to_string();
        if next != shelf.seed {
            shelf.seed = next;
            shelf.dirty = true;
        }
    }
}

pub(super) fn handle(
    world: &mut World,
    before: Screen,
    selected_before: usize,
    outcome: &mut InputOutcome,
    availability: LoadAvailability,
    focused: bool,
    shortcuts: MenuShortcuts,
) {
    world.resource_scope(|world, mut shelf: Mut<Shelf>| {
        let screen = world.resource::<MenuState>().screen;
        update_seed(world, &mut shelf, before, focused, shortcuts);
        if screen != Screen::ConfirmDelete {
            shelf.delete = None;
        }
        if let Some(result) = shelf.operation.as_mut().and_then(|t| block_on(poll_once(t))) {
            shelf.operation = None;
            world.resource_mut::<MenuState>().sanctuary_busy = false;
            shelf.dirty = true;
            match result {
                #[cfg(feature = "gpu-runtime")]
                Ok(ShelfChange::Created(target)) => {
                    world.resource_mut::<MenuState>().offered_save = None;
                    if screen == Screen::NewWorld {
                        select_load(world, target, outcome, availability);
                    }
                }
                Ok(ShelfChange::Retired(path)) => {
                    #[cfg(feature = "gpu-runtime")]
                    shelf.verified.evict(&path);
                    let mut menu = world.resource_mut::<MenuState>();
                    if menu.offered_save.as_ref().is_some_and(|(offered, _)| same_path_identity(offered, &path)) {
                        menu.offered_save = None;
                    }
                }
                Err(err) => world.resource_mut::<Fvr05ProductionUxStateResource>().last_error = Some(err),
            }
            let after_screen = world.resource::<MenuState>().screen;
            if matches!(after_screen, Screen::Worlds | Screen::Main | Screen::NewWorld | Screen::Recovery) {
                request_scan(&mut shelf, world, after_screen);
            } else {
                shelf.scan = None;
            }
        }
        let pending = world.resource::<MenuState>().pending;
        if matches!(pending, Some(Action::Continue | Action::Sanctuary(_))) {
            world.resource_mut::<MenuState>().pending = None;
        }
        if screen != Screen::Main
            || !focused
            || pending.is_some_and(|a| a != Action::Continue)
            || (shelf.continue_pending && world.resource::<MenuState>().selected != selected_before)
        {
            shelf.continue_pending = false;
        } else if pending == Some(Action::Continue) {
            if availability == LoadAvailability::Ready {
                // A paused edit can be saved again at the same path and tick.
                // Re-rank on demand, without waiting on filesystem I/O in Update.
                request_scan(&mut shelf, world, screen);
                shelf.continue_pending = true;
            } else {
                outcome.load_error = availability.error();
            }
        }
        if shelf.continue_pending && shelf.scan.is_none() {
            shelf.continue_pending = false;
            if !shelf.catalog.unavailable.is_empty() {
                // No load request or implicit fallback. Leave save/retry errors
                // intact and offer independently verified alternatives.
                let mut state = world.resource_mut::<MenuState>();
                state.screen = Screen::Worlds;
                state.selected = 0;
                state.release_gate = true;
            } else if let Some(slot) = shelf.catalog.slots.first() {
                select_load(world, slot.target.clone(), outcome, availability);
            } else {
                outcome.load_error = Some("No saved world could be verified. The current world is unchanged.");
            }
        }
        if shelf.layout.is_some() && screen == shelf.screen {
            scroll(world, &mut shelf, focused, pending);
        }
        if let Some(Action::Sanctuary(ctrl)) = pending {
            shelf.dirty |= !matches!(ctrl, Control::ScrollUp | Control::ScrollDown);
            match ctrl {
                Control::Load(i) => {
                    if let Some(s) = shelf.catalog.slots.get(i) {
                        select_load(world, s.target.clone(), outcome, availability);
                    }
                }
                Control::Delete(i) => {
                    let active =
                        PathBuf::from(&world.resource::<Fvr05ProductionUxStateResource>().settings.runtime_save_path);
                    if let Some(s) =
                        shelf.catalog.slots.get(i).filter(|s| s.managed && !same_path_identity(&s.target.path, &active))
                    {
                        shelf.delete = Some((s.target.path.clone(), s.description()));
                        world.resource_mut::<MenuState>().confirm_delete();
                    }
                }
                Control::Remove if screen == Screen::ConfirmDelete => {
                    if let Some((path, _)) = shelf.delete.take() {
                        remove(world, &mut shelf, path);
                    }
                    world.resource_mut::<MenuState>().finish_delete();
                }
                Control::Remove | Control::ScrollUp | Control::ScrollDown => {}
                Control::Seed => shelf.edit_seed = !shelf.edit_seed,
                Control::Shuffle => shelf.seed = random_seed(),
                Control::Fewer => shelf.population = (shelf.population - 1).max(1),
                Control::More => shelf.population = (shelf.population + 1).min(6),
                Control::Founder => shelf.founder = (shelf.founder + 1) % founder_choice_count(&shelf),
                Control::Lifespan => shelf.ageless = !shelf.ageless,
                Control::Create if availability == LoadAvailability::Ready => create(world, &mut shelf),
                Control::Create => outcome.load_error = availability.error(),
            }
        }
        world.resource_mut::<MenuState>().sanctuary_busy = shelf.operation.is_some();
    });
    prepare(world);
}

fn select_load(world: &mut World, target: SelectedSave, outcome: &mut InputOutcome, availability: LoadAvailability) {
    let mut state = world.resource_mut::<MenuState>();
    if state.request_load(true, availability) {
        state.slot_to_load = Some(target);
        outcome.opening = true;
    } else {
        outcome.load_error = availability.error();
    }
}

fn remove(world: &mut World, shelf: &mut Shelf, path: PathBuf) {
    if shelf.operation.is_some() {
        return;
    }
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let active = PathBuf::from(&ux.settings.runtime_save_path);
    if same_path_identity(&path, &active) {
        return;
    }
    let root = directory(ux);
    let Some(folder) = path.parent().map(Path::to_path_buf) else { return };
    if active.parent().is_some_and(|parent| same_path_identity(parent, &folder)) {
        return;
    }
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        if !is_plain_directory(&root)
            || !is_plain_directory(&folder)
            || !(0..SLOT_COUNT).any(|i| {
                let expected = slot_dir(&root, i);
                same_path_identity(&expected, &folder) && same_path_identity(&expected.join("sanctuary.json"), &path)
            })
        {
            return Err("World slot changed".into());
        }
        fs::rename(folder, root.join(format!("retired-{}", stamp()))).map_err(|e| e.to_string())?;
        Ok(ShelfChange::Retired(path))
    }));
}

#[cfg(feature = "gpu-runtime")]
fn create(world: &mut World, shelf: &mut Shelf) {
    if shelf.operation.is_some() {
        return;
    }
    let Ok(seed) = shelf.seed.parse::<u64>() else {
        world.resource_mut::<Fvr05ProductionUxStateResource>().last_error = Some("Invalid seed".into());
        return;
    };
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let (root, shared_asset_root, assets_path) =
        (directory(ux), ux.fallback_asset_root().to_path_buf(), PathBuf::from(&ux.settings.asset_manifest_path));
    let (population, disable_age_death, (founder, tier)) = (shelf.population, shelf.ageless, selected_founder(shelf));
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        let assets = alife_world::AssetManifest::from_json_file(&assets_path).map_err(|e| e.to_string())?;
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        if !is_plain_directory(&root) {
            return Err("World shelf is unavailable".into());
        }
        let folder = (0..SLOT_COUNT)
            .find_map(|i| {
                let f = slot_dir(&root, i);
                fs::create_dir(&f).ok().map(|()| f)
            })
            .ok_or_else(|| "World shelf is full".to_string())?;
        let save_path = folder.join("sanctuary.json");
        let owned_asset_root = match crate::initialize_owned_world_asset_root(&save_path, &shared_asset_root, &assets) {
            Ok(owned) => owned,
            Err(e) => {
                let _ = fs::remove_dir_all(folder);
                return Err(e.to_string());
            }
        };
        let req = crate::CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population,
            disable_age_death,
            save_path: save_path.clone(),
            asset_root: owned_asset_root.clone(),
            config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(seed, tier),
            assets,
        };
        match crate::create_canonical_new_game_runtime_with_founder(req, founder) {
            Ok(created) => {
                drop(created);
                verified_save(&save_path, true, &owned_asset_root).map(ShelfChange::Created)
            }
            Err(e) => {
                if !save_path.try_exists().unwrap_or(true) {
                    let _ = fs::remove_dir_all(folder);
                }
                Err(e.to_string())
            }
        }
    }));
}
#[cfg(not(feature = "gpu-runtime"))]
fn create(_: &mut World, _: &mut Shelf) {}

#[cfg(feature = "gpu-runtime")]
fn breeds_directory(ux: &Fvr05ProductionUxStateResource) -> PathBuf {
    ux.ui_settings_path.with_file_name("founder-breeds")
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn breed_eligible(runtime: &crate::GpuLiveBrainRuntime, stable: u64) -> Option<alife_core::OrganismId> {
    let rec = runtime.world().organism_registry().iter().find(|r| r.world_entity_id().raw() == stable)?;
    let id = rec.organism_id();
    (rec.lifecycle().is_alive()
        && crate::founder_promotion::adult(rec)
        && crate::founder_promotion::supported_capacity_class_id(rec.genome().foundation.brain_class_id))
    .then_some(id)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn promote_breed(
    world: &mut World,
    stable: u64,
    name: &str,
    archived: Option<(alife_core::OrganismId, alife_core::Blake3Digest)>,
) -> Result<(), String> {
    let root = breeds_directory(world.resource::<Fvr05ProductionUxStateResource>());
    let name = name.to_owned();
    crate::bevy_shell::run_authoritative_command(world, move |runtime| {
        let inv = |m: &str| GameAppShellError::InvalidProductionFrontend { message: m.into() };
        let (id, src) = match archived {
            Some((id, d)) => (id, Some(d)),
            None => (breed_eligible(runtime, stable).ok_or_else(|| inv("Individual is ineligible"))?, None),
        };
        let token = stamp();
        fs::create_dir_all(&root)?;
        if !is_plain_directory(&root) {
            return Err(inv("Breed catalog is unavailable"));
        }
        let pending = alife_storage::TemporaryDirectory::new_in(&root)?;
        crate::founder_promotion::promote(runtime, id, &name, pending.path(), src)?;
        fs::rename(pending.path(), root.join(format!("breed-{token}")))?;
        Ok(())
    })
    .map_err(|e| match e {
        GameAppShellError::InvalidProductionFrontend { message } => message,
        other => {
            eprintln!("Breed promotion: {other}");
            "Could not save the breed. The original creature is unchanged.".into()
        }
    })
}

#[cfg(all(test, feature = "gpu-runtime"))]
mod continue_tests;
#[cfg(all(test, feature = "gpu-runtime"))]
mod layout_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::keyboard::Key;

    #[test]
    fn seed_editing_delete_confirm_and_slot_naming_preserve_safety() {
        let mut world = World::new();
        world.insert_resource(MenuState {
            screen: Screen::NewWorld,
            sanctuary_rows: vec![
                (Action::Sanctuary(Control::Seed), "Seed"),
                (Action::Sanctuary(Control::Shuffle), "Randomize"),
            ],
            ..default()
        });
        world.init_resource::<Messages<KeyboardInput>>();
        let mut shelf = Shelf { seed: "123".into(), edit_seed: true, ..default() };
        let primary = world.spawn(PrimaryWindow).id();
        let digit = |window| KeyboardInput {
            key_code: KeyCode::Digit7,
            logical_key: Key::Character("7".into()),
            state: ButtonState::Pressed,
            text: Some("7".into()),
            repeat: false,
            window,
        };
        world.write_message(digit(primary));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, false, default());
        world.write_message(digit(Entity::PLACEHOLDER));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, true, default());
        assert_eq!(shelf.seed, "123");
        world.write_message(digit(primary));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, true, default());
        assert_eq!(shelf.seed, "1237");

        let path = slot_dir(Path::new("saves"), 4).join("sanctuary.json");
        assert_eq!(slot_name(&path, true, false), "World 5");

        let remove = Action::Sanctuary(Control::Remove);
        let mut menu = MenuState {
            screen: Screen::Worlds,
            pointer_confirm_armed: true,
            sanctuary_rows: vec![(remove, "Delete"), (Action::Back, "Back")],
            ..default()
        };
        menu.confirm_delete();
        assert_eq!(menu.rows()[menu.selected].0, Action::Back);
        let mut kb = ButtonInput::default();
        kb.press(KeyCode::Escape);
        menu.input(&kb, false, false, false, None, true, &[], false, false, LoadAvailability::Ready);
        assert!(menu.pending.is_none());
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn founder_selector_exposes_builtin_and_promoted_tier_badges() {
        use crate::founder_promotion::BreedChoice;
        use alife_core::BrainScaleTier;
        let mut shelf = Shelf {
            breeds: vec![BreedChoice {
                name: "Cinder Line".into(),
                path: PathBuf::from("breed-cinder/breed.json"),
                tier: BrainScaleTier::Standard2048,
                badge: "N2048",
            }],
            ..Shelf::default()
        };
        assert_eq!(founder_choice_count(&shelf), 6);
        assert_eq!(founder_display_label(&shelf), "Certified · N2048 (Rival Clans)");
        assert_eq!(selected_founder(&shelf).1, BrainScaleTier::Standard2048);
        shelf.founder = 1;
        assert_eq!(founder_display_label(&shelf), "Certified · N2048 (Hearthkin)");
        shelf.founder = 2;
        assert_eq!(founder_display_label(&shelf), "Certified · N2048 (Bramblekin)");
        shelf.founder = 3;
        assert_eq!(founder_display_label(&shelf), "Built-in · N2048");
        shelf.founder = 4;
        assert_eq!(founder_display_label(&shelf), "Built-in · N512");
        assert_eq!(selected_founder(&shelf).1, BrainScaleTier::Nano512);
        shelf.founder = 5;
        assert_eq!(founder_display_label(&shelf), "Promoted Cinder Line · N2048");
        assert_eq!(selected_founder(&shelf).1, BrainScaleTier::Standard2048);
    }
}

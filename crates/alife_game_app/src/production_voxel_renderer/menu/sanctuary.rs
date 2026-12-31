//! Player-owned slot catalog and parchment sanctuary screens (Worlds / NewWorld / ConfirmDelete).
use super::*;
use crate::production_voxel_frontend::same_path_identity;
use bevy::ecs::relationship::RelatedSpawner;
use bevy::input::mouse::MouseWheel;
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
impl Slot {
    fn description(&self) -> String {
        format!("{} · Day {} · {} living Hearthlings", self.name, self.day, self.residents.len())
    }
}

#[derive(Default)]
struct Catalog {
    slots: Vec<Slot>,
    unavailable: Vec<String>,
    newest: Option<(PathBuf, bool)>,
    active_unavailable: bool,
}

const MAX_VERIFIED_SAVES: usize = SLOT_COUNT + 2;

#[derive(Clone)]
struct VerifiedSummary {
    seed: u64,
    tick: u64,
    digest: crate::GpuSaveManifestDigest,
    day: u64,
    residents: Vec<(alife_core::OrganismId, String)>,
}
impl VerifiedSummary {
    fn from_loaded(loaded: &crate::GpuLoadedSaveManifest) -> Self {
        let (day, residents) = slot_details(&loaded.save);
        Self {
            seed: loaded.save.deterministic_seed,
            tick: loaded.save.world.tick.raw(),
            digest: loaded.digest.clone(),
            day,
            residents,
        }
    }
    fn into_slot(self, path: &Path, managed: bool, name: String) -> Slot {
        let target = selected_save(path, &name, self.seed, self.tick, self.day, self.residents.len(), self.digest);
        Slot { name, target, managed, day: self.day, residents: self.residents, plate: None }
    }
}

#[derive(Clone)]
pub(crate) struct VerifiedEntry {
    launcher_seed: Option<u64>,
    proof: crate::GpuVerifiedManifestProof,
    summary: VerifiedSummary,
}
impl VerifiedEntry {
    pub(crate) fn take_from_resume(resume: &mut crate::production_voxel_frontend::VerifiedResume) -> Option<Self> {
        let proof = resume.proof.take()?;
        let summary = VerifiedSummary::from_loaded(&resume.loaded);
        Some(Self { launcher_seed: Some(summary.seed), proof, summary })
    }
    pub(crate) fn install(self, app: &mut App) {
        app.world_mut().resource_mut::<Shelf>().verified.upsert(self);
    }
}

#[derive(Clone, Default)]
struct VerifiedSaves {
    entries: Vec<VerifiedEntry>,
}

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
            return Some(summary.into_slot(path, managed, name));
        }
        let Ok((_, loaded, proof)) = crate::GpuDurableSaveManifest::open_verified_with_proof(path, resolved_assets)
        else {
            self.evict(path);
            return None;
        };
        if launcher_seed
            .is_some_and(|seed| crate::VoxelLaunchConfig::validate_island_checkpoint(seed, &loaded.save).is_err())
        {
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
        let (canonical_save, canonical_assets) = (fs::canonicalize(path).ok()?, fs::canonicalize(assets).ok()?);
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
    verified: VerifiedSaves,
}
enum ShelfChange {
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
    launcher: Option<(PathBuf, u64)>,
    verified: VerifiedSaves,
    scan: Option<Task<ScanResult>>,
    continue_pending: bool,
    last_completed: Option<(PathBuf, alife_core::Tick)>,
    cameo: Option<Handle<Image>>,
    operation: Option<Task<Result<ShelfChange, String>>>,
    delete: Option<(PathBuf, String)>,
    seed: String,
    pub(super) edit_seed: bool,
    population: u16,
    founder: usize,
    breeds: Vec<crate::founder_promotion::BreedChoice>,

    ageless: bool,
    keys: MessageCursor<KeyboardInput>,
    last_error: Option<String>,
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
            verified: VerifiedSaves::default(),
            scan: None,
            continue_pending: false,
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
pub(super) fn directory(ux: &PlayState) -> PathBuf {
    ux.ui_settings_path.with_file_name("world-slots")
}
fn slot_dir(root: &Path, index: usize) -> PathBuf {
    root.join(format!("world-{}", index + 1))
}
fn slot_path(root: &Path, index: usize) -> PathBuf {
    slot_dir(root, index).join("sanctuary.json")
}
fn is_world_screen(s: Screen) -> bool {
    matches!(s, Screen::Worlds | Screen::Main | Screen::NewWorld | Screen::Recovery)
}
fn is_shelf_screen(s: Screen) -> bool {
    matches!(s, Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete)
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

pub(crate) fn recovery_world_paths(root: &Path) -> Vec<(usize, PathBuf)> {
    if !is_plain_directory(root) {
        return Vec::new();
    }
    (0..SLOT_COUNT)
        .filter_map(|i| is_plain_directory(&slot_dir(root, i)).then(|| (i + 1, slot_path(root, i))))
        .collect()
}

fn catalog_with_verified(
    root: &Path,
    current: &Path,
    assets: &Path,
    screen: Screen,
    previous: Option<(PathBuf, bool)>,
    launcher: Option<&(PathBuf, u64)>,
    verified: &mut VerifiedSaves,
) -> Catalog {
    let main = screen == Screen::Main;
    let mut paths: Vec<_> = recovery_world_paths(root).into_iter().map(|(_, path)| (path, true)).collect();
    let launcher = launcher.filter(|(path, _)| path.parent() == root.parent());
    if !(0..SLOT_COUNT).any(|i| same_path_identity(&slot_path(root, i), current)) {
        paths.push((current.to_path_buf(), false));
    } else if let Some((path, _)) = launcher {
        let profile = root.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if is_plain_directory(profile) {
            paths.push((path.clone(), false));
        }
    }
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
    if let Some((path, managed)) =
        previous.filter(|(path, _)| !candidates.iter().any(|(p, _, _)| same_path_identity(p, path)))
    {
        result.unavailable.push(slot_name(&path, managed, same_path_identity(&path, current)));
        if main {
            result.newest = Some((path, managed));
            return result;
        }
    }
    for (path, managed, modified) in candidates.into_iter().take(if main { 1 } else { SLOT_COUNT + 1 }) {
        let is_current = same_path_identity(&path, current);
        let name = slot_name(&path, managed, is_current);
        let launcher_seed = launcher.filter(|(p, _)| !managed && same_path_identity(p, &path)).map(|(_, seed)| *seed);
        let slot = if main && modified.is_none() {
            None
        } else {
            {
                verified.card(&path, managed, assets, name.clone(), launcher_seed)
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

fn ensure_regular_save_pointer(path: &Path) -> Result<(), crate::GpuRuntimeError> {
    let md = fs::symlink_metadata(path)?;
    if is_reparse_or_symlink(&md) || !md.is_file() {
        return Err(crate::GpuRuntimeError::InvalidProductionFrontend {
            message: "Saved world pointer must be a regular file".into(),
        });
    }
    Ok(())
}

fn verified_manifest(path: &Path, assets: &Path) -> Result<crate::GpuLoadedSaveManifest, crate::GpuRuntimeError> {
    ensure_regular_save_pointer(path)?;
    let (manifest, loaded) = crate::GpuDurableSaveManifest::open_loaded(path, assets)?;
    manifest.published_journal_len(&loaded)?;
    Ok(loaded)
}

pub(super) enum OpeningSave {
    Verified,
    Damaged,
    Unreadable(std::io::Error),
}

pub(super) fn recheck_opening(ux: &PlayState) -> Task<OpeningSave> {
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
    digest: crate::GpuSaveManifestDigest,
) -> SelectedSave {
    let noun = if residents == 1 { "creature" } else { "creatures" };
    SelectedSave {
        path: path.to_owned(),
        prompt: format!(
            "Load {name}?\nDay {day} · {residents} {noun}\nSeed {seed}\nTick {tick}\nUnsaved changes will be lost."
        ),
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
            (
                r.organism_id(),
                save.world
                    .objects
                    .iter()
                    .find(|o| o.id == r.world_entity_id())
                    .map_or("Hearthling", |o| o.label.as_str())
                    .to_string(),
            )
        })
        .collect();
    (save.world.island_climate.map_or(1, |c| c.day), residents)
}

fn verified_save(path: &Path, managed: bool, assets: &Path) -> Result<SelectedSave, String> {
    let save = VerifiedSummary::from_loaded(&verified_manifest(path, assets).map_err(|e| e.to_string())?);
    let name = slot_name(path, managed, true);
    Ok(selected_save(path, &name, save.seed, save.tick, save.day, save.residents.len(), save.digest))
}

fn request_scan(shelf: &mut Shelf, world: &World, screen: Screen) {
    let ux = world.resource::<PlayState>();
    let (root, current, source) =
        (directory(ux), PathBuf::from(&ux.settings.runtime_save_path), ux.source_save_path.clone());
    if shelf.launcher.is_none() {
        let seed = ux.deterministic_seed;
        let id = format!("phase3-new-game-{seed}");
        if seed != 0 && ux.save_id == id && source == current && source == root.with_file_name(format!("{id}.json")) {
            shelf.launcher = Some((source.clone(), seed));
        }
    }
    let (launcher, assets, previous) = (
        shelf.launcher.clone(),
        ux.fallback_asset_root().to_path_buf(),
        world.resource::<MenuState>().offered_save.clone(),
    );
    let mut verified = shelf.verified.clone();
    if shelf.screen != Screen::Main || screen != Screen::Main {
        shelf.catalog = Catalog::default();
    }
    (shelf.dirty, shelf.continue_pending) = (true, false);
    shelf.scan = Some(IoTaskPool::get().spawn(async move {
        let current = if matches!(fs::symlink_metadata(&current), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            source
        } else {
            current
        };
        let catalog =
            catalog_with_verified(&root, &current, &assets, screen, previous, launcher.as_ref(), &mut verified);
        ScanResult { catalog, verified }
    }));
}

#[derive(Component)]
pub(super) struct SettingSelected(pub(super) bool);
#[derive(Component)]
struct ShelfViewport;
#[derive(Component)]
struct ShelfFooter;
#[derive(Component)]
struct WorldCard;

struct Controls<'a> {
    screen: Screen,
    rows: &'a mut Vec<(Action, &'static str)>,
}
type ChildrenSpawner<'a> = RelatedSpawner<'a, ChildOf>;

fn row() -> Node {
    ui_kit::row(10., AlignItems::Center, JustifyContent::Default)
}
fn group() -> AccessibilityNode {
    AccessibilityNode(accesskit::Node::new(Role::Group))
}
fn column() -> Node {
    Node { flex_shrink: 0., ..ui_kit::column(9.) }
}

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
        let node = Node {
            width: Val::Auto,
            min_width: px(58),
            flex_shrink: 1.0,
            flex_grow: 1.0,
            height: Val::Auto,
            min_height: px(36),
            padding: UiRect::axes(px(6), px(4)),
            ..button_node()
        };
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

pub(super) fn observe_queued_save(world: &mut World) {
    if world.get_non_send::<BrainRuntime>().is_some_and(|o| {
        matches!(o.runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Queued { .. })
    }) {
        if let Some(mut shelf) = world.get_resource_mut::<Shelf>() {
            shelf.last_completed = None;
        }
    }
}

fn play_hint(world: &World) -> String {
    let fallback = || main_hint(Action::Play).unwrap().to_owned();
    let Some(frame) = world.get_resource::<PresentationFrames>() else {
        return fallback();
    };
    if frame.current.authoritative_world_tick.raw() != 0 {
        return island::atmosphere::world_climate(world)
            .map_or_else(|| "Resume this island".to_owned(), |c| format!("Resume day {}", c.day));
    }
    match frame.current.organisms().filter(|r| status_hud::valid_row(r.world_entity_id, r.organism_id, r)).count() {
        0 => fallback(),
        1 => "Meet 1 creature".to_owned(),
        n => format!("Meet {n} creatures"),
    }
}

fn main_heading(world: &mut World, shelf: &Shelf) {
    let ux = world.resource::<PlayState>();
    let (current, root) = (Path::new(&ux.settings.runtime_save_path), directory(ux));
    let heading = if let Some(name) = shelf.catalog.unavailable.first() {
        format!("{name} save unavailable.\nChoose a save in Worlds.")
    } else if let Some(i) = (0..SLOT_COUNT).find(|&i| same_path_identity(&slot_path(&root, i), current)) {
        format!("Sanctuary · World {}", i + 1)
    } else {
        "Sanctuary".to_owned()
    };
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
        if let Some(next) = description(marker.0) {
            set_text_if_changed(&mut text, next);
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
    refresh(world, !matches!(world.resource::<MenuState>().screen, Screen::Worlds | Screen::NewWorld));
}
pub(super) fn prepare(world: &mut World) {
    let poll_scan = !world.resource::<Shelf>().continue_pending;
    refresh(world, poll_scan);
}

fn refresh(world: &mut World, poll_scan: bool) {
    let screen = world.resource::<MenuState>().screen;
    world.resource_scope(|world, mut shelf: Mut<Shelf>| {
        let entering = shelf.screen != screen;
        let current_err = world.resource::<PlayState>().last_error.clone();
        let new_error = current_err != shelf.last_error;
        if new_error {
            shelf.last_error = current_err;
            if is_shelf_screen(screen) {
                shelf.dirty = true;
            }
        }
        let saved = {
            let status = world
                .get_non_send::<BrainRuntime>()
                .map(|o| o.runtime.manual_checkpoint_status())
                .or_else(|| world.resource::<PlayState>().last_manual_checkpoint_status.as_ref());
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

        if saved {
            world.resource_mut::<MenuState>().offered_save = None;
        }
        if (entering || saved) && is_world_screen(screen) {
            request_scan(&mut shelf, world, screen);
        } else if entering {
            (shelf.scan, shelf.continue_pending) = (None, false);
        }
        if entering && screen == Screen::NewWorld {
            let root = breeds_directory(world.resource());
            shelf.breeds = crate::founder_promotion::choices(&root);
            shelf.founder = shelf.founder.min(founder_choice_count(&shelf) - 1);
        }
        let scan = shelf.scan.as_mut().filter(|_| poll_scan).and_then(|t| block_on(poll_once(t)));
        let scanned = scan.is_some();
        if let Some(scan) = scan {
            let catalog = scan.catalog;
            {
                shelf.verified = scan.verified;
                if catalog.active_unavailable {
                    if let Some(opening) = &mut world.resource_mut::<MenuState>().opening_world {
                        opening.recheck_save = true;
                    }
                }
            }
            if screen == Screen::Main {
                world.resource_mut::<MenuState>().offered_save = catalog.newest.clone();
            }
            (shelf.scan, shelf.catalog, shelf.dirty) = (None, catalog, true);
        }
        let layout = is_shelf_screen(screen).then(|| {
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
            (shelf.scroll_y, shelf.last_focus) = (0., Some(world.resource::<MenuState>().selected));
        } else if resized {
            shelf.last_focus = None;
        }
        (shelf.screen, shelf.dirty) = (screen, false);
        if let Some(root) = shelf.root.take() {
            world.despawn(root);
        }

        match screen {
            Screen::Main => main_heading(world, &shelf),
            Screen::ConfirmLoad => {
                let prompt = world.resource::<MenuState>().slot_to_load.as_ref().map(|t| t.prompt.clone());
                set_save_heading(world, screen, prompt.as_deref().unwrap_or(LOAD_WARNING));
            }
            Screen::Recovery if shelf.scan.is_some() => set_save_heading(world, screen, RECOVERY_NOTICE),
            Screen::Recovery => {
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
            _ => {}
        }

        let mut rows = Vec::new();
        if let Some((layout, _)) = &shelf.layout {
            let safe = layout.size * (layout.safe_pct * 0.01);
            let runtime_save_path = world.resource::<PlayState>().settings.runtime_save_path.clone();
            let plates: Vec<_> = if matches!(screen, Screen::Worlds | Screen::NewWorld) {
                if shelf.cameo.is_none() {
                    shelf.cameo = Some(care_dock::decode_png(
                        world,
                        include_bytes!("../../../../../assets/ui/kinship/cameo.png"),
                    ));
                }
                let mut images = world.resource_mut::<Assets<Image>>();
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
            let (padding, gap) = if compact { (6., 6.) } else { (16., 12.) };
            let width = safe.x.floor().min(match screen {
                Screen::NewWorld if shelf.catalog.slots.len() > 4 => 1100.,
                Screen::NewWorld => 874.,
                Screen::Worlds => 710.,
                _ => 455.,
            });
            let inner = width - 2. * (padding + 2.);
            let panel = Node {
                width: px(width),
                max_height: px(safe.y.floor()),
                padding: UiRect::all(px(padding)),
                row_gap: px(gap),
                ..panel_node()
            };

            let (panel_ov, ov_bg, ov_z) = ui_kit::overlay(Color::srgba_u8(46, 35, 26, 95), 101);
            let root = world
                .spawn((MenuRoot(screen), panel_ov, ov_bg, ov_z))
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
                                Node { min_height: px(0), overflow: Overflow::scroll_y(), ..ui_kit::column(0.) },
                                group(),
                            ))
                            .with_children(|view| {
                                view.spawn((Node { width: px(inner), ..column() }, group())).with_children(|body| {
                                    mount_body(
                                        body,
                                        &mut controls,
                                        &shelf,
                                        &runtime_save_path,
                                        &plates,
                                        inner,
                                        compact,
                                    );
                                });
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
            menu.selected = rows.iter().position(|(a, _)| *a == Action::Back).unwrap_or_default();
        } else if !rows.is_empty() {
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
        i => shelf
            .breeds
            .get(i - 5)
            .map_or_else(|| "Certified · N2048 (Rival Clans)".into(), |b| format!("Promoted {} · {}", b.name, b.badge)),
    }
}

fn selected_founder(shelf: &Shelf) -> (crate::NewGameFounderSelection, alife_core::BrainScaleTier) {
    use crate::NewGameFounderSelection as F;
    use alife_core::BrainScaleTier::{Nano512, Standard2048};
    match shelf.founder {
        0 => (F::CertifiedStandard2048, Standard2048),
        1 => (F::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Hearthkin), Standard2048),
        2 => (F::CertifiedStandard2048Breed(alife_world::FoundingChemistryBreed::Bramblekin), Standard2048),
        3 => (F::BuiltinStandard2048, Standard2048),
        4 => (F::BuiltinNano512, Nano512),
        i => shelf.breeds.get(i - 5).map_or((F::CertifiedStandard2048, Standard2048), |b| {
            (F::DurableLearnedFounder { manifest_path: b.path.clone() }, b.tier)
        }),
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
            Node { padding: UiRect::axes(px(10), px(6)), ..paper::border(1.5, 6.0) },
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
                    split.spawn((Node { width: px(width), ..column() }, group())).with_children(|w| {
                        w.spawn(paper::text("Worlds", if compact { 16. } else { 20. }));
                        mount_worlds(w, controls, shelf, runtime_save_path, plates, width, compact);
                    });
                    split
                        .spawn((Node { width: px(if stacked { inner } else { form }), ..column() }, group()))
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
    let columns = ((width + 10.) / 198.).floor().clamp(1., 3.);
    let card_width = ((width + 10.) / columns - 10.).floor().min(250.);
    let photo_width = (card_width - 16.).min(if compact { 96. } else { 192. });
    panel
        .spawn((
            Node { flex_wrap: FlexWrap::Wrap, row_gap: px(10), align_items: AlignItems::Stretch, ..row() },
            group(),
        ))
        .with_children(|grid| {
            for (idx, slot) in shelf.catalog.slots.iter().enumerate() {
                grid.spawn((
                    WorldCard,
                    Node {
                        width: px(card_width),
                        padding: UiRect::all(px(if compact { 4. } else { 7. })),
                        flex_direction: FlexDirection::Column,
                        row_gap: px(if compact { 3. } else { 6. }),
                        ..paper::border(1.0, 8.0)
                    },
                    BackgroundColor(paper::WELL),
                    paper::label(Role::Group, slot.description()),
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|card| {
                    if let Some(photo) = &plates[idx] {
                        card.spawn((
                            ImageNode::new(photo.clone()),
                            Node {
                                width: px(photo_width),
                                height: px(photo_width * 9. / 16.),
                                align_self: AlignSelf::Center,
                                ..default()
                            },
                        ));
                    }
                    card.spawn((
                        paper::text(format!("{}\nDay {} · {} Living", slot.name, slot.day, slot.residents.len()), 14.0),
                        TextLayout::justify(Justify::Center),
                    ));
                    card.spawn((Node { column_gap: px(5), justify_content: JustifyContent::Center, ..row() }, group()))
                        .with_children(|cameos| {
                            let img = shelf.cameo.as_ref().expect("slot cameo is loaded");
                            for (id, name) in slot.residents.iter().take(6) {
                                cameos
                                    .spawn((
                                        Node {
                                            width: px(22),
                                            height: px(22),
                                            justify_content: JustifyContent::Center,
                                            align_items: AlignItems::Center,
                                            border_radius: BorderRadius::all(percent(50)),
                                            ..default()
                                        },
                                        BackgroundColor(CAMEOS[id.raw() as usize % CAMEOS.len()]),
                                        paper::label(Role::Image, name.as_str()),
                                    ))
                                    .with_child((
                                        ImageNode::new(img.clone()),
                                        Node { width: px(20), height: px(20), ..default() },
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

fn scroll(world: &mut World, shelf: &mut Shelf, focused: bool, pending: Option<Action>) {
    let screen = shelf.screen;
    let Some((view, node, transform)) =
        world.query_filtered::<(Entity, &ComputedNode, &UiGlobalTransform), With<ShelfViewport>>().iter(world).next()
    else {
        return;
    };
    let units = node.inverse_scale_factor();
    let (height, center, wide) = (node.size().y * units, transform.translation.y, node.size().x * units >= 420.);
    if height <= 0. {
        return;
    }
    let limit = ((node.content_size().y - node.size().y) * units).max(0.);
    if limit <= 0.5 {
        shelf.scroll_y = 0.;
        return;
    }
    let (up, down) = (Action::Sanctuary(Control::ScrollUp), Action::Sanctuary(Control::ScrollDown));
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
    let wheel = -ui_kit::wheel_scroll_delta(world, &mut shelf.wheel, window, 42., units);
    let menu = world.resource::<MenuState>();
    let (selected, step) = (menu.selected, (height - 40.).max(12.));
    let mut offset = shelf.scroll_y.clamp(0., limit);
    if pending == Some(up) || pending == Some(down) {
        offset += if pending == Some(up) { -step } else { step };
    } else if focused && !menu.release_gate && !menu.busy() && pending.is_none() && wheel != 0. {
        world.resource_mut::<MenuState>().selected = menu.rows().len() - if wheel > 0. { 1 } else { 2 };
        offset += wheel;
    } else if shelf.last_focus != Some(selected) {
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
        (shelf.edit_seed, shelf.dirty) = (false, true);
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
            (shelf.seed, shelf.dirty) = (next, true);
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
            (shelf.operation, shelf.dirty) = (None, true);
            world.resource_mut::<MenuState>().sanctuary_busy = false;
            match result {
                Ok(ShelfChange::Created(target)) => {
                    world.resource_mut::<MenuState>().offered_save = None;
                    if screen == Screen::NewWorld {
                        select_load(world, target, outcome, availability);
                    }
                }
                Ok(ShelfChange::Retired(path)) => {
                    shelf.verified.evict(&path);
                    let mut menu = world.resource_mut::<MenuState>();
                    if menu.offered_save.as_ref().is_some_and(|(o, _)| same_path_identity(o, &path)) {
                        menu.offered_save = None;
                    }
                }
                Err(err) => world.resource_mut::<PlayState>().last_error = Some(err),
            }
            let after = world.resource::<MenuState>().screen;
            if is_world_screen(after) {
                request_scan(&mut shelf, world, after);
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
                request_scan(&mut shelf, world, screen);
                shelf.continue_pending = true;
            } else {
                outcome.load_error = availability.error();
            }
        }
        if shelf.continue_pending && shelf.scan.is_none() {
            shelf.continue_pending = false;
            if !shelf.catalog.unavailable.is_empty() {
                let mut state = world.resource_mut::<MenuState>();
                (state.screen, state.selected, state.release_gate) = (Screen::Worlds, 0, true);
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
                    let active = PathBuf::from(&world.resource::<PlayState>().settings.runtime_save_path);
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
    let ux = world.resource::<PlayState>();
    let (active, root) = (PathBuf::from(&ux.settings.runtime_save_path), directory(ux));
    let Some(folder) = path.parent().map(Path::to_path_buf) else { return };
    if same_path_identity(&path, &active) || active.parent().is_some_and(|p| same_path_identity(p, &folder)) {
        return;
    }
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        alife_core::bail_if!(
            !is_plain_directory(&root)
                || !is_plain_directory(&folder)
                || !(0..SLOT_COUNT).any(|i| {
                    same_path_identity(&slot_dir(&root, i), &folder) && same_path_identity(&slot_path(&root, i), &path)
                }),
            "World slot changed".into()
        );
        fs::rename(folder, root.join(format!("retired-{}", stamp()))).map_err(|e| e.to_string())?;
        Ok(ShelfChange::Retired(path))
    }));
}

fn create(world: &mut World, shelf: &mut Shelf) {
    if shelf.operation.is_some() {
        return;
    }
    let Ok(seed) = shelf.seed.parse::<u64>() else {
        world.resource_mut::<PlayState>().last_error = Some("Invalid seed".into());
        return;
    };
    let ux = world.resource::<PlayState>();
    let (root, shared_asset_root, assets_path) =
        (directory(ux), ux.fallback_asset_root().to_path_buf(), PathBuf::from(&ux.settings.asset_manifest_path));
    let (population, disable_age_death, (founder, tier)) = (shelf.population, shelf.ageless, selected_founder(shelf));
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        let assets = alife_world::AssetManifest::from_json_file(&assets_path).map_err(|e| e.to_string())?;
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        alife_core::bail_if!(!is_plain_directory(&root), "World shelf is unavailable".into());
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

fn breeds_directory(ux: &PlayState) -> PathBuf {
    ux.ui_settings_path.with_file_name("founder-breeds")
}

pub(crate) fn breed_eligible(runtime: &crate::GpuLiveBrainRuntime, stable: u64) -> Option<alife_core::OrganismId> {
    let rec = runtime.world().organism_registry().iter().find(|r| r.world_entity_id().raw() == stable)?;
    (rec.lifecycle().is_alive()
        && crate::founder_promotion::adult(rec)
        && crate::founder_promotion::supported_capacity_class_id(rec.genome().foundation.brain_class_id))
    .then_some(rec.organism_id())
}

pub(crate) fn promote_breed(
    world: &mut World,
    stable: u64,
    name: &str,
    archived: Option<(alife_core::OrganismId, alife_core::Blake3Digest)>,
) -> Result<(), String> {
    let (root, name) = (breeds_directory(world.resource::<PlayState>()), name.to_owned());
    crate::bevy_shell::run_authoritative_command(world, move |runtime| {
        let inv = |m: &str| GameAppShellError::frontend(m);
        let (id, src) = match archived {
            Some((id, d)) => (id, Some(d)),
            None => (breed_eligible(runtime, stable).ok_or_else(|| inv("Individual is ineligible"))?, None),
        };
        let token = stamp();
        fs::create_dir_all(&root)?;
        alife_core::bail_if!(!is_plain_directory(&root), inv("Breed catalog is unavailable"));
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

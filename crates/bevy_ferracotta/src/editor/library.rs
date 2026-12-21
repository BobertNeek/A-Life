//! The library owns its recipes. Neither removing a part nor undoing an
//! import can delete an entry. Only the visible page needs meshes in RAM.
use super::*;
use ferracotta_core::{PartBlueprint, PartCategory, PartDescriptor};
use std::{collections::HashSet, fs, io, path::Path};

pub(super) const CATEGORY: &str = "My Parts";
pub(super) const PAGE_SIZE: usize = 12;
pub(super) const ALL: &str = "All parts";

// Retained in PartCatalog and the mesher for backward compatibility with existing
// cards (such as Pip.png) and tests, but hidden from the Studio tray as a visual
// duplicate of `mouth-kit` (Kit smile).
const HIDDEN_CATALOG_IDS: &[&str] = &["mouth-whisker"];

fn catalog_matches(d: &PartDescriptor, cat: &str) -> bool {
    match cat {
        ALL => true,
        "Custom" => custom(&d.category),
        "Tails" => d.category == "Tails & Wings" && d.default_role == ferracotta_core::PartRole::Tail,
        "Wings" => d.category == "Tails & Wings" && d.default_role != ferracotta_core::PartRole::Tail,
        "Arms" => d.category == cat || d.default_role == ferracotta_core::PartRole::ManipulatorLimb,
        _ => d.category == cat,
    }
}

fn stock_page_filter(shelf: &Shelf, registry: &CreaturePartRegistry, category: &str) -> (usize, HashSet<String>) {
    fn suppress_desc(suppress: &mut HashSet<String>, d: &PartDescriptor) {
        if let Ok(p) = PartBlueprint::from_descriptor(d) {
            suppress.insert(p.key());
        }
        if d.default_scale != [1.0; 3] {
            let mut legacy = d.clone();
            legacy.default_scale = [1.0; 3];
            if let Ok(p) = PartBlueprint::from_descriptor(&legacy) {
                suppress.insert(p.key());
            }
        }
    }
    let mut count = 0usize;
    let mut suppress = HashSet::new();
    for s in shelf.stock(registry, category) {
        count += 1;
        match s {
            Stock::Catalog(d) => suppress_desc(&mut suppress, d),
            Stock::Example(_, item) => {
                suppress.insert(item.key());
            }
        }
    }
    for id in HIDDEN_CATALOG_IDS {
        if let Some(d) = registry.catalog.get(id) {
            if catalog_matches(d, category) {
                suppress_desc(&mut suppress, d);
            }
        }
    }
    (count, suppress)
}

pub(super) enum Stock<'a> {
    Catalog(&'a PartDescriptor),
    Example(&'a String, &'a PartBlueprint),
}

pub(super) fn label(kind: PartCategory) -> &'static str {
    if kind == PartCategory::Slime {
        "Slime & Extra"
    } else {
        kind.title()
    }
}

pub(super) fn custom(name: &str) -> bool {
    !STARTER_PART_CATEGORIES.contains(&name)
}

pub(super) struct Tile {
    pub key: String,
    pub item: PartBlueprint,
    pub icon: Handle<Image>,
}

#[derive(Default)]
pub(super) struct Shelf {
    pub game: Option<std::sync::Arc<game::Menu>>,
    pub samples: Option<StudioSamples>,
    pub examples: Vec<samples::Example>,
    pub tiles: Vec<Tile>,
    pub last: usize,
    pub refresh: bool,
}

impl Shelf {
    // The visible tray and the disk page must use the very same ordering.
    // A complete arm can also donate just its hand at a wrist.
    pub fn stock<'a>(&'a self, registry: &'a CreaturePartRegistry, cat: &'a str) -> impl Iterator<Item = Stock<'a>> {
        let stock = registry
            .catalog
            .iter()
            .filter(|d| !HIDDEN_CATALOG_IDS.contains(&d.id.as_str()))
            .filter(move |d| catalog_matches(d, cat))
            .map(Stock::Catalog);
        stock.chain(
            self.sample_parts()
                .filter(move |(_, item)| cat == ALL || label(item.category()) == cat)
                .map(|(id, item)| Stock::Example(id, item)),
        )
    }

    pub fn sample_parts(&self) -> impl Iterator<Item = (&String, &PartBlueprint)> {
        self.samples.as_ref().and_then(|s| s.parts().ok()).into_iter().flatten()
    }
    pub fn item(&self, id: &str) -> Option<&PartBlueprint> {
        if let Some(menu) = &self.game {
            return menu.slots.get(id)?.recipe.as_ref();
        }
        if let Some(item) = self.samples.as_ref().and_then(|s| s.parts().ok()).and_then(|p| p.get(id)) {
            return Some(item);
        }
        self.tiles.iter().find(|t| t.key == id).map(|t| &t.item)
    }

    pub fn descriptor(&self, registry: &CreaturePartRegistry, id: &str) -> Option<PartDescriptor> {
        if let Some(menu) = &self.game {
            let slot = menu.slots.get(id)?;
            return Some(
                slot.recipe.as_ref().map_or_else(|| slot.descriptor.clone(), |p| p.descriptor(&p.part.part_id)),
            );
        }
        self.item(id).map(|item| item.descriptor(&item.part.part_id)).or_else(|| registry.catalog.get(id).cloned())
    }
}

pub(super) struct Page {
    pub number: usize,
    pub last: usize,
    pub skipped: usize,
    tiles: Vec<(String, PartBlueprint, Vec<u8>)>,
}

impl Page {
    pub fn load(self, state: &mut StudioState, images: &mut Assets<Image>) {
        let t = &mut state.tools;
        t.parts_page = self.number;
        t.shelf.last = self.last;
        t.shelf.tiles = self
            .tiles
            .into_iter()
            .map(|(key, item, rgba)| Tile { key, item, icon: images.add(ui::image(128, 128, rgba)) })
            .collect();
        if self.skipped != 0 {
            t.notice = Some(format!("Skipped {} unreadable parts on this page", self.skipped));
        }
    }
}

fn folder(base: &Path) -> PathBuf {
    base.with_file_name("Parts")
}

/// Local Studio storage. A root contains `Parts` and `Sculptiary`. All
/// methods perform blocking I/O, so call them from an I/O task in a game.
pub struct PartLibrary {
    base: PathBuf,
    style: StudioTheme,
}

impl PartLibrary {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self { base: root.as_ref().join("creature_blueprint.json"), style: StudioTheme::default() }
    }

    /// Choose the preview palette for newly imported Sculptiary cards.
    pub fn with_theme(mut self, style: StudioTheme) -> Self {
        self.style = style;
        self
    }

    pub fn keep(&self, item: &PartBlueprint) -> Result<String, String> {
        store(&self.base, item)
    }

    pub fn open(&self, key: &str) -> Result<PartBlueprint, String> {
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Expected a part key from the library".into());
        }
        let item = read(&folder(&self.base).join(format!("{key}.fpart")))?;
        if item.key() != key {
            return Err("Library key doesn't match its part".into());
        }
        Ok(item)
    }

    /// Read the saved recipes one at a time. Damaged files are reported
    /// independently so one damaged part never hides the rest of the shelf.
    pub fn visit(&self, mut visitor: impl FnMut(Result<PartBlueprint, String>)) -> Result<(), String> {
        let dir = folder(&self.base);
        if !dir.try_exists().map_err(|e| e.to_string())? {
            return Ok(());
        }
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if entry.file_type().is_ok_and(|t| t.is_file()) && files::ext(&entry.path()) == "fpart" {
                visitor(read(&entry.path()))
            }
        }
        Ok(())
    }

    /// Group the visible objects into one part, keeping each component as well.
    pub fn import_part(&self, path: &Path) -> Result<PartBlueprint, String> {
        if files::ext(path) == "fpart" {
            let item = read(path)?;
            self.keep(&item)?;
            return Ok(item);
        }
        let draft = blender::ImportDraft::read(path, ferracotta_core::ImportMode::Part)?;
        let blender::Imported::Part(p) = self.commit_import(&draft, draft.plan())? else { unreachable!() };
        Ok(*p)
    }

    /// Archive all the embedded source meshes in a card or family document.
    pub fn collect(&self, bp: &CreatureBlueprint) -> Result<(), String> {
        bp.validate().map_err(|e| e.to_string())?;
        collect(&self.base, bp)
    }

    /// Convert the visible scene to a fitted creature and keep its meshes
    /// and a native editable PNG. Never modify the file being converted.
    pub fn import_creature(&self, path: &Path) -> Result<CreatureBlueprint, String> {
        let draft = blender::ImportDraft::read(path, ferracotta_core::ImportMode::Creature)?;
        let blender::Imported::Creature(bp) = self.commit_import(&draft, draft.plan())? else { unreachable!() };
        Ok(*bp)
    }

    /// Resolve and archive a reviewed model. Calling ImportDraft::resolve
    /// alone provides the identical geometry without writing a library.
    pub fn commit_import(
        &self,
        draft: &blender::ImportDraft,
        plan: &ferracotta_core::ImportPlan,
    ) -> Result<blender::Imported, String> {
        let mut result = draft.resolve(plan)?;
        match &mut result {
            blender::Imported::Part(p) => {
                store_reviewed(&self.base, p)?;
            }
            blender::Imported::Creature(bp) => {
                bp.auto_generate_variants();
                bp.validate().map_err(|e| e.to_string())?;
                collect_inner(&self.base, bp, true)?;
                files::stash(&self.base, bp, &self.style)?;
            }
        }
        draft.keep_sources(&self.base, plan)?;
        Ok(result)
    }
}

/// Write an editable JSON part, including embedded geometry when present.
pub fn save_part(item: &PartBlueprint, path: &Path) -> Result<(), String> {
    item.validate().map_err(|e| e.to_string())?;
    files::persist(path, &serde_json::to_vec(item).map_err(|e| e.to_string())?)
}

pub fn read(path: &Path) -> Result<PartBlueprint, String> {
    let mut item: PartBlueprint = serde_json::from_slice(&files::read_bytes(path)?).map_err(|e| e.to_string())?;
    item.part.design.upgrade_legacy_palette();
    item.validate().map_err(|e| e.to_string())?;
    Ok(item)
}

/// Return the existing key without rewriting a duplicate or relying on
/// the artist's filename. A damaged file is never silently overwritten.
pub(super) fn store(base: &Path, item: &PartBlueprint) -> Result<String, String> {
    item.validate().map_err(|e| e.to_string())?;
    let key = item.key();
    let dir = folder(base);
    fs::create_dir_all(&dir).map_err(|e| format!("Unable to save to My Parts • {e}"))?;
    let path = dir.join(format!("{key}.fpart"));
    if path.try_exists().map_err(|e| e.to_string())? {
        if read(&path)?.key() != key {
            return Err("An unrelated part already occupies this filename".into());
        }
    } else {
        save_part(item, &path)?;
    }
    Ok(key)
}

// An explicitly reviewed classification may update the matching recipe.
// Refuse to overwrite a damaged file or a different shape at that key.
fn store_reviewed(base: &Path, item: &PartBlueprint) -> Result<String, String> {
    let key = store(base, item)?;
    if item.part.design.tag.is_some() {
        let path = folder(base).join(format!("{key}.fpart"));
        let current = read(&path)?;
        if current.key() != key {
            return Err("Unrelated part at this library key".into());
        }
        if current.part.design.tag != item.part.design.tag {
            save_part(item, &path)?;
            REVIEW_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok(key)
}

// Converted documents can have five forms backed by precisely the same
// mesh. Resolve each immutable source once before checking the disk.
pub(super) fn collect(base: &Path, bp: &CreatureBlueprint) -> Result<(), String> {
    collect_inner(base, bp, false)
}
fn collect_inner(base: &Path, bp: &CreatureBlueprint, reviewed: bool) -> Result<(), String> {
    let archive = if reviewed { store_reviewed } else { store };
    let mut seen = HashSet::new();
    let mut sources = HashSet::new();
    let forms = bp.variants.as_ref().into_iter().flat_map(|v| [&*v.baby, &*v.male, &*v.pregnant, &*v.elder]);
    for form in std::iter::once(bp).chain(forms) {
        if let Some(src) = &form.design.source {
            let mut item =
                PartBlueprint::from_mesh(&format!("{} body", form.name), (**src).clone()).map_err(|e| e.to_string())?;
            if form.design.regions.is_empty() {
                if let Some(tag) = form.design.tag.clone() {
                    item.set_tag(tag).map_err(|e| e.to_string())?;
                }
            }
            if seen.insert(item.key()) {
                archive(base, &item)?;
            }
            if !form.design.regions.is_empty() {
                let torso = form.design.extract(None).map_err(|e| e.to_string())?;
                let mut item =
                    PartBlueprint::from_mesh(&format!("{} torso", form.name), torso).map_err(|e| e.to_string())?;
                if let Some(tag) = form.design.tag.clone() {
                    item.set_tag(tag).map_err(|e| e.to_string())?;
                }
                if seen.insert(item.key()) {
                    archive(base, &item)?;
                }
            }
        }
        for a in form.attachments.iter().filter(|a| a.design.source.is_some() || form.design.region(a).is_some()) {
            // Generated family forms may scale the same source four different ways.
            // Only explicit user saves need to capture each variation separately.
            let mut h = blake3::Hasher::new();
            if let Some(src) = &a.design.source {
                src.hash_geometry(&mut h);
            } else if let Some(src) = &form.design.source {
                src.hash_geometry(&mut h);
                h.update(a.part_id.as_bytes());
            }
            if !sources.insert(h.finalize()) {
                continue;
            }
            let item = PartBlueprint::selected(&a.part_id, form, a).map_err(|e| e.to_string())?;
            if seen.insert(item.key()) {
                archive(base, &item)?;
            }
        }
    }
    Ok(())
}

pub(super) fn page(base: &Path, number: usize, focus: Option<&str>) -> Result<Page, String> {
    Index::default().page(base, number, focus, CATEGORY, 0, &HashSet::new())
}

// Keep only the metadata for off-page files. Looking through a large
// personal library must not decode every imported model on each click.
static REVIEW_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
struct Index {
    generation: u64,
    entries: std::collections::HashMap<PathBuf, Entry>,
}

struct Entry {
    modified: std::time::SystemTime,
    bytes: u64,
    category: PartCategory,
    key: String,
}

impl Index {
    fn page(
        &mut self,
        base: &Path,
        number: usize,
        focus: Option<&str>,
        category: &str,
        stock_count: usize,
        suppress: &HashSet<String>,
    ) -> Result<Page, String> {
        let mut known = suppress.clone();
        let mut paths = vec![];
        match fs::read_dir(folder(base)) {
            Ok(items) => {
                for result in items {
                    let entry = result.map_err(|e| e.to_string())?;
                    let path = entry.path();
                    if entry.file_type().is_ok_and(|t| t.is_file()) && files::ext(&path) == "fpart" {
                        paths.push((entry.metadata().and_then(|m| m.modified()).ok(), path));
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
        paths.sort_by(|a, b| b.cmp(a));
        let current_gen = REVIEW_GEN.load(std::sync::atomic::Ordering::Relaxed);
        if self.generation != current_gen {
            self.entries.clear();
            self.generation = current_gen;
        }
        let mut parsed: std::collections::HashMap<PathBuf, PartBlueprint> = Default::default();
        let mut skipped = 0;
        if category != CATEGORY {
            let mut old = std::mem::take(&mut self.entries);
            paths.retain(|(stamp, path)| {
                let size = path.metadata().map(|m| m.len()).ok();
                let cached = old.remove(path).filter(|e| Some(e.modified) == *stamp && Some(e.bytes) == size);
                let (group, key) = if let Some(e) = cached {
                    let info = (e.category, e.key.clone());
                    self.entries.insert(path.clone(), e);
                    info
                } else {
                    let Ok(item) = read(path) else {
                        skipped += 1;
                        return false;
                    };
                    let group = item.category();
                    let key = item.key();
                    if let (Some(modified), Some(bytes)) = (*stamp, size) {
                        self.entries.insert(path.clone(), Entry { modified, bytes, category: group, key: key.clone() });
                    }
                    parsed.insert(path.clone(), item);
                    (group, key)
                };
                (category == ALL || label(group) == category) && known.insert(key)
            });
        }
        let last = (stock_count + paths.len()).saturating_sub(1) / PAGE_SIZE;
        let number = focus
            .and_then(|key| paths.iter().position(|(_, p)| p.file_stem().and_then(|s| s.to_str()) == Some(key)))
            .map(|i| (stock_count + i) / PAGE_SIZE)
            .unwrap_or(number)
            .min(last);
        let mut tiles = vec![];
        let start = (number * PAGE_SIZE).saturating_sub(stock_count);
        let space = ((number + 1) * PAGE_SIZE).saturating_sub(stock_count).min(PAGE_SIZE);
        for (_, path) in paths.into_iter().skip(start).take(space) {
            match parsed.remove(&path).map_or_else(|| read(&path), Ok) {
                Ok(item) => {
                    let key = item.key();
                    let pixels = thumbnail::recipe(&item, 128);
                    tiles.push((key, item, pixels));
                }
                Err(_) => skipped += 1,
            }
        }
        Ok(Page { number, last, skipped, tiles })
    }
}

type Scan = (Index, String, usize, Result<Page, String>);

#[derive(Default)]
pub(super) struct Browser {
    index: Index,
    job: Option<bevy::tasks::Task<Scan>>,
}

/// Paging is independent of file dialogs and document operations. A reply
/// for an earlier category must never replace the parts under the mouse.
pub(super) fn browse(
    mut local: Local<Browser>,
    mut state: ResMut<StudioState>,
    registry: Res<CreaturePartRegistry>,
    mut images: ResMut<Assets<Image>>,
) {
    use bevy::tasks::{block_on, poll_once, IoTaskPool};
    if let Some(job) = &mut local.job {
        let Some((index, category, number, result)) = block_on(poll_once(job)) else { return };
        local.index = index;
        local.job = None;
        if state.active_part_category == category && state.tools.parts_page == number && !state.tools.shelf.refresh {
            match result {
                Ok(page) => page.load(&mut state, &mut images),
                Err(e) => state.tools.notice = Some(e),
            }
        }
    }
    if state.tools.hidden
        || state.tools.gallery
        || state.active_tab != StudioTab::Sculpt
        || state.tools.shelf.game.is_some()
    {
        return;
    }
    if !state.tools.shelf.refresh && !registry.is_changed() {
        return;
    }
    state.tools.shelf.refresh = false;
    let category = state.active_part_category.clone();
    let number = state.tools.parts_page;
    let base = state.save_path.clone();
    let samples = state.tools.shelf.samples.clone();
    let registry = registry.clone();
    let mut index = std::mem::take(&mut local.index);
    local.job = Some(IoTaskPool::get().spawn(async move {
        let shelf = Shelf { samples, ..default() };
        let (stock_count, suppress) = stock_page_filter(&shelf, &registry, &category);
        let result = index.page(&base, number, None, &category, stock_count, &suppress);
        (index, category, number, result)
    }));
}

pub(super) fn remember(state: &mut StudioState, bp: &CreatureBlueprint, id: u32) {
    if let Some(a) = bp.attachments.iter().find(|a| a.id == id) {
        remember_item(state, PartBlueprint::selected(&a.part_id, bp, a));
    }
}

pub(super) fn remember_item(state: &mut StudioState, item: Result<PartBlueprint, ferracotta_core::BlueprintError>) {
    if state.tools.shelf.game.is_some() {
        return;
    }
    let result = item.map_err(|e| e.to_string()).and_then(|item| store(&state.save_path, &item));
    match result {
        Ok(_) => state.tools.shelf.refresh = true,
        Err(e) => state.tools.notice = Some(format!("Placed, but couldn't save a library copy • {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_outlive_undo_and_reopen_without_their_original_creature() {
        let dir = blender::Temp::new().unwrap();
        let base = dir.0.join("test.json");
        let mut bp = CreatureBlueprint::default();
        let a = bp.attachments.remove(0);
        let item = PartBlueprint::from_attachment("eye", &a).unwrap();
        let first = store(&base, &item).unwrap();
        assert_eq!(first, store(&base, &PartBlueprint::from_attachment("rename", &a).unwrap()).unwrap());
        assert_eq!(page(&base, 0, None).unwrap().tiles.len(), 1);
        for a in bp.attachments {
            store(&base, &PartBlueprint::from_attachment("part", &a).unwrap()).unwrap();
        }
        let eyes = Index::default().page(&base, 0, None, "Eyes", 0, &HashSet::new()).unwrap();
        assert_eq!(eyes.tiles.len(), 1);
        assert_eq!(eyes.tiles[0].0, first);
        assert!(Index::default()
            .page(&base, 0, None, label(PartCategory::Slime), 0, &HashSet::new())
            .unwrap()
            .tiles
            .is_empty());
        // Exercise pagination regardless of how many parts the mascot has.
        let mut variant = a.clone();
        for i in 0..PAGE_SIZE {
            variant.scale[0] = 0.51 + 0.035 * i as f32;
            store(&base, &PartBlueprint::from_attachment("scaled", &variant).unwrap()).unwrap();
        }
        let reopened = page(&base, 999, Some(&first)).unwrap();
        assert!(reopened.last >= 1);
        assert_eq!(page(&base, 0, None).unwrap().tiles.len(), PAGE_SIZE);
        let (_, saved, pixels) = reopened.tiles.iter().find(|tile| tile.0 == first).unwrap();
        assert_eq!(saved, &item);
        assert!(pixels.as_chunks::<4>().0.iter().any(|c| c[3] > 0));
        let mine = folder(&base).join(format!("{first}.fpart"));
        fs::write(&mine, b"keep").unwrap();
        assert!(store(&base, &item).is_err());
        assert_eq!(fs::read(mine).unwrap(), b"keep");
        assert_eq!(page(&base, 0, Some(&first)).unwrap().skipped, 1);
        for file in fs::read_dir(folder(&base)).unwrap().flatten() {
            fs::remove_file(file.path()).unwrap();
        }
        fs::remove_dir(folder(&base)).unwrap();
    }

    #[test]
    fn hides_whisker_smile_and_suppresses_legacy_scale_stock_duplicates() {
        let registry = CreaturePartRegistry::starter();
        let shelf = Shelf::default();
        let mouth_ids: Vec<_> = shelf
            .stock(&registry, "Mouths")
            .filter_map(|s| match s {
                Stock::Catalog(d) => Some(d.id.as_str()),
                Stock::Example(_, _) => None,
            })
            .collect();
        assert!(mouth_ids.contains(&"mouth-kit"));
        assert!(mouth_ids.contains(&"mouth-skipper"));
        assert!(!mouth_ids.contains(&"mouth-whisker"));

        let dir = blender::Temp::new().unwrap();
        let base = dir.0.join("test.json");
        let mut underbite = registry.catalog.get("mouth-underbite").unwrap().clone();
        underbite.default_scale = [1.0; 3];
        store(&base, &PartBlueprint::from_descriptor(&underbite).unwrap()).unwrap();
        let whisker = registry.catalog.get("mouth-whisker").unwrap();
        store(&base, &PartBlueprint::from_descriptor(whisker).unwrap()).unwrap();

        let (stock_count, suppress) = stock_page_filter(&shelf, &registry, "Mouths");
        assert_eq!(stock_count, mouth_ids.len());
        let page = Index::default().page(&base, 0, None, "Mouths", stock_count, &suppress).unwrap();
        assert!(page.tiles.is_empty(), "expected no duplicate mouth tiles, got {}", page.tiles.len());

        for file in fs::read_dir(folder(&base)).unwrap().flatten() {
            fs::remove_file(file.path()).unwrap();
        }
        fs::remove_dir(folder(&base)).unwrap();
    }
}

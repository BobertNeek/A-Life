//! The library owns its recipes. Neither removing a part nor undoing an
//! import can delete an entry. Only the visible page needs meshes in RAM.
use super::*;
use ferracotta_core::{PartBlueprint, PartCategory, PartDescriptor};
use std::{collections::HashSet, fs, io, path::Path};

pub(super) const CATEGORY: &str = "My Parts";
const PAGE_SIZE: usize = 6;

pub(super) struct Tile {
    pub key: String,
    pub item: PartBlueprint,
    pub icon: Handle<Image>,
}

#[derive(Default)]
pub(super) struct Shelf {
    pub filter: Option<PartCategory>,
    pub tiles: Vec<Tile>,
    pub last: usize,
    pub refresh: bool,
}

impl Shelf {
    pub fn item(&self, id: &str) -> Option<&PartBlueprint> {
        self.tiles.iter().find(|t| t.key == id).map(|t| &t.item)
    }

    pub fn descriptor(&self, registry: &CreaturePartRegistry, id: &str) -> Option<PartDescriptor> {
        self.item(id).map(|item| item.descriptor(&item.part.part_id)).or_else(|| registry.catalog.get(id).cloned())
    }
}

pub(super) struct Page {
    filter: Option<PartCategory>,
    pub number: usize,
    pub last: usize,
    pub skipped: usize,
    tiles: Vec<(String, PartBlueprint, Vec<u8>)>,
}

impl Page {
    pub fn load(self, state: &mut StudioState, images: &mut Assets<Image>) {
        let t = &mut state.tools;
        // Ignore a slow disk reply if a later click changed the filter.
        if self.filter != t.shelf.filter {
            return;
        }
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
    let item: PartBlueprint = serde_json::from_slice(&files::read_bytes(path)?).map_err(|e| e.to_string())?;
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

pub(super) fn page(
    base: &Path,
    number: usize,
    focus: Option<&str>,
    filter: Option<PartCategory>,
) -> Result<Page, String> {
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
    let mut skipped = 0;
    if let Some(category) = filter {
        // Only keep file paths between passes. A shelf of imported meshes
        // can be much larger than the memory budget for six thumbnails.
        paths.retain(|(_, path)| match read(path) {
            Ok(item) => item.category() == category,
            Err(_) => {
                skipped += 1;
                false
            }
        });
    }
    paths.sort_by(|a, b| b.cmp(a));
    let last = paths.len().saturating_sub(1) / PAGE_SIZE;
    let number = focus
        .and_then(|key| paths.iter().position(|(_, p)| p.file_stem().and_then(|s| s.to_str()) == Some(key)))
        .map(|i| i / PAGE_SIZE)
        .unwrap_or(number)
        .min(last);
    let mut tiles = vec![];
    for (_, path) in paths.into_iter().skip(number * PAGE_SIZE).take(PAGE_SIZE) {
        match read(&path) {
            Ok(item) => {
                let key = item.key();
                let pixels = thumbnail::recipe(&item, 128);
                tiles.push((key, item, pixels));
            }
            Err(_) => skipped += 1,
        }
    }
    Ok(Page { number, last, skipped, tiles, filter })
}

pub(super) fn remember(state: &mut StudioState, bp: &CreatureBlueprint, id: u32) {
    if let Some(a) = bp.attachments.iter().find(|a| a.id == id) {
        remember_item(state, PartBlueprint::selected(&a.part_id, bp, a));
    }
}

pub(super) fn remember_item(state: &mut StudioState, item: Result<PartBlueprint, ferracotta_core::BlueprintError>) {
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
        assert_eq!(page(&base, 0, None, None).unwrap().tiles.len(), 1);
        for a in bp.attachments {
            store(&base, &PartBlueprint::from_attachment("part", &a).unwrap()).unwrap();
        }
        let eyes = page(&base, 0, None, Some(PartCategory::Eyes)).unwrap();
        assert_eq!(eyes.tiles.len(), 1);
        assert_eq!(eyes.tiles[0].0, first);
        assert!(page(&base, 0, None, Some(PartCategory::Slime)).unwrap().tiles.is_empty());
        let reopened = page(&base, 999, Some(&first), None).unwrap();
        assert_eq!(reopened.last, 1);
        let (_, saved, pixels) = reopened.tiles.iter().find(|tile| tile.0 == first).unwrap();
        assert_eq!(saved, &item);
        assert!(pixels.as_chunks::<4>().0.iter().any(|c| c[3] > 0));
        let mine = folder(&base).join(format!("{first}.fpart"));
        fs::write(&mine, b"keep").unwrap();
        assert!(store(&base, &item).is_err());
        assert_eq!(fs::read(mine).unwrap(), b"keep");
        assert_eq!(page(&base, 0, Some(&first), None).unwrap().skipped, 1);
        for file in fs::read_dir(folder(&base)).unwrap().flatten() {
            fs::remove_file(file.path()).unwrap();
        }
        fs::remove_dir(folder(&base)).unwrap();
    }
}

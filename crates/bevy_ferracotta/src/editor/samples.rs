//! Build reusable recipes from an editable creature without a file dialog or a running app.
use super::{thumbnail, ui, PartLibrary, StudioState};
use bevy::{
    prelude::*,
    tasks::{block_on, poll_once, AsyncComputeTaskPool, Task},
};
use ferracotta_core::{CreatureBlueprint, PartBlueprint, PartCatalog, PartCategory, PartTag, SymmetryMode};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

/// One recipe per attachment plus a separate torso. A single bilateral
/// attachment keeps its pairing. Detached surface regions no longer depend
/// on the imported cage. Only the supplied form is extracted.
pub fn creature_parts(bp: &CreatureBlueprint) -> Result<Vec<PartBlueprint>, String> {
    bp.validate().map_err(|e| e.to_string())?;
    let catalog = PartCatalog::starter_library();
    let mut items = Vec::with_capacity(bp.attachments.len() + 1);
    for a in &bp.attachments {
        let title = catalog.get(&a.part_id).map_or(&a.part_id, |d| &d.display_name);
        let label = format!("{} {title}", bp.name);
        let mut part = PartBlueprint::selected(&label, bp, a).map_err(|e| e.to_string())?;
        if part.part.design.tag.is_none() {
            let mut tag = PartTag::new(&part.name, part.category());
            tag.paired = part.part.symmetry == SymmetryMode::BilateralX;
            // Retain centerline parts as well as bilateral and single ones.
            part.part.design.tag = Some(tag);
        }
        part.validate().map_err(|e| e.to_string())?;
        items.push(part);
    }
    let label = format!("{} torso", bp.name);
    let mut body = if !bp.design.regions.is_empty() {
        let mesh = bp.design.extract(None).map_err(|e| e.to_string())?;
        PartBlueprint::from_mesh(&label, mesh)
    } else {
        PartBlueprint::from_body(bp)
    }
    .map_err(|e| e.to_string())?;
    body.set_tag(PartTag::new(&label, PartCategory::Body)).map_err(|e| e.to_string())?;
    items.push(body);
    Ok(items)
}

type Recipes = BTreeMap<String, PartBlueprint>;

/// Optional, read-only examples for a standalone editor. The desktop app
/// supplies its own cards. A game may leave this resource out entirely.
#[derive(Resource, Clone)]
pub struct StudioSamples {
    cards: &'static [(&'static str, &'static [u8])],
    pack: Option<&'static [u8]>,
    curated_only: bool,
    recipes: Arc<OnceLock<Result<Recipes, String>>>,
}

impl StudioSamples {
    /// Each entry pairs a stable starter ID with a self-contained PNG card.
    pub fn new(cards: &'static [(&'static str, &'static [u8])]) -> Self {
        Self { cards, pack: None, curated_only: false, recipes: default() }
    }

    /// Append loose parts without inventing a starter creature. The JSON
    /// object maps stable IDs to the contents of validated .fpart files.
    /// The tray and programmatic edits address each one as `sample-<id>`.
    pub fn with_part_pack(self, pack: &'static [u8]) -> Self {
        Self { pack: Some(pack), recipes: default(), ..self }
    }

    /// Use only the curated JSON part pack for the tray instead of extracting
    /// every raw attachment and torso from the starter cards.
    pub fn with_curated_part_pack(self, pack: &'static [u8]) -> Self {
        Self { pack: Some(pack), curated_only: true, recipes: default(), ..self }
    }

    pub fn is_curated_only(&self) -> bool {
        self.curated_only
    }

    pub fn ids(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.cards.iter().map(|&(key, _)| key)
    }

    pub fn open(&self, id: &str) -> Result<CreatureBlueprint, String> {
        let (_, bytes) =
            self.cards.iter().find(|(key, _)| *key == id).ok_or_else(|| format!("Unknown example '{id}'"))?;
        crate::document::decode_card(bytes)
    }

    /// Stable IDs are shared by the tray, the command line and edit programs.
    pub fn parts(&self) -> Result<&BTreeMap<String, PartBlueprint>, String> {
        self.recipes
            .get_or_init(|| {
                let mut parts = BTreeMap::new();
                if let Some(pack) = self.pack {
                    for (id, item) in serde_json::from_slice::<Recipes>(pack).map_err(|e| e.to_string())? {
                        if id.is_empty()
                            || !id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                        {
                            return Err(format!("Invalid sample ID '{id}'"));
                        }
                        item.validate().map_err(|e| format!("Invalid part '{id}' • {e}"))?;
                        parts.insert(format!("sample-{id}"), item);
                    }
                }
                if !self.curated_only {
                    for id in self.ids() {
                        for recipe in creature_parts(&self.open(id)?)? {
                            let key = format!("sample-{}", recipe.name.to_lowercase().replace(' ', "-"));
                            if parts.insert(key.clone(), recipe).is_some() {
                                return Err(format!("Duplicate example part '{key}'"));
                            }
                        }
                    }
                }
                Ok(parts)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    pub fn resolve(&self, id: &str, library: &PartLibrary) -> Result<PartBlueprint, String> {
        if id.starts_with("sample-") {
            return self.parts()?.get(id).cloned().ok_or_else(|| format!("Unknown example part '{id}'"));
        }
        library.open(id)
    }
}

pub(super) struct Example {
    pub id: &'static str,
    pub name: String,
    pub icon: Handle<Image>,
}

struct Portrait {
    id: &'static str,
    name: String,
    rgba: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Previews {
    started: bool,
    task: Option<Task<Result<Vec<Portrait>, String>>>,
}

/// Decode examples off the UI thread. Merely browsing them never writes
/// any files or changes the user's personal library.
pub(super) fn prepare(
    source: Option<Res<StudioSamples>>,
    mut previews: Local<Previews>,
    mut state: ResMut<StudioState>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(source) = source else { return };
    if !previews.started {
        previews.started = true;
        let samples = source.clone();
        previews.task = Some(AsyncComputeTaskPool::get().spawn(async move {
            samples.parts()?;
            samples
                .ids()
                .map(|id| {
                    let bp = samples.open(id)?;
                    let rgba = thumbnail::portrait(&bp, 160, None);
                    Ok(Portrait { id, name: bp.name, rgba })
                })
                .collect()
        }));
    }
    let Some(task) = &mut previews.task else { return };
    let Some(result) = block_on(poll_once(task)) else { return };
    previews.task = None;
    match result {
        Ok(rows) => {
            state.tools.shelf.samples = Some(source.clone());
            state.tools.shelf.refresh = true;
            state.tools.shelf.examples = rows
                .into_iter()
                .map(|p| Example { id: p.id, name: p.name, icon: images.add(ui::image(160, 160, p.rgba)) })
                .collect();
        }
        Err(e) => state.tools.notice = Some(format!("Could not load examples • {e}")),
    }
}

//! Native file dialogs and bounded card IO. A card is an ordinary RGBA PNG
//! with one compressed UTF-8 record before IDAT. No files are referenced by
//! the record, including for converted Blender meshes.
use super::*;
use bevy::{
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    tasks::{block_on, poll_once, IoTaskPool, Task},
    window::FileDragAndDrop,
};
use std::{
    fs,
    io::{self, Cursor, Read, Write},
    path::Path,
};
use tools::FileAction;

const RECORD: &str = "Ferracotta.Blueprint";
const LEGACY_RECORD: &str = "CreatureForge.Blueprint";

fn is_blueprint(keyword: &str) -> bool {
    matches!(keyword, RECORD | LEGACY_RECORD)
}
const LIMIT: usize = 128 * 1024 * 1024;
const RES: usize = 384;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn document(bp: &CreatureBlueprint) -> Result<String, String> {
    bp.validate().map_err(err)?;
    let text = serde_json::to_string(bp).map_err(err)?;
    if text.len() > LIMIT {
        return Err("Blueprint exceeds the 128 MiB card limit".into());
    }
    Ok(text)
}

/// Encode all forms supplied by the caller, including embedded meshes.
pub fn encode_card(bp: &CreatureBlueprint) -> Result<Vec<u8>, String> {
    encode_card_with_theme(bp, &StudioTheme::default())
}

/// Only the preview uses the studio palette. Its embedded document is identical.
pub fn encode_card_with_theme(bp: &CreatureBlueprint, style: &StudioTheme) -> Result<Vec<u8>, String> {
    let mut chunk = png::text_metadata::ITXtChunk::new(RECORD, document(bp)?);
    chunk.compressed = true;
    let rgba = thumbnail::portrait(bp, RES, Some(style));
    let mut data = Vec::new();
    let mut enc = png::Encoder::new(&mut data, RES as u32, RES as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(err)?;
    writer.write_text_chunk(&chunk).map_err(err)?;
    writer.write_image_data(&rgba).map_err(err)?;
    writer.finish().map_err(err)?;
    if data.len() > LIMIT {
        return Err("Card exceeds 128 MiB".into());
    }
    Ok(data)
}

fn read_png(data: &[u8]) -> Result<png::Reader<Cursor<&[u8]>>, String> {
    if data.len() > LIMIT {
        return Err("Card too large".into());
    }
    let reader =
        png::Decoder::new_with_limits(Cursor::new(data), png::Limits { bytes: LIMIT }).read_info().map_err(err)?;
    let info = reader.info();
    if info.width > 4096
        || info.height > 4096
        || info.utf8_text.iter().filter(|t| is_blueprint(&t.keyword)).count() != 1
    {
        return Err("Expected a Ferracotta creature card".into());
    }
    Ok(reader)
}

/// Decode and validate both the visible PNG and the blueprint. Limits apply
/// to the compressed file, pixel dimensions and decompressed record.
pub fn decode_card(data: &[u8]) -> Result<CreatureBlueprint, String> {
    let mut reader = read_png(data)?;
    let mut record =
        reader.info().utf8_text.iter().find(|t| is_blueprint(&t.keyword)).ok_or("No creature data")?.clone();
    record.decompress_text_with_limit(LIMIT).map_err(err)?;
    let text = record.get_text().map_err(err)?;
    let n = reader.output_buffer_size().filter(|&n| n <= LIMIT).ok_or("Image too large")?;
    reader.next_frame(&mut vec![0; n]).map_err(err)?;
    reader.finish().map_err(err)?;
    CreatureBlueprint::from_json(&text).map_err(err)
}

pub(super) fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let f = fs::File::open(path).map_err(err)?;
    if !f.metadata().map_err(err)?.is_file() {
        return Err("Expected a regular file".into());
    }
    f.take((LIMIT + 1) as u64).read_to_end(&mut bytes).map_err(err)?;
    if bytes.len() > LIMIT {
        return Err("File exceeds 128 MiB".into());
    }
    Ok(bytes)
}
pub(super) fn ext(path: &Path) -> String {
    path.extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase()
}

/// Load a local JSON document, creature card, or trusted Blender-compatible model.
pub fn read(path: &Path) -> Result<CreatureBlueprint, String> {
    match ext(path).as_str() {
        "json" => CreatureBlueprint::from_json(std::str::from_utf8(&read_bytes(path)?).map_err(err)?).map_err(err),
        "png" => decode_card(&read_bytes(path)?),
        "blend" | "glb" | "gltf" | "obj" | "fbx" => super::blender::convert(path),
        _ => Err("Choose a Ferracotta JSON, PNG creature card or Blender model".into()),
    }
}

/// Write an editable JSON/PNG document or a rigged GLB/Blender scene. An
/// existing destination is replaced only after encoding succeeds. Call on
/// an I/O worker when exporting from a running application.
pub fn write(bp: &CreatureBlueprint, path: &Path) -> Result<(), String> {
    write_with_theme(bp, path, &StudioTheme::default())
}

/// Use a custom background when writing a card. Other formats ignore the theme.
pub fn write_with_theme(bp: &CreatureBlueprint, path: &Path, style: &StudioTheme) -> Result<(), String> {
    let bytes = match ext(path).as_str() {
        "json" => document(bp)?.into_bytes(),
        "png" => encode_card_with_theme(bp, style)?,
        "blend" => return blender::export_blend(bp, path),
        "glb" => ferracotta_core::export_glb(bp)?,
        _ => return Err("Choose a JSON, PNG, GLB or Blender destination".into()),
    };
    persist(path, &bytes)
}

pub(super) fn persist(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let key = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(err)?.as_nanos();
    let tmp = path.with_file_name(format!(".ferracotta-{}-{key}.tmp", std::process::id()));
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(&tmp).map_err(err)?;
    let result = f.write_all(bytes).and_then(|_| f.sync_all());
    drop(f);
    if let Err(e) = result.and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(err(e));
    }
    Ok(())
}

pub(super) struct Entry {
    pub title: String,
    pub path: PathBuf,
    pub icon: Handle<Image>,
}
struct Preview {
    title: String,
    path: PathBuf,
    rgba: Vec<u8>,
}

fn sculptiary_folder(base: &Path) -> PathBuf {
    base.with_file_name("Sculptiary")
}
fn list(base: &Path) -> Result<(Vec<Preview>, usize), String> {
    // Legacy galleries stay in place. Studio only writes to Sculptiary.
    let mut dirs = vec![sculptiary_folder(base), base.with_file_name("creature_gallery")];
    if let Some(parent) = base.parent().filter(|p| p.ends_with("Ferracotta")) {
        dirs.push(parent.with_file_name("Creature Forge").join("creature_gallery"));
    }
    let mut files = Vec::new();
    let mut skipped = 0;
    for (i, dir) in dirs.into_iter().enumerate() {
        let contents = match fs::read_dir(dir) {
            Ok(contents) => contents,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) if i > 0 => {
                skipped += 1;
                continue;
            }
            Err(e) => return Err(err(e)),
        };
        for item in contents.flatten() {
            if item.file_type().is_ok_and(|t| t.is_file()) && ext(&item.path()) == "png" {
                files.push((item.metadata().and_then(|m| m.modified()).ok(), item.path()));
            }
        }
    }
    files.sort_by(|a, b| b.cmp(a));
    let mut cards = Vec::new();
    for (_, path) in files {
        // Decode only the image. Opening the selected card verifies the blueprint.
        let get = || -> Result<Preview, String> {
            let bytes = read_bytes(&path)?;
            let mut reader = read_png(&bytes)?;
            let info = reader.info();
            if info.width != RES as u32
                || info.height != RES as u32
                || info.color_type != png::ColorType::Rgba
                || info.bit_depth != png::BitDepth::Eight
            {
                return Err("Preview requires a native card".into());
            }
            let mut image = vec![0; RES * RES * 4];
            reader.next_frame(&mut image).map_err(err)?;
            let rgba = image
                .as_chunks::<{ RES * 4 }>()
                .0
                .iter()
                .step_by(3)
                .flat_map(|row| row.as_chunks::<4>().0.iter().step_by(3).flatten().copied())
                .collect();
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let title = stem
                .rsplit_once('_')
                .filter(|(_, id)| id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()))
                .map_or(stem.as_ref(), |(name, _)| name)
                .replace('_', " ");
            Ok(Preview { title, path, rgba })
        };
        match get() {
            Ok(p) => cards.push(p),
            Err(_) => skipped += 1,
        }
    }
    Ok((cards, skipped))
}

enum Outcome {
    Prompt(PathBuf),
    Review(Box<blender::ImportDraft>, Option<usize>),
    Program([u8; 32], Box<ferracotta_core::edit::Edited>),
    Shelf(library::Page, Option<(String, bool)>),
    Open(Box<CreatureBlueprint>, Option<usize>),
    Wrote(PathBuf, bool),
    Gallery(Vec<Preview>, usize),
    Photo(PathBuf),
    Cancelled,
}

#[derive(Resource, Default)]
pub(super) struct Io {
    task: Option<Task<Result<Outcome, String>>>,
    review_parent: Option<usize>,
    photo: Option<(PathBuf, u8)>,
}

pub(super) use ferracotta_core::STARTERS;

pub(super) fn starter(i: usize) -> CreatureBlueprint {
    STARTERS[i].build()
}

fn safe_name(s: &str) -> String {
    let mut name =
        s.chars().take(48).map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>();
    if name.is_empty() {
        name.push_str("Creature");
    }
    name
}

pub(super) fn stash(base: &Path, bp: &CreatureBlueprint, style: &StudioTheme) -> Result<PathBuf, String> {
    let folder = sculptiary_folder(base);
    fs::create_dir_all(&folder).map_err(err)?;
    let name = format!("{}_{}.png", safe_name(&bp.name), &bp.digest_hex()[..16]);
    let path = folder.join(name);
    if path.try_exists().map_err(err)? {
        if read(&path)? != *bp {
            return Err("Sculptiary contains another card with that filename".into());
        }
    } else {
        persist(&path, &encode_card_with_theme(bp, style)?)?;
    }
    Ok(path)
}

fn shelf_item(base: &Path, item: &ferracotta_core::PartBlueprint, place: bool) -> Result<Outcome, String> {
    show_item(base, library::store(base, item)?, place)
}

fn show_item(base: &Path, key: String, place: bool) -> Result<Outcome, String> {
    let page = library::page(base, 0, Some(&key), None)?;
    Ok(Outcome::Shelf(page, Some((key, place))))
}

fn open_input(
    path: &Path,
    base: &Path,
    parent: Option<usize>,
    action: FileAction,
    bp: &CreatureBlueprint,
) -> Result<Outcome, String> {
    let ext = ext(path);
    let model = matches!(ext.as_str(), "blend" | "glb" | "gltf" | "obj" | "fbx");
    if ext == "fedit" {
        if parent.is_some() {
            return Err("Choose a creature as the parent".into());
        }
        let lib = PartLibrary::new(base.parent().unwrap_or_else(|| Path::new(".")));
        let mut data = Vec::new();
        fs::File::open(path)
            .map_err(err)?
            .take(ferracotta_core::edit::MAX_PROGRAM_BYTES as u64 + 1)
            .read_to_end(&mut data)
            .map_err(err)?;
        let change = ferracotta_core::edit::apply(bp, &data, |key| lib.open(key)).map_err(err)?;
        return Ok(Outcome::Program(bp.digest(), Box::new(change)));
    }
    if ext == "fpart" {
        return shelf_item(base, &library::read(path)?, true);
    }
    if model {
        if !matches!(action, FileAction::AsPart | FileAction::AsCreature) && parent.is_none() {
            return Ok(Outcome::Prompt(path.to_owned()));
        }
        let mode = if action == FileAction::AsPart {
            ferracotta_core::ImportMode::Part
        } else {
            ferracotta_core::ImportMode::Creature
        };
        return Ok(Outcome::Review(Box::new(blender::ImportDraft::read(path, mode)?), parent));
    }
    let bp = Box::new(read(path)?);
    library::collect(base, &bp)?;
    Ok(Outcome::Open(bp, parent))
}

async fn request(
    action: FileAction,
    path: Option<PathBuf>,
    base: PathBuf,
    bp: CreatureBlueprint,
    parent: Option<usize>,
    style: StudioTheme,
) -> Result<Outcome, String> {
    use FileAction::*;
    if let Some(p) = path {
        return open_input(&p, &base, parent, action, &bp);
    }
    match action {
        Choose(i) if i < STARTERS.len() => Ok(Outcome::Open(Box::new(starter(i)), parent)),
        Choose(_) => Err("Sculptiary entry no longer available".into()),
        Stash => Ok(Outcome::Wrote(stash(&base, &bp, &style)?, true)),
        AsPart | AsCreature => Err("Select a model before converting".into()),
        SavePart(selected) => {
            use ferracotta_core::PartBlueprint;
            let item = if let Some(id) = selected {
                let a = bp.attachments.iter().find(|a| a.id == id).ok_or("Select a part to keep")?;
                PartBlueprint::selected(&format!("{} • {}", bp.name, a.part_id), &bp, a)
            } else {
                PartBlueprint::from_body(&bp)
            }
            .map_err(err)?;
            shelf_item(&base, &item, false)
        }
        Open | Blend => {
            let file = rfd::AsyncFileDialog::new();
            let file = if action == Blend {
                file.add_filter("Blender model", &["blend", "glb", "gltf", "obj", "fbx"])
            } else {
                file.add_filter("Ferracotta", &["json", "png", "fpart", "fedit", "blend", "glb", "gltf", "obj", "fbx"])
            };
            let Some(file) = file.pick_file().await else { return Ok(Outcome::Cancelled) };
            open_input(file.path(), &base, parent, action, &bp)
        }
        Save | Card | Photo | Glb | ExportBlend => {
            let suffix = match action {
                Save => "json",
                Glb => "glb",
                ExportBlend => "blend",
                _ => "png",
            };
            let dialog = rfd::AsyncFileDialog::new().add_filter("Ferracotta", &[suffix]).set_file_name(format!(
                "{}.{}",
                safe_name(&bp.name),
                suffix
            ));
            let Some(file) = dialog.save_file().await else { return Ok(Outcome::Cancelled) };
            let mut path = file.path().to_owned();
            if path.extension().is_none() {
                path.set_extension(suffix);
                if path.exists() {
                    return Err("Choose an unused filename or specify the extension".into());
                }
            }
            if ext(&path) != suffix {
                return Err(format!("Expected a .{suffix} filename"));
            }
            if action == Photo {
                return Ok(Outcome::Photo(path));
            }
            write_with_theme(&bp, &path, &style)?;
            Ok(Outcome::Wrote(path, false))
        }
    }
}

fn capture(path: PathBuf) -> impl FnMut(On<ScreenshotCaptured>, ResMut<StudioState>) {
    move |shot, state| {
        let mut state = state;
        let result = (|| -> Result<(), String> {
            let pixels = shot.image.clone().try_into_dynamic().map_err(err)?.to_rgb8();
            let mut bytes = Vec::new();
            let mut enc = png::Encoder::new(&mut bytes, pixels.width(), pixels.height());
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().map_err(err)?;
            writer.write_image_data(&pixels).map_err(err)?;
            writer.finish().map_err(err)?;
            persist(&path, &bytes)
        })();
        state.tools.hidden = false;
        state.tools.notice = Some(match result {
            Ok(_) => format!("Photo saved • {}", path.display()),
            Err(e) => e,
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update(
    mut commands: Commands,
    mut io: ResMut<Io>,
    mut review: ResMut<ImportReview>,
    style: Res<StudioTheme>,
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut history: ResMut<StudioHistory>,
    mut drag: MessageReader<FileDragAndDrop>,
    mut images: ResMut<Assets<Image>>,
    mut subject: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok((mut bp, mut driver)) = subject.single_mut() else { return };
    let style = *style;
    for event in drag.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = event {
            state.queue_open(path_buf.clone());
        }
    }
    if let Some((_, frames)) = &mut io.photo {
        if *frames > 0 {
            *frames -= 1;
            return;
        }
        let (path, _) = io.photo.take().unwrap();
        commands.spawn(Screenshot::primary_window()).observe(capture(path));
        return;
    }
    if state.tools.hidden {
        return;
    }
    if review.active() && io.task.is_none() {
        if let Some((draft, plan)) = review.take_request() {
            let parent = io.review_parent.take();
            let base = state.save_path.clone();
            io.task = Some(IoTaskPool::get().spawn(async move {
                let lib = PartLibrary::new(base.parent().unwrap_or_else(|| Path::new("."))).with_theme(style);
                match lib.commit_import(&draft, &plan)? {
                    blender::Imported::Part(item) => show_item(&base, item.key(), true),
                    blender::Imported::Creature(bp) => Ok(Outcome::Open(bp, parent)),
                }
            }));
            io.review_parent = parent;
        }
        return;
    }
    if let Some(job) = io.task.as_mut() {
        let Some(result) = block_on(poll_once(job)) else { return };
        io.task = None;
        if review.active() {
            if let Err(error) = result {
                review.finish(Some(error));
                return;
            }
            review.finish(None);
            io.review_parent = None;
        }
        match result {
            Ok(Outcome::Review(draft, parent)) => {
                state.cancel_gesture();
                state.placing_part_id = None;
                state.tools.gallery = false;
                state.tools.over_ui = true;
                state.tools.notice = None;
                io.review_parent = parent;
                if let Err(e) = review.open(*draft, None) {
                    state.tools.notice = Some(e);
                }
                return;
            }
            Ok(Outcome::Program(expected, change)) => {
                let mut snapshot = bank.clone();
                snapshot.store_current(&bp.blueprint);
                if snapshot.pack_for_save().digest() != expected {
                    state.tools.notice = Some("Creature changed during import • Drop the edit again".into());
                    return;
                }
                state.cancel_gesture();
                history.sync(&bank);
                history.push(bp.blueprint.clone());
                bank.load_from_blueprint(change.blueprint);
                bank.active_form = change.form;
                history.sync(&bank);
                bp.blueprint = bank.get_form(change.form);
                bp.mark_dirty();
                state.selected_attachment = None;
                state.selected_node = None;
                state.placing_part_id = None;
                state.hover_snap = None;
                state.active_tab = StudioTab::Sculpt;
                state.tools.gallery = false;
                state.tools.frame = true;
                state.tools.notice = Some("Applied edits • Ctrl Z to undo the entire file".into());
                for item in change.parts {
                    library::remember_item(&mut state, Ok(item));
                }
            }
            Ok(Outcome::Prompt(path)) => {
                state.cancel_gesture();
                state.placing_part_id = None;
                state.tools.gallery = false;
                state.tools.parent = None;
                state.tools.import = Some(path);
                state.tools.over_ui = true;
            }
            Ok(Outcome::Shelf(page, focus)) => {
                if let Some((key, place)) = focus {
                    state.cancel_gesture();
                    state.active_tab = StudioTab::Sculpt;
                    state.tools.gallery = false;
                    state.tools.parent = None;
                    state.tools.edit = Tool::Move;
                    state.active_part_category = library::CATEGORY.into();
                    state.tools.shelf.filter = None;
                    state.tools.shelf.refresh = false;
                    state.placing_part_id = place.then_some(key);
                    state.tools.notice = Some(
                        if place {
                            "In My Parts • Click a surface to place, or right-click to cancel"
                        } else {
                            "Saved to My Parts • Drag the tile to reuse"
                        }
                        .into(),
                    );
                }
                if state.active_part_category == library::CATEGORY {
                    page.load(&mut state, &mut images);
                }
            }
            Ok(Outcome::Open(bp, Some(slot))) => {
                let image = ui::image(128, 128, thumbnail::portrait(&bp, 128, None));
                state.tools.parents[slot] = Some(*bp);
                state.tools.parent_icons[slot] = Some(images.add(image));
                state.tools.parent = None;
            }
            Ok(Outcome::Open(data, None)) => {
                state.cancel_gesture();
                history.sync(&bank);
                history.push(bp.blueprint.clone());
                bank.load_from_blueprint(*data);
                history.sync(&bank);
                bp.blueprint = bank.female.clone();
                bp.mark_dirty();
                *driver = CreatureAnimationDriver::default();
                state.active_tab = StudioTab::Sculpt;
                state.selected_node = None;
                state.selected_attachment = None;
                state.placing_part_id = None;
                state.hover_snap = None;
                state.tools.frame = true;
                state.tools.refresh_gallery = true;
                state.tools.shelf.refresh = true;
                state.tools.gallery = false;
                state.tools.edit = Tool::Move;
                state.tools.notice = Some(format!("Opened {}", bp.blueprint.name));
            }
            Ok(Outcome::Wrote(path, stash)) => {
                state.tools.notice = Some(format!("Saved {}", path.file_name().unwrap_or_default().to_string_lossy()));
                if stash {
                    state.tools.page = 0;
                    state.tools.refresh_gallery = true;
                }
            }
            Ok(Outcome::Gallery(cards, skipped)) => {
                state.tools.page = state.tools.page.min(cards.len().saturating_sub(1) / 10);
                state.tools.cards = cards
                    .into_iter()
                    .map(|p| Entry { title: p.title, path: p.path, icon: images.add(ui::image(128, 128, p.rgba)) })
                    .collect();
                if skipped > 0 {
                    state.tools.notice = Some(format!("Skipped {skipped} unreadable previews"))
                }
            }
            Ok(Outcome::Photo(path)) => {
                state.tools.hidden = true;
                io.photo = Some((path, 2));
                return;
            }
            Ok(Outcome::Cancelled) => {}
            Err(e) => {
                state.tools.notice =
                    Some(format!("Couldn’t complete request • {}", e.chars().take(180).collect::<String>()))
            }
        }
    }
    let base = state.save_path.clone();
    let deciding = state.tools.import.is_some();
    if deciding && !matches!(state.tools.pending, Some(FileAction::AsCreature | FileAction::AsPart)) {
        return;
    }
    let drop = if deciding {
        state.tools.import.take()
    } else if state.tools.pending.is_none() {
        state.tools.inputs.pop_front()
    } else {
        None
    };
    let next = state.tools.pending.take().or_else(|| drop.as_ref().map(|_| FileAction::Open));
    if let Some(action) = next {
        let path = match action {
            FileAction::Choose(i) if i >= STARTERS.len() => {
                state.tools.cards.get(i - STARTERS.len()).map(|p| p.path.clone())
            }
            _ => drop,
        };
        let mut snapshot = bank.clone();
        snapshot.store_current(&bp.blueprint);
        let parent = if matches!(action, FileAction::Choose(_) | FileAction::Open | FileAction::Blend) {
            state.tools.parent
        } else {
            None
        };
        if matches!(action, FileAction::AsCreature | FileAction::AsPart) {
            state.tools.notice = Some("Converting the model in Blender…".into());
        }
        let export = matches!(action, FileAction::Glb | FileAction::ExportBlend);
        let document = if matches!(action, FileAction::Save | FileAction::Stash | FileAction::Card | FileAction::Open) {
            snapshot.pack_for_save()
        } else {
            bp.blueprint.clone()
        };
        if export {
            state.tools.notice = Some("Preparing the selected form and its skeleton…".into());
        }
        io.task = Some(IoTaskPool::get().spawn(request(action, path, base, document, parent, style)));
    } else if state.active_part_category == library::CATEGORY && state.tools.shelf.refresh && !state.tools.gallery {
        state.tools.shelf.refresh = false;
        let page = state.tools.parts_page;
        let filter = state.tools.shelf.filter;
        io.task = Some(
            IoTaskPool::get().spawn(async move { Ok(Outcome::Shelf(library::page(&base, page, None, filter)?, None)) }),
        );
    } else if state.tools.gallery && state.tools.refresh_gallery {
        state.tools.refresh_gallery = false;
        io.task = Some(IoTaskPool::get().spawn(async move {
            let (items, skipped) = list(&base)?;
            Ok(Outcome::Gallery(items, skipped))
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dropped_edit_is_one_undo_and_cannot_overwrite_an_intervening_change() {
        use bevy::ecs::system::RunSystemOnce;
        for intervene in [false, true] {
            let (mut app, win, actor, _) = super::super::tests::pointer_fixture();
            let w = app.world_mut();
            w.init_resource::<Assets<Image>>();
            w.init_resource::<Messages<FileDragAndDrop>>();
            let path = w.resource::<StudioState>().save_path.with_extension("fedit");
            let old = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
            fs::write(
                &path,
                br#"{"version":1,"operations":[{"op":"rename","name":"Foundry"},{"op":"coat","iris":[43,55,88]}]}"#,
            )
            .unwrap();
            w.write_message(FileDragAndDrop::DroppedFile { window: win, path_buf: path.clone() });
            w.run_system_once(update).unwrap();
            w.resource_mut::<Messages<FileDragAndDrop>>().clear();
            if intervene {
                w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name = "Edited".into();
            }
            let start = std::time::Instant::now();
            while w.resource::<Io>().task.is_some() {
                w.run_system_once(update).unwrap();
                assert!(start.elapsed().as_secs() < 10);
                std::thread::yield_now();
            }
            fs::remove_file(path).unwrap();
            let after = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
            let mut history = w.resource_mut::<StudioHistory>();
            if intervene {
                assert_eq!(after.name, "Edited");
                assert_eq!(after.coat, old.coat);
                assert!(history.undo_stack.is_empty());
            } else {
                assert_eq!(after.name, "Foundry");
                assert_eq!(after.coat.iris_rgb, [43, 55, 88]);
                assert_eq!(history.undo_stack.len(), 1);
                assert_eq!(history.undo(after).unwrap(), old);
            }
        }
    }

    #[test]
    fn unicode_five_form_cards_reject_truncation_and_round_trip() {
        let mut bp = CreatureBlueprint::preset_biped();
        bp.name = "Mérida 🐾".into();
        bp.auto_generate_variants();
        bp.variants.as_mut().unwrap().elder.coat.iris_rgb = [1, 182, 47];
        let bytes = encode_card(&bp).unwrap();
        assert_eq!(decode_card(&bytes).unwrap(), bp);
        let neutral = encode_card_with_theme(&bp, &StudioTheme::neutral()).unwrap();
        assert_ne!(bytes, neutral);
        assert_eq!(decode_card(&neutral).unwrap(), bp);
        assert!(decode_card(&bytes[..bytes.len() / 2]).is_err());
        assert!(decode_card(b"not an image").is_err());
    }
}

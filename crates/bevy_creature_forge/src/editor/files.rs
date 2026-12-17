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
    io::{Cursor, Read, Write},
    path::Path,
};
use tools::FileAction;

const RECORD: &str = "CreatureForge.Blueprint";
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
    let mut chunk = png::text_metadata::ITXtChunk::new(RECORD, document(bp)?);
    chunk.compressed = true;
    let rgba = thumbnail::portrait(bp, RES, true);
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
    if info.width > 4096 || info.height > 4096 || info.utf8_text.iter().filter(|t| t.keyword == RECORD).count() != 1 {
        return Err("This image is not a Forge creature card".into());
    }
    Ok(reader)
}

/// Decode and validate both the visible PNG and the blueprint. Limits apply
/// to the compressed file, pixel dimensions and decompressed record.
pub fn decode_card(data: &[u8]) -> Result<CreatureBlueprint, String> {
    let mut reader = read_png(data)?;
    let mut record = reader.info().utf8_text.iter().find(|t| t.keyword == RECORD).ok_or("No creature data")?.clone();
    record.decompress_text_with_limit(LIMIT).map_err(err)?;
    let text = record.get_text().map_err(err)?;
    let n = reader.output_buffer_size().filter(|&n| n <= LIMIT).ok_or("Image too large")?;
    reader.next_frame(&mut vec![0; n]).map_err(err)?;
    reader.finish().map_err(err)?;
    CreatureBlueprint::from_json(&text).map_err(err)
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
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
fn ext(path: &Path) -> String {
    path.extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase()
}

/// Load a local JSON document, creature card, or trusted Blender-compatible model.
pub fn read(path: &Path) -> Result<CreatureBlueprint, String> {
    match ext(path).as_str() {
        "json" => CreatureBlueprint::from_json(std::str::from_utf8(&read_bytes(path)?).map_err(err)?).map_err(err),
        "png" => decode_card(&read_bytes(path)?),
        "blend" | "glb" | "gltf" | "obj" | "fbx" => super::blender::convert(path),
        _ => Err("Choose a Forge JSON, PNG creature card or Blender model".into()),
    }
}

/// Write an editable JSON/PNG document or a rigged GLB/Blender scene. An
/// existing destination is replaced only after encoding succeeds. Call on
/// an I/O worker when exporting from a running application.
pub fn write(bp: &CreatureBlueprint, path: &Path) -> Result<(), String> {
    let bytes = match ext(path).as_str() {
        "json" => document(bp)?.into_bytes(),
        "png" => encode_card(bp)?,
        "blend" => return blender::export_blend(bp, path),
        "glb" => creature_forge_core::export_glb(bp)?,
        _ => return Err("Choose a JSON, PNG, GLB or Blender destination".into()),
    };
    persist(path, &bytes)
}

pub(super) fn persist(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let key = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(err)?.as_nanos();
    let tmp = path.with_file_name(format!(".forge-{}-{key}.tmp", std::process::id()));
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

fn gallery_folder(base: &Path) -> PathBuf {
    base.parent().unwrap_or(Path::new(".")).join("creature_gallery")
}
fn list(base: &Path) -> Result<(Vec<Preview>, usize), String> {
    let dir = gallery_folder(base);
    if !dir.exists() {
        return Ok((Vec::new(), 0));
    }
    let mut files = Vec::new();
    for item in fs::read_dir(dir).map_err(err)?.flatten() {
        if item.file_type().is_ok_and(|t| t.is_file()) && ext(&item.path()) == "png" {
            files.push((item.metadata().and_then(|m| m.modified()).ok(), item.path()));
        }
    }
    files.sort_by(|a, b| b.cmp(a));
    let mut cards = Vec::new();
    let mut skipped = 0;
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
                .chunks_exact(RES * 4)
                .step_by(3)
                .flat_map(|row| row.chunks_exact(4).step_by(3).flatten().copied())
                .collect();
            let title = path.file_stem().unwrap_or_default().to_string_lossy().replace('_', " ");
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
    Open(Box<CreatureBlueprint>, Option<usize>),
    Wrote(PathBuf, bool),
    Gallery(Vec<Preview>, usize),
    Photo(PathBuf),
    Cancelled,
}

#[derive(Resource, Default)]
pub(super) struct Io {
    task: Option<Task<Result<Outcome, String>>>,
    photo: Option<(PathBuf, u8)>,
    files: std::collections::VecDeque<PathBuf>,
}

pub(super) const STARTERS: [&str; 5] = ["Two legs", "Four legs", "Serpent", "Winged glider", "Start with a bare spine"];
pub(super) fn starter(i: usize) -> CreatureBlueprint {
    match i {
        0 => CreatureBlueprint::preset_biped(),
        1 => CreatureBlueprint::preset_quadruped(),
        2 => CreatureBlueprint::preset_serpent(),
        3 => CreatureBlueprint::preset_glider(),
        _ => CreatureBlueprint::preset_blank(),
    }
}

fn safe_name(s: &str) -> String {
    let mut name =
        s.chars().take(48).map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>();
    if name.is_empty() {
        name.push_str("Creature");
    }
    name
}

async fn request(
    action: FileAction,
    path: Option<PathBuf>,
    base: PathBuf,
    bp: CreatureBlueprint,
    parent: Option<usize>,
) -> Result<Outcome, String> {
    use FileAction::*;
    if let Some(p) = path {
        return Ok(Outcome::Open(Box::new(read(&p)?), parent));
    }
    match action {
        Choose(i) if i < STARTERS.len() => Ok(Outcome::Open(Box::new(starter(i)), parent)),
        Choose(_) => Err("Gallery entry no longer available".into()),
        Stash => {
            let folder = gallery_folder(&base);
            fs::create_dir_all(&folder).map_err(err)?;
            let name = format!("{}_{}.png", safe_name(&bp.name), &bp.digest_hex()[..16]);
            let path = folder.join(name);
            if path.exists() {
                if read(&path)? != bp {
                    return Err("The gallery contains another card with that filename".into());
                }
                return Ok(Outcome::Wrote(path, true));
            }
            persist(&path, &encode_card(&bp)?)?;
            Ok(Outcome::Wrote(path, true))
        }
        Open | Blend => {
            let file = rfd::AsyncFileDialog::new();
            let file = if action == Blend {
                file.add_filter("Blender model", &["blend", "glb", "gltf", "obj", "fbx"])
            } else {
                file.add_filter("Creature Forge", &["json", "png", "blend", "glb", "gltf", "obj", "fbx"])
            };
            let Some(file) = file.pick_file().await else { return Ok(Outcome::Cancelled) };
            Ok(Outcome::Open(Box::new(read(file.path())?), parent))
        }
        Save | Card | Photo | Glb | ExportBlend => {
            let suffix = match action {
                Save => "json",
                Glb => "glb",
                ExportBlend => "blend",
                _ => "png",
            };
            let dialog = rfd::AsyncFileDialog::new().add_filter("Creature Forge", &[suffix]).set_file_name(format!(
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
            write(&bp, &path)?;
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
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut history: ResMut<StudioHistory>,
    mut drag: MessageReader<FileDragAndDrop>,
    mut images: ResMut<Assets<Image>>,
    mut subject: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok((mut bp, mut driver)) = subject.single_mut() else { return };
    for event in drag.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = event {
            io.files.push_back(path_buf.clone());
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
    if let Some(job) = io.task.as_mut() {
        let Some(result) = block_on(poll_once(job)) else { return };
        io.task = None;
        match result {
            Ok(Outcome::Open(bp, Some(slot))) => {
                let image = ui::image(128, 128, thumbnail::portrait(&bp, 128, false));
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
    let drop = io.files.pop_front();
    let next = if drop.is_some() { Some(FileAction::Open) } else { state.tools.pending.take() };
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
        if action == FileAction::Blend || path.as_ref().is_some_and(|p| ext(p) == "blend") {
            state.tools.notice = Some("Converting the model in Blender…".into());
        }
        let export = matches!(action, FileAction::Glb | FileAction::ExportBlend);
        let document = if export { bp.blueprint.clone() } else { snapshot.pack_for_save() };
        if export {
            state.tools.notice = Some("Preparing the selected form and its skeleton…".into());
        }
        io.task = Some(IoTaskPool::get().spawn(request(action, path, base, document, parent)));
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
    fn unicode_five_form_cards_reject_truncation_and_round_trip() {
        let mut bp = CreatureBlueprint::preset_biped();
        bp.name = "Mérida 🐾".into();
        bp.auto_generate_variants();
        bp.variants.as_mut().unwrap().elder.coat.iris_rgb = [1, 182, 47];
        let bytes = encode_card(&bp).unwrap();
        assert_eq!(decode_card(&bytes).unwrap(), bp);
        assert!(decode_card(&bytes[..bytes.len() / 2]).is_err());
        assert!(decode_card(b"not an image").is_err());
    }
}

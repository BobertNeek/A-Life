//! An icon set changes only the art. Layout, hit boxes, tooltips and
//! keyboard shortcuts are shared by every set.
use super::super::{ui, IconSet, StudioTheme};
use bevy::{ecs::system::SystemParam, prelude::*};
use std::{
    collections::HashMap,
    io::{Cursor, Read},
    path::Path,
};

/// Stable identifiers shared by the editor, import dialog and CLI.
pub const ICON_NAMES: &[&str] = &[
    "adult",
    "afraid",
    "all_parts",
    "arm",
    "baby",
    "back",
    "belly",
    "body",
    "breed",
    "brush",
    "card",
    "chain",
    "check",
    "clear",
    "clone",
    "close",
    "comb",
    "cross",
    "cube",
    "curious",
    "dance",
    "dna",
    "down",
    "drop",
    "ear",
    "elder",
    "erase",
    "expecting",
    "export",
    "export_model",
    "eye",
    "frame",
    "fur",
    "gallery",
    "glb",
    "grab",
    "hand",
    "happy",
    "head",
    "help",
    "horn",
    "hungry",
    "hurt",
    "idle",
    "import",
    "inspect",
    "jump",
    "keep",
    "leg",
    "love",
    "male",
    "minus",
    "mirror",
    "morph",
    "mountain",
    "mouth",
    "move",
    "next",
    "nose",
    "open",
    "palette",
    "parent_left",
    "parent_right",
    "pause",
    "paw",
    "photo",
    "pick",
    "play",
    "plus",
    "pose",
    "random",
    "redo",
    "rename",
    "rest",
    "rotate",
    "run",
    "save",
    "scale",
    "select",
    "serpent",
    "shelf",
    "shell",
    "sides",
    "sing",
    "size",
    "sleep",
    "sound",
    "spark",
    "spin",
    "spine",
    "spots",
    "sun",
    "tail",
    "target",
    "test",
    "thicker",
    "thinner",
    "tired",
    "torso",
    "trash",
    "trim",
    "undo",
    "up",
    "walk",
    "water",
    "wave",
    "wet",
    "wing",
];

/// Sparse icon replacements. Supply native Bevy image handles or a directory
/// of square PNGs. Missing keys use `base`, then the theme's built-in set.
#[derive(Resource, Default, Clone)]
pub struct StudioIcons {
    pub base: Option<IconSet>,
    replacements: HashMap<&'static str, (Handle<Image>, bool)>,
}

fn known(key: &str) -> Result<&'static str, String> {
    ICON_NAMES.binary_search(&key).map(|i| ICON_NAMES[i]).map_err(|_| format!("Unknown icon '{key}'"))
}

impl StudioIcons {
    pub fn new(base: IconSet) -> Self {
        Self { base: Some(base), ..default() }
    }

    /// Set `tint` for white silhouettes that should follow the control's
    /// foreground color. Leave it off to preserve full-color artwork.
    pub fn set(&mut self, name: &str, image: Handle<Image>, tint: bool) -> Result<(), String> {
        self.replacements.insert(known(name)?, (image, tint));
        Ok(())
    }

    pub fn remove(&mut self, name: &str) {
        self.replacements.remove(name);
    }

    /// Read only the top-level PNGs. Use `hand.png` for full color or
    /// `hand.mask.png` to tint just the alpha silhouette. Fail atomically
    /// on a typo, a duplicate slot, malformed input or an empty pack.
    pub fn from_directory(dir: &Path, images: &mut Assets<Image>) -> Result<Self, String> {
        let mut decoded = HashMap::new();
        let err = |e: std::io::Error| format!("{}: {e}", dir.display());
        for entry in std::fs::read_dir(dir).map_err(err)? {
            let entry = entry.map_err(err)?;
            let path = entry.path();
            if !entry.file_type().map_err(err)?.is_file()
                || !path.extension().is_some_and(|s| s.eq_ignore_ascii_case("png"))
            {
                continue;
            }
            let stem = path.file_stem().and_then(|s| s.to_str()).ok_or("Invalid icon filename")?;
            let (name, mask) = stem.strip_suffix(".mask").map_or((stem, false), |s| (s, true));
            let key = known(name)?;
            if decoded.contains_key(key) {
                return Err(format!("Multiple overrides for icon '{key}'"));
            }
            let mut bytes = Vec::new();
            std::fs::File::open(&path).map_err(err)?.take(2_097_153).read_to_end(&mut bytes).map_err(err)?;
            decoded.insert(key, (decode(&bytes, mask).map_err(|e| format!("{}: {e}", path.display()))?, mask));
        }
        if decoded.is_empty() {
            return Err(format!("No PNG icons in {}", dir.display()));
        }
        let replacements = decoded.into_iter().map(|(key, (image, mask))| (key, (images.add(image), mask))).collect();
        Ok(Self { base: None, replacements })
    }

    /// Return a tintable built-in glyph for a host control.
    pub fn image(base: IconSet, name: &str) -> Result<Image, String> {
        Ok(ui::image(128, 128, super::glyph(known(name)?, base)))
    }

    /// Get an editable, transparent white mask at the built-in 128 px size.
    pub fn png(base: IconSet, name: &str) -> Result<Vec<u8>, String> {
        let pixels = super::glyph(known(name)?, base);
        let mut bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut bytes, 128, 128);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&pixels).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
        Ok(bytes)
    }
}

fn decode(bytes: &[u8], mask: bool) -> Result<Image, String> {
    if bytes.len() > 2_097_152 {
        return Err("Icon exceeds 2 MiB".into());
    }
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), png::Limits { bytes: 4_194_304 });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let (w, h) = reader.info().size();
    if w != h || w > 512 || reader.info().animation_control.is_some() {
        return Err("Expected a static square PNG up to 512 px".into());
    }
    let mut src = vec![0; reader.output_buffer_size().ok_or("Invalid image size")?];
    let info = reader.next_frame(&mut src).map_err(|e| e.to_string())?;
    reader.finish().map_err(|e| e.to_string())?;
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for px in src.chunks_exact(info.color_type.samples()) {
        let (r, g, b, a) = match *px {
            [v] => (v, v, v, 255),
            [v, a] => (v, v, v, a),
            [r, g, b] => (r, g, b, 255),
            [r, g, b, a] => (r, g, b, a),
            _ => return Err("Unsupported PNG".into()),
        };
        rgba.extend(if mask { [255, 255, 255, a] } else { [r, g, b, a] });
    }
    if mask && rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
        return Err("A mask needs a transparent background".into());
    }
    Ok(ui::image(w, h, rgba))
}

#[derive(Resource, Default)]
pub(in crate::editor) struct Cache(HashMap<(IconSet, &'static str), Handle<Image>>);

#[derive(SystemParam)]
pub(in crate::editor) struct Skin<'w> {
    pub theme: Res<'w, StudioTheme>,
    icons: Res<'w, StudioIcons>,
    cache: ResMut<'w, Cache>,
}

impl Skin<'_> {
    pub fn changed(&self) -> bool {
        self.theme.is_changed() || self.icons.is_changed()
    }

    pub fn node(&mut self, key: &'static str, color: Color, images: &mut Assets<Image>) -> ImageNode {
        let set = self.icons.base.unwrap_or(self.theme.icons);
        let (image, tint) = if let Some((handle, tint)) = self.icons.replacements.get(key) {
            (handle.clone(), *tint)
        } else {
            let handle = self
                .cache
                .0
                .entry((set, key))
                .or_insert_with(|| images.add(ui::image(128, 128, super::glyph(key, set))));
            (handle.clone(), true)
        };
        ImageNode { color: if tint { color } else { Color::WHITE }, ..ImageNode::new(image) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;
    use std::fs;

    #[test]
    fn both_sets_cover_each_key_with_a_transparent_mask() {
        assert!(ICON_NAMES.windows(2).all(|w| w[0] < w[1]));
        for name in ICON_NAMES {
            for set in [IconSet::Kilnivore, IconSet::Neutral] {
                let rgba = super::super::glyph(name, set);
                assert!(rgba.as_chunks::<4>().0.iter().any(|p| p[3] > 0), "{name}");
                assert_eq!(rgba.len(), 128 * 128 * 4);
                assert!(rgba.as_chunks::<4>().0.iter().any(|p| p[3] == 0));
                let png = StudioIcons::png(set, name).unwrap();
                let loaded = decode(&png, true).unwrap();
                assert!(loaded.data.as_deref() == Some(rgba.as_slice()), "{set:?} {name} changed after reload");
            }
        }
        assert!(StudioIcons::png(IconSet::Neutral, "unknown").is_err());
    }

    #[test]
    fn a_partial_pack_preserves_color_or_inherits_tint_and_swaps_live() {
        let temp = crate::editor::blender::Temp::new().unwrap();
        let mut images = Assets::default();
        let base = StudioIcons::png(IconSet::Kilnivore, "head").unwrap();
        let color = temp.0.join("gallery.png");
        let mask = temp.0.join("save.mask.png");
        let other = temp.0.join("save.png");
        fs::write(&color, &base).unwrap();
        fs::write(&mask, &base).unwrap();
        fs::write(&other, &base).unwrap();
        assert!(StudioIcons::from_directory(&temp.0, &mut images).is_err());
        assert_eq!(images.len(), 0);
        fs::remove_file(other).unwrap();
        fs::write(&mask, [0, 1, 2]).unwrap();
        assert!(StudioIcons::from_directory(&temp.0, &mut images).is_err());
        assert_eq!(images.len(), 0);
        fs::write(&mask, &base).unwrap();
        let pack = StudioIcons::from_directory(&temp.0, &mut images).unwrap();
        fs::remove_file(&color).unwrap();
        fs::remove_file(&mask).unwrap();

        let mut w = World::new();
        w.insert_resource(StudioTheme::kiln());
        w.insert_resource(images);
        w.insert_resource(pack);
        w.init_resource::<Cache>();
        let draw = |mut skin: Skin, mut images: ResMut<Assets<Image>>| {
            ["gallery", "save", "baby"].map(|key| skin.node(key, Color::BLACK, &mut images))
        };
        let first = w.run_system_once(draw).unwrap();
        assert_eq!(first[0].color, Color::WHITE);
        assert_eq!(first[1].color, Color::BLACK);
        assert_eq!(first[2].color, Color::BLACK);
        w.insert_resource(StudioTheme::neutral());
        let second = w.run_system_once(draw).unwrap();
        assert_eq!(first[0].image, second[0].image);
        assert_eq!(first[1].image, second[1].image);
        assert_ne!(first[2].image, second[2].image);
        w.resource_mut::<StudioIcons>().remove("gallery");
        let last = w.run_system_once(draw).unwrap();
        assert_eq!(last[0].color, Color::BLACK);
        assert_eq!(last[2].image, second[2].image);
    }
}

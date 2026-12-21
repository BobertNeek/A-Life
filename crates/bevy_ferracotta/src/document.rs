//! Read Studio documents in a game without linking the editor or invoking Blender.
use crate::CreatureBlueprintComponent;
use ferracotta_core::CreatureBlueprint;
use std::{
    fs,
    io::{Cursor, Read},
    path::Path,
};

pub(crate) const RECORD: &str = "Ferracotta.Blueprint";
const LEGACY_RECORD: &str = "CreatureForge.Blueprint";

fn is_blueprint(keyword: &str) -> bool {
    matches!(keyword, RECORD | LEGACY_RECORD)
}
pub(crate) const LIMIT: usize = 128 * 1024 * 1024;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub(crate) fn read_png(data: &[u8]) -> Result<png::Reader<Cursor<&[u8]>>, String> {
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

pub(crate) fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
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

impl CreatureBlueprintComponent {
    /// Read a Ferracotta PNG card or UTF-8 JSON blueprint, including embedded meshes.
    /// No window, filesystem access or model conversion is involved.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > LIMIT {
            return Err("Creature document exceeds 128 MiB".into());
        }
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            return decode_card(bytes).map(Self::new);
        }
        let text = std::str::from_utf8(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes)).map_err(err)?;
        CreatureBlueprint::from_json(text).map(Self::new).map_err(err)
    }

    /// Read a local card or JSON file once at startup or on an IO task.
    /// Use [Self::from_bytes] for bundled assets or an existing asset pipeline.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        read_bytes(path).and_then(|bytes| Self::from_bytes(&bytes)).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_embedded_json_and_rejects_bad_documents_without_studio() {
        let original = CreatureBlueprint::preset_biped();
        let text = original.to_json_pretty().unwrap();
        let loaded = CreatureBlueprintComponent::from_bytes(text.as_bytes()).unwrap();
        assert_eq!(original, loaded.blueprint);
        assert!(loaded.dirty);
        assert!(CreatureBlueprintComponent::from_bytes(b"nope").is_err());
        assert!(CreatureBlueprintComponent::from_bytes(b"\x89PNG\r\n\x1a\n").is_err());
    }
}

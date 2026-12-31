//! Minimal read-only loader for `.alife-checkpoint` (`ALIFE-CURRENT-1`) files
//! used by the R86 N2048 survival benchmark (`hot_weight_workbench` and `generational_survivor_eval`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Component, Path, PathBuf},
};

use alife_core::PhenotypeCompilerInputs;
use alife_gpu_backend::GpuTrainingSamplingConfig;
use alife_runtime::GpuDurableSaveManifest;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 16] = b"ALIFE-CURRENT-1\n";
const HEADER: usize = 16 + 8 + 32;
pub const MAX_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn resolve_isolated_output<'a>(
    output: &Path,
    preserved_sources: impl IntoIterator<Item = &'a Path>,
) -> io::Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(output)?.components() {
        match component {
            Component::Prefix(_) => {
                resolved.push(component.as_os_str());
                continue;
            }
            Component::CurDir => continue,
            Component::ParentDir => {
                resolved.pop();
            }
            _ => resolved.push(component.as_os_str()),
        }
        match fs::symlink_metadata(&resolved) {
            Ok(_) => resolved = resolved.canonicalize()?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
    }
    for src in preserved_sources {
        let src = src.canonicalize()?;
        if resolved.starts_with(&src) || src.starts_with(&resolved) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "output path must not overlap read-only checkpoint directory",
            ));
        }
    }
    Ok(resolved)
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0]).ok_or("invalid base64 char")?;
        let b = val(chunk[1]).ok_or("invalid base64 char")?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or("invalid base64 char")?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or("invalid base64 char")?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("invalid base64 padding".into());
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Deserialize)]
pub struct CurrentLifeCheckpoint {
    pub world_json: String,
    pub sleep_journal_json: String,
    pub assets_base64: BTreeMap<String, String>,
}

impl CurrentLifeCheckpoint {
    pub fn asset_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let encoded = self.assets_base64.get(name).ok_or("missing private checkpoint asset")?;
        decode_base64(encoded)
    }

    pub fn materialize(&self, root: &Path) -> Result<()> {
        let save = alife_world::PortableSaveFile::from_json_str(&self.world_json)?;
        let expected: BTreeSet<&str> = save.assets.entries.iter().map(|e| e.relative_path.as_str()).collect();
        if expected != self.assets_base64.keys().map(String::as_str).collect() {
            return Err("private checkpoint asset closure mismatch".into());
        }
        let assets = root.join("world-assets");
        fs::create_dir(&assets)?;
        for name in self.assets_base64.keys() {
            if name.is_empty()
                || name.contains(['\\', ':'])
                || !Path::new(name).components().all(|c| matches!(c, Component::Normal(_)))
            {
                return Err("invalid private checkpoint asset path".into());
            }
            let path = assets.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            alife_storage::write(path, self.asset_bytes(name)?)?;
        }
        alife_storage::write(root.join("world.json"), &self.world_json)?;
        alife_storage::write(root.join(".world.json.sleep-journal-v2.json"), &self.sleep_journal_json)?;
        let (_durable, loaded) = GpuDurableSaveManifest::open_loaded(root.join("world.json"), &assets)?;
        loaded.save.validate_with_asset_root(&assets)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ActorHeadCheckpoint {
    pub weights: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HandoffCheckpoint {
    pub policy_version: u64,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub actor: ActorHeadCheckpoint,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SameIndividualTag {
    pub sampling_state: GpuTrainingSamplingConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct R86Checkpoint {
    pub schema_version: u16,
    pub seed: u64,
    pub handoff: HandoffCheckpoint,
    pub life: Option<CurrentLifeCheckpoint>,
    #[serde(default)]
    pub same_individual: Option<SameIndividualTag>,
    #[serde(default)]
    pub terminal_disposition: Option<serde_json::Value>,
}

impl R86Checkpoint {
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER
            || bytes.len() as u64 > MAX_CHECKPOINT_BYTES
            || &bytes[..16] != MAGIC
            || u64::from_le_bytes(bytes[16..24].try_into()?) != (bytes.len() - HEADER) as u64
            || Sha256::digest(&bytes[HEADER..]).as_slice() != &bytes[24..HEADER]
        {
            return Err("checkpoint length, format or SHA-256 mismatch".into());
        }
        let cp: Self = serde_json::from_slice(&bytes[HEADER..])?;
        if cp.schema_version != 1 || cp.seed == 0 {
            return Err("invalid checkpoint identity".into());
        }
        Ok(cp)
    }

    pub fn read(path: &Path) -> Result<(Self, String)> {
        let meta = fs::symlink_metadata(path)?;
        if !meta.is_file() || meta.len() > MAX_CHECKPOINT_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "checkpoint must be a bounded regular file").into());
        }
        let bytes = fs::read(path)?;
        let digest = sha256_hex(&bytes);
        let cp = Self::decode(&bytes)?;
        Ok((cp, digest))
    }

    pub fn saved_training_sampling(&self) -> Result<Option<GpuTrainingSamplingConfig>> {
        let Some(tag) = &self.same_individual else { return Ok(None) };
        tag.sampling_state.validate()?;
        Ok(Some(tag.sampling_state))
    }
}

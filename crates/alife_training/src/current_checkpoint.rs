//! Self-contained accepted fresh-cohort state. Episode/replay history is temporary.
use crate::FoundationTrainingHandoffV1;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};

const MAGIC: &[u8; 16] = b"ALIFE-CURRENT-1\n";
const HEADER: usize = 16 + 8 + 32;
pub const MAX_CURRENT_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

mod new_life;
mod same_individual;
mod terminal;
mod training_attempt;
pub use new_life::*;
pub use same_individual::*;
pub use terminal::*;
pub use training_attempt::*;

struct Sha256Writer(Sha256);
impl io::Write for Sha256Writer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn sha(value: &impl Serialize) -> Result<String> {
    let mut w = Sha256Writer(Sha256::new());
    serde_json::to_writer(&mut w, value)?;
    Ok(format!("{:x}", w.0.finalize()))
}

pub(super) fn is_hash(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointSeedsV1 {
    pub historical_freshness: String,
    pub excluded_ranges: Vec<[u64; 2]>,
    pub pending_range: Option<[u64; 2]>,
}

impl CheckpointSeedsV1 {
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.historical_freshness.as_str(), "operator-attested-complete" | "unknown")
            || self.excluded_ranges.len() > 1_000_000
        {
            return Err("invalid checkpoint seed metadata".into());
        }
        let mut prev = None;
        for &[a, b] in &self.excluded_ranges {
            if a == 0 || a > b || prev.is_some_and(|end: u64| end.saturating_add(1) >= a) {
                return Err("checkpoint exclusions must be sorted, disjoint and coalesced".into());
            }
            prev = Some(b);
        }
        if let Some([a, b]) = self.pending_range {
            if a == 0 || a > b || !self.excluded_ranges.iter().any(|&[x, y]| x <= a && b <= y) {
                return Err("pending allocation must be fully excluded and nonempty".into());
            }
        }
        Ok(())
    }

    pub fn contains(&self, seed: u64) -> bool {
        self.excluded_ranges.iter().any(|&[a, b]| a <= seed && seed <= b)
    }

    pub(super) fn is_consumed(&self, seed: u64) -> bool {
        self.contains(seed) && !self.pending_range.is_some_and(|[a, b]| a <= seed && seed <= b)
    }

    pub fn reserve(&mut self, first: u64, last: u64) -> Result<()> {
        self.validate()?;
        if self.pending_range == Some([first, last]) {
            return Ok(());
        }
        if self.pending_range.is_some() {
            return Err("resume the current unused seed allocation first".into());
        }
        if first == 0 || first > last || self.excluded_ranges.iter().any(|&[a, b]| first <= b && a <= last) {
            return Err("allocation overlaps an excluded seed or is invalid".into());
        }
        self.excluded_ranges.push([first, last]);
        self.excluded_ranges.sort_unstable();
        let mut ranges: Vec<[u64; 2]> = Vec::new();
        for [a, b] in self.excluded_ranges.drain(..) {
            if let Some(last) = ranges.last_mut().filter(|l| l[1].saturating_add(1) >= a) {
                last[1] = last[1].max(b);
            } else {
                ranges.push([a, b]);
            }
        }
        self.excluded_ranges = ranges;
        self.pending_range = Some([first, last]);
        self.validate()
    }

    pub fn consume(&mut self, seed: u64) -> Result<()> {
        self.validate()?;
        let [first, last] = self.pending_range.ok_or("no owned seed allocation")?;
        if seed != first {
            return Err("dispatch must consume the next owned seed".into());
        }
        self.pending_range = (first != last).then_some([first + 1, last]);
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentLifeCheckpointV1 {
    pub world_json: String,
    pub sleep_journal_json: String,
    pub assets_base64: std::collections::BTreeMap<String, String>,
}

impl CurrentLifeCheckpointV1 {
    pub fn asset_bytes(&self, name: &str) -> Result<Vec<u8>> {
        use base64::Engine;
        Ok(base64::engine::general_purpose::STANDARD
            .decode(self.assets_base64.get(name).ok_or("missing private checkpoint asset")?)?)
    }
    pub fn insert_asset(&mut self, name: String, bytes: &[u8]) {
        use base64::Engine;
        self.assets_base64.insert(name, base64::engine::general_purpose::STANDARD.encode(bytes));
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentTrainingCheckpointV1 {
    pub schema_version: u16,
    pub seed: u64,
    pub founder_seed_base: u64,
    pub seeds: CheckpointSeedsV1,
    pub handoff: FoundationTrainingHandoffV1,
    pub life: Option<CurrentLifeCheckpointV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_individual: Option<SameIndividualCurrentV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_disposition: Option<CurrentTerminalDispositionV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_attempt_origin: Option<TrainingAttemptOriginV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_life_origin: Option<NewLifeOriginV1>,
}

impl CurrentTrainingCheckpointV1 {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1 || self.seed == 0 || self.founder_seed_base == 0 {
            return Err("invalid current checkpoint identity".into());
        }
        self.seeds.validate()?;
        if !self.seeds.contains(self.seed) {
            return Err("accepted source seed must remain excluded".into());
        }
        if !self.seeds.is_consumed(self.seed) {
            return Err("accepted source seed cannot be unused".into());
        }
        if let Some(life) = &self.life {
            let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
            if save.deterministic_seed != self.seed {
                return Err("private life belongs to a different accepted episode seed".into());
            }
            // Older terrain transfers can retain an earlier private life. Do
            // not extend that exception across the motion-coordinate boundary.
            let motion = self.handoff.compiler_inputs.sensor_profile().uses_gaze_motion();
            for brain in save.creatures.iter().filter_map(|c| c.gpu_brain.as_ref()) {
                if brain.sensor_profile.profile()?.uses_gaze_motion() != motion {
                    return Err("private brain and handoff use different motion profiles".into());
                }
            }
            let records = save.world.organism_records.as_deref().unwrap_or_default();
            if motion && records.is_empty() {
                return Err("motion checkpoint lacks a private founder".into());
            }
            for record in records {
                let inherited_motion = record
                    .genome()
                    .n2048_foundation_candidate
                    .as_ref()
                    .is_some_and(|asset| asset.manifest().sensor_profile().uses_gaze_motion());
                if inherited_motion != motion {
                    return Err("private founder and handoff use different motion profiles".into());
                }
            }
        }
        self.handoff.validate()?;
        match &self.same_individual {
            Some(tag) => tag.validate(self)?,
            None if self.handoff.continuation == crate::FoundationContinuationKindV1::FreshCohort => {}
            None => return Err("same-individual handoff requires its exact private/progress tag".into()),
        }
        if let Some(d) = &self.terminal_disposition {
            d.validate(self)?;
        }
        if let Some(o) = &self.training_attempt_origin {
            o.validate(self)?;
        }
        if let Some(o) = &self.new_life_origin {
            o.validate(self)?;
        }
        self.handoff.policy_version.checked_add(1).ok_or("policy overflow")?;
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut bytes = Vec::with_capacity(128);
        bytes.resize(HEADER, 0);
        serde_json::to_writer(&mut bytes, self)?;
        if bytes.len() as u64 > MAX_CURRENT_CHECKPOINT_BYTES {
            return Err("current checkpoint byte limit exceeded".into());
        }
        let payload_len = (bytes.len() - HEADER) as u64;
        let digest = Sha256::digest(&bytes[HEADER..]);
        bytes[..16].copy_from_slice(MAGIC);
        bytes[16..24].copy_from_slice(&payload_len.to_le_bytes());
        bytes[24..HEADER].copy_from_slice(&digest);
        Ok(bytes.into_boxed_slice().into_vec())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER
            || bytes.len() as u64 > MAX_CURRENT_CHECKPOINT_BYTES
            || &bytes[..16] != MAGIC
            || u64::from_le_bytes(bytes[16..24].try_into()?) != (bytes.len() - HEADER) as u64
            || Sha256::digest(&bytes[HEADER..]).as_slice() != &bytes[24..HEADER]
        {
            return Err("current checkpoint length, format or SHA-256 mismatch".into());
        }
        let cp: Self = serde_json::from_slice(&bytes[HEADER..])?;
        cp.validate()?;
        Ok(cp)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        if !meta.is_file() || meta.len() > MAX_CURRENT_CHECKPOINT_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "checkpoint must be a bounded regular file").into());
        }
        Self::decode(&fs::read(path)?)
    }
}

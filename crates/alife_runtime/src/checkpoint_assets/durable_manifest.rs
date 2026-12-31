//! Atomic portable-save publication for durable GPU checkpoint transactions.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::Instant,
};

use alife_core::{
    Blake3Digest, CanonicalDigestBuilder, ConsolidationState, OrganismId, ScaffoldContractError, SleepPhase,
    SleepState, SleepTrigger, Tick, Validate,
};
use alife_world::persistence::{PortableAssetDigest, PortableSaveFile};
use serde::{Deserialize, Serialize};

use super::content_store::{file_equals_bytes, GpuCheckpointAssetStore};
use super::owned_store::{
    is_owned_store_directory, materialize_owned_copy_assets, reclaim_unreferenced_gpu_assets,
    verify_publish_target_matches_owned_store,
};
use crate::GameAppShellError;

static SAVE_CAS_GUARDS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
static SAVE_CAS_NONCE: AtomicU64 = AtomicU64::new(1);

pub const GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION: u16 = 2;
pub const GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES: usize = 4096;
const SLEEP_JOURNAL_DIGEST_DOMAIN: &[u8] = b"alife.gpu.sleep-transaction-journal.v2";
const AUTHORITY_DIGEST_DOMAIN: &[u8] = b"alife.gpu-checkpoint-authority.v2";
const PUBLISH_LOCK: &str = ".gpu-checkpoint-publish.lock";

fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

macro_rules! bail_if {
    ($cond:expr, $err:expr) => {
        if $cond {
            return Err(($err).into());
        }
    };
}

fn reserved_publication_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false };
    let name = name.trim_end_matches([' ', '.']).to_ascii_lowercase();
    name == PUBLISH_LOCK
        || (name.starts_with('.') && name.ends_with(".sleep-journal-v2.json"))
}

fn check_manifest_destination(path: &Path) -> Result<(), GameAppShellError> {
    bail_if!(
        reserved_publication_name(path),
        invalid("GPU checkpoint destination is reserved for publication locking or journal sidecars")
    );
    Ok(())
}

type PublicationGuard = (fs::File, MutexGuard<'static, ()>);

enum PublicationLock {
    Held(PublicationGuard),
    Contended(std::io::Error),
}

#[derive(Clone, Copy)]
enum CheckpointCas {
    Idempotent,
    Live,
    RetireRestored { count: usize, digest: [u64; 4] },
}

fn windows_lock_contention(error: &std::io::Error) -> bool {
    cfg!(windows) && matches!(error.raw_os_error(), Some(32 | 33))
}

fn lock_cas(path: &Path) -> Result<PublicationGuard, GameAppShellError> {
    match acquire_publication_lock(path)? {
        PublicationLock::Held(guard) => Ok(guard),
        PublicationLock::Contended(error) => Err(error.into()),
    }
}

fn acquire_publication_lock(path: &Path) -> Result<PublicationLock, GameAppShellError> {
    check_manifest_destination(path)?;
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    path.parent().hash(&mut hash);
    let guard = &SAVE_CAS_GUARDS[hash.finish() as usize % SAVE_CAS_GUARDS.len()];
    let local = guard.lock().map_err(|_| invalid("GPU checkpoint save CAS lock was poisoned"))?;
    let opened =
        OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path.with_file_name(PUBLISH_LOCK));
    let file = match opened {
        Err(error) if windows_lock_contention(&error) => return Ok(PublicationLock::Contended(error)),
        result => result?,
    };
    file.lock()?;
    Ok(PublicationLock::Held((file, local)))
}

fn try_acquire_publication_lock(path: &Path) -> Option<PublicationGuard> {
    check_manifest_destination(path).ok()?;
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    path.parent().hash(&mut hash);
    let guard = &SAVE_CAS_GUARDS[hash.finish() as usize % SAVE_CAS_GUARDS.len()];
    let local = guard.try_lock().ok()?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_file_name(PUBLISH_LOCK))
        .ok()?;
    file.try_lock().ok()?;
    Some((file, local))
}

fn timed<T>(measure: bool, field: &mut u64, f: impl FnOnce() -> T) -> T {
    let start = measure.then(Instant::now);
    let out = f();
    if let Some(s) = start {
        *field = field.saturating_add(u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    out
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuSleepJournalPublicationTiming {
    pub input_validation_wall_ns: u64,
    pub cas_lock_wait_wall_ns: u64,
    pub cas_base_reload_wall_ns: u64,
    pub save_encode_wall_ns: u64,
    pub save_artifact_write_wall_ns: u64,
    pub journal_encode_wall_ns: u64,
    pub journal_artifact_write_wall_ns: u64,
    pub pointer_build_validation_wall_ns: u64,
    pub prepared_artifact_reload_validation_wall_ns: u64,
    pub manifest_encode_wall_ns: u64,
    pub manifest_write_wall_ns: u64,
    pub manifest_reload_validation_wall_ns: u64,
    pub final_journal_reload_validation_wall_ns: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuSleepJournalPublicationReceipt {
    pub published: GpuLoadedSaveManifest,
    pub timing: GpuSleepJournalPublicationTiming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SleepJournalAnchorDisposition {
    Current,
    Superseded,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSleepTransactionJournalEntryV2 {
    pub organism_id: OrganismId,
    pub transition_tick: Tick,
    pub transition_ordinal: u8,
    pub source: SleepState,
    pub target: SleepState,
    pub rollback_to_exact_base: bool,
    pub entry_digest: [u64; 4],
}

impl GpuSleepTransactionJournalEntryV2 {
    pub fn try_new(
        organism_id: OrganismId,
        transition_tick: Tick,
        source: SleepState,
        target: SleepState,
    ) -> Result<Self, ScaffoldContractError> {
        Self::try_new_with_ordinal(organism_id, transition_tick, 0, source, target)
    }

    pub fn try_new_with_ordinal(
        organism_id: OrganismId,
        transition_tick: Tick,
        transition_ordinal: u8,
        source: SleepState,
        target: SleepState,
    ) -> Result<Self, ScaffoldContractError> {
        let mut entry = Self {
            organism_id,
            transition_tick,
            transition_ordinal,
            source,
            target,
            rollback_to_exact_base: true,
            entry_digest: [0; 4],
        };
        entry.entry_digest = entry.recompute_digest()?;
        entry.validate()?;
        Ok(entry)
    }

    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        self.organism_id.validate()?;
        self.source.validate_contract()?;
        self.target.validate_contract()?;
        bail_if!(
            !self.rollback_to_exact_base
                || self.transition_ordinal > 1
                || self.transition_tick.raw() == 0
                || self.source.phase_started_tick.raw() > self.transition_tick.raw()
                || self.target.phase_started_tick.raw() > self.transition_tick.raw()
                || self.entry_digest != self.recompute_digest()?,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        let valid_edge = match (self.source.consolidation, self.target.consolidation) {
            (ConsolidationState::None, ConsolidationState::None) => {
                canonical_pre_pending_phase_edge(self.source, self.target)
            }
            (ConsolidationState::None, ConsolidationState::Pending { intent, .. }) => {
                self.source.phase == SleepPhase::Consolidating
                    && intent.cycle_id == self.source.active_cycle_id
                    && sleep_identity_unchanged_except_consolidation(self.source, self.target)
            }
            (
                ConsolidationState::Pending {
                    replay_digest, replay_event_count, replay_eligibility_sample_count, ..
                },
                ConsolidationState::Prepared { request },
            ) => {
                request.cycle_id == self.source.active_cycle_id
                    && request.replay_digest == replay_digest
                    && request.max_replay_events >= replay_event_count
                    && request.max_replay_eligibility_samples >= replay_eligibility_sample_count
            }
            (ConsolidationState::Prepared { request: s }, ConsolidationState::Submitted { request: t, .. }) => s == t,
            (
                ConsolidationState::Submitted { request: s, job_id: lost },
                ConsolidationState::Submitted { request: t, job_id: recovered },
            ) => s == t && lost != recovered && sleep_identity_unchanged_except_consolidation(self.source, self.target),
            (
                ConsolidationState::Completed { request, staged },
                ConsolidationState::Committed { cycle_id, output_generation, output_digest },
            ) => {
                (cycle_id, output_generation, output_digest)
                    == (request.cycle_id, staged.output_generation, staged.output_digest)
                    && sleep_identity_unchanged_except_consolidation(self.source, self.target)
            }
            (ConsolidationState::Committed { .. }, ConsolidationState::Committed { .. }) => {
                self.source.consolidation == self.target.consolidation
            }
            (ConsolidationState::Committed { .. }, ConsolidationState::None) => self.target.phase == SleepPhase::Awake,
            _ => false,
        };
        bail_if!(!valid_edge, ScaffoldContractError::ConsolidationGenerationMismatch);
        Ok(())
    }

    fn recompute_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        let mut d = CanonicalDigestBuilder::new(SLEEP_JOURNAL_DIGEST_DOMAIN);
        d.write_u16(GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION);
        d.write_u64(self.organism_id.raw());
        d.write_u64(self.transition_tick.raw());
        d.write_u8(self.transition_ordinal);
        write_sleep_identity(&mut d, self.source)?;
        write_sleep_identity(&mut d, self.target)?;
        d.write_bool(self.rollback_to_exact_base);
        Ok(d.finish256())
    }
}

fn canonical_pre_pending_phase_edge(s: SleepState, t: SleepState) -> bool {
    use SleepPhase::{Awake, Consolidating, EnteringSleep, ForcedRecoverySleep};
    if (s.schema_version, s.cycles_completed, s.last_consolidated_cycle_id, s.consolidation)
        != (t.schema_version, t.cycles_completed, t.last_consolidated_cycle_id, t.consolidation)
    {
        return false;
    }
    match (s.phase, t.phase) {
        (Awake, EnteringSleep | ForcedRecoverySleep) => {
            let trigger_ok = if t.phase == EnteringSleep {
                matches!(t.last_trigger, Some(SleepTrigger::FatigueThreshold | SleepTrigger::RestOnsetV1))
            } else {
                matches!(
                    t.last_trigger,
                    Some(
                        SleepTrigger::ForcedRequest
                            | SleepTrigger::RecoveryProtocol
                            | SleepTrigger::SeizureHyperactivity
                            | SleepTrigger::CatatoniaEnergyHypoplasia
                            | SleepTrigger::ExtremeFatigue
                            | SleepTrigger::UnsafeActiveState
                    )
                )
            };
            s.active_cycle_id == 0
                && s.entered_sleep_tick.is_none()
                && t.entered_sleep_tick == Some(t.phase_started_tick)
                && trigger_ok
                && t.active_cycle_id == s.last_consolidated_cycle_id.saturating_add(1)
        }
        (EnteringSleep | ForcedRecoverySleep, Consolidating) => {
            (s.entered_sleep_tick, s.last_trigger, s.active_cycle_id)
                == (t.entered_sleep_tick, t.last_trigger, t.active_cycle_id)
        }
        _ => false,
    }
}

fn sleep_identity_unchanged_except_consolidation(s: SleepState, t: SleepState) -> bool {
    (
        s.schema_version,
        s.phase,
        s.phase_started_tick,
        s.entered_sleep_tick,
        s.cycles_completed,
        s.last_trigger,
        s.active_cycle_id,
        s.last_consolidated_cycle_id,
    ) == (
        t.schema_version,
        t.phase,
        t.phase_started_tick,
        t.entered_sleep_tick,
        t.cycles_completed,
        t.last_trigger,
        t.active_cycle_id,
        t.last_consolidated_cycle_id,
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSleepTransactionJournalV2 {
    pub schema_version: u16,
    pub exact_base_manifest_digest: String,
    pub exact_base_checkpoint_tick: Tick,
    pub entries: Vec<GpuSleepTransactionJournalEntryV2>,
    pub journal_digest: [u64; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PublishedJournalFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    publication_generation: Option<u64>,
    #[serde(flatten)]
    journal: GpuSleepTransactionJournalV2,
}

impl GpuSleepTransactionJournalV2 {
    pub fn empty(base: &GpuLoadedSaveManifest) -> Result<Self, ScaffoldContractError> {
        Self::try_new(base.exact_save_anchor_digest()?.0, base.save.world.tick, Vec::new())
    }

    pub fn try_new(
        exact_base_manifest_digest: String,
        exact_base_checkpoint_tick: Tick,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
    ) -> Result<Self, ScaffoldContractError> {
        bail_if!(
            entries.len() > GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        let mut journal = Self {
            schema_version: GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION,
            exact_base_manifest_digest,
            exact_base_checkpoint_tick,
            entries,
            journal_digest: [0; 4],
        };
        journal.journal_digest = journal.recompute_digest()?;
        journal.validate()?;
        Ok(journal)
    }

    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        bail_if!(
            self.entries.len() > GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        let mut prev: Option<((u64, u64, u8), &GpuSleepTransactionJournalEntryV2)> = None;
        for entry in &self.entries {
            let key = (entry.organism_id.raw(), entry.transition_tick.raw(), entry.transition_ordinal);
            let ok = match prev {
                Some((pk, pe)) if pk < key && pk.0 == key.0 => {
                    !matches!(
                        (entry.source.consolidation, entry.target.consolidation),
                        (ConsolidationState::Submitted { .. }, ConsolidationState::Submitted { .. })
                    ) && pe.target == entry.source
                        && if pk.1 == key.1 {
                            pk.2.checked_add(1) == Some(key.2)
                                && matches!(
                                    (pe.source.consolidation, pe.target.consolidation),
                                    (ConsolidationState::None, ConsolidationState::None)
                                )
                                && matches!(
                                    (entry.source.consolidation, entry.target.consolidation),
                                    (ConsolidationState::None, ConsolidationState::Pending { .. })
                                )
                        } else {
                            key.2 == 0
                        }
                }
                Some((pk, _)) => pk < key && key.2 == 0,
                None => key.2 == 0,
            };
            bail_if!(!ok, ScaffoldContractError::ConsolidationGenerationMismatch);
            prev = Some((key, entry));
        }
        bail_if!(
            self.schema_version != GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION
                || PortableAssetDigest(self.exact_base_manifest_digest.clone()).validate_format().is_err()
                || self.entries.iter().any(|e| e.validate().is_err())
                || self.journal_digest != self.recompute_digest()?,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        Ok(())
    }

    fn recompute_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        let mut d = CanonicalDigestBuilder::new(SLEEP_JOURNAL_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_utf8(&self.exact_base_manifest_digest);
        d.write_u64(self.exact_base_checkpoint_tick.raw());
        d.write_sequence_len(self.entries.len());
        for entry in &self.entries {
            for word in entry.entry_digest {
                d.write_u64(word);
            }
        }
        Ok(d.finish256())
    }
}

fn validate_journal_against_exact_base(
    journal: &GpuSleepTransactionJournalV2,
    exact_base_manifest_digest: &str,
    exact_base_checkpoint_tick: Tick,
    exact_base_sleep_states: &BTreeMap<u64, SleepState>,
) -> Result<SleepJournalAnchorDisposition, ScaffoldContractError> {
    journal.validate()?;
    if journal.exact_base_manifest_digest != exact_base_manifest_digest
        || journal.exact_base_checkpoint_tick != exact_base_checkpoint_tick
    {
        return Ok(SleepJournalAnchorDisposition::Superseded);
    }
    let mut job_ids = BTreeSet::new();
    for sleep in exact_base_sleep_states.values() {
        let id = match sleep.consolidation {
            ConsolidationState::Submitted { job_id, .. } => job_id,
            ConsolidationState::Completed { staged, .. } => staged.job_id,
            _ => continue,
        };
        bail_if!(!job_ids.insert(id.raw()), ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let mut last_org = None;
    for entry in &journal.entries {
        bail_if!(
            entry.transition_tick.raw() <= exact_base_checkpoint_tick.raw(),
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        let org = entry.organism_id.raw();
        if let ConsolidationState::Submitted { job_id, .. } = entry.target.consolidation {
            bail_if!(!job_ids.insert(job_id.raw()), ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        if last_org != Some(org) {
            last_org = Some(org);
            bail_if!(
                exact_base_sleep_states.get(&org) != Some(&entry.source),
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
        }
    }
    Ok(SleepJournalAnchorDisposition::Current)
}

fn exact_base_sleep_states(save: &PortableSaveFile) -> Result<BTreeMap<u64, SleepState>, ScaffoldContractError> {
    let mut states = BTreeMap::new();
    for c in &save.creatures {
        if let Some(b) = &c.gpu_brain {
            bail_if!(
                states.insert(c.organism_id.raw(), b.sleep).is_some(),
                ScaffoldContractError::BrainOwnershipMismatch
            );
        }
    }
    Ok(states)
}

fn write_sleep_identity(d: &mut CanonicalDigestBuilder, s: SleepState) -> Result<(), ScaffoldContractError> {
    s.validate_contract()?;
    d.write_u16(s.schema_version);
    d.write_u16(s.phase.raw());
    d.write_u64(s.phase_started_tick.raw());
    d.write_bool(s.entered_sleep_tick.is_some());
    if let Some(tick) = s.entered_sleep_tick {
        d.write_u64(tick.raw());
    }
    d.write_u32(s.cycles_completed);
    d.write_u8(match s.last_trigger {
        None => 0,
        Some(SleepTrigger::FatigueThreshold) => 1,
        Some(SleepTrigger::ForcedRequest) => 2,
        Some(SleepTrigger::RecoveryProtocol) => 3,
        Some(SleepTrigger::SeizureHyperactivity) => 4,
        Some(SleepTrigger::CatatoniaEnergyHypoplasia) => 5,
        Some(SleepTrigger::ExtremeFatigue) => 6,
        Some(SleepTrigger::UnsafeActiveState) => 7,
        Some(SleepTrigger::RestOnsetV1) => 8,
    });
    d.write_u64(s.active_cycle_id);
    d.write_u64(s.last_consolidated_cycle_id);
    d.write_u16(s.consolidation.kind_raw());
    match s.consolidation {
        ConsolidationState::None => {}
        ConsolidationState::Pending { intent, replay_digest, replay_event_count, replay_eligibility_sample_count } => {
            d.write_u64(intent.cycle_id);
            for w in replay_digest {
                d.write_u64(w);
            }
            d.write_u32(replay_event_count);
            d.write_u32(replay_eligibility_sample_count);
        }
        ConsolidationState::Prepared { request }
        | ConsolidationState::Submitted { request, .. }
        | ConsolidationState::Completed { request, .. } => {
            for w in request.request_digest {
                d.write_u64(w);
            }
            if let ConsolidationState::Submitted { job_id, .. } = s.consolidation {
                d.write_u64(job_id.raw());
            }
            if let ConsolidationState::Completed { staged, .. } = s.consolidation {
                for w in staged.staging_digest {
                    d.write_u64(w);
                }
            }
        }
        ConsolidationState::Committed { cycle_id, output_generation, output_digest } => {
            d.write_u64(cycle_id);
            d.write_u64(output_generation);
            for w in output_digest {
                d.write_u64(w);
            }
        }
    }
    Ok(())
}

fn compute_authority_digest(generation: u64, save_content: &PortableAssetDigest, journal_digest: [u64; 4]) -> [u64; 4] {
    let mut d = CanonicalDigestBuilder::new(AUTHORITY_DIGEST_DOMAIN);
    d.write_u64(generation);
    d.write_utf8(&save_content.0);
    for w in journal_digest {
        d.write_u64(w);
    }
    d.finish256()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSaveManifestDigest {
    save_content: PortableAssetDigest,
    authority: Option<[u64; 4]>,
}

impl GpuSaveManifestDigest {
    fn for_bytes(bytes: &[u8]) -> Self {
        Self { save_content: PortableAssetDigest::for_bytes(bytes), authority: None }
    }

    fn for_generation(save_content: PortableAssetDigest, generation: u64, journal_digest: [u64; 4]) -> Self {
        let authority = compute_authority_digest(generation, &save_content, journal_digest);
        Self { save_content, authority: Some(authority) }
    }

    pub fn as_str(&self) -> &str {
        &self.save_content.0
    }

    fn verify_current(&self, actual: &Self) -> Result<(), GameAppShellError> {
        if self != actual {
            return Err(GameAppShellError::GpuCheckpointManifestConflict {
                expected: self.as_str().to_string(),
                actual: actual.as_str().to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactSave {
    pub save: PortableSaveFile,
    anchor: PortableAssetDigest,
}

impl GpuExactSave {
    fn new(save: PortableSaveFile) -> Result<Self, GameAppShellError> {
        let anchor = PortableAssetDigest::for_pretty_json(&save)?;
        Ok(Self { save, anchor })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuLoadedSaveManifest {
    exact: Arc<GpuExactSave>,
    pub digest: GpuSaveManifestDigest,
    generation: Option<u64>,
    verified_journal_len: Option<usize>,
}

impl std::ops::Deref for GpuLoadedSaveManifest {
    type Target = GpuExactSave;
    fn deref(&self) -> &Self::Target {
        &self.exact
    }
}

impl GpuLoadedSaveManifest {
    pub fn exact_save_anchor_digest(&self) -> Result<PortableAssetDigest, ScaffoldContractError> {
        Ok(self.exact.anchor.clone())
    }

    pub fn same_exact_save(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.exact, &other.exact) || self.exact == other.exact
    }

    pub fn into_save(self) -> PortableSaveFile {
        Arc::unwrap_or_clone(self.exact).save
    }

    pub fn authority_generation(&self) -> Option<u64> {
        self.generation
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSaveManifestCasOutcome {
    Replaced { replacement_digest: GpuSaveManifestDigest },
    AlreadyApplied { replacement_digest: GpuSaveManifestDigest },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileProof {
    len: u64,
    digest: Blake3Digest,
}

impl FileProof {
    fn for_bytes(bytes: &[u8]) -> Self {
        Self { len: u64::try_from(bytes.len()).unwrap_or(u64::MAX), digest: Blake3Digest::for_bytes(bytes) }
    }

    fn matches_path(&self, path: &Path) -> std::io::Result<bool> {
        let mut file = fs::File::open(path)?;
        let md = file.metadata()?;
        if !md.is_file() || md.len() != self.len {
            return Ok(false);
        }
        Ok(Blake3Digest::for_reader(&mut file)? == self.digest)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuVerifiedManifestProof {
    save_path: PathBuf,
    asset_root: PathBuf,
    save_proof: FileProof,
    journal_path: PathBuf,
    journal_proof: Option<FileProof>,
    assets: alife_world::persistence::AssetManifest,
}

impl GpuVerifiedManifestProof {
    pub fn save_path(&self) -> &Path {
        &self.save_path
    }

    pub fn asset_root(&self) -> &Path {
        &self.asset_root
    }

    pub fn revalidate(&self, save_path: &Path, asset_root: &Path) -> bool {
        let (Ok(canonical_save), Ok(canonical_assets)) = (fs::canonicalize(save_path), fs::canonicalize(asset_root))
        else {
            return false;
        };
        if canonical_save != self.save_path || canonical_assets != self.asset_root {
            return false;
        }
        if alife_storage::budget_for(&canonical_save).is_err() {
            return false;
        }
        if !self.save_proof.matches_path(&canonical_save).unwrap_or(false) {
            return false;
        }
        let journal_ok = match &self.journal_proof {
            Some(proof) => proof.matches_path(&self.journal_path).unwrap_or(false),
            None => matches!(self.journal_path.try_exists(), Ok(false)),
        };
        journal_ok && self.assets.validate_with_root(&canonical_assets).is_ok()
    }
}

#[derive(Debug)]
pub struct GpuDurableSaveManifest {
    save_path: PathBuf,
    asset_root: PathBuf,
    _output_budget: Option<alife_storage::OutputBudget>,
    owned_reclaim: bool,
}

impl Clone for GpuDurableSaveManifest {
    fn clone(&self) -> Self {
        Self {
            save_path: self.save_path.clone(),
            asset_root: self.asset_root.clone(),
            _output_budget: self._output_budget.clone(),
            owned_reclaim: false,
        }
    }
}

impl PartialEq for GpuDurableSaveManifest {
    fn eq(&self, other: &Self) -> bool {
        self.save_path == other.save_path
            && self.asset_root == other.asset_root
            && self._output_budget == other._output_budget
    }
}

impl Eq for GpuDurableSaveManifest {}

struct EncodedArtifact {
    bytes: Vec<u8>,
    digest: PortableAssetDigest,
}

impl EncodedArtifact {
    fn new(save: &PortableSaveFile) -> Result<Self, GameAppShellError> {
        let bytes = serde_json::to_vec_pretty(save)?;
        let digest = PortableAssetDigest::for_bytes(&bytes);
        Ok(Self { bytes, digest })
    }
}

impl GpuDurableSaveManifest {
    pub fn open(save_path: impl Into<PathBuf>, asset_root: impl AsRef<Path>) -> Result<Self, GameAppShellError> {
        Self::open_loaded(save_path, asset_root).map(|(d, _)| d)
    }

    fn open_handle(save_path: PathBuf, asset_root: &Path) -> Result<Self, GameAppShellError> {
        let (asset_root, canonical_save) = (fs::canonicalize(asset_root)?, fs::canonicalize(save_path)?);
        Ok(Self {
            _output_budget: alife_storage::budget_for(&canonical_save)?,
            save_path: canonical_save,
            asset_root,
            owned_reclaim: false,
        })
    }

    pub fn try_claim_owned_reclamation(&mut self) -> bool {
        if is_owned_store_directory(&self.asset_root) {
            self.owned_reclaim = true;
            true
        } else {
            false
        }
    }

    pub fn is_owned_reclamation_active(&self) -> bool {
        self.owned_reclaim
    }

    pub fn reclaim_owned_after_publish(
        &self,
        _store: &GpuCheckpointAssetStore,
        prior_head: &GpuLoadedSaveManifest,
        published_head: &GpuLoadedSaveManifest,
    ) {
        if !self.owned_reclaim {
            return;
        }
        reclaim_unreferenced_gpu_assets(&self.asset_root, &[&prior_head.save, &published_head.save]);
    }

    pub fn open_loaded(
        save_path: impl Into<PathBuf>,
        asset_root: impl AsRef<Path>,
    ) -> Result<(Self, GpuLoadedSaveManifest), GameAppShellError> {
        let durable = Self::open_handle(save_path.into(), asset_root.as_ref())?;
        let loaded = durable.load()?;
        Ok((durable, loaded))
    }

    pub fn open_verified_with_proof(
        save_path: impl Into<PathBuf>,
        asset_root: impl AsRef<Path>,
    ) -> Result<(Self, GpuLoadedSaveManifest, Option<GpuVerifiedManifestProof>), GameAppShellError> {
        let durable = Self::open_handle(save_path.into(), asset_root.as_ref())?;
        let (loaded, proof) = durable.load_verified_with_proof()?;
        Ok((durable, loaded, proof))
    }

    pub fn save_path(&self) -> &Path {
        &self.save_path
    }

    pub fn asset_root(&self) -> &Path {
        &self.asset_root
    }

    fn sleep_journal_path(&self) -> Result<PathBuf, GameAppShellError> {
        let name = self
            .save_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| invalid("GPU checkpoint save manifest requires a UTF-8 file name"))?;
        Ok(self.save_path.with_file_name(format!(".{name}.sleep-journal-v2.json")))
    }

    pub fn load(&self) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        self.load_inner(false).map(|(loaded, _)| loaded)
    }

    fn load_verified_with_proof(
        &self,
    ) -> Result<(GpuLoadedSaveManifest, Option<GpuVerifiedManifestProof>), GameAppShellError> {
        let (loaded, proofs) = self.load_inner(true)?;
        let (save_proof, journal_path, journal_proof) = proofs.expect("capture_proof requested");
        let proof = loaded
            .save
            .creatures
            .iter()
            .all(|c| c.composite_genetics.is_none() && c.lifetime_state_asset.is_none())
            .then(|| GpuVerifiedManifestProof {
                save_path: self.save_path.clone(),
                asset_root: self.asset_root.clone(),
                save_proof,
                journal_path,
                journal_proof,
                assets: loaded.save.assets.clone(),
            });
        Ok((loaded, proof))
    }

    fn load_inner(
        &self,
        capture_proof: bool,
    ) -> Result<(GpuLoadedSaveManifest, Option<(FileProof, PathBuf, Option<FileProof>)>), GameAppShellError> {
        let bytes = fs::read(&self.save_path)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| invalid("GPU checkpoint save must be valid UTF-8 JSON"))?;
        let save = PortableSaveFile::from_json_str(text)?;
        save.validate_with_asset_root(&self.asset_root)?;
        let exact = GpuExactSave::new(save)?;
        let save_content = PortableAssetDigest::for_bytes(&bytes);
        let journal_path = self.sleep_journal_path()?;

        let (generation, digest, verified_journal_len, journal_proof) = if journal_path.is_file() {
            let jbytes = fs::read(&journal_path)?;
            let parsed: PublishedJournalFile = serde_json::from_slice(&jbytes)?;
            let states = exact_base_sleep_states(&exact.save)?;
            let disposition = validate_journal_against_exact_base(
                &parsed.journal,
                &exact.anchor.0,
                exact.save.world.tick,
                &states,
            )?;
            let jp = capture_proof.then(|| FileProof::for_bytes(&jbytes));
            match parsed.publication_generation {
                Some(gen) => {
                    bail_if!(
                        gen == 0 || disposition != SleepJournalAnchorDisposition::Current,
                        invalid("GPU checkpoint sleep journal does not match its save")
                    );
                    let digest = GpuSaveManifestDigest::for_generation(
                        save_content,
                        gen,
                        parsed.journal.journal_digest,
                    );
                    (Some(gen), digest, Some(parsed.journal.entries.len()), jp)
                }
                None => {
                    let count = match disposition {
                        SleepJournalAnchorDisposition::Current => parsed.journal.entries.len(),
                        SleepJournalAnchorDisposition::Superseded => 0,
                    };
                    (None, GpuSaveManifestDigest::for_bytes(&bytes), Some(count), jp)
                }
            }
        } else {
            (None, GpuSaveManifestDigest::for_bytes(&bytes), None, None)
        };

        let proofs = capture_proof.then(|| (FileProof::for_bytes(&bytes), journal_path, journal_proof));
        Ok((
            GpuLoadedSaveManifest {
                exact: Arc::new(exact),
                digest,
                generation,
                verified_journal_len,
            },
            proofs,
        ))
    }

    pub fn published_journal_len(&self, base: &GpuLoadedSaveManifest) -> Result<usize, GameAppShellError> {
        match base.verified_journal_len {
            Some(len) => Ok(len),
            None => Ok(self.load_sleep_transaction_journal(base)?.entries.len()),
        }
    }

    pub fn load_sleep_transaction_journal(
        &self,
        base: &GpuLoadedSaveManifest,
    ) -> Result<GpuSleepTransactionJournalV2, GameAppShellError> {
        let path = self.sleep_journal_path()?;
        if !path.is_file() {
            return Ok(GpuSleepTransactionJournalV2::empty(base)?);
        }
        let bytes = fs::read(&path)?;
        let parsed: PublishedJournalFile = serde_json::from_slice(&bytes)?;
        let states = exact_base_sleep_states(&base.save)?;
        match validate_journal_against_exact_base(
            &parsed.journal,
            &base.exact_save_anchor_digest()?.0,
            base.save.world.tick,
            &states,
        )? {
            SleepJournalAnchorDisposition::Current => Ok(parsed.journal),
            SleepJournalAnchorDisposition::Superseded => {
                if parsed.publication_generation.is_some() && base.generation.is_some() {
                    return Err(invalid("GPU checkpoint sleep journal does not match its save"));
                }
                Ok(GpuSleepTransactionJournalV2::empty(base)?)
            }
        }
    }

    pub fn publish_sleep_transaction_journal(
        &self,
        base: &GpuLoadedSaveManifest,
        journal: &GpuSleepTransactionJournalV2,
    ) -> Result<(), GameAppShellError> {
        self.publish_sleep_transaction_journal_profiled(base, journal, false).map(|_| ())
    }

    pub fn publish_sleep_transaction_journal_profiled(
        &self,
        base: &GpuLoadedSaveManifest,
        journal: &GpuSleepTransactionJournalV2,
        measure: bool,
    ) -> Result<GpuSleepJournalPublicationReceipt, GameAppShellError> {
        let mut timing = GpuSleepJournalPublicationTiming::default();
        verify_publish_target_matches_owned_store(&self.save_path, &self.asset_root)?;
        timed(measure, &mut timing.input_validation_wall_ns, || -> Result<(), GameAppShellError> {
            journal.validate()?;
            let states = exact_base_sleep_states(&base.save)?;
            bail_if!(
                validate_journal_against_exact_base(
                    journal,
                    &base.exact_save_anchor_digest()?.0,
                    base.save.world.tick,
                    &states
                )? != SleepJournalAnchorDisposition::Current,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
            Ok(())
        })?;
        let _guard = timed(measure, &mut timing.cas_lock_wait_wall_ns, || lock_cas(&self.save_path))?;
        let current = timed(measure, &mut timing.cas_base_reload_wall_ns, || self.load())?;
        base.digest.verify_current(&current.digest)?;
        if base.generation.is_none() {
            bail_if!(current.save != base.save, ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let next_gen = current.generation.unwrap_or(0).saturating_add(1);
        let journal_bytes = timed(measure, &mut timing.journal_encode_wall_ns, || {
            serde_json::to_vec_pretty(&PublishedJournalFile {
                publication_generation: Some(next_gen),
                journal: journal.clone(),
            })
        })?;
        let journal_path = self.sleep_journal_path()?;
        timed(measure, &mut timing.journal_artifact_write_wall_ns, || {
            write_atomic_file(&journal_path, &journal_bytes)
        })?;
        let digest =
            GpuSaveManifestDigest::for_generation(current.digest.save_content.clone(), next_gen, journal.journal_digest);
        let published = GpuLoadedSaveManifest {
            exact: Arc::clone(&current.exact),
            digest,
            generation: Some(next_gen),
            verified_journal_len: Some(journal.entries.len()),
        };
        Ok(GpuSleepJournalPublicationReceipt { published, timing })
    }

    pub fn replacement_digest(
        &self,
        replacement: &PortableSaveFile,
    ) -> Result<GpuSaveManifestDigest, GameAppShellError> {
        replacement.validate_with_asset_root(&self.asset_root)?;
        Ok(GpuSaveManifestDigest { save_content: PortableAssetDigest::for_pretty_json(replacement)?, authority: None })
    }

    fn publish_replacement_under_lock(
        &self,
        replacement: &PortableSaveFile,
        encoded: &EncodedArtifact,
        prior_generation: Option<u64>,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let next_gen = prior_generation.unwrap_or(0).saturating_add(1);
        let exact = GpuExactSave::new(replacement.clone())?;
        let journal = GpuSleepTransactionJournalV2::try_new(exact.anchor.0.clone(), replacement.world.tick, Vec::new())?;
        let journal_bytes = serde_json::to_vec_pretty(&PublishedJournalFile {
            publication_generation: Some(next_gen),
            journal: journal.clone(),
        })?;
        write_atomic_file(&self.save_path, &encoded.bytes)?;
        let journal_path = self.sleep_journal_path()?;
        write_atomic_file(&journal_path, &journal_bytes)?;
        let digest = GpuSaveManifestDigest::for_generation(encoded.digest.clone(), next_gen, journal.journal_digest);
        Ok(GpuLoadedSaveManifest {
            exact: Arc::new(exact),
            digest,
            generation: Some(next_gen),
            verified_journal_len: Some(0),
        })
    }

    fn snapshot_path(req: &Path) -> Result<PathBuf, GameAppShellError> {
        let req = if req.is_absolute() { req.to_path_buf() } else { std::env::current_dir()?.join(req) };
        let parent = req.parent().ok_or_else(|| invalid("GPU checkpoint save manifest has no parent directory"))?;
        fs::create_dir_all(parent)?;
        let file_name = req.file_name().ok_or_else(|| invalid("GPU checkpoint save manifest requires a file name"))?;
        let path = fs::canonicalize(parent)?.join(file_name);
        check_manifest_destination(&path)?;
        Ok(path)
    }

    fn existing_snapshot(path: &Path) -> Result<Option<PathBuf>, GameAppShellError> {
        match fs::canonicalize(path) {
            Ok(resolved) => {
                check_manifest_destination(&resolved)?;
                Ok(Some(resolved))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn complete_manual_save(
        &self,
        destination: &Path,
        published: &GpuLoadedSaveManifest,
    ) -> Result<(), GameAppShellError> {
        if let Some(error) = self.complete_manual_save_for_checkpoint(destination, published)? {
            return Err(error.into());
        }
        Ok(())
    }

    pub fn complete_manual_save_for_checkpoint(
        &self,
        destination: &Path,
        published: &GpuLoadedSaveManifest,
    ) -> Result<Option<std::io::Error>, GameAppShellError> {
        if destination == self.save_path {
            return self.refresh_committed_recency(published);
        }
        let path = Self::snapshot_path(destination)?;
        if path == self.save_path {
            return self.refresh_committed_recency(published);
        }
        let existing = Self::existing_snapshot(&path)?;
        if existing.as_ref() == Some(&self.save_path) {
            return self.refresh_committed_recency(published);
        }
        if is_owned_store_directory(&self.asset_root) {
            let mut materialized = materialize_owned_copy_assets(&path, &self.asset_root, &[&published.save.assets])?;
            Self::publish_snapshot(path, materialized.asset_root(), &published.save)?;
            materialized.disarm();
        } else {
            Self::publish_snapshot(path, &self.asset_root, &published.save)?;
        }
        Ok(None)
    }

    fn refresh_committed_recency(
        &self,
        published: &GpuLoadedSaveManifest,
    ) -> Result<Option<std::io::Error>, GameAppShellError> {
        let _guard = match lock_cas(&self.save_path) {
            Ok(guard) => guard,
            Err(GameAppShellError::Io(error)) => return Ok(Some(error)),
            Err(error) => return Err(error),
        };
        let current = self.load()?;
        published.digest.verify_current(&current.digest)?;
        let file = match OpenOptions::new().write(true).open(&self.save_path) {
            Ok(file) => file,
            Err(error) => return Ok(Some(error)),
        };
        Ok(file.set_modified(std::time::SystemTime::now()).err())
    }

    pub fn publish_snapshot(
        save_path: impl AsRef<Path>,
        asset_root: impl AsRef<Path>,
        replacement: &PortableSaveFile,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        Self::publish_snapshot_loaded(save_path, asset_root, replacement).map(|(_, loaded)| loaded)
    }

    pub fn publish_snapshot_loaded(
        save_path: impl AsRef<Path>,
        asset_root: impl AsRef<Path>,
        replacement: &PortableSaveFile,
    ) -> Result<(Self, GpuLoadedSaveManifest), GameAppShellError> {
        let asset_root = fs::canonicalize(asset_root)?;
        let save_path = Self::snapshot_path(save_path.as_ref())?;
        let _ = Self::existing_snapshot(&save_path)?;
        verify_publish_target_matches_owned_store(&save_path, &asset_root)?;
        replacement.validate_with_asset_root(&asset_root)?;
        let encoded = EncodedArtifact::new(replacement)?;
        let durable = Self {
            _output_budget: alife_storage::budget_for(&save_path)?,
            save_path,
            asset_root,
            owned_reclaim: false,
        };
        let _guard = lock_cas(&durable.save_path)?;
        let prior_generation = if durable.save_path.is_file() {
            durable.load().ok().and_then(|loaded| loaded.generation)
        } else {
            None
        };
        let published = durable.publish_replacement_under_lock(replacement, &encoded, prior_generation)?;
        Ok((durable, published))
    }

    pub fn compare_and_swap(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<GpuSaveManifestCasOutcome, GameAppShellError> {
        self.compare_and_swap_loaded(expected, replacement).map(|(outcome, _)| outcome)
    }

    pub fn compare_and_swap_loaded(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest), GameAppShellError> {
        let encoded = self.encode_replacement(replacement)?;
        let guard = lock_cas(&self.save_path)?;
        self.compare_and_swap_under_lock(&guard, expected, replacement, encoded, CheckpointCas::Idempotent, true)
    }

    pub fn compare_and_swap_loaded_for_checkpoint(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<Option<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest)>, GameAppShellError> {
        self.checkpoint_cas(expected, replacement, CheckpointCas::Idempotent)
    }

    pub fn compare_and_swap_checkpoint_with_restore(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
        restored_journal: Option<(usize, [u64; 4])>,
    ) -> Result<Option<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest)>, GameAppShellError> {
        let mode = match restored_journal {
            Some((count, digest)) => CheckpointCas::RetireRestored { count, digest },
            None => CheckpointCas::Live,
        };
        self.checkpoint_cas(expected, replacement, mode)
    }

    fn checkpoint_cas(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
        mode: CheckpointCas,
    ) -> Result<Option<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest)>, GameAppShellError> {
        let encoded = self.encode_replacement(replacement)?;
        let guard = match acquire_publication_lock(&self.save_path)? {
            PublicationLock::Held(guard) => guard,
            PublicationLock::Contended(_) => {
                let prior = self.load()?;
                expected.verify_current(&prior.digest)?;
                self.verify_checkpoint_journal(&prior, mode)?;
                return Ok(None);
            }
        };
        self.compare_and_swap_under_lock(&guard, expected, replacement, encoded, mode, false).map(Some)
    }

    pub fn pin_unpublished_manual_base(
        &self,
        expected: &GpuLoadedSaveManifest,
        count: usize,
        restored: Option<[u64; 4]>,
    ) -> Result<PublicationGuard, GameAppShellError> {
        let guard = try_acquire_publication_lock(&self.save_path)
            .ok_or_else(|| invalid("cannot exclude concurrent checkpoint publication"))?;
        verify_publish_target_matches_owned_store(&self.save_path, &self.asset_root)?;
        let current = self.load()?;
        expected.digest.verify_current(&current.digest)?;
        bail_if!(
            current.generation != expected.generation
                || !current.same_exact_save(expected)
                || self.published_journal_len(&current)? != count,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        self.verify_checkpoint_journal(
            &current,
            restored.map_or(CheckpointCas::Live, |digest| CheckpointCas::RetireRestored { count, digest }),
        )?;
        Ok(guard)
    }

    fn verify_checkpoint_journal(
        &self,
        current: &GpuLoadedSaveManifest,
        mode: CheckpointCas,
    ) -> Result<(), GameAppShellError> {
        if let CheckpointCas::RetireRestored { count, digest } = mode {
            let journal = self.load_sleep_transaction_journal(current)?;
            bail_if!(
                count == 0 || journal.entries.len() != count || journal.journal_digest != digest,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
        } else if current.generation.is_none() {
            let count = self.published_journal_len(current)?;
            bail_if!(
                matches!(mode, CheckpointCas::Live) && count != 0,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
        }
        Ok(())
    }

    fn encode_replacement(&self, replacement: &PortableSaveFile) -> Result<EncodedArtifact, GameAppShellError> {
        verify_publish_target_matches_owned_store(&self.save_path, &self.asset_root)?;
        replacement.validate_with_asset_root(&self.asset_root)?;
        EncodedArtifact::new(replacement)
    }

    fn compare_and_swap_under_lock(
        &self,
        _guard: &PublicationGuard,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
        encoded: EncodedArtifact,
        mode: CheckpointCas,
        run_reclaim: bool,
    ) -> Result<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest), GameAppShellError> {
        let current = self.load()?;
        let identical = current.digest.save_content == encoded.digest;
        let live_writer = !matches!(mode, CheckpointCas::Idempotent);
        if live_writer || !identical {
            expected.verify_current(&current.digest)?;
        }
        if live_writer {
            self.verify_checkpoint_journal(&current, mode)?;
        }
        if identical && !matches!(mode, CheckpointCas::RetireRestored { .. }) {
            return Ok((
                GpuSaveManifestCasOutcome::AlreadyApplied { replacement_digest: current.digest.clone() },
                current,
            ));
        }
        let published = if identical {
            bail_if!(current.save != *replacement, ScaffoldContractError::ConsolidationGenerationMismatch);
            let next_gen = current.generation.unwrap_or(0).saturating_add(1);
            let empty = GpuSleepTransactionJournalV2::empty(&current)?;
            let journal_bytes = serde_json::to_vec_pretty(&PublishedJournalFile {
                publication_generation: Some(next_gen),
                journal: empty.clone(),
            })?;
            write_atomic_file(&self.sleep_journal_path()?, &journal_bytes)?;
            let digest =
                GpuSaveManifestDigest::for_generation(current.digest.save_content.clone(), next_gen, empty.journal_digest);
            GpuLoadedSaveManifest {
                exact: Arc::clone(&current.exact),
                digest,
                generation: Some(next_gen),
                verified_journal_len: Some(0),
            }
        } else {
            let published = self.publish_replacement_under_lock(replacement, &encoded, current.generation)?;
            if run_reclaim && self.owned_reclaim {
                reclaim_unreferenced_gpu_assets(&self.asset_root, &[&current.save, &published.save]);
            }
            published
        };
        Ok((GpuSaveManifestCasOutcome::Replaced { replacement_digest: published.digest.clone() }, published))
    }
}

fn write_atomic_file(destination: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    let parent = destination.parent().ok_or_else(|| invalid("GPU checkpoint destination has no parent directory"))?;
    let name = destination
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("GPU checkpoint destination requires a UTF-8 file name"))?;
    let temp = parent.join(format!(
        ".{name}.gpu-cas-{}-{}.tmp",
        std::process::id(),
        SAVE_CAS_NONCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&temp)?;
    let write_res = (|| -> std::io::Result<()> {
        alife_storage::write_all(&temp, &mut file, bytes)?;
        file.sync_all()?;
        drop(file);
        alife_storage::rename(&temp, destination)?;
        sync_parent_directory(parent)?;
        if !file_equals_bytes(destination, bytes)? {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "atomic save verification mismatch"));
        }
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = alife_storage::remove_file(&temp);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(unix)]
fn sync_parent_directory(parent: &Path) -> std::io::Result<()> {
    fs::File::open(parent)?.sync_all()
}
#[cfg(not(unix))]
fn sync_parent_directory(_parent: &Path) -> std::io::Result<()> {
    Ok(())
}

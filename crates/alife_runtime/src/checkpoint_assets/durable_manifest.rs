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
    has_no_reparse_ancestors, is_owned_store_directory, materialize_owned_copy_assets, record_committed_generation,
    verify_publish_target_matches_owned_store, AssetLease, OwnedReclaimOwner,
};
#[cfg(windows)]
use super::owned_store::{parse_any_save_generation, reclaim_superseded_exact_generations};
use crate::GameAppShellError;

// Serialize publications in the same canonical directory, including aliases
// of the destination. Independent worlds need not wait for each other's I/O.
static SAVE_CAS_GUARDS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
static SAVE_CAS_NONCE: AtomicU64 = AtomicU64::new(1);
#[cfg(test)]
thread_local! {
    static AUTHORITY_TEST_FAILURE_STAGE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
pub const GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION: u16 = 2;
pub const GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES: usize = 4096;
const SLEEP_JOURNAL_DIGEST_DOMAIN: &[u8] = b"alife.gpu.sleep-transaction-journal.v2";
const GPU_CHECKPOINT_AUTHORITY_SCHEMA: &str = "alife.gpu-checkpoint-authority";
const GPU_CHECKPOINT_AUTHORITY_SCHEMA_VERSION: u16 = 1;
const GPU_CHECKPOINT_AUTHORITY_DIGEST_DOMAIN: &[u8] = b"alife.gpu-checkpoint-authority.v1";
const AUTHORITY_STAGE_SAVE_PREPARED: u64 = 1;
const AUTHORITY_STAGE_JOURNAL_PREPARED: u64 = 2;
const AUTHORITY_STAGE_POINTER_COMMIT: u64 = 3;
const AUTHORITY_STAGE_REOPEN: u64 = 4;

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

pub(super) const PUBLISH_LOCK: &str = ".gpu-checkpoint-publish.lock";

// Authority artifacts contain valid JSON saves but are immutable. Only
// the public manifest may be replaced. Keep this grammar in sync with
// authority_artifact_file_name, including older generations.
pub(super) fn reserved_publication_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false };
    let name = name.trim_end_matches([' ', '.']).to_ascii_lowercase();
    if name == PUBLISH_LOCK {
        return true;
    }
    let Some(stem) = name.strip_prefix('.').and_then(|s| s.strip_suffix(".json")) else { return false };
    if stem.ends_with(".sleep-journal-v2") {
        return true;
    }
    let Some((base, tag)) = stem.rsplit_once('.') else { return false };
    let Some(parts) = tag.strip_prefix("save-g").or_else(|| tag.strip_prefix("sleep-journal-v2-g")) else {
        return false;
    };
    let Some((generation, digest)) = parts.split_once('-') else { return false };
    !base.is_empty()
        && generation.len() == 20
        && generation.bytes().all(|c| c.is_ascii_digit())
        && digest.len() == 16
        && digest.bytes().all(|c| c.is_ascii_hexdigit())
}

fn check_manifest_destination(path: &Path) -> Result<(), GameAppShellError> {
    bail_if!(
        reserved_publication_name(path),
        invalid("GPU checkpoint destination is reserved for immutable artifacts or publication locking")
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

fn lock_cas(path: &Path) -> Result<PublicationGuard, GameAppShellError> {
    match acquire_publication_lock(path)? {
        PublicationLock::Held(guard) => Ok(guard),
        PublicationLock::Contended(error) => Err(error.into()),
    }
}

fn windows_lock_contention(error: &std::io::Error) -> bool {
    // ERROR_SHARING_VIOLATION or ERROR_LOCK_VIOLATION.
    cfg!(windows) && matches!(error.raw_os_error(), Some(32 | 33))
}

fn acquire_publication_lock(path: &Path) -> Result<PublicationLock, GameAppShellError> {
    check_manifest_destination(path)?;
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    path.parent().hash(&mut hash);
    let guard = &SAVE_CAS_GUARDS[hash.finish() as usize % SAVE_CAS_GUARDS.len()];
    let local = guard.lock().map_err(|_| invalid("GPU checkpoint save CAS lock was poisoned"))?;
    // Atomic replace changes the manifest's file identity. Lock a stable,
    // empty sibling across processes until validation or rollback completes.
    // Never unlink the lock file: other handles may already be waiting on it.
    let opened =
        OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path.with_file_name(PUBLISH_LOCK));
    let file = match opened {
        // Only opening this stable sibling can report precommit contention.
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
    let started = measure.then(Instant::now);
    let out = f();
    if let Some(s) = started {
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

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
enum AuthorityTestFailureStage {
    SavePrepared = AUTHORITY_STAGE_SAVE_PREPARED,
    JournalPrepared = AUTHORITY_STAGE_JOURNAL_PREPARED,
    PointerCommit = AUTHORITY_STAGE_POINTER_COMMIT,
    Reopen = AUTHORITY_STAGE_REOPEN,
}

#[cfg(test)]
fn set_authority_test_failure(stage: AuthorityTestFailureStage) {
    AUTHORITY_TEST_FAILURE_STAGE.set(stage as u64);
}

fn maybe_fail_authority_stage(stage: u64) -> Result<(), GameAppShellError> {
    #[cfg(test)]
    if AUTHORITY_TEST_FAILURE_STAGE.get() == stage {
        AUTHORITY_TEST_FAILURE_STAGE.set(0);
        return Err(invalid(format!("injected GPU checkpoint authority failure at stage {stage}")));
    }
    let _ = stage;
    Ok(())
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
                    // The lost GPU job must have come from the exact checkpoint.
                    // Once this resident has advanced, any submission in this
                    // journal belongs to the current process and cannot be remapped.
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
    // A job number names one submission across the whole population. Check
    // the exact base as well, including sleepers with no journal entry.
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSaveManifestDigest {
    save_content: PortableAssetDigest,
    authority: Option<[u64; 4]>,
}

impl GpuSaveManifestDigest {
    fn for_bytes(bytes: &[u8]) -> Self {
        Self { save_content: PortableAssetDigest::for_bytes(bytes), authority: None }
    }
    fn for_authority(save_content: PortableAssetDigest, authority: [u64; 4]) -> Self {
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GpuCheckpointAuthoritySaveArtifactV1 {
    pub(super) file_name: String,
    digest: PortableAssetDigest,
    size_bytes: u64,
    save_schema: String,
    save_schema_version: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GpuCheckpointAuthorityJournalArtifactV1 {
    pub(super) file_name: String,
    digest: PortableAssetDigest,
    size_bytes: u64,
    journal_schema_version: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GpuCheckpointAuthorityPointerV1 {
    schema: String,
    schema_version: u16,
    pub(super) generation: u64,
    prior_generation: Option<u64>,
    prior_authority_digest: Option<[u64; 4]>,
    asset_manifest_identity: PortableAssetDigest,
    pub(super) save: GpuCheckpointAuthoritySaveArtifactV1,
    pub(super) journal: GpuCheckpointAuthorityJournalArtifactV1,
    authority_digest: [u64; 4],
}

impl GpuCheckpointAuthorityPointerV1 {
    fn try_new(
        generation: u64,
        prior: Option<&Self>,
        asset_manifest_identity: PortableAssetDigest,
        save: GpuCheckpointAuthoritySaveArtifactV1,
        journal: GpuCheckpointAuthorityJournalArtifactV1,
    ) -> Result<Self, GameAppShellError> {
        let mut p = Self {
            schema: GPU_CHECKPOINT_AUTHORITY_SCHEMA.to_string(),
            schema_version: GPU_CHECKPOINT_AUTHORITY_SCHEMA_VERSION,
            generation,
            prior_generation: prior.map(|v| v.generation),
            prior_authority_digest: prior.map(|v| v.authority_digest),
            asset_manifest_identity,
            save,
            journal,
            authority_digest: [0; 4],
        };
        p.authority_digest = p.recompute_digest();
        p.validate()?;
        Ok(p)
    }

    pub(super) fn validate(&self) -> Result<(), GameAppShellError> {
        self.asset_manifest_identity.validate_format()?;
        self.save.digest.validate_format()?;
        self.journal.digest.validate_format()?;
        let prior_ok = if self.generation == 0 {
            false
        } else if self.generation == 1 {
            self.prior_generation.is_none() && self.prior_authority_digest.is_none()
        } else {
            self.prior_generation == Some(self.generation - 1) && self.prior_authority_digest.is_some()
        };
        bail_if!(
            self.schema != GPU_CHECKPOINT_AUTHORITY_SCHEMA
                || self.schema_version != GPU_CHECKPOINT_AUTHORITY_SCHEMA_VERSION
                || !prior_ok
                || self.save.size_bytes == 0
                || self.save.save_schema.is_empty()
                || self.save.save_schema_version == 0
                || !valid_authority_artifact_file_name(&self.save.file_name)
                || self.journal.size_bytes == 0
                || self.journal.journal_schema_version != GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION
                || !valid_authority_artifact_file_name(&self.journal.file_name)
                || self.authority_digest != self.recompute_digest(),
            invalid("GPU checkpoint authority pointer is malformed or unsupported")
        );
        Ok(())
    }

    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(GPU_CHECKPOINT_AUTHORITY_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64(self.generation);
        match (self.prior_generation, self.prior_authority_digest) {
            (Some(g), Some(dig)) => {
                d.write_some();
                d.write_u64(g);
                for w in dig {
                    d.write_u64(w);
                }
            }
            _ => d.write_none(),
        }
        d.write_utf8(&self.asset_manifest_identity.0);
        d.write_utf8(&self.save.file_name);
        d.write_utf8(&self.save.digest.0);
        d.write_u64(self.save.size_bytes);
        d.write_utf8(&self.save.save_schema);
        d.write_u16(self.save.save_schema_version);
        d.write_utf8(&self.journal.file_name);
        d.write_utf8(&self.journal.digest.0);
        d.write_u64(self.journal.size_bytes);
        d.write_u16(self.journal.journal_schema_version);
        d.finish256()
    }
}

/// All journal generations based on one validated save share its immutable value.
/// A changed save must be published as a new exact generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuLoadedSaveManifest {
    exact: Arc<GpuExactSave>,
    pub digest: GpuSaveManifestDigest,
    authority: GpuCheckpointAuthoritySource,
    // A v1 authority generation binds a specific journal. Legacy direct
    // files do not: their separate journal is checked only when needed.
    verified_journal_len: Option<usize>,
    asset_lease: AssetLease,
    #[cfg(feature = "epoch-reader-leases")]
    _reader: crate::epoch_readers::Lease,
}

/// Decoded checkpoint and its canonical serialized identity. The raw artifact
/// digest can differ on older saves that used different whitespace or defaults.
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

// Preserve read access to loaded.save without exposing a way to mutate the
// validated save while retaining its old journal anchor.
impl std::ops::Deref for GpuLoadedSaveManifest {
    type Target = GpuExactSave;
    fn deref(&self) -> &Self::Target {
        &self.exact
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(clippy::large_enum_variant, reason = "this infrequent durable snapshot keeps its generation evidence inline")]
enum GpuCheckpointAuthoritySource {
    LegacyDirectV1,
    GenerationV1(GpuCheckpointAuthorityPointerV1),
}

impl GpuCheckpointAuthoritySource {
    fn generation(&self) -> Option<&GpuCheckpointAuthorityPointerV1> {
        match self {
            Self::LegacyDirectV1 => None,
            Self::GenerationV1(p) => Some(p),
        }
    }
}

impl GpuLoadedSaveManifest {
    pub fn exact_save_anchor_digest(&self) -> Result<PortableAssetDigest, ScaffoldContractError> {
        Ok(self.exact.anchor.clone())
    }

    pub fn same_exact_save(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.exact, &other.exact) || self.exact == other.exact
    }

    /// Take ownership for an independent edit or handoff, leaving any other
    /// loaded generation and the files it names unchanged.
    pub fn into_save(self) -> PortableSaveFile {
        Arc::unwrap_or_clone(self.exact).save
    }

    pub fn authority_generation(&self) -> Option<u64> {
        self.authority.generation().map(|p| p.generation)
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
enum VerifiedManifestArtifacts {
    GenerationV1 { save_path: PathBuf, save: FileProof, journal_path: PathBuf, journal: FileProof },
    LegacyDirectV1 { journal_path: PathBuf, journal: Option<FileProof> },
}

/// Cryptographic proof of the exact files validated by a cold manifest open
/// (including its published journal), allowing unchanged saves to revalidate
/// without re-decoding or re-serializing the full `PortableSaveFile`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuVerifiedManifestProof {
    save_path: PathBuf,
    asset_root: PathBuf,
    pointer: FileProof,
    artifacts: VerifiedManifestArtifacts,
    assets: alife_world::persistence::AssetManifest,
}

impl GpuVerifiedManifestProof {
    pub fn save_path(&self) -> &Path {
        &self.save_path
    }

    pub fn asset_root(&self) -> &Path {
        &self.asset_root
    }

    /// Re-check canonical identity, storage budget, exact bytes for the pointer
    /// and bound/legacy artifacts, and live world assets. Any change, lock
    /// contention, or I/O error returns `false` so callers fall back to a full
    /// cold open.
    pub fn revalidate(&self, save_path: &Path, asset_root: &Path) -> bool {
        let (Ok(canonical_save), Ok(canonical_assets)) = (fs::canonicalize(save_path), fs::canonicalize(asset_root))
        else {
            return false;
        };
        if canonical_save != self.save_path || canonical_assets != self.asset_root {
            return false;
        }
        let Ok(_budget) = alife_storage::budget_for(&canonical_save) else {
            return false;
        };
        let Ok(_asset_lease) = AssetLease::try_acquire_shared(&canonical_assets) else {
            return false;
        };
        #[cfg(feature = "epoch-reader-leases")]
        let _loading = crate::epoch_readers::Lease::reserve(&canonical_assets, || None);
        if !self.pointer.matches_path(&canonical_save).unwrap_or(false) {
            return false;
        }
        let artifacts_ok = match &self.artifacts {
            VerifiedManifestArtifacts::GenerationV1 { save_path, save, journal_path, journal } => {
                save.matches_path(save_path).unwrap_or(false) && journal.matches_path(journal_path).unwrap_or(false)
            }
            VerifiedManifestArtifacts::LegacyDirectV1 { journal_path, journal } => match journal {
                Some(proof) => proof.matches_path(journal_path).unwrap_or(false),
                None => matches!(journal_path.try_exists(), Ok(false)),
            },
        };
        artifacts_ok && self.assets.validate_with_root(&canonical_assets).is_ok()
    }
}

#[derive(Debug)]
pub struct GpuDurableSaveManifest {
    save_path: PathBuf,
    asset_root: PathBuf,
    _output_budget: Option<alife_storage::OutputBudget>,
    requested_reparse_free: bool,
    owned_reclaim: Option<OwnedReclaimOwner>,
}

impl Clone for GpuDurableSaveManifest {
    fn clone(&self) -> Self {
        // Exclusive reclamation ownership never duplicates onto clones.
        Self {
            save_path: self.save_path.clone(),
            asset_root: self.asset_root.clone(),
            _output_budget: self._output_budget.clone(),
            requested_reparse_free: self.requested_reparse_free,
            owned_reclaim: None,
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

pub(super) fn parse_authority_pointer(
    bytes: &[u8],
) -> Result<Option<GpuCheckpointAuthorityPointerV1>, GameAppShellError> {
    // Skip all compatibility payloads while reading the pointer. A missing
    // field denotes a legacy save, but an explicit null must still fail.
    #[derive(Deserialize)]
    struct Header {
        #[serde(default, deserialize_with = "present")]
        gpu_checkpoint_authority: Option<GpuCheckpointAuthorityPointerV1>,
    }
    fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<GpuCheckpointAuthorityPointerV1>, D::Error> {
        GpuCheckpointAuthorityPointerV1::deserialize(d).map(Some)
    }
    Ok(serde_json::from_slice::<Header>(bytes)?.gpu_checkpoint_authority)
}

struct EncodedArtifact {
    bytes: Vec<u8>,
    digest: PortableAssetDigest,
}

enum AuthorityReopen<'a> {
    PreparedSave(&'a EncodedArtifact),
    ReusedSave { journal_len: usize },
}

impl EncodedArtifact {
    fn new(value: &impl Serialize) -> Result<Self, GameAppShellError> {
        let bytes = serde_json::to_vec_pretty(value)?;
        Ok(Self { digest: PortableAssetDigest::for_bytes(&bytes), bytes })
    }
}

impl GpuDurableSaveManifest {
    fn sleep_journal_path(&self) -> Result<PathBuf, GameAppShellError> {
        let name = self
            .save_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| invalid("GPU checkpoint save manifest requires a UTF-8 file name"))?;
        Ok(self.save_path.with_file_name(format!(".{name}.sleep-journal-v2.json")))
    }

    pub fn open(save_path: impl Into<PathBuf>, asset_root: impl AsRef<Path>) -> Result<Self, GameAppShellError> {
        Self::open_loaded(save_path, asset_root).map(|(d, _)| d)
    }

    fn open_handle(save_path: PathBuf, asset_root: &Path) -> Result<Self, GameAppShellError> {
        let requested_reparse_free = has_no_reparse_ancestors(&save_path) && has_no_reparse_ancestors(asset_root);
        let (asset_root, canonical_save) = (fs::canonicalize(asset_root)?, fs::canonicalize(save_path)?);
        Ok(Self {
            _output_budget: alife_storage::budget_for(&canonical_save)?,
            save_path: canonical_save,
            asset_root,
            requested_reparse_free,
            owned_reclaim: None,
        })
    }

    /// Attempts to claim exclusive superseded-generation reclamation ownership
    /// for a verified Windows local fixed NTFS owned store. Returns `false`
    /// without failing on legacy roots, non-Windows/non-NTFS volumes, budgeted
    /// trees, reparse/junction ancestors, tainted stores, or contended owner
    /// locks.
    pub fn try_claim_owned_reclamation(&mut self) -> bool {
        if !self.requested_reparse_free {
            return false;
        }
        if let Some(owner) = &self.owned_reclaim {
            return !owner.is_disabled();
        }
        self.owned_reclaim = OwnedReclaimOwner::try_claim(&self.save_path, &self.asset_root);
        self.owned_reclaim.is_some()
    }

    pub fn is_owned_reclamation_active(&self) -> bool {
        self.owned_reclaim.as_ref().is_some_and(|owner| !owner.is_disabled())
    }

    /// Best-effort post-commit retirement for live checkpoint publishers after
    /// `published_head` has durably replaced `prior_head`. Acquires
    /// `PUBLISH_LOCK` non-blockingly, verifies `published_head` is still on
    /// disk, and temporarily unlocks ONLY `store` (when uniquely owned),
    /// `prior_head` (`prev_save_gen`, unconditionally retained), and
    /// `published_head` (unconditionally retained) via their already-open OS
    /// handles before restoring them under `PUBLISH_LOCK`. Never returns an
    /// error or jeopardizes an already-committed save.
    pub fn reclaim_owned_after_publish(
        &self,
        store: &GpuCheckpointAssetStore,
        prior_head: &GpuLoadedSaveManifest,
        published_head: &GpuLoadedSaveManifest,
    ) {
        #[cfg(not(windows))]
        {
            let _ = (store, prior_head, published_head);
        }
        #[cfg(windows)]
        {
            let Some(owner) = self.owned_reclaim.as_ref().filter(|o| !o.is_disabled()) else {
                return;
            };
            let (Some(prior_pointer), Some(published_pointer)) =
                (prior_head.authority.generation(), published_head.authority.generation())
            else {
                return;
            };
            if published_pointer.prior_generation != Some(prior_pointer.generation)
                || published_pointer.prior_authority_digest != Some(prior_pointer.authority_digest)
            {
                return;
            }
            let (Some(prev_gen), Some(pub_gen)) = (
                parse_any_save_generation(&prior_pointer.save.file_name),
                parse_any_save_generation(&published_pointer.save.file_name),
            ) else {
                return;
            };
            if pub_gen <= prev_gen {
                return;
            }
            let Some(_guard) = try_acquire_publication_lock(&self.save_path) else {
                return;
            };
            let Ok((head_digest, head_authority)) = self.load_current_manifest_identity() else {
                return;
            };
            if head_digest != published_head.digest || head_authority != published_head.authority {
                return;
            }
            let store_lease = store.asset_lease();
            let Ok(_store_unlock) = store_lease.unlock_for_owned_reclaim(owner, &self.asset_root, true) else {
                return;
            };
            let _prior_unlock = if prior_head.asset_lease.same_slot(store_lease) {
                None
            } else {
                match prior_head.asset_lease.unlock_for_owned_reclaim(owner, &self.asset_root, false) {
                    Ok(guard) => Some(guard),
                    Err(_) => return,
                }
            };
            let _published_unlock = if published_head.asset_lease.same_slot(store_lease)
                || published_head.asset_lease.same_slot(&prior_head.asset_lease)
            {
                None
            } else {
                match published_head.asset_lease.unlock_for_owned_reclaim(owner, &self.asset_root, false) {
                    Ok(guard) => Some(guard),
                    Err(_) => return,
                }
            };
            reclaim_superseded_exact_generations(
                owner,
                &self.save_path,
                &self.asset_root,
                prior_head,
                published_head,
                prior_pointer,
                published_pointer,
            );
        }
    }

    pub fn open_loaded(
        save_path: impl Into<PathBuf>,
        asset_root: impl AsRef<Path>,
    ) -> Result<(Self, GpuLoadedSaveManifest), GameAppShellError> {
        let durable = Self::open_handle(save_path.into(), asset_root.as_ref())?;
        let loaded = durable.load()?;
        Ok((durable, loaded))
    }

    /// Open, fully validate (including any legacy sibling sleep journal), and
    /// return a revalidation proof bound to the exact decoded bytes when all
    /// disk checks are covered by those files and the asset manifest.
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

    pub fn load(&self) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let lease = AssetLease::acquire_shared(&self.asset_root)?;
        // Cover the read-to-decode gap. Publication reopens are already
        // protected by the publisher's file lock.
        #[cfg(feature = "epoch-reader-leases")]
        let _loading = crate::epoch_readers::Lease::reserve(&self.asset_root, || None);
        self.decode_manifest_with_lease(&fs::read(&self.save_path)?, lease)
    }

    fn load_unleased_under_publish_lock(
        &self,
        _guard: &PublicationGuard,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        self.decode_manifest_with_lease(&fs::read(&self.save_path)?, AssetLease::none())
    }

    fn load_verified_with_proof(
        &self,
    ) -> Result<(GpuLoadedSaveManifest, Option<GpuVerifiedManifestProof>), GameAppShellError> {
        let lease = AssetLease::acquire_shared(&self.asset_root)?;
        #[cfg(feature = "epoch-reader-leases")]
        let _loading = crate::epoch_readers::Lease::reserve(&self.asset_root, || None);
        let bytes = fs::read(&self.save_path)?;
        let (loaded, artifacts) = self.decode_manifest_with_artifacts(&bytes, true, lease)?;
        let artifacts = match artifacts {
            Some(artifacts) => artifacts,
            None => {
                let journal_path = self.sleep_journal_path()?;
                let (_, journal) = load_legacy_sleep_transaction_journal(&loaded, &journal_path, true)?;
                VerifiedManifestArtifacts::LegacyDirectV1 { journal_path, journal }
            }
        };
        let proof = loaded
            .save
            .creatures
            .iter()
            .all(|c| c.composite_genetics.is_none() && c.lifetime_state_asset.is_none())
            .then(|| GpuVerifiedManifestProof {
                save_path: self.save_path.clone(),
                asset_root: self.asset_root.clone(),
                pointer: FileProof::for_bytes(&bytes),
                artifacts,
                assets: loaded.save.assets.clone(),
            });
        Ok((loaded, proof))
    }

    fn decode_manifest_with_lease(
        &self,
        bytes: &[u8],
        asset_lease: AssetLease,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        self.decode_manifest_with_artifacts(bytes, false, asset_lease).map(|(loaded, _)| loaded)
    }

    fn decode_manifest_with_artifacts(
        &self,
        bytes: &[u8],
        capture_artifacts: bool,
        asset_lease: AssetLease,
    ) -> Result<(GpuLoadedSaveManifest, Option<VerifiedManifestArtifacts>), GameAppShellError> {
        let (exact, digest, authority, verified_journal_len, artifacts) = match parse_authority_pointer(bytes)? {
            Some(pointer) => {
                pointer.validate()?;
                let (save, save_proof) = self.read_authority_save_with_proof(&pointer, capture_artifacts)?;
                bail_if!(
                    pointer.asset_manifest_identity != asset_manifest_identity(&save)?,
                    invalid("GPU checkpoint authority asset-manifest identity mismatch")
                );
                let exact = GpuExactSave::new(save)?;
                let (journal, journal_proof) =
                    self.read_authority_journal_with_proof(&pointer, &exact, capture_artifacts)?;
                let entries = journal.entries.len();
                let artifacts = match (save_proof, journal_proof) {
                    (Some(save), Some(journal)) => Some(VerifiedManifestArtifacts::GenerationV1 {
                        save_path: self.authority_artifact_path(&pointer.save.file_name)?,
                        save,
                        journal_path: self.authority_artifact_path(&pointer.journal.file_name)?,
                        journal,
                    }),
                    _ => None,
                };
                let digest =
                    GpuSaveManifestDigest::for_authority(pointer.save.digest.clone(), pointer.authority_digest);
                (exact, digest, GpuCheckpointAuthoritySource::GenerationV1(pointer), Some(entries), artifacts)
            }
            None => {
                let text = std::str::from_utf8(bytes)
                    .map_err(|_| invalid("legacy GPU checkpoint save must be valid UTF-8 JSON"))?;
                let save = PortableSaveFile::from_json_str(text)?;
                save.validate_with_asset_root(&self.asset_root)?;
                (
                    GpuExactSave::new(save)?,
                    GpuSaveManifestDigest::for_bytes(bytes),
                    GpuCheckpointAuthoritySource::LegacyDirectV1,
                    None,
                    None,
                )
            }
        };
        Ok((
            GpuLoadedSaveManifest {
                #[cfg(feature = "epoch-reader-leases")]
                _reader: crate::epoch_readers::Lease::from_save(&self.asset_root, &exact.save),
                exact: Arc::new(exact),
                digest,
                authority,
                verified_journal_len,
                asset_lease,
            },
            artifacts,
        ))
    }

    fn load_current_manifest_identity(
        &self,
    ) -> Result<(GpuSaveManifestDigest, GpuCheckpointAuthoritySource), GameAppShellError> {
        let bytes = fs::read(&self.save_path)?;
        match parse_authority_pointer(&bytes)? {
            Some(p) => {
                p.validate()?;
                Ok((
                    GpuSaveManifestDigest::for_authority(p.save.digest.clone(), p.authority_digest),
                    GpuCheckpointAuthoritySource::GenerationV1(p),
                ))
            }
            None => Ok((GpuSaveManifestDigest::for_bytes(&bytes), GpuCheckpointAuthoritySource::LegacyDirectV1)),
        }
    }

    fn read_verified_artifact(
        &self,
        file_name: &str,
        size_bytes: u64,
        digest: &PortableAssetDigest,
        err_msg: &'static str,
    ) -> Result<Vec<u8>, GameAppShellError> {
        let bytes = fs::read(self.authority_artifact_path(file_name)?)?;
        bail_if!(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX) != size_bytes
                || PortableAssetDigest::for_bytes(&bytes) != *digest,
            invalid(err_msg)
        );
        Ok(bytes)
    }

    // Only for a save encoded by this publication. Check the pointer binding
    // and every byte on disk, including EOF, on both sides of the commit.
    fn verify_prepared_save(
        &self,
        pointer: &GpuCheckpointAuthorityPointerV1,
        encoded: &EncodedArtifact,
    ) -> Result<(), GameAppShellError> {
        bail_if!(
            pointer.save.size_bytes != u64::try_from(encoded.bytes.len()).unwrap_or(u64::MAX)
                || pointer.save.digest != encoded.digest
                || !file_equals_bytes(&self.authority_artifact_path(&pointer.save.file_name)?, &encoded.bytes)?,
            invalid("GPU checkpoint authority save artifact mismatch")
        );
        Ok(())
    }

    fn read_authority_save_with_proof(
        &self,
        pointer: &GpuCheckpointAuthorityPointerV1,
        capture_proof: bool,
    ) -> Result<(PortableSaveFile, Option<FileProof>), GameAppShellError> {
        let bytes = self.read_verified_artifact(
            &pointer.save.file_name,
            pointer.save.size_bytes,
            &pointer.save.digest,
            "GPU checkpoint authority save artifact mismatch",
        )?;
        let save = Self::decode_authority_save(pointer, &bytes)?;
        let proof = capture_proof.then(|| FileProof::for_bytes(&bytes));
        drop(bytes);
        save.validate_with_asset_root(&self.asset_root)?;
        Ok((save, proof))
    }

    fn decode_authority_save(
        pointer: &GpuCheckpointAuthorityPointerV1,
        bytes: &[u8],
    ) -> Result<PortableSaveFile, GameAppShellError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| invalid("GPU checkpoint authority save artifact must be UTF-8 JSON"))?;
        let save = PortableSaveFile::from_json_str(text)?;
        bail_if!(
            save.schema != pointer.save.save_schema || save.schema_version != pointer.save.save_schema_version,
            invalid("GPU checkpoint authority save schema identity mismatch")
        );
        Ok(save)
    }

    /// Count at the validated generation, without another file operation after
    /// committing a pointer. Legacy direct saves have no bound journal.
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
        match &base.authority {
            GpuCheckpointAuthoritySource::GenerationV1(p) => self.read_authority_journal(p, &base.exact),
            GpuCheckpointAuthoritySource::LegacyDirectV1 => {
                let path = self.sleep_journal_path()?;
                load_legacy_sleep_transaction_journal(base, &path, false).map(|(journal, _)| journal)
            }
        }
    }

    fn read_authority_journal(
        &self,
        pointer: &GpuCheckpointAuthorityPointerV1,
        exact: &GpuExactSave,
    ) -> Result<GpuSleepTransactionJournalV2, GameAppShellError> {
        self.read_authority_journal_with_proof(pointer, exact, false).map(|(journal, _)| journal)
    }

    fn read_authority_journal_with_proof(
        &self,
        pointer: &GpuCheckpointAuthorityPointerV1,
        exact: &GpuExactSave,
        capture_proof: bool,
    ) -> Result<(GpuSleepTransactionJournalV2, Option<FileProof>), GameAppShellError> {
        let save = &exact.save;
        pointer.validate()?;
        let bytes = self.read_verified_artifact(
            &pointer.journal.file_name,
            pointer.journal.size_bytes,
            &pointer.journal.digest,
            "GPU checkpoint authority journal artifact mismatch",
        )?;
        let journal: GpuSleepTransactionJournalV2 = serde_json::from_slice(&bytes)?;
        journal.validate()?;
        let states = exact_base_sleep_states(save)?;
        let anchor = &exact.anchor;
        bail_if!(
            validate_journal_against_exact_base(&journal, &anchor.0, save.world.tick, &states)?
                != SleepJournalAnchorDisposition::Current,
            ScaffoldContractError::ConsolidationGenerationMismatch
        );
        let proof = capture_proof.then(|| FileProof::for_bytes(&bytes));
        Ok((journal, proof))
    }

    fn authority_artifact_path(&self, file_name: &str) -> Result<PathBuf, GameAppShellError> {
        bail_if!(
            !valid_authority_artifact_file_name(file_name),
            invalid("GPU checkpoint authority artifact name is invalid")
        );
        let parent =
            self.save_path.parent().ok_or_else(|| invalid("GPU checkpoint save manifest has no parent directory"))?;
        Ok(parent.join(file_name))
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
        let next_lease = AssetLease::acquire_shared(&self.asset_root)?;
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
        let guard = timed(measure, &mut timing.cas_lock_wait_wall_ns, || lock_cas(&self.save_path))?;
        let (actual_digest, actual_authority) =
            timed(measure, &mut timing.cas_base_reload_wall_ns, || self.load_current_manifest_identity())?;
        if actual_digest != base.digest || actual_authority != base.authority {
            return Err(GameAppShellError::GpuCheckpointManifestConflict {
                expected: base.digest.as_str().to_string(),
                actual: actual_digest.as_str().to_string(),
            });
        }
        if let Some(prior) = base.authority.generation() {
            // Recheck the previous journal under the publication lock. A copy
            // read by a worker before that lock may since have been damaged.
            self.read_authority_journal(prior, &base.exact)?;
        } else {
            // A direct save has no immutable artifact yet. Check the actual
            // legacy payload before promoting it on the first journal write.
            bail_if!(
                self.load_unleased_under_publish_lock(&guard)?.save != base.save,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
        }
        self.publish_validated_journal_under_lock_with_lease(&guard, base, journal, next_lease, measure, timing)
    }

    #[cfg(test)]
    fn publish_validated_journal_under_lock(
        &self,
        guard: &PublicationGuard,
        base: &GpuLoadedSaveManifest,
        journal: &GpuSleepTransactionJournalV2,
        measure: bool,
        timing: GpuSleepJournalPublicationTiming,
    ) -> Result<GpuSleepJournalPublicationReceipt, GameAppShellError> {
        let next_lease = AssetLease::acquire_shared(&self.asset_root)?;
        self.publish_validated_journal_under_lock_with_lease(guard, base, journal, next_lease, measure, timing)
    }

    // The caller validated the base and its prior journal under this guard.
    // Reuse that single lock through pointer validation and any rollback.
    fn publish_validated_journal_under_lock_with_lease(
        &self,
        _guard: &PublicationGuard,
        base: &GpuLoadedSaveManifest,
        journal: &GpuSleepTransactionJournalV2,
        next_lease: AssetLease,
        measure: bool,
        mut timing: GpuSleepJournalPublicationTiming,
    ) -> Result<GpuSleepJournalPublicationReceipt, GameAppShellError> {
        let prior = base.authority.generation();
        let encoded = if prior.is_none() {
            Some(timed(measure, &mut timing.save_encode_wall_ns, || EncodedArtifact::new(&base.save))?)
        } else {
            None
        };
        let pointer = self.prepare_authority_generation_profiled(
            &base.save,
            prior,
            encoded.as_ref(),
            journal,
            measure,
            &mut timing,
        )?;
        let mut reopened = if let Some(encoded) = &encoded {
            self.commit_authority_pointer(&base.save, &pointer, encoded)?
        } else {
            self.commit_reused_save_authority_pointer_profiled(base, &pointer, measure, &mut timing)?
        };
        bail_if!(
            reopened.authority.generation() != Some(&pointer),
            invalid("GPU checkpoint journal authority generation failed reopen validation")
        );
        if let Some(encoded) = &encoded {
            record_committed_generation(
                &self.save_path,
                &self.asset_root,
                pointer.generation,
                &pointer.save.file_name,
                &encoded.bytes,
                &reopened.save,
            );
        }
        reopened.asset_lease = next_lease;
        // Reusing a save can bypass decode. Attach the lease before releasing
        // the publisher lock, even when the base came from a different root.
        #[cfg(feature = "epoch-reader-leases")]
        let reopened = GpuLoadedSaveManifest {
            _reader: crate::epoch_readers::Lease::from_save(&self.asset_root, &reopened.save),
            ..reopened
        };
        Ok(GpuSleepJournalPublicationReceipt { published: reopened, timing })
    }

    fn write_authority_artifact(
        &self,
        generation: u64,
        kind: &str,
        encoded: &EncodedArtifact,
        stage: u64,
    ) -> Result<(String, PortableAssetDigest, u64), GameAppShellError> {
        let name = authority_artifact_file_name(&self.save_path, generation, kind, &encoded.digest)?;
        write_immutable_authority_artifact(&self.authority_artifact_path(&name)?, &encoded.bytes)?;
        maybe_fail_authority_stage(stage)?;
        Ok((name, encoded.digest.clone(), u64::try_from(encoded.bytes.len()).unwrap_or(u64::MAX)))
    }

    fn prepare_authority_generation_profiled(
        &self,
        save: &PortableSaveFile,
        prior: Option<&GpuCheckpointAuthorityPointerV1>,
        encoded: Option<&EncodedArtifact>,
        journal: &GpuSleepTransactionJournalV2,
        measure: bool,
        timing: &mut GpuSleepJournalPublicationTiming,
    ) -> Result<GpuCheckpointAuthorityPointerV1, GameAppShellError> {
        let generation = match prior {
            Some(p) => {
                p.generation.checked_add(1).ok_or_else(|| invalid("GPU checkpoint authority generation overflow"))?
            }
            None => 1,
        };
        let (asset_manifest_id, save_artifact) = if let Some(encoded) = encoded {
            let (file_name, digest, size_bytes) = timed(measure, &mut timing.save_artifact_write_wall_ns, || {
                self.write_authority_artifact(generation, "save", encoded, AUTHORITY_STAGE_SAVE_PREPARED)
            })?;
            (
                asset_manifest_identity(save)?,
                GpuCheckpointAuthoritySaveArtifactV1 {
                    file_name,
                    digest,
                    size_bytes,
                    save_schema: save.schema.clone(),
                    save_schema_version: save.schema_version,
                },
            )
        } else {
            let p = prior.ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
            (p.asset_manifest_identity.clone(), p.save.clone())
        };
        let encoded = timed(measure, &mut timing.journal_encode_wall_ns, || EncodedArtifact::new(journal))?;
        let (file_name, digest, size_bytes) = timed(measure, &mut timing.journal_artifact_write_wall_ns, || {
            self.write_authority_artifact(generation, "sleep-journal-v2", &encoded, AUTHORITY_STAGE_JOURNAL_PREPARED)
        })?;
        timed(measure, &mut timing.pointer_build_validation_wall_ns, || {
            GpuCheckpointAuthorityPointerV1::try_new(
                generation,
                prior,
                asset_manifest_id,
                save_artifact,
                GpuCheckpointAuthorityJournalArtifactV1 {
                    file_name,
                    digest,
                    size_bytes,
                    journal_schema_version: GPU_SLEEP_TRANSACTION_JOURNAL_SCHEMA_VERSION,
                },
            )
        })
    }

    fn commit_authority_pointer(
        &self,
        compatibility_save: &PortableSaveFile,
        pointer: &GpuCheckpointAuthorityPointerV1,
        encoded: &EncodedArtifact,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let mut timing = GpuSleepJournalPublicationTiming::default();
        pointer.validate()?;
        self.verify_prepared_save(pointer, encoded)?;
        let prepared_save = Self::decode_authority_save(pointer, &encoded.bytes)?;
        prepared_save.validate_with_asset_root(&self.asset_root)?;
        bail_if!(
            prepared_save != *compatibility_save
                || pointer.asset_manifest_identity != asset_manifest_identity(&prepared_save)?,
            invalid("GPU checkpoint prepared authority save does not match the candidate")
        );
        let prepared = Arc::new(GpuExactSave::new(prepared_save)?);
        self.read_authority_journal(pointer, &prepared)?;
        self.commit_prevalidated_authority_pointer_profiled(
            &prepared,
            pointer,
            false,
            &mut timing,
            AuthorityReopen::PreparedSave(encoded),
        )
    }

    fn commit_reused_save_authority_pointer_profiled(
        &self,
        base: &GpuLoadedSaveManifest,
        pointer: &GpuCheckpointAuthorityPointerV1,
        measure: bool,
        timing: &mut GpuSleepJournalPublicationTiming,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let journal_len = timed(
            measure,
            &mut timing.prepared_artifact_reload_validation_wall_ns,
            || -> Result<usize, GameAppShellError> {
                pointer.validate()?;
                let prior =
                    base.authority.generation().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                bail_if!(
                    pointer.prior_generation != Some(prior.generation)
                        || pointer.asset_manifest_identity != prior.asset_manifest_identity
                        || pointer.save != prior.save
                        || pointer.asset_manifest_identity != asset_manifest_identity(&base.save)?,
                    invalid("GPU checkpoint reused authority save differs from its validated base")
                );
                self.read_verified_artifact(
                    &pointer.save.file_name,
                    pointer.save.size_bytes,
                    &pointer.save.digest,
                    "GPU checkpoint reused authority save artifact mismatch",
                )?;
                // A previously valid save can lose a required brain asset
                // between checkpoints. Never advance its journal in that case.
                base.save.assets.validate_with_root(&self.asset_root)?;
                Ok(self.read_authority_journal(pointer, &base.exact)?.entries.len())
            },
        )?;
        self.commit_prevalidated_authority_pointer_profiled(
            &base.exact,
            pointer,
            measure,
            timing,
            AuthorityReopen::ReusedSave { journal_len },
        )
    }

    fn commit_prevalidated_authority_pointer_profiled(
        &self,
        exact: &Arc<GpuExactSave>,
        pointer: &GpuCheckpointAuthorityPointerV1,
        measure: bool,
        timing: &mut GpuSleepJournalPublicationTiming,
        reopen: AuthorityReopen<'_>,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let prior_public_pointer = match fs::read(&self.save_path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        maybe_fail_authority_stage(AUTHORITY_STAGE_POINTER_COMMIT)?;
        let encoded =
            timed(measure, &mut timing.manifest_encode_wall_ns, || encode_authoritative_save(&exact.save, pointer))?;
        timed(measure, &mut timing.manifest_write_wall_ns, || write_atomic_manifest(&self.save_path, &encoded))?;
        let reopen_res = timed(measure, &mut timing.manifest_reload_validation_wall_ns, || {
            verify_atomic_manifest(&self.save_path, &encoded)?;
            maybe_fail_authority_stage(AUTHORITY_STAGE_REOPEN)?;
            let journal_len = match reopen {
                AuthorityReopen::ReusedSave { journal_len } => journal_len,
                AuthorityReopen::PreparedSave(artifact) => {
                    // The public bytes were read back above. Bind their pointer to
                    // the prepared decode, then re-read its entire immutable file.
                    // External assets and the journal have independent lifetimes.
                    bail_if!(
                        parse_authority_pointer(&encoded)?.as_ref() != Some(pointer),
                        invalid("GPU checkpoint exact generation failed reopen validation")
                    );
                    pointer.validate()?;
                    self.verify_prepared_save(pointer, artifact)?;
                    exact.save.validate_with_asset_root(&self.asset_root)?;
                    self.read_authority_journal(pointer, exact)?.entries.len()
                }
            };
            Ok(GpuLoadedSaveManifest {
                exact: Arc::clone(exact),
                digest: GpuSaveManifestDigest::for_authority(pointer.save.digest.clone(), pointer.authority_digest),
                authority: GpuCheckpointAuthoritySource::GenerationV1(pointer.clone()),
                verified_journal_len: Some(journal_len),
                asset_lease: AssetLease::none(),
                #[cfg(feature = "epoch-reader-leases")]
                _reader: match reopen {
                    AuthorityReopen::PreparedSave(_) => {
                        crate::epoch_readers::Lease::from_save(&self.asset_root, &exact.save)
                    }
                    // The journal publisher attaches its reader with the next lease.
                    AuthorityReopen::ReusedSave { .. } => Default::default(),
                },
            })
        });
        reopen_res.map_err(|reopen_error: GameAppShellError| {
            let rollback = self.restore_prior_authority_pointer(
                &encoded,
                prior_public_pointer.as_deref(),
                pointer.prior_generation,
            );
            let rollback_verified = rollback.is_ok();
            let message = match rollback {
                Ok(()) => format!("{reopen_error}. Checkpoint rollback succeeded and was verified."),
                Err(e) => format!("{reopen_error}. Could not verify checkpoint rollback: {e}"),
            };
            GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                committed_generation: pointer.generation,
                last_known_good_generation: pointer.prior_generation.unwrap_or(0),
                rollback_verified,
                message,
            }
        })
    }

    fn restore_prior_authority_pointer(
        &self,
        attempted: &[u8],
        prior_public_pointer: Option<&[u8]>,
        prior_generation: Option<u64>,
    ) -> Result<(), GameAppShellError> {
        // Cooperating writers hold PUBLISH_LOCK. Also reject a different head
        // if a writer outside that protocol has already replaced the file.
        bail_if!(
            !file_equals_bytes(&self.save_path, attempted)?,
            invalid("GPU checkpoint rollback refused because the public manifest changed")
        );
        match prior_public_pointer {
            Some(bytes) => {
                write_atomic_manifest(&self.save_path, bytes)?;
                verify_atomic_manifest(&self.save_path, bytes)?;
                bail_if!(
                    self.decode_manifest_with_lease(bytes, AssetLease::none())?.authority_generation()
                        != prior_generation,
                    invalid("GPU checkpoint prior authority pointer rollback generation mismatch")
                );
            }
            None => {
                match alife_storage::remove_file(&self.save_path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
                let parent = self
                    .save_path
                    .parent()
                    .ok_or_else(|| invalid("GPU checkpoint save manifest has no parent directory"))?;
                sync_parent_directory(parent)?;
                bail_if!(
                    self.save_path.exists(),
                    invalid("GPU checkpoint new authority pointer rollback left a public manifest")
                );
            }
        }
        Ok(())
    }

    pub fn replacement_digest(
        &self,
        replacement: &PortableSaveFile,
    ) -> Result<GpuSaveManifestDigest, GameAppShellError> {
        let _lease = AssetLease::acquire_shared(&self.asset_root)?;
        replacement.validate_with_asset_root(&self.asset_root)?;
        Ok(GpuSaveManifestDigest { save_content: PortableAssetDigest::for_pretty_json(replacement)?, authority: None })
    }

    fn publish_replacement_under_lock(
        &self,
        replacement: &PortableSaveFile,
        encoded: &EncodedArtifact,
        prior: GpuCheckpointAuthoritySource,
        next_lease: AssetLease,
    ) -> Result<GpuLoadedSaveManifest, GameAppShellError> {
        let journal =
            GpuSleepTransactionJournalV2::try_new(encoded.digest.0.clone(), replacement.world.tick, Vec::new())?;
        let pointer = self.prepare_authority_generation_profiled(
            replacement,
            prior.generation(),
            Some(encoded),
            &journal,
            false,
            &mut GpuSleepJournalPublicationTiming::default(),
        )?;
        // The reopen inside the rollback boundary checks the save,
        // pointer and journal. A further read could report an ordinary
        // failure after an already committed publication.
        let mut published = self.commit_authority_pointer(replacement, &pointer, encoded)?;
        record_committed_generation(
            &self.save_path,
            &self.asset_root,
            pointer.generation,
            &pointer.save.file_name,
            &encoded.bytes,
            &published.save,
        );
        published.asset_lease = next_lease;
        Ok(published)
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
        // Check existing aliases (including Windows short names) without
        // redirecting a write through a symlink.
        match fs::canonicalize(path) {
            Ok(resolved) => {
                check_manifest_destination(&resolved)?;
                Ok(Some(resolved))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Synchronous callers require the timestamp refresh as well as the save.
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

    /// Finish a worker request after its live exact publication and journal
    /// have committed and reopened. Some reports a recency warning for that
    /// verified live destination only. An independent copy must still commit.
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
            self.refresh_committed_recency(published)
        } else {
            // A loaded older pointer may use a custom artifact name.
            if let Some(pointer) = published.authority.generation() {
                for name in [&pointer.save.file_name, &pointer.journal.file_name] {
                    let artifact = self.authority_artifact_path(name)?;
                    if path == artifact || existing.as_ref() == Some(&artifact) {
                        return Err(invalid("GPU checkpoint destination is an artifact of the live generation"));
                    }
                }
            }
            if is_owned_store_directory(&self.asset_root) {
                let mut materialized =
                    materialize_owned_copy_assets(&path, &self.asset_root, &[&published.save.assets])?;
                Self::publish_snapshot(path, materialized.asset_root(), &published.save)?;
                materialized.disarm();
            } else {
                Self::publish_snapshot(path, &self.asset_root, &published.save)?;
            }
            Ok(None)
        }
    }

    fn refresh_committed_recency(
        &self,
        published: &GpuLoadedSaveManifest,
    ) -> Result<Option<std::io::Error>, GameAppShellError> {
        // A second lock cannot undo the original commit. Still check for
        // another writer or damage even if we cannot update the timestamp.
        let lock = match lock_cas(&self.save_path) {
            Ok(guard) => Ok(guard),
            Err(GameAppShellError::Io(error)) => Err(error),
            Err(error) => return Err(error),
        };
        let unavailable = |error: &std::io::Error| {
            use std::io::ErrorKind::{Interrupted, PermissionDenied, TimedOut, WouldBlock};
            matches!(error.kind(), Interrupted | PermissionDenied | TimedOut | WouldBlock)
                || windows_lock_contention(error)
        };
        match self.load() {
            Ok(current) => published.digest.verify_current(&current.digest)?,
            Err(GameAppShellError::Io(error)) if unavailable(&error) => {
                // An inaccessible artifact may belong to a newer generation.
                // Reject a visible mismatch even if cold validation stalled.
                match self.load_current_manifest_identity() {
                    Ok((head, _)) => published.digest.verify_current(&head)?,
                    Err(GameAppShellError::Io(e)) if unavailable(&e) => {}
                    Err(e) => return Err(e),
                }
                return Ok(Some(error));
            }
            Err(error) => return Err(error),
        }
        let _guard = match lock {
            Ok(guard) => guard,
            Err(error) => return Ok(Some(error)),
        };
        // A known live path can bypass alias resolution before the read.
        // Keep the reserved-name check on the resolved target before writing.
        match Self::existing_snapshot(&self.save_path) {
            Ok(Some(_)) => {}
            Ok(None) => return Err(invalid("GPU checkpoint disappeared before its timestamp refresh")),
            Err(GameAppShellError::Io(error)) if unavailable(&error) => return Ok(Some(error)),
            Err(error) => return Err(error),
        }
        // A paused save may reuse its generation. Refresh Continue under the
        // same lock as the check, preserving the pointer and its journal.
        let file = match OpenOptions::new().write(true).open(&self.save_path) {
            Ok(file) => file,
            Err(error) if unavailable(&error) || error.kind() == std::io::ErrorKind::ReadOnlyFilesystem => {
                return Ok(Some(error));
            }
            Err(error) => return Err(error.into()),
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

    /// Attach to the exact base validated under the publisher's lock.
    /// A new open could silently adopt another writer's intervening save.
    pub fn publish_snapshot_loaded(
        save_path: impl AsRef<Path>,
        asset_root: impl AsRef<Path>,
        replacement: &PortableSaveFile,
    ) -> Result<(Self, GpuLoadedSaveManifest), GameAppShellError> {
        let requested_reparse_free =
            has_no_reparse_ancestors(save_path.as_ref()) && has_no_reparse_ancestors(asset_root.as_ref());
        let asset_root = fs::canonicalize(asset_root)?;
        let save_path = Self::snapshot_path(save_path.as_ref())?;
        let _ = Self::existing_snapshot(&save_path)?;
        verify_publish_target_matches_owned_store(&save_path, &asset_root)?;
        let lease = AssetLease::acquire_shared(&asset_root)?;
        replacement.validate_with_asset_root(&asset_root)?;
        let encoded = EncodedArtifact::new(replacement)?;
        let durable = Self {
            _output_budget: alife_storage::budget_for(&save_path)?,
            save_path,
            asset_root,
            requested_reparse_free,
            owned_reclaim: None,
        };
        let guard = lock_cas(&durable.save_path)?;
        let prior = if durable.save_path.try_exists()? {
            durable.load_unleased_under_publish_lock(&guard)?.authority
        } else {
            GpuCheckpointAuthoritySource::LegacyDirectV1
        };
        let published = durable.publish_replacement_under_lock(replacement, &encoded, prior, lease)?;
        Ok((durable, published))
    }

    pub fn compare_and_swap(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<GpuSaveManifestCasOutcome, GameAppShellError> {
        self.compare_and_swap_loaded(expected, replacement).map(|(outcome, _)| outcome)
    }

    /// Return the generation verified on disk while holding the manifest lock.
    /// On retry this is the existing generation, including its current journal.
    /// A separate load after unlocking could observe a subsequent publication.
    pub fn compare_and_swap_loaded(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest), GameAppShellError> {
        let (encoded, next_lease) = self.encode_replacement(replacement)?;
        let guard = lock_cas(&self.save_path)?;
        self.compare_and_swap_under_lock(
            &guard,
            expected,
            replacement,
            encoded,
            next_lease,
            CheckpointCas::Idempotent,
            true,
        )
    }

    /// Idempotent CAS with verified Windows lock contention reported as None.
    /// Live writers use `compare_and_swap_checkpoint_with_restore` to require
    /// the original generation even if the replacement is already present.
    pub fn compare_and_swap_loaded_for_checkpoint(
        &self,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
    ) -> Result<Option<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest)>, GameAppShellError> {
        self.checkpoint_cas(expected, replacement, CheckpointCas::Idempotent)
    }

    /// A live writer must still own the full generation, even on a no-op.
    /// A restored checkpoint can also own a discarded sleep journal. Its
    /// verified (entry count, digest) authorizes retirement only on that exact
    /// generation, including when the new save content is byte-identical.
    /// None grants no permit. A retry must acquire the lock and CAS again.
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
        let (encoded, next_lease) = self.encode_replacement(replacement)?;
        let guard = match acquire_publication_lock(&self.save_path)? {
            PublicationLock::Held(guard) => guard,
            PublicationLock::Contended(_) => {
                let prior = self.load()?;
                expected.verify_current(&prior.digest)?;
                self.verify_checkpoint_journal(&prior, mode)?;
                // No lock was acquired. A writer may have replaced the head
                // during cold verification, even with the same save content.
                let (head, _) = self.load_current_manifest_identity()?;
                expected.verify_current(&head)?;
                return Ok(None);
            }
        };
        self.compare_and_swap_under_lock(&guard, expected, replacement, encoded, next_lease, mode, false).map(Some)
    }

    /// Pin the prior authority across admission of a joined encoding refusal.
    /// A competing publisher, even one holding an unchanged head, prevents
    /// recovery. Never infer journal identity from the save digest alone.
    pub fn pin_unpublished_manual_base(
        &self,
        expected: &GpuLoadedSaveManifest,
        count: usize,
        restored: Option<[u64; 4]>,
    ) -> Result<PublicationGuard, GameAppShellError> {
        let guard = try_acquire_publication_lock(&self.save_path)
            .ok_or_else(|| invalid("cannot exclude concurrent checkpoint publication"))?;
        verify_publish_target_matches_owned_store(&self.save_path, &self.asset_root)?;
        let current = self.load_unleased_under_publish_lock(&guard)?;
        expected.digest.verify_current(&current.digest)?;
        bail_if!(
            current.authority != expected.authority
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
        } else if current.authority_generation().is_none() {
            // A direct save's token does not cover its sidecar. A live writer
            // needs a pinned restore identity to accept any nonempty journal.
            let count = self.published_journal_len(current)?;
            bail_if!(
                matches!(mode, CheckpointCas::Live) && count != 0,
                ScaffoldContractError::ConsolidationGenerationMismatch
            );
        }
        Ok(())
    }

    fn encode_replacement(
        &self,
        replacement: &PortableSaveFile,
    ) -> Result<(EncodedArtifact, AssetLease), GameAppShellError> {
        verify_publish_target_matches_owned_store(&self.save_path, &self.asset_root)?;
        let lease = AssetLease::acquire_shared(&self.asset_root)?;
        replacement.validate_with_asset_root(&self.asset_root)?;
        Ok((EncodedArtifact::new(replacement)?, lease))
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_and_swap_under_lock(
        &self,
        guard: &PublicationGuard,
        expected: &GpuSaveManifestDigest,
        replacement: &PortableSaveFile,
        encoded: EncodedArtifact,
        next_lease: AssetLease,
        mode: CheckpointCas,
        run_reclaim: bool,
    ) -> Result<(GpuSaveManifestCasOutcome, GpuLoadedSaveManifest), GameAppShellError> {
        let mut current = self.load_unleased_under_publish_lock(guard)?;
        let identical = current.digest.save_content == encoded.digest;
        // Only an ordinary retry may observe another writer's matching
        // content. The live runtime would also adopt its journal authority.
        let live_writer = !matches!(mode, CheckpointCas::Idempotent);
        if live_writer || !identical {
            expected.verify_current(&current.digest)?;
        }
        if live_writer {
            self.verify_checkpoint_journal(&current, mode)?;
        }
        if identical && !matches!(mode, CheckpointCas::RetireRestored { .. }) {
            current.asset_lease = next_lease;
            return Ok((
                GpuSaveManifestCasOutcome::AlreadyApplied { replacement_digest: current.digest.clone() },
                current,
            ));
        }
        let published = if identical {
            // The exact save is unchanged, but the verified tail is not a
            // no-op. Publish only the empty journal, reusing the save artifact.
            bail_if!(current.save != *replacement, ScaffoldContractError::ConsolidationGenerationMismatch);
            let empty = GpuSleepTransactionJournalV2::empty(&current)?;
            self.publish_validated_journal_under_lock_with_lease(
                guard,
                &current,
                &empty,
                next_lease,
                false,
                Default::default(),
            )?
            .published
        } else {
            let published =
                self.publish_replacement_under_lock(replacement, &encoded, current.authority.clone(), next_lease)?;
            #[cfg(windows)]
            if run_reclaim {
                if let (Some(owner), Some(current_pointer), Some(published_pointer)) =
                    (self.owned_reclaim.as_ref(), current.authority.generation(), published.authority.generation())
                {
                    if !owner.is_disabled() {
                        if let Ok(_published_unlock) =
                            published.asset_lease.unlock_for_owned_reclaim(owner, &self.asset_root, true)
                        {
                            reclaim_superseded_exact_generations(
                                owner,
                                &self.save_path,
                                &self.asset_root,
                                &current,
                                &published,
                                current_pointer,
                                published_pointer,
                            );
                        }
                    }
                }
            }
            #[cfg(not(windows))]
            let _ = run_reclaim;
            published
        };
        Ok((GpuSaveManifestCasOutcome::Replaced { replacement_digest: published.digest.clone() }, published))
    }
}

fn load_legacy_sleep_transaction_journal(
    base: &GpuLoadedSaveManifest,
    path: &Path,
    capture_proof: bool,
) -> Result<(GpuSleepTransactionJournalV2, Option<FileProof>), GameAppShellError> {
    if !path.try_exists()? {
        return Ok((GpuSleepTransactionJournalV2::empty(base)?, None));
    }
    let bytes = fs::read(path)?;
    let journal: GpuSleepTransactionJournalV2 = serde_json::from_slice(&bytes)?;
    journal.validate()?;
    let states = exact_base_sleep_states(&base.save)?;
    let journal = match validate_journal_against_exact_base(
        &journal,
        &base.exact_save_anchor_digest()?.0,
        base.save.world.tick,
        &states,
    )? {
        SleepJournalAnchorDisposition::Current => journal,
        SleepJournalAnchorDisposition::Superseded => GpuSleepTransactionJournalV2::empty(base)?,
    };
    let proof = capture_proof.then(|| FileProof::for_bytes(&bytes));
    Ok((journal, proof))
}

fn valid_authority_artifact_file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 240
        && !name.contains('/')
        && !name.contains('\\')
        && name != "."
        && name != ".."
        && name.is_ascii()
}

fn asset_manifest_identity(save: &PortableSaveFile) -> Result<PortableAssetDigest, GameAppShellError> {
    Ok(PortableAssetDigest::for_bytes(&serde_json::to_vec(&save.assets)?))
}

fn authority_artifact_file_name(
    save_path: &Path,
    generation: u64,
    kind: &str,
    digest: &PortableAssetDigest,
) -> Result<String, GameAppShellError> {
    digest.validate_format()?;
    let save_name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("GPU checkpoint save manifest requires a UTF-8 file name"))?;
    let hex = digest
        .0
        .strip_prefix("fnv1a64:")
        .ok_or_else(|| invalid("GPU checkpoint journal digest uses an unsupported algorithm"))?;
    let file_name = format!(".{save_name}.{kind}-g{generation:020}-{hex}.json");
    bail_if!(
        !valid_authority_artifact_file_name(&file_name),
        invalid("GPU checkpoint authority journal file name is invalid")
    );
    Ok(file_name)
}

fn encode_authoritative_save(
    save: &PortableSaveFile,
    pointer: &GpuCheckpointAuthorityPointerV1,
) -> Result<Vec<u8>, GameAppShellError> {
    pointer.validate()?;
    #[derive(Serialize)]
    struct Manifest<'a> {
        #[serde(flatten)]
        save: &'a PortableSaveFile,
        gpu_checkpoint_authority: &'a GpuCheckpointAuthorityPointerV1,
    }
    Ok(serde_json::to_vec_pretty(&Manifest { save, gpu_checkpoint_authority: pointer })?)
}

fn write_immutable_authority_artifact(path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    match OpenOptions::new().create_new(true).write(true).open(path) {
        Ok(mut file) => {
            if let Err(error) = (|| -> std::io::Result<()> {
                alife_storage::write_all(path, &mut file, bytes)?;
                file.sync_all()?;
                drop(file);
                sync_parent_directory(path.parent().ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "authority artifact has no parent")
                })?)
            })() {
                let _ = alife_storage::remove_file(path);
                return Err(error.into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            bail_if!(
                !file_equals_bytes(path, bytes)?,
                invalid("GPU checkpoint immutable authority artifact conflicts")
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    }
    bail_if!(
        !file_equals_bytes(path, bytes)?,
        invalid("GPU checkpoint immutable authority artifact failed verification")
    );
    Ok(())
}

fn write_atomic_manifest(save_path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    let parent = save_path.parent().ok_or_else(|| invalid("GPU checkpoint save manifest has no parent directory"))?;
    let name = save_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("GPU checkpoint save manifest requires a UTF-8 file name"))?;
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
        atomic_replace(&temp, save_path)
    })();
    if let Err(e) = write_res {
        let _ = alife_storage::remove_file(&temp);
        return Err(e.into());
    }
    Ok(())
}

// The rename has already succeeded here, so directory sync or read errors
// must enter the same recovery path as any other failed reopen.
fn verify_atomic_manifest(save_path: &Path, bytes: &[u8]) -> Result<(), GameAppShellError> {
    let parent = save_path.parent().ok_or_else(|| invalid("GPU checkpoint save manifest has no parent directory"))?;
    sync_parent_directory(parent)?;
    bail_if!(!file_equals_bytes(save_path, bytes)?, invalid("atomic GPU checkpoint publication digest mismatch"));
    Ok(())
}

#[cfg(windows)]
fn atomic_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
    alife_storage::replace_with(source, destination, || {
        let src: Vec<u16> = source.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let dst: Vec<u16> = destination.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // SAFETY: both pointers reference live, NUL-terminated UTF-16 buffers for the duration of the call.
        let moved =
            unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) };
        if moved == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    })
}

#[cfg(not(windows))]
fn atomic_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    alife_storage::rename(source, destination)
}

#[cfg(unix)]
fn sync_parent_directory(parent: &Path) -> std::io::Result<()> {
    fs::File::open(parent)?.sync_all()
}
#[cfg(not(unix))]
fn sync_parent_directory(_parent: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    mod checkpoint_publication;

    use super::*;
    use alife_core::{BrainScaleTier, ConsolidationState, SleepPhase, Vec3f, SLEEP_CONSOLIDATION_SCHEMA_VERSION};
    use alife_world::{
        persistence::{AssetManifest, RuntimeConfig},
        HeadlessScenarioBuilder,
    };

    fn current_authority_save(save_id: &str) -> PortableSaveFile {
        let world =
            HeadlessScenarioBuilder::new(73_128).food("authority-stage-food", Vec3f::ZERO, 0.25).build().unwrap();
        PortableSaveFile::from_headless_world(
            save_id,
            &world,
            RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap()
    }

    fn committed_sleep(phase: SleepPhase, tick: u64) -> SleepState {
        SleepState {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            phase,
            phase_started_tick: Tick::new(tick),
            entered_sleep_tick: Some(Tick::new(1)),
            cycles_completed: 0,
            last_trigger: None,
            active_cycle_id: 1,
            last_consolidated_cycle_id: 0,
            consolidation: ConsolidationState::Committed { cycle_id: 1, output_generation: 2, output_digest: [7; 4] },
        }
    }

    #[test]
    fn journal_rejects_interleaved_broken_organism_chain() {
        let (s, t) = (committed_sleep(SleepPhase::Consolidating, 1), committed_sleep(SleepPhase::Waking, 1));
        let entries = vec![
            GpuSleepTransactionJournalEntryV2::try_new(OrganismId(1), Tick::new(2), s, t).unwrap(),
            GpuSleepTransactionJournalEntryV2::try_new(OrganismId(2), Tick::new(3), s, t).unwrap(),
            GpuSleepTransactionJournalEntryV2::try_new(OrganismId(1), Tick::new(4), s, t).unwrap(),
        ];
        assert!(GpuSleepTransactionJournalV2::try_new("fnv1a64:0123456789abcdef".to_string(), Tick::new(1), entries)
            .is_err());
    }

    #[test]
    fn lost_submission_recovery_must_start_at_the_exact_checkpoint() {
        use alife_core::{
            ConsolidationJobId, GpuConsolidationRequest, PhenotypeHash, GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
        };
        let mut request = GpuConsolidationRequest {
            schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
            request_flags: 0,
            cycle_id: 1,
            phenotype_hash: PhenotypeHash([1; 4]),
            input_generation: 1,
            expected_output_generation: 2,
            input_digest: [2; 4],
            replay_digest: [3; 4],
            max_replay_events: 1,
            max_replay_eligibility_samples: 1,
            request_digest: [0; 4],
        };
        request.request_digest = request.recompute_request_digest().unwrap();
        let submitted = |id| SleepState {
            consolidation: ConsolidationState::Submitted {
                request,
                job_id: ConsolidationJobId::try_from_raw(id).unwrap(),
            },
            ..committed_sleep(SleepPhase::Consolidating, 1)
        };
        let edge = |org, tick, source, id| {
            GpuSleepTransactionJournalEntryV2::try_new(OrganismId(org), Tick::new(tick), source, submitted(id)).unwrap()
        };
        let digest = "fnv1a64:0123456789abcdef";
        let journal = |entries| GpuSleepTransactionJournalV2::try_new(digest.to_owned(), Tick::new(1), entries);
        let states = BTreeMap::from([(1, submitted(11)), (2, submitted(12))]);
        let first = edge(1, 2, submitted(11), 13);
        let second = edge(2, 2, submitted(12), 14);
        let valid = journal(vec![first.clone(), second]).unwrap();
        assert_eq!(
            validate_journal_against_exact_base(&valid, digest, Tick::new(1), &states).unwrap(),
            SleepJournalAnchorDisposition::Current
        );
        let collision = journal(vec![edge(1, 2, submitted(11), 12)]).unwrap();
        assert!(validate_journal_against_exact_base(&collision, digest, Tick::new(1), &states).is_err());
        let wrong_source = journal(vec![edge(1, 2, submitted(9), 13)]).unwrap();
        assert!(validate_journal_against_exact_base(&wrong_source, digest, Tick::new(1), &states).is_err());
        assert!(journal(vec![first, edge(1, 3, submitted(13), 14)]).is_err());
        let prepared = SleepState { consolidation: ConsolidationState::Prepared { request }, ..submitted(11) };
        assert!(journal(vec![edge(1, 2, prepared, 13), edge(1, 3, submitted(13), 14)]).is_err());
    }

    #[test]
    fn journal_checks_the_first_source_only_for_the_matching_base() {
        let digest = "fnv1a64:0123456789abcdef";
        let journal = |tick| {
            let entry = GpuSleepTransactionJournalEntryV2::try_new(
                OrganismId(1),
                Tick::new(tick),
                committed_sleep(SleepPhase::Consolidating, 2),
                committed_sleep(SleepPhase::Waking, tick),
            )
            .unwrap();
            GpuSleepTransactionJournalV2::try_new(digest.to_owned(), Tick::new(1), vec![entry]).unwrap()
        };
        let states = BTreeMap::from([(OrganismId(1).raw(), SleepState::awake_at(Tick::new(1)))]);
        assert!(validate_journal_against_exact_base(&journal(3), digest, Tick::new(1), &states).is_err());
        assert_eq!(
            validate_journal_against_exact_base(
                &journal(30),
                "fnv1a64:fedcba9876543210",
                Tick::new(2),
                &BTreeMap::new()
            )
            .unwrap(),
            SleepJournalAnchorDisposition::Superseded
        );
    }

    fn publication_fixture(name: &str) -> (PathBuf, GpuDurableSaveManifest, GpuLoadedSaveManifest) {
        let root = std::env::temp_dir().join(format!(
            "alife-publish-{}-{}-{}",
            name,
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let path = root.join("current.json");
        let (durable, base) =
            GpuDurableSaveManifest::publish_snapshot_loaded(&path, &root, &current_authority_save(name)).unwrap();
        (root, durable, base)
    }

    #[test]
    fn refused_encoding_rejects_journal_only_advancement_and_unreadable_tails() {
        let (root, durable, base) = publication_fixture("refused-encoding");
        drop(durable.pin_unpublished_manual_base(&base, 0, None).unwrap());
        let journal = GpuSleepTransactionJournalV2::empty(&base).unwrap();
        let newer = durable.publish_sleep_transaction_journal_profiled(&base, &journal, false).unwrap().published;
        assert_eq!(base.digest.as_str(), newer.digest.as_str());
        assert_ne!(base.digest, newer.digest);
        assert!(durable.pin_unpublished_manual_base(&base, 0, None).is_err());
        assert!(durable.pin_unpublished_manual_base(&newer, 1, Some(journal.journal_digest)).is_err());
        drop(durable.pin_unpublished_manual_base(&newer, 0, None).unwrap());
        let path = root.join(&newer.authority.generation().unwrap().journal.file_name);
        fs::write(path, b"corrupt").unwrap();
        assert!(durable.pin_unpublished_manual_base(&newer, 0, None).is_err());
        let legacy = root.join("legacy.json");
        fs::write(&legacy, serde_json::to_vec(&base.save).unwrap()).unwrap();
        let (direct, selected) = GpuDurableSaveManifest::open_loaded(&legacy, &root).unwrap();
        fs::write(root.join(".legacy.json.sleep-journal-v2.json"), b"unknown").unwrap();
        assert!(direct.pin_unpublished_manual_base(&selected, 0, None).is_err());
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn attachment_keeps_its_published_generation_and_stale_cas_fails() {
        let (root, durable, base) = publication_fixture("attachment");
        let newer = current_authority_save("other-writer");
        let other = GpuDurableSaveManifest::publish_snapshot(durable.save_path(), &root, &newer).unwrap();
        assert_ne!(base.digest, other.digest);
        assert_eq!(durable.published_journal_len(&base).unwrap(), 0);
        assert!(matches!(
            durable.compare_and_swap(&base.digest, &current_authority_save("stale-writer")),
            Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
        ));
        assert_eq!(durable.load().unwrap(), other);

        let (outcome, retry) = durable.compare_and_swap_loaded(&base.digest, &newer).unwrap();
        assert!(matches!(outcome, GpuSaveManifestCasOutcome::AlreadyApplied { .. }));
        assert_eq!(retry, other);
        let journal = root.join(&other.authority.generation().unwrap().journal.file_name);
        alife_storage::remove_file(&journal).unwrap();
        // An error on a subsequent read cannot turn a committed write into
        // a failed publication. A new load must still detect the loss.
        assert_eq!(durable.published_journal_len(&retry).unwrap(), 0);
        assert!(durable.load().is_err());
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn manual_save_reuses_the_live_generation_and_keeps_the_next_compare_and_swap_valid() {
        let (root, durable, first) = publication_fixture("manual");
        let journal = GpuSleepTransactionJournalV2::empty(&first).unwrap();
        let published = durable.publish_sleep_transaction_journal_profiled(&first, &journal, false).unwrap().published;
        let before = fs::read(durable.save_path()).unwrap();
        let older = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_600_000_000);
        let modified = || fs::metadata(durable.save_path()).unwrap().modified().unwrap();
        let backdate =
            || OpenOptions::new().write(true).open(durable.save_path()).unwrap().set_modified(older).unwrap();
        backdate();
        assert_eq!(modified(), older);
        durable.complete_manual_save(&root.join(".").join("current.json"), &published).unwrap();
        assert!(modified() > older);
        assert_eq!(fs::read(durable.save_path()).unwrap(), before);
        let pointer = published.authority.generation().unwrap();
        for name in [
            &pointer.save.file_name,
            &pointer.journal.file_name,
            &first.authority.generation().unwrap().journal.file_name,
        ] {
            let path = root.join(name);
            let bytes = fs::read(&path).unwrap();
            assert!(durable.complete_manual_save(&path, &published).is_err());
            assert!(GpuDurableSaveManifest::publish_snapshot(&path, &root, &published.save).is_err());
            assert!(reserved_publication_name(&root.join(format!("{}. ", name.to_ascii_uppercase()))));
            assert_eq!(fs::read(&path).unwrap(), bytes);
        }
        let immutable = root.join(&pointer.save.file_name);
        let (artifact, direct) = GpuDurableSaveManifest::open_loaded(&immutable, &root).unwrap();
        let mut changed = direct.save.clone();
        changed.save_id = "cannot-replace-artifact".into();
        assert!(artifact.compare_and_swap(&direct.digest, &changed).is_err());
        assert!(durable.complete_manual_save(&root.join(PUBLISH_LOCK), &published).is_err());
        assert!(!reserved_publication_name(&root.join(".my.save-g1-2.json")));
        assert_eq!(durable.load().unwrap(), published);
        assert_eq!(fs::read(durable.save_path()).unwrap(), before);
        let alternate = root.join("other").join("copy.json");
        durable.complete_manual_save(&alternate, &published).unwrap();
        assert_eq!(GpuDurableSaveManifest::open_loaded(&alternate, &root).unwrap().1.save, published.save);
        assert_eq!(durable.load().unwrap().digest, published.digest);
        let mut next = published.save.clone();
        next.save_id = "manual-second".into();
        let (outcome, replacement) = durable.compare_and_swap_loaded(&published.digest, &next).unwrap();
        assert!(matches!(outcome, GpuSaveManifestCasOutcome::Replaced { .. }));
        backdate();
        assert!(matches!(
            durable.complete_manual_save(durable.save_path(), &published),
            Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
        ));
        assert_eq!(modified(), older);
        durable.complete_manual_save(durable.save_path(), &replacement).unwrap();
        assert!(modified() > older);
        assert_eq!(durable.load().unwrap().save, next);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn journal_only_publication_shares_one_immutable_save_and_uses_canonical_identity() {
        let (root, durable, first) = publication_fixture("canonical");
        let mut pointer = first.authority.generation().unwrap().clone();
        let journal = GpuSleepTransactionJournalV2::empty(&first).unwrap();
        let anchor = first.exact_save_anchor_digest().unwrap();
        // A recognized older encoding may include additional fields. A journal
        // always binds to the decoded save's canonical serialization.
        let mut alternate = serde_json::to_vec_pretty(&first.save).unwrap();
        assert_eq!(alternate.pop(), Some(b'}'));
        alternate.extend_from_slice(b",\n  \"gpu_checkpoint_authority\": null\n}");
        pointer.save.digest = PortableAssetDigest::for_bytes(&alternate);
        assert_ne!(pointer.save.digest, anchor);
        pointer.save.size_bytes = alternate.len() as u64;
        pointer.save.file_name = "alternate-save.json".to_string();
        fs::write(root.join(&pointer.save.file_name), &alternate).unwrap();
        pointer.authority_digest = pointer.recompute_digest();
        fs::write(durable.save_path(), encode_authoritative_save(&first.save, &pointer).unwrap()).unwrap();

        let base = durable.load().unwrap();
        assert!(first.same_exact_save(&base));
        assert_eq!(base.exact_save_anchor_digest().unwrap(), anchor);
        assert!(durable.complete_manual_save(&root.join(&pointer.save.file_name), &base).is_err());
        assert_eq!(durable.load().unwrap(), base);
        let wrong =
            GpuSleepTransactionJournalV2::try_new(pointer.save.digest.0.clone(), base.save.world.tick, Vec::new())
                .unwrap();
        assert!(durable.publish_sleep_transaction_journal(&base, &wrong).is_err());
        let published = durable.publish_sleep_transaction_journal_profiled(&base, &journal, true).unwrap().published;
        assert!(Arc::ptr_eq(&published.exact, &base.exact));
        assert_eq!(published, durable.load().unwrap());
        assert_eq!(durable.load_sleep_transaction_journal(&published).unwrap(), journal);
        assert_eq!(PortableSaveFile::from_json_file(durable.save_path()).unwrap(), first.save);
        assert!(durable.publish_sleep_transaction_journal(&base, &journal).is_err());

        let mut detached = published.clone().into_save();
        detached.save_id.push_str("-changed");
        assert_ne!(detached, published.save);
        assert_eq!(published.exact_save_anchor_digest().unwrap(), anchor);
        assert_eq!(durable.load().unwrap(), published);
        pointer.generation = 0;
        assert!(pointer.validate().is_err());
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn replacement_keeps_artifacts_required_by_the_new_generation_and_open_readers() {
        use alife_world::persistence::{AssetKind, AssetManifestEntry, AssetPresence};
        let (root, durable, base) = publication_fixture("reference");
        let earlier = base.authority.generation().unwrap();
        let mut next = current_authority_save("reference-next");
        next.assets.entries.push(AssetManifestEntry {
            asset_id: "ancestral-snapshot".to_string(),
            kind: AssetKind::Other,
            relative_path: earlier.save.file_name.clone(),
            digest: earlier.save.digest.clone(),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(earlier.save.size_bytes),
            provenance: None,
        });
        let (_, newer) = durable.compare_and_swap_loaded(&base.digest, &next).unwrap();
        assert!(!newer.same_exact_save(&base));
        assert_eq!(durable.load().unwrap(), newer);
        assert_eq!(durable.read_authority_save_with_proof(earlier, false).unwrap().0, base.save);
        let journal = GpuSleepTransactionJournalV2::empty(&newer).unwrap();
        let previous = fs::read(durable.save_path()).unwrap();
        let required = root.join(&earlier.save.file_name);
        let valid = fs::read(&required).unwrap();
        for missing in [false, true] {
            if missing {
                alife_storage::remove_file(&required).unwrap();
            } else {
                let mut changed = valid.clone();
                changed[0] ^= 1;
                fs::write(&required, changed).unwrap();
            }
            assert!(durable.publish_sleep_transaction_journal(&newer, &journal).is_err());
            assert_eq!(fs::read(durable.save_path()).unwrap(), previous);
            fs::write(&required, &valid).unwrap();
            assert_eq!(durable.load().unwrap(), newer);
        }
        durable.publish_sleep_transaction_journal(&newer, &journal).unwrap();
        assert_eq!(
            durable.load_sleep_transaction_journal(&base).unwrap(),
            GpuSleepTransactionJournalV2::empty(&base).unwrap()
        );
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn prior_corruption_cannot_be_silently_replaced() {
        let (root, durable, base) = publication_fixture("corruption");
        let prior = base.authority.generation().unwrap();
        let journal = GpuSleepTransactionJournalV2::empty(&base).unwrap();
        let public = fs::read(durable.save_path()).unwrap();
        let next = current_authority_save("corruption-replacement");
        for file in [&prior.journal.file_name, &prior.save.file_name] {
            let path = root.join(file);
            let bytes = fs::read(&path).unwrap();
            fs::write(&path, b"damaged").unwrap();
            assert!(durable.compare_and_swap(&base.digest, &next).is_err());
            assert!(GpuDurableSaveManifest::publish_snapshot(durable.save_path(), &root, &next).is_err());
            assert!(durable.publish_sleep_transaction_journal(&base, &journal).is_err());
            assert_eq!(fs::read(durable.save_path()).unwrap(), public);
            fs::write(path, bytes).unwrap();
            assert_eq!(durable.load().unwrap(), base);
        }
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn publication_locks_a_stable_file_and_rollback_refuses_a_newer_head() {
        let (root, durable, base) = publication_fixture("rollback");
        let guard = lock_cas(durable.save_path()).unwrap();
        let contender = OpenOptions::new().read(true).write(true).open(root.join(PUBLISH_LOCK)).unwrap();
        assert!(contender.try_lock().is_err());
        drop(guard);
        contender.try_lock().unwrap();
        drop(contender);

        let prior = fs::read(durable.save_path()).unwrap();
        let (_, middle) =
            durable.compare_and_swap_loaded(&base.digest, &current_authority_save("rollback-middle")).unwrap();
        let attempted = fs::read(durable.save_path()).unwrap();
        let (_, latest) =
            durable.compare_and_swap_loaded(&middle.digest, &current_authority_save("rollback-latest")).unwrap();
        assert!(durable.restore_prior_authority_pointer(&attempted, Some(&prior), Some(1)).is_err());
        assert!(durable.restore_prior_authority_pointer(&attempted, None, None).is_err());
        assert_eq!(durable.load().unwrap(), latest);
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn authority_failure_stages_never_expose_a_mixed_pair() {
        let root = std::env::temp_dir().join(format!("alife-gpu-authority-stage-failure-{}", std::process::id()));
        if root.exists() {
            alife_storage::remove_dir_all(&root).unwrap();
        }
        fs::create_dir_all(&root).unwrap();
        let save_path = root.join("current.json");
        let base = current_authority_save("authority-stage-base");
        fs::write(&save_path, serde_json::to_vec(&base).unwrap()).unwrap();
        let (durable, legacy) = GpuDurableSaveManifest::open_loaded(&save_path, &root).unwrap();
        assert_eq!(legacy.authority_generation(), None);
        let journal = GpuSleepTransactionJournalV2::empty(&legacy).unwrap();
        durable.publish_sleep_transaction_journal(&legacy, &journal).unwrap();
        assert!(durable.publish_sleep_transaction_journal(&legacy, &journal).is_err());
        let loaded = durable.load().unwrap();
        assert_eq!(loaded.authority_generation(), Some(1));
        assert_eq!(durable.load_sleep_transaction_journal(&loaded).unwrap(), journal);
        let old_pointer_bytes = fs::read(&save_path).unwrap();
        assert_eq!(PortableSaveFile::from_json_file(&save_path).unwrap(), base);
        assert!(parse_authority_pointer(&serde_json::to_vec(&base).unwrap()).unwrap().is_none());
        assert!(parse_authority_pointer(br#"{"gpu_checkpoint_authority":null}"#).is_err());
        assert_eq!(parse_authority_pointer(&old_pointer_bytes).unwrap().as_ref(), loaded.authority.generation());
        let mut replacement = loaded.save.clone();
        replacement.save_id = "authority-stage-replacement".to_string();

        for stage in [
            AuthorityTestFailureStage::SavePrepared,
            AuthorityTestFailureStage::JournalPrepared,
            AuthorityTestFailureStage::PointerCommit,
        ] {
            set_authority_test_failure(stage);
            assert!(durable.compare_and_swap(&loaded.digest, &replacement).is_err());
            assert_eq!(fs::read(&save_path).unwrap(), old_pointer_bytes);
            let still = durable.load().unwrap();
            assert_eq!((&still.save, still.authority_generation()), (&loaded.save, Some(1)));
        }

        set_authority_test_failure(AuthorityTestFailureStage::Reopen);
        assert!(matches!(
            durable.compare_and_swap(&loaded.digest, &replacement),
            Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                committed_generation: 2,
                last_known_good_generation: 1,
                rollback_verified: true,
                ..
            })
        ));
        assert_eq!(fs::read(&save_path).unwrap(), old_pointer_bytes);
        let committed = durable.load().unwrap();
        assert_eq!((&committed.save, committed.authority_generation()), (&loaded.save, Some(1)));
        assert!(durable.load_sleep_transaction_journal(&committed).unwrap().entries.is_empty());
        alife_storage::remove_dir_all(root).unwrap();
    }

    #[test]
    fn verified_manifest_proof_revalidates_unchanged_authority_and_rejects_tampers_locks_and_generations() {
        use alife_world::persistence::{AssetKind, AssetManifestEntry, AssetPresence};

        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let other_root = root.join("other-assets");
        fs::create_dir_all(&other_root).unwrap();
        let save_path = root.join("island.json");
        let asset_path = root.join("checkpoint.bin");
        let asset_bytes = b"test lifetime state";
        fs::write(&asset_path, asset_bytes).unwrap();
        let mut save = current_authority_save("proof-authority");
        save.assets.entries.push(AssetManifestEntry {
            asset_id: "checkpoint".into(),
            kind: AssetKind::Other,
            relative_path: "checkpoint.bin".into(),
            digest: PortableAssetDigest::for_bytes(asset_bytes),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(asset_bytes.len() as u64),
            provenance: None,
        });
        let (_, published) = GpuDurableSaveManifest::publish_snapshot_loaded(&save_path, root, &save).unwrap();
        let (durable, loaded, proof) = GpuDurableSaveManifest::open_verified_with_proof(&save_path, root).unwrap();
        let proof = proof.expect("ordinary GPU save should yield a revalidation proof");
        assert_eq!(loaded, published);
        assert_eq!(proof.save_path(), durable.save_path());
        assert!(proof.revalidate(&save_path, root));
        assert!(!proof.revalidate(&save_path, &other_root));

        let pointer = loaded.authority.generation().unwrap();
        let save_artifact = root.join(&pointer.save.file_name);
        let journal_artifact = root.join(&pointer.journal.file_name);
        for target in [&asset_path, &save_artifact, &journal_artifact, &save_path] {
            let original = fs::read(target).unwrap();
            let stamp = fs::metadata(target).unwrap().modified().unwrap();
            let mut tampered = original.clone();
            tampered[0] ^= 1;
            fs::write(target, &tampered).unwrap();
            OpenOptions::new().write(true).open(target).unwrap().set_modified(stamp).unwrap();
            assert!(!proof.revalidate(&save_path, root), "tampered {} must fail revalidation", target.display());
            fs::write(target, &original).unwrap();
            OpenOptions::new().write(true).open(target).unwrap().set_modified(stamp).unwrap();
            assert!(proof.revalidate(&save_path, root));
        }

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            for target in [&save_path, &save_artifact, &journal_artifact, &asset_path] {
                let guard = OpenOptions::new().read(true).share_mode(0).open(target).unwrap();
                assert!(!proof.revalidate(&save_path, root), "locked {} must fail revalidation", target.display());
                drop(guard);
                assert!(proof.revalidate(&save_path, root));
            }
        }

        let stamp = fs::metadata(&save_path).unwrap().modified().unwrap();
        let gen2 = GpuDurableSaveManifest::publish_snapshot(&save_path, root, &loaded.save).unwrap();
        OpenOptions::new().write(true).open(&save_path).unwrap().set_modified(stamp).unwrap();
        assert_ne!(gen2.digest, loaded.digest);
        assert!(!proof.revalidate(&save_path, root));
        let (_, loaded2, proof2) = GpuDurableSaveManifest::open_verified_with_proof(&save_path, root).unwrap();
        assert_eq!(loaded2.authority_generation(), Some(2));
        assert_eq!(loaded2.digest, gen2.digest);
        assert!(proof2.unwrap().revalidate(&save_path, root));
    }

    #[test]
    fn verified_manifest_proof_tracks_legacy_journals_and_skips_creature_lifetime_assets() {
        use alife_core::{FoundationWeightAsset, SensorProfile};
        use alife_world::{
            create_canonical_new_game,
            persistence::{persist_creature_lifetime_state_asset, CreatureLifetimeStateAsset},
            CanonicalNewGameConfig,
        };

        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let legacy = root.join("legacy.json");
        let base = current_authority_save("proof-legacy");
        fs::write(&legacy, serde_json::to_vec(&base).unwrap()).unwrap();
        let (_, loaded, proof) = GpuDurableSaveManifest::open_verified_with_proof(&legacy, root).unwrap();
        let proof = proof.expect("clean legacy save should yield a revalidation proof");
        assert!(loaded.authority_generation().is_none());
        assert!(proof.revalidate(&legacy, root));

        let journal_path = root.join(".legacy.json.sleep-journal-v2.json");
        fs::write(&journal_path, b"invalid journal").unwrap();
        assert!(!proof.revalidate(&legacy, root));
        assert!(GpuDurableSaveManifest::open_verified_with_proof(&legacy, root).is_err());

        let valid_journal = GpuSleepTransactionJournalV2::empty(&loaded).unwrap();
        let journal_bytes = serde_json::to_vec_pretty(&valid_journal).unwrap();
        fs::write(&journal_path, &journal_bytes).unwrap();
        assert!(!proof.revalidate(&legacy, root));
        let (_, _, proof_with_journal) = GpuDurableSaveManifest::open_verified_with_proof(&legacy, root).unwrap();
        let proof_with_journal = proof_with_journal.expect("legacy save with valid journal should yield a proof");
        assert!(proof_with_journal.revalidate(&legacy, root));
        let stamp = fs::metadata(&journal_path).unwrap().modified().unwrap();
        let mut tampered = journal_bytes;
        tampered[0] = b'[';
        fs::write(&journal_path, &tampered).unwrap();
        OpenOptions::new().write(true).open(&journal_path).unwrap().set_modified(stamp).unwrap();
        assert!(!proof_with_journal.revalidate(&legacy, root));

        let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let game = create_canonical_new_game(&CanonicalNewGameConfig::phase3(73_131, 4).unwrap(), &foundation).unwrap();
        let mut with_lifetime = PortableSaveFile::from_headless_world(
            "proof-lifetime-creature",
            &game.world,
            RuntimeConfig::deterministic_default(game.world.seed(), BrainScaleTier::Nano512),
            AssetManifest::empty(),
            game.creatures,
        )
        .unwrap();
        assert_eq!(with_lifetime.creatures.len(), 4);
        let residents_save = root.join("residents.json");
        GpuDurableSaveManifest::publish_snapshot(&residents_save, root, &with_lifetime).unwrap();
        let (_, _, residents_proof) = GpuDurableSaveManifest::open_verified_with_proof(&residents_save, root).unwrap();
        assert!(residents_proof
            .expect("multi-resident save without external creature assets should yield a proof")
            .revalidate(&residents_save, root));

        let state = CreatureLifetimeStateAsset {
            schema_version: 1,
            organism_id: with_lifetime.creatures[0].organism_id,
            memory_records: Vec::new(),
            lifetime_weight_values: Vec::new(),
        };
        let (life_ref, life_entry) = persist_creature_lifetime_state_asset(root, &state).unwrap();
        with_lifetime.assets.entries.push(life_entry);
        with_lifetime.creatures[0].lifetime_state_asset = Some(life_ref);
        let lifetime_save = root.join("lifetime.json");
        GpuDurableSaveManifest::publish_snapshot(&lifetime_save, root, &with_lifetime).unwrap();
        let (_, _, lifetime_proof) = GpuDurableSaveManifest::open_verified_with_proof(&lifetime_save, root).unwrap();
        assert!(lifetime_proof.is_none());
    }

    #[cfg(feature = "epoch-reader-leases")]
    #[test]
    fn verified_manifest_proof_keeps_loaded_lease_and_does_not_pin_idle_assets() {
        use alife_world::persistence::{AssetKind, AssetManifestEntry, AssetPresence};

        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = fs::canonicalize(scratch.path()).unwrap();
        let readers = crate::epoch_readers::Readers::subscribe(root.clone()).unwrap();
        let save_path = root.join("island.json");
        let asset_bytes = b"leased checkpoint asset";
        fs::write(root.join("checkpoint.bin"), asset_bytes).unwrap();
        let mut save = current_authority_save("proof-lease");
        save.assets.entries.push(AssetManifestEntry {
            asset_id: "checkpoint".into(),
            kind: AssetKind::Other,
            relative_path: "checkpoint.bin".into(),
            digest: PortableAssetDigest::for_bytes(asset_bytes),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: Some(asset_bytes.len() as u64),
            provenance: None,
        });
        set_authority_test_failure(AuthorityTestFailureStage::Reopen);
        assert!(matches!(
            GpuDurableSaveManifest::publish_snapshot(&save_path, &root, &save),
            Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                committed_generation: 1,
                last_known_good_generation: 0,
                rollback_verified: true,
                ..
            })
        ));
        assert!(!save_path.exists());
        assert_eq!(readers.try_protect().unwrap().paths().count(), 0);
        let published = GpuDurableSaveManifest::publish_snapshot(&save_path, &root, &save).unwrap();
        assert_eq!(readers.try_protect().unwrap().paths().collect::<Vec<_>>(), ["checkpoint.bin"]);
        drop(published);
        assert_eq!(readers.try_protect().unwrap().paths().count(), 0);

        let (_, loaded, proof) = GpuDurableSaveManifest::open_verified_with_proof(&save_path, &root).unwrap();
        let proof = proof.expect("ordinary save should yield a proof");
        {
            let protected = readers.try_protect().unwrap();
            assert_eq!(protected.paths().collect::<Vec<_>>(), ["checkpoint.bin"]);
        }
        drop(loaded);
        {
            let protected = readers.try_protect().unwrap();
            assert_eq!(protected.paths().count(), 0);
        }
        assert!(proof.revalidate(&save_path, &root));
        {
            let protected = readers.try_protect().unwrap();
            assert_eq!(protected.paths().count(), 0);
        }
    }
}

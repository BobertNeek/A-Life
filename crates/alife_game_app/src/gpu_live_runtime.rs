//! GPU-authoritative live cognition for the explicit neural policy.
use alife_runtime::canonical_preparation::*;

// Crate-private reset, presentation, and performance entrypoints below have
// production callers in the `bevy-app` host. Their item-scoped dead-code
// allowances keep the `gpu-runtime` CPU build available without that host.

mod appearance;
mod approximate_cognition;
#[cfg(all(test, feature = "gpu-tests"))]
mod care_lesson;
mod checkpoint_poll;
mod checkpoint_runtime;
mod cpu_preparation;
mod durability_hold;
#[cfg(all(test, feature = "gpu-tests", feature = "world-epoch"))]
mod environment_learning;
mod exact_population_checkpoint;
#[cfg(feature = "foundation-training")]
mod foundation_worlds;
#[cfg(feature = "foundation-training")]
mod germline_v11;
#[cfg(feature = "bevy-app")]
pub(crate) mod headless_trace;
#[cfg(all(test, feature = "gpu-tests"))]
mod journal_capacity_tests;
mod live_policy;
#[cfg(all(test, not(feature = "foundation-training")))]
mod locomotion_trace;
#[cfg(all(test, feature = "gpu-tests", any(windows, target_os = "linux")))]
mod manual_publication_tests;
mod neural_receptor_cache;
#[cfg(test)]
mod newborn_admission_tests;
mod performance_accounting;
#[cfg(all(test, feature = "gpu-tests"))]
mod prenatal_learning;
#[cfg(feature = "hot-weight-workbench")]
mod qualia_growth;
#[cfg(all(test, feature = "gpu-tests"))]
mod rest_onset_tests;
mod restore_reconciliation;
pub(crate) mod semantic_prior;
#[cfg(all(test, feature = "gpu-tests"))]
mod sleep_atomicity_tests;
#[cfg(test)]
mod sleeping_body_contact_tests;
mod staged_tick;

// Retired actors are intentionally absent from the live presentation. Keep their
// committed final actions for the experiment, for just the tick that retired them.
#[cfg(feature = "world-epoch")]
pub(crate) struct EpochFinalTick {
    pub(crate) summary: LiveBrainTickSummary,
    pub(crate) patch: Option<ExperiencePatch>,
    pub(crate) sleep: SleepState,
    pub(crate) heard_tokens: u64,
    pub(crate) utterances: u64,
}
#[cfg(feature = "hot-weight-workbench")]
pub(crate) mod workbench;
use cpu_preparation::{
    preparation_worker_count, prepare_cpu_rows, CapturedCpuPreparation, CapturedLivePreparation, CpuPreparationJob,
    CpuPreparationOutcome,
};
#[cfg(feature = "foundation-training")]
pub use foundation_worlds::*;
pub use semantic_prior::SemanticPriorMetrics;

use appearance::CreatureAppearanceCache;
use durability_hold::{
    brain_atp_world_tick_mode, motor_eligible, sleep_recovery_body_event_due, sleeping_body_contact_due,
    BrainAtpWorldTickMode,
};
use neural_receptor_cache::ResidentNeuralReceptors;

use exact_population_checkpoint::{
    ExactCheckpointOrigin, ExactCheckpointRequestDispositionV1, ExactPopulationCheckpointCoordinatorV1,
    ExactPopulationCheckpointIdentityV1, ExactPopulationCheckpointStageV1, ManualCheckpointRequestV1,
};

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
        Mutex,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use alife_archive::{GeneticArchiveInput, LifeArchiveInput, LineageLibrary, LineageLibraryConfig};
use alife_core::cognitive_work::{CognitiveWorkCostPolicy, CognitiveWorkCounters};
use alife_core::predictive::{GroundedSuccessorPredictor, SuccessorPrediction};
use alife_core::sleep::{SleepReplayEvidence, SleepWorkReceipt};
#[cfg(feature = "hot-weight-workbench")]
use alife_core::UtteranceSourceKind;
use alife_core::{
    factorized_motor_bundle_for_candidates_with_speech_flags, select_focal_targets, speech_prompt_flags_for_frame,
    ArchiveCheckpointRetention, ArchiveLearnedCapturePolicy, ArchiveRetirementReceipt, BiochemistryState, Blake3Digest,
    BodyEventDelta, BoundedReplayBatch, BrainCapacityClass, BrainGenome, BrainScaleTier, BrainTickStatus,
    BrainWorkCounters, BrainWorkReceipt, CanonicalDigestBuilder, CognitiveContextFrame, CognitiveWorkReceipt,
    ConsolidationDriverEvent, ConsolidationIntent, ConsolidationState, DecisionSnapshot, DevelopmentState,
    EnvironmentalRegime, ExperiencePatch, ExperienceSequenceId, FinalizedMemoryRecall, FoundationCompatibilityFamilyId,
    FoundationGeneticIdentity, FoundationId, FoundationVersion, FoundationWeightApplication, FoundationWeightAsset,
    HomeostaticParameters, HomeostaticSnapshot, JointMotorCondition, LanguageGroundingLedger,
    LegacyNano512CompatibilityReceipt, LineageId, MemoryBankConfig, MemoryCompactionCheckpoint,
    MemoryCompactionReceipt, MemoryRecallReceipt, MemorySidecarState, MemoryUpdateReceipt, MotorCommandBundle,
    N512FounderFoundationProjection, NeuralActionSelection, NeuralEmission, NeuralEmissionClass, NeuralEmissionFrame,
    NeuralReceptorEffects, NeuralReceptorFrame, NormalizedScalar, OrganismId, PassiveLifeEvent, PassiveLifeStatistics,
    PerceptionFrame, PhenotypeCompiler, PhenotypeCompilerInputs, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, ScaffoldContractError, SensorProfile, SensorProfileIdentity, SensoryAbiVersion,
    SignedValence, SleepConsolidationConfig, SleepConsolidator, SleepPhase, SleepState, SleepTransition, Tick,
    TopologicalMapConfig, TopologyObservationReceipt, TopologySidecar, Validate, Vec3f, WorldEntityId,
};
#[cfg(test)]
use alife_core::{NeuralReceptorPhenotype, SemanticStateVector};
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::GpuExactPopulationCaptureMetricsV1;
use alife_gpu_backend::{
    decode_exact_population_sleep_replay, GpuActivityRuntimeSnapshot, GpuAuthorityReceiptV1, GpuBrainHandle,
    GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuClosedLoopTick,
    GpuCompactCheckpointAuthorityV1, GpuCuratedResidencyCohort, GpuCuratedResidencyEntry, GpuCuratedResidencyOutcome,
    GpuCuratedResidencyReceipt, GpuCuratedResidencyTargetIdentity, GpuExactPopulationCapturePollV1,
    GpuExactPopulationCaptureTicketV1, GpuExactPopulationCaptureV1, GpuLearningReceipt, GpuMemoryContextUpload,
    GpuV11WorkReceipt, PendingEligibilityDiscardReceipt, PendingEligibilityIdentity, PendingEligibilityReceipt,
    GPU_CLOSED_LOOP_TICK_READBACK_BYTES, GPU_FAST_PLASTICITY_COMMIT_BYTES,
};
use alife_runtime::{
    DurableGpuCheckpointMonotonicityPermit, DurableGpuCheckpointRef, GpuAuthoritativeSession,
    GpuExactCheckpointTransactionContextV1, GpuSessionAuthority, GpuSessionConsumerKind, GpuSessionFailStopCause,
    GpuSleepJournalPublicationTiming, GpuSleepTransactionJournalEntryV2, GpuSleepTransactionJournalV2,
    SleepPhaseReceipt, SleepWorkDue,
};
use alife_world::{
    grounded_peripheral_summaries,
    persistence::{
        AssetManifest, CreatureMindSaveSummary, CreatureSaveState, ExactCognitiveCheckpointState, GpuBrainSaveState,
        LearningTraceSaveSummary, PortableAssetDigest, PortableSaveFile, RuntimeConfig, WeightLayerSaveSummary,
        V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
    },
    CreatureAppearanceGenome, HabitatActor, HabitatAuthorityError, HabitatBreedingReceipt, HabitatId, HabitatOperation,
    HabitatOperationRequest, HabitatPermissionReceipt, HeadlessWorld, HeadlessWorldSignatureDigest,
    WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismAdmissionSnapshot, WorldOrganismRecord,
};
use thiserror::Error;

use crate::{
    curated_founder_materializer::{materialize_curated_founder_bundle, CuratedFounderMaterializationError},
    curated_founder_staging::{
        CuratedFounderDurableOperation, CuratedFounderDurableOperationAttempt, CuratedFounderDurablePublicationReceipt,
        CuratedFounderPublicationStatus, CuratedFounderSaveState, CuratedFounderStagingError,
    },
    merge_gpu_checkpoint_manifest_entries, plan_curated_founder_reset, AppShellLaunchConfig, CuratedFounderAgentInput,
    CuratedFounderResetError, CuratedFounderResetRequest, GameAppShellError, GpuBrainAuthorityTelemetry,
    GpuBrainCheckpointWrite, GpuBrainSidecarCapture, GpuCheckpointAssetStore, GpuDurableSaveManifest,
    GpuLoadedSaveManifest, GpuSleepConsolidationDriver, GpuSleepScheduleEvent, GpuSleepScheduler, LiveBrainCausalStage,
    LiveBrainTickSummary, LiveCognitivePresentationSnapshot, RetainedLearningCapture, CURATED_FOUNDER_RESET_POLICY,
    G03_LIVE_BRAIN_LOOP_SCHEMA, G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
};

mod resident_arc_serde {
    use std::sync::Arc;

    use serde::{Serialize, Serializer};

    pub fn serialize<S, T>(value: &Arc<T>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        value.as_ref().serialize(serializer)
    }

    pub fn serialize_option<S, T>(value: &Option<Arc<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        value.as_deref().serialize(serializer)
    }
}

#[derive(Debug, Clone)]
enum StoredCognitiveContext {
    Materialized(std::sync::Arc<CognitiveContextFrame>),
    FromSealedPatch(std::sync::Arc<(ExperiencePatch, alife_core::cognitive_context::CognitivePredictionView)>),
}

impl StoredCognitiveContext {
    fn from_sealed_patch(
        patch: ExperiencePatch,
        prediction: alife_core::cognitive_context::CognitivePredictionView,
    ) -> Self {
        Self::FromSealedPatch(std::sync::Arc::new((patch, prediction)))
    }

    fn materialize(&self) -> Option<CognitiveContextFrame> {
        match self {
            Self::Materialized(context) => Some((**context).clone()),
            Self::FromSealedPatch(inner) => {
                let (patch, prediction) = inner.as_ref();
                let mut context = patch.pre_action().cognitive_context.clone()?;
                context.prediction = prediction.clone();
                Some(context)
            }
        }
    }

    #[cfg(feature = "hot-weight-workbench")]
    fn as_projection_context(&self) -> Option<&CognitiveContextFrame> {
        match self {
            Self::Materialized(context) => Some(context),
            Self::FromSealedPatch(inner) => inner.0.pre_action().cognitive_context.as_ref(),
        }
    }
}

impl serde::Serialize for StoredCognitiveContext {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Materialized(context) => context.serialize(serializer),
            Self::FromSealedPatch(_) => self.materialize().serialize(serializer),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
struct ResidentCognition {
    #[serde(skip)]
    approximate_cache: std::sync::Arc<approximate_cognition::ApproximateCognitionCache>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    phenotype: std::sync::Arc<alife_core::BrainPhenotype>,
    // Derived from this immutable phenotype at admission/restore, never saved.
    #[serde(skip)]
    neural_receptors: ResidentNeuralReceptors,
    #[serde(skip)]
    factorized_motor_channels: std::sync::Arc<[alife_core::MotorChannel]>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    compiler_inputs: std::sync::Arc<PhenotypeCompilerInputs>,
    legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    genome: std::sync::Arc<BrainGenome>,
    #[serde(skip)]
    verified_source_phenotype: Option<std::sync::Arc<alife_core::CreaturePhenotype>>,
    development: DevelopmentState,
    homeostasis: HomeostaticSnapshot,
    sleep_scheduler: GpuSleepScheduler,
    next_sequence: u64,
    language_grounding: LanguageGroundingLedger,
    life_statistics: PassiveLifeStatistics,
    attention_hysteresis: alife_core::HysteresisState,
    predictor: GroundedSuccessorPredictor,
    last_cognitive_context: Option<StoredCognitiveContext>,
    #[serde(serialize_with = "resident_arc_serde::serialize_option")]
    last_selected_motor_bundle: Option<std::sync::Arc<MotorCommandBundle>>,
    last_cognitive_work: CognitiveWorkReceipt,
    last_sleep_work: Option<SleepWorkReceipt>,
    last_structural_edit_receipts: Vec<alife_core::StructuralEditBatch>,
    last_sleep_report: Option<alife_core::SleepConsolidationReport>,
}

struct StagedLiveAuthority {
    world: HeadlessWorld,
    residents: BTreeMap<u64, ResidentCognition>,
}

type CompiledBirthResult = Result<(alife_core::BrainPhenotype, ResidentCognition), GameAppShellError>;

#[derive(Debug, Default)]
enum StagedSealedPatchesRollback {
    #[default]
    Inactive,
    Clean {
        original_len: usize,
    },
    EvictedFrontOne {
        original_len: usize,
        evicted_patch: Box<ExperiencePatch>,
    },
    EvictedFrontPrefix {
        original_len: usize,
        evicted: Vec<ExperiencePatch>,
    },
    Evicted {
        original_len: usize,
        evicted: Vec<(usize, ExperiencePatch)>,
    },
    FullSnapshot(Vec<ExperiencePatch>),
}

#[derive(Debug, Default)]
struct StagedMemoriesRollback {
    active: bool,
    observations: Vec<(u64, alife_core::MemorySidecarObservationUndo)>,
    // Replacements are rare. Record their position in the observation log
    // instead of reserving a full replacement slot for every owner every tick.
    replacements: Vec<(usize, u64, Option<MemorySidecarState>)>,
}

impl StagedMemoriesRollback {
    fn begin(&mut self) {
        self.commit();
        self.active = true;
    }

    fn commit(&mut self) {
        self.active = false;
        self.observations.clear();
        self.replacements.clear();
    }

    fn record_observation_undo(&mut self, raw: u64, undo: alife_core::MemorySidecarObservationUndo) {
        if self.active {
            self.observations.push((raw, undo));
        }
    }

    fn record_replaced(&mut self, raw: u64, previous: Option<MemorySidecarState>) {
        if self.active {
            self.replacements.push((self.observations.len(), raw, previous));
        }
    }

    fn restore(&mut self, memories: &mut BTreeMap<u64, MemorySidecarState>) {
        let mut rewind = |start, memories: &mut BTreeMap<u64, MemorySidecarState>| {
            for (raw, undo) in self.observations.drain(start..).rev() {
                if let Some(memory) = memories.get_mut(&raw) {
                    memory.restore_observation_undo(undo);
                }
            }
        };
        for (start, raw, previous) in self.replacements.drain(..).rev() {
            rewind(start, memories);
            if let Some(previous) = previous {
                memories.insert(raw, previous);
            } else {
                memories.remove(&raw);
            }
        }
        rewind(0, memories);
        self.active = false;
    }
}

#[derive(Debug, Default)]
enum StagedLastSealedPatchesRollback {
    #[default]
    Inactive,
    Clean {
        original_len: usize,
        replaced: Vec<(usize, ExperiencePatch)>,
    },
    FullSnapshot(Vec<ExperiencePatch>),
}

fn materialize_staged_last_sealed_patches_rollback(
    rollback: &mut StagedLastSealedPatchesRollback,
    patches: &[ExperiencePatch],
) {
    match std::mem::take(rollback) {
        StagedLastSealedPatchesRollback::Inactive => {}
        StagedLastSealedPatchesRollback::Clean { original_len, replaced } => {
            let end = original_len.min(patches.len());
            let mut snapshot = patches[..end].to_vec();
            for (idx, prev) in replaced.into_iter().rev() {
                if idx < snapshot.len() {
                    snapshot[idx] = prev;
                }
            }
            *rollback = StagedLastSealedPatchesRollback::FullSnapshot(snapshot);
        }
        StagedLastSealedPatchesRollback::FullSnapshot(snapshot) => {
            *rollback = StagedLastSealedPatchesRollback::FullSnapshot(snapshot);
        }
    }
}

fn restore_staged_last_sealed_patches(
    rollback: &mut StagedLastSealedPatchesRollback,
    patches: &mut Vec<ExperiencePatch>,
) {
    match std::mem::take(rollback) {
        StagedLastSealedPatchesRollback::Inactive => {}
        StagedLastSealedPatchesRollback::Clean { original_len, replaced } => {
            patches.truncate(original_len);
            for (idx, prev) in replaced.into_iter().rev() {
                if idx < patches.len() {
                    patches[idx] = prev;
                }
            }
        }
        StagedLastSealedPatchesRollback::FullSnapshot(snapshot) => {
            *patches = snapshot;
        }
    }
}

fn materialize_staged_sealed_patches_rollback(rollback: &mut StagedSealedPatchesRollback, patches: &[ExperiencePatch]) {
    match std::mem::take(rollback) {
        StagedSealedPatchesRollback::Inactive => {}
        StagedSealedPatchesRollback::Clean { original_len } => {
            let end = original_len.min(patches.len());
            *rollback = StagedSealedPatchesRollback::FullSnapshot(patches[..end].to_vec());
        }
        StagedSealedPatchesRollback::EvictedFrontOne { original_len, evicted_patch } => {
            let retained_original = original_len.saturating_sub(1).min(patches.len());
            let mut snapshot = Vec::with_capacity(retained_original.saturating_add(1));
            snapshot.push(*evicted_patch);
            snapshot.extend(patches[..retained_original].iter().cloned());
            *rollback = StagedSealedPatchesRollback::FullSnapshot(snapshot);
        }
        StagedSealedPatchesRollback::EvictedFrontPrefix { original_len, mut evicted } => {
            let retained_original = original_len.saturating_sub(evicted.len()).min(patches.len());
            evicted.reserve(retained_original);
            evicted.extend(patches[..retained_original].iter().cloned());
            *rollback = StagedSealedPatchesRollback::FullSnapshot(evicted);
        }
        StagedSealedPatchesRollback::Evicted { original_len, evicted } => {
            let retained_original = original_len.saturating_sub(evicted.len()).min(patches.len());
            let mut snapshot = Vec::with_capacity(original_len);
            let mut retained_iter = patches[..retained_original].iter();
            let mut evicted_iter = evicted.into_iter().peekable();
            for idx in 0..original_len {
                if evicted_iter.peek().is_some_and(|(e_idx, _)| *e_idx == idx) {
                    snapshot.push(evicted_iter.next().expect("peeked evicted patch").1);
                } else if let Some(patch) = retained_iter.next() {
                    snapshot.push(patch.clone());
                }
            }
            *rollback = StagedSealedPatchesRollback::FullSnapshot(snapshot);
        }
        StagedSealedPatchesRollback::FullSnapshot(snapshot) => {
            *rollback = StagedSealedPatchesRollback::FullSnapshot(snapshot);
        }
    }
}

/// Retains the host replay patch window. Production keeps only patches
/// that can still correspond to the backend's bounded replay ring, while
/// diagnostic profiles retain the full sealed history.
fn retain_bounded_replay_patches(
    residents: &BTreeMap<u64, ResidentCognition>,
    patches: &mut Vec<ExperiencePatch>,
    cached_counts: &mut Option<BTreeMap<u64, usize>>,
    rollback: &mut StagedSealedPatchesRollback,
    additions: &[ExperiencePatch],
) {
    if patches.is_empty() && additions.is_empty() {
        *cached_counts = Some(BTreeMap::new());
        return;
    }
    if residents.len() == 1 {
        if let Some((&only_raw, resident)) = residents.iter().next() {
            let capacity = resident.phenotype.replay_capture_plan().event_capacity() as usize;
            if capacity > 0
                && cached_counts.as_ref().is_some_and(|counts| {
                    counts.len() <= 1
                        && counts.keys().all(|&raw| raw == only_raw)
                        && counts.get(&only_raw).copied().unwrap_or(0) == patches.len()
                })
                && additions.iter().all(|patch| patch.header().organism_id.raw() == only_raw)
            {
                if additions.is_empty() && patches.len() <= capacity {
                    return;
                }
                if additions.len() == 1 && patches.len() < capacity {
                    patches.push(additions[0].clone());
                    if let Some(counts) = cached_counts.as_mut() {
                        *counts.entry(only_raw).or_default() += 1;
                    }
                    return;
                }
                if additions.len() == 1
                    && patches.len() == capacity
                    && matches!(
                        *rollback,
                        StagedSealedPatchesRollback::Inactive | StagedSealedPatchesRollback::Clean { .. }
                    )
                {
                    let evicted = patches.remove(0);
                    if let StagedSealedPatchesRollback::Clean { original_len } = *rollback {
                        if original_len == capacity {
                            *rollback = StagedSealedPatchesRollback::EvictedFrontOne {
                                original_len,
                                evicted_patch: Box::new(evicted),
                            };
                        } else {
                            let retained_original = original_len.saturating_sub(1).min(patches.len());
                            let mut snapshot = Vec::with_capacity(original_len);
                            if original_len > 0 {
                                snapshot.push(evicted);
                            }
                            snapshot.extend(patches[..retained_original].iter().cloned());
                            *rollback = StagedSealedPatchesRollback::FullSnapshot(snapshot);
                        }
                    }
                    patches.push(additions[0].clone());
                    return;
                }
            }
        }
    }
    if additions.is_empty() {
        if let Some(counts) = cached_counts.as_ref() {
            let already_bounded = counts.iter().all(|(&raw, &count)| {
                residents
                    .get(&raw)
                    .is_some_and(|resident| count <= resident.phenotype.replay_capture_plan().event_capacity() as usize)
            });
            if already_bounded {
                return;
            }
        } else {
            let mut counts_by_organism = BTreeMap::<u64, usize>::new();
            let mut already_bounded = true;
            for patch in patches.iter() {
                let raw = patch.header().organism_id.raw();
                let Some(resident) = residents.get(&raw) else {
                    already_bounded = false;
                    break;
                };
                let capacity = resident.phenotype.replay_capture_plan().event_capacity() as usize;
                let count = counts_by_organism.entry(raw).or_default();
                *count += 1;
                if *count > capacity {
                    already_bounded = false;
                    break;
                }
            }
            if already_bounded {
                *cached_counts = Some(counts_by_organism);
                return;
            }
        }
    }
    // Fast FIFO path when cached per-organism counts are valid and every
    // existing resident is present: either no eviction is needed (warm-up) or
    // the exact overflow matches a contiguous prefix at the front of `patches`.
    if !additions.is_empty() {
        if let Some(counts) = cached_counts.as_mut() {
            let existing_valid = counts.keys().all(|raw| residents.contains_key(raw));
            if existing_valid {
                let mut add_counts = BTreeMap::<u64, usize>::new();
                let mut all_additions_fit = true;
                for patch in additions {
                    let raw = patch.header().organism_id.raw();
                    let Some(resident) = residents.get(&raw) else {
                        all_additions_fit = false;
                        break;
                    };
                    let cap = resident.phenotype.replay_capture_plan().event_capacity() as usize;
                    let cnt = add_counts.entry(raw).or_default();
                    *cnt += 1;
                    if *cnt > cap {
                        all_additions_fit = false;
                        break;
                    }
                }
                if all_additions_fit {
                    let mut overflow = BTreeMap::<u64, usize>::new();
                    let mut total_overflow = 0_usize;
                    for (&raw, &added) in &add_counts {
                        let cap = residents[&raw].phenotype.replay_capture_plan().event_capacity() as usize;
                        let current = counts.get(&raw).copied().unwrap_or(0);
                        let over = current.saturating_add(added).saturating_sub(cap);
                        if over > 0 {
                            overflow.insert(raw, over);
                            total_overflow = total_overflow.saturating_add(over);
                        }
                    }
                    if total_overflow == 0 {
                        patches.extend(additions.iter().cloned());
                        for (raw, added) in add_counts {
                            *counts.entry(raw).or_default() += added;
                        }
                        return;
                    }
                    let rollback_allows_prefix = match *rollback {
                        StagedSealedPatchesRollback::Inactive => true,
                        StagedSealedPatchesRollback::Clean { original_len } => total_overflow <= original_len,
                        _ => false,
                    };
                    if rollback_allows_prefix && total_overflow <= patches.len() {
                        let mut remaining = overflow;
                        let mut prefix_matches = true;
                        for patch in &patches[..total_overflow] {
                            let raw = patch.header().organism_id.raw();
                            if let Some(rem) = remaining.get_mut(&raw) {
                                if *rem == 0 {
                                    prefix_matches = false;
                                    break;
                                }
                                *rem -= 1;
                            } else {
                                prefix_matches = false;
                                break;
                            }
                        }
                        if prefix_matches && remaining.values().all(|&rem| rem == 0) {
                            let evicted: Vec<ExperiencePatch> = patches.drain(0..total_overflow).collect();
                            if let StagedSealedPatchesRollback::Clean { original_len } = *rollback {
                                *rollback = StagedSealedPatchesRollback::EvictedFrontPrefix { original_len, evicted };
                            }
                            patches.extend(additions.iter().cloned());
                            for (raw, added) in add_counts {
                                let cap = residents[&raw].phenotype.replay_capture_plan().event_capacity() as usize;
                                let entry = counts.entry(raw).or_default();
                                *entry = (*entry + added).min(cap);
                            }
                            return;
                        }
                    }
                }
            }
        }
    }
    let mut retained_count_by_organism = BTreeMap::<u64, usize>::new();
    let mut keep_additions = vec![false; additions.len()];
    for (idx, patch) in additions.iter().enumerate().rev() {
        let raw = patch.header().organism_id.raw();
        let Some(resident) = residents.get(&raw) else {
            continue;
        };
        let capacity = resident.phenotype.replay_capture_plan().event_capacity() as usize;
        let count = retained_count_by_organism.entry(raw).or_default();
        if *count < capacity {
            *count += 1;
            keep_additions[idx] = true;
        }
    }
    let mut keep_patches = vec![false; patches.len()];
    let mut any_evicted = false;
    for (idx, patch) in patches.iter().enumerate().rev() {
        let raw = patch.header().organism_id.raw();
        let Some(resident) = residents.get(&raw) else {
            any_evicted = true;
            continue;
        };
        let capacity = resident.phenotype.replay_capture_plan().event_capacity() as usize;
        let count = retained_count_by_organism.entry(raw).or_default();
        if *count < capacity {
            *count += 1;
            keep_patches[idx] = true;
        } else {
            any_evicted = true;
        }
    }
    if !any_evicted {
        for (idx, patch) in additions.iter().enumerate() {
            if keep_additions[idx] {
                patches.push(patch.clone());
            }
        }
        *cached_counts = Some(retained_count_by_organism);
        return;
    }
    if matches!(*rollback, StagedSealedPatchesRollback::Inactive | StagedSealedPatchesRollback::Clean { .. }) {
        let original_len_opt = match *rollback {
            StagedSealedPatchesRollback::Clean { original_len } => Some(original_len),
            _ => None,
        };
        let old_patches = std::mem::take(patches);
        let mut next_patches = Vec::with_capacity(old_patches.len().saturating_add(additions.len()));
        let mut evicted = Vec::new();
        for (idx, patch) in old_patches.into_iter().enumerate() {
            if keep_patches[idx] {
                next_patches.push(patch);
            } else if let Some(original_len) = original_len_opt {
                if idx < original_len {
                    evicted.push((idx, patch));
                }
            }
        }
        for (idx, patch) in additions.iter().enumerate() {
            if keep_additions[idx] {
                next_patches.push(patch.clone());
            }
        }
        *patches = next_patches;
        *cached_counts = Some(retained_count_by_organism);
        if let Some(original_len) = original_len_opt {
            if !evicted.is_empty() {
                *rollback = StagedSealedPatchesRollback::Evicted { original_len, evicted };
            }
        }
        return;
    }
    materialize_staged_sealed_patches_rollback(rollback, patches);
    let old_patches = std::mem::take(patches);
    let mut next_patches = Vec::with_capacity(old_patches.len().saturating_add(additions.len()));
    for (idx, patch) in old_patches.into_iter().enumerate() {
        if keep_patches[idx] {
            next_patches.push(patch);
        }
    }
    for (idx, patch) in additions.iter().enumerate() {
        if keep_additions[idx] {
            next_patches.push(patch.clone());
        }
    }
    *patches = next_patches;
    *cached_counts = Some(retained_count_by_organism);
}

fn restore_staged_sealed_patches(
    rollback: &mut StagedSealedPatchesRollback,
    patches: &mut Vec<ExperiencePatch>,
    original_len: usize,
) {
    match std::mem::take(rollback) {
        StagedSealedPatchesRollback::Inactive | StagedSealedPatchesRollback::Clean { .. } => {
            patches.truncate(original_len);
        }
        StagedSealedPatchesRollback::EvictedFrontOne { original_len, evicted_patch } => {
            patches.truncate(original_len.saturating_sub(1));
            patches.insert(0, *evicted_patch);
        }
        StagedSealedPatchesRollback::EvictedFrontPrefix { original_len, mut evicted } => {
            let retained_original = original_len.saturating_sub(evicted.len()).min(patches.len());
            patches.truncate(retained_original);
            evicted.reserve(retained_original);
            evicted.append(patches);
            *patches = evicted;
        }
        StagedSealedPatchesRollback::Evicted { original_len, evicted } => {
            let retained_original = original_len.saturating_sub(evicted.len()).min(patches.len());
            patches.truncate(retained_original);
            let retained = std::mem::take(patches);
            let mut restored = Vec::with_capacity(original_len);
            let mut retained_iter = retained.into_iter();
            let mut evicted_iter = evicted.into_iter().peekable();
            for idx in 0..original_len {
                if evicted_iter.peek().is_some_and(|(e_idx, _)| *e_idx == idx) {
                    restored.push(evicted_iter.next().expect("peeked evicted patch").1);
                } else if let Some(patch) = retained_iter.next() {
                    restored.push(patch);
                }
            }
            *patches = restored;
        }
        StagedSealedPatchesRollback::FullSnapshot(sealed_patches) => {
            *patches = sealed_patches;
        }
    }
}

// Cognitive sidecars share the enclosing world/resident transaction. Persistence
// workers cannot be rolled back: after acceptance their queues retain ownership.
struct StagedSleepAuthority {
    topologies: BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    restored_replay_patches: std::sync::Arc<Vec<ExperiencePatch>>,
    sealed_patches_len: usize,
    sealed_patch_count: usize,
    retained_learning: BTreeMap<u64, RetainedLearningRecovery>,
    sleep_journal_neural_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
    // Learned global heads may advance between periodic exact snapshots. Before
    // a sleep journal can bind a request to those heads, establish a new exact
    // private epoch; do not reuse the older packet's phenotype identity.
    live_policy_exact_base_required: bool,
    pending_recovery_sleep_edges: BTreeMap<u64, PendingRecoverySleepEdge>,
    pending_exact_sleep_journal_entries: Vec<GpuSleepTransactionJournalEntryV2>,
    pending_sleep_journal_entries: Vec<GpuSleepTransactionJournalEntryV2>,
    exact_checkpoint_waiting_for_sleep_journal: bool,
}

impl StagedSleepAuthority {
    fn capture(runtime: &mut GpuLiveBrainRuntime) -> Self {
        let sealed_patches_len = runtime.sealed_patches.len();
        runtime.staged_sealed_patches_rollback =
            StagedSealedPatchesRollback::Clean { original_len: sealed_patches_len };
        runtime.staged_memories_rollback.begin();
        runtime.staged_last_sealed_patches_rollback = StagedLastSealedPatchesRollback::Clean {
            original_len: runtime.last_sealed_patches.len(),
            replaced: Vec::new(),
        };
        Self {
            topologies: runtime.topologies.clone(),
            restored_replay_patches: runtime.restored_replay_patches.clone(),
            sealed_patches_len,
            sealed_patch_count: runtime.sealed_patch_count,
            retained_learning: runtime.retained_learning.clone(),
            sleep_journal_neural_authorities: runtime.sleep_journal_neural_authorities.clone(),
            live_policy_exact_base_required: runtime.live_policy_exact_base_required,
            pending_recovery_sleep_edges: runtime.pending_recovery_sleep_edges.clone(),
            pending_exact_sleep_journal_entries: runtime.pending_exact_sleep_journal_entries.clone(),
            pending_sleep_journal_entries: runtime.pending_sleep_journal_entries.clone(),
            exact_checkpoint_waiting_for_sleep_journal: runtime.exact_checkpoint_waiting_for_sleep_journal,
        }
    }

    fn restore(self, runtime: &mut GpuLiveBrainRuntime) {
        runtime.staged_memories_rollback.restore(&mut runtime.memories);
        runtime.topologies = self.topologies;
        runtime.restored_replay_patches = self.restored_replay_patches;
        restore_staged_sealed_patches(
            &mut runtime.staged_sealed_patches_rollback,
            &mut runtime.sealed_patches,
            self.sealed_patches_len,
        );
        runtime.sealed_patch_counts = None;
        restore_staged_last_sealed_patches(
            &mut runtime.staged_last_sealed_patches_rollback,
            &mut runtime.last_sealed_patches,
        );
        runtime.sealed_patch_count = self.sealed_patch_count;
        runtime.retained_learning = self.retained_learning;
        if !runtime.post_irreversible_gpu_commit_fail_stop_armed {
            runtime.sleep_journal_neural_authorities = self.sleep_journal_neural_authorities;
            runtime.live_policy_exact_base_required = self.live_policy_exact_base_required;
            runtime.pending_recovery_sleep_edges = self.pending_recovery_sleep_edges;
            runtime.pending_exact_sleep_journal_entries = self.pending_exact_sleep_journal_entries;
            runtime.pending_sleep_journal_entries = self.pending_sleep_journal_entries;
            runtime.exact_checkpoint_waiting_for_sleep_journal = self.exact_checkpoint_waiting_for_sleep_journal;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RollbackCloneSample {
    total_wall_ns: u64,
    world_task_ns: u64,
    residents_task_ns: u64,
    resident_rows: u64,
    world_object_rows: u64,
}

impl StagedLiveAuthority {
    fn begin(
        world: &HeadlessWorld,
        residents: &BTreeMap<u64, ResidentCognition>,
        measure_wall_time: bool,
    ) -> (Self, RollbackCloneSample) {
        let total_started = measure_wall_time.then(Instant::now);
        let ((staged_world, world_task_ns), (staged_residents, residents_task_ns)) = if residents.len() >= 4 {
            rayon::join(
                || {
                    let world_started = measure_wall_time.then(Instant::now);
                    let w = world.clone();
                    (w, world_started.map_or(0, elapsed_ns))
                },
                || {
                    let residents_started = measure_wall_time.then(Instant::now);
                    let r = residents.clone();
                    (r, residents_started.map_or(0, elapsed_ns))
                },
            )
        } else {
            let world_started = measure_wall_time.then(Instant::now);
            let w = world.clone();
            let w_ns = world_started.map_or(0, elapsed_ns);
            let residents_started = measure_wall_time.then(Instant::now);
            let r = residents.clone();
            let r_ns = residents_started.map_or(0, elapsed_ns);
            ((w, w_ns), (r, r_ns))
        };
        let total_wall_ns = total_started.map_or(0, elapsed_ns);
        let sample = RollbackCloneSample {
            total_wall_ns,
            world_task_ns,
            residents_task_ns,
            resident_rows: u64::try_from(residents.len()).unwrap_or(u64::MAX),
            world_object_rows: u64::try_from(world.object_count()).unwrap_or(u64::MAX),
        };
        (Self { world: staged_world, residents: staged_residents }, sample)
    }
}

fn retire_staged_authority(staged: StagedLiveAuthority) {
    use std::sync::{mpsc, OnceLock};
    static RECYCLER: OnceLock<mpsc::SyncSender<StagedLiveAuthority>> = OnceLock::new();
    let tx = RECYCLER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<StagedLiveAuthority>(2);
        let _ = std::thread::Builder::new().name("alife-rollback-drop".into()).spawn(move || {
            while let Ok(old) = rx.recv() {
                drop(old);
            }
        });
        tx
    });
    if let Err(mpsc::TrySendError::Full(old) | mpsc::TrySendError::Disconnected(old)) = tx.try_send(staged) {
        drop(old);
    }
}

trait LiveAuthorityOwner {
    fn world_and_residents(&mut self) -> (&mut HeadlessWorld, &mut BTreeMap<u64, ResidentCognition>);
}

fn tick_with_sleep_progress_inner<O, T, E>(
    owner: &mut O,
    measure_clone_wall_time: bool,
    staged_tick: impl FnOnce(&mut O) -> Result<T, E>,
) -> (Result<T, E>, RollbackCloneSample)
where
    O: LiveAuthorityOwner,
{
    let (staged, clone_sample) = {
        let (world, residents) = owner.world_and_residents();
        StagedLiveAuthority::begin(world, residents, measure_clone_wall_time)
    };
    let result = staged_tick(owner);
    if result.is_err() {
        let (world, residents) = owner.world_and_residents();
        *world = staged.world;
        *residents = staged.residents;
    } else {
        retire_staged_authority(staged);
    }
    (result, clone_sample)
}

#[derive(Debug, Clone)]
struct ResidentAuthorityPlan {
    organism_id: OrganismId,
    world_tick: Tick,
    phenotype: alife_core::BrainPhenotype,
    compiler_inputs: PhenotypeCompilerInputs,
    legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
    genome: BrainGenome,
    development: DevelopmentState,
    biochemistry: BiochemistryState,
}

#[derive(Debug, Clone, Copy)]
struct ResidentCheckpointMetadata<'a> {
    organism_id: OrganismId,
    phenotype_hash: alife_core::PhenotypeHash,
    capacity_class_id: alife_core::BrainClassId,
    checkpoint_tick: Tick,
    phenotype: &'a alife_core::BrainPhenotype,
    compiler_inputs: &'a PhenotypeCompilerInputs,
    legacy_nano512_compatibility_receipt: Option<&'a LegacyNano512CompatibilityReceipt>,
}

#[derive(Debug, Clone, PartialEq)]
struct SleepJournalNeuralAuthority {
    compact: GpuCompactCheckpointAuthorityV1,
    activity: GpuActivityRuntimeSnapshot,
}

#[derive(Debug, Clone, Copy)]
struct PendingRecoverySleepEdge {
    source: SleepState,
    target: SleepState,
}

fn capture_sleep_journal_neural_authority(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
) -> Result<SleepJournalNeuralAuthority, ScaffoldContractError> {
    let compact = backend.compact_checkpoint_authority(handle)?;
    backend.validate_compact_checkpoint_authority(handle, &compact)?;
    Ok(SleepJournalNeuralAuthority { compact, activity: backend.snapshot_activity_state(handle)? })
}

fn validate_sleep_journal_neural_authority(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
    expected: &SleepJournalNeuralAuthority,
) -> Result<(), ScaffoldContractError> {
    backend.validate_compact_checkpoint_authority(handle, &expected.compact)?;
    let current = backend.snapshot_activity_state(handle)?;
    if current.next_sequence_cursor != expected.activity.next_sequence_cursor
        || current.next_completed_gpu_time_ns != expected.activity.next_completed_gpu_time_ns
        || current.pressure != expected.activity.pressure
        || current.throttle != expected.activity.throttle
        || current.work != expected.activity.work
    {
        return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
    }
    Ok(())
}

fn captured_sleep_covers_queued_target(queued: SleepState, captured: SleepState) -> bool {
    if queued == captured {
        return true;
    }
    let same_sleep_identity = queued.schema_version == captured.schema_version
        && queued.phase == captured.phase
        && queued.phase_started_tick == captured.phase_started_tick
        && queued.entered_sleep_tick == captured.entered_sleep_tick
        && queued.cycles_completed == captured.cycles_completed
        && queued.last_trigger == captured.last_trigger
        && queued.active_cycle_id == captured.active_cycle_id
        && queued.last_consolidated_cycle_id == captured.last_consolidated_cycle_id;
    same_sleep_identity
        && matches!(
            (queued.consolidation, captured.consolidation),
            (
                ConsolidationState::Submitted {
                    request: queued_request,
                    job_id: queued_job_id,
                },
                ConsolidationState::Completed {
                    request: captured_request,
                    staged,
                },
            ) if queued_request == captured_request && queued_job_id == staged.job_id
        )
}

#[cfg(all(test, feature = "gpu-tests"))]
pub(crate) fn experimental_software_roundtrip_smoke(
    runtime: &mut GpuLiveBrainRuntime,
    root: &std::path::Path,
    seed: u64,
) -> Result<(), GameAppShellError> {
    runtime.finish_checkpoint_publication(std::time::Duration::from_secs(90))?;
    let expected = runtime.world.canonical_signature_digest()?;
    let save = runtime.capture_portable_checkpoint()?;
    let path = root.join("experimental-roundtrip.json");
    GpuDurableSaveManifest::publish_snapshot(&path, root, &save)?;
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(path, root)?;
    let mut restored = GpuLiveBrainRuntime::restore_loaded_save(
        runtime.new_staging_like_live()?,
        manifest,
        loaded,
        seed,
        BrainScaleTier::Standard2048,
    )?;
    assert_eq!(restored.world.canonical_signature_digest()?, expected);
    assert_eq!(restored.world.tick(), Tick(1));
    restored.tick()?;
    assert_eq!(restored.world.tick(), Tick(2));
    Ok(())
}

fn resident_authority_plan_from_record(
    record: &WorldOrganismRecord,
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    world_tick: Tick,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
) -> Result<ResidentAuthorityPlan, ScaffoldContractError> {
    let admission = record.authoritative_admission_at(world_tick)?;
    if admission.organism_id != organism_id || admission.world_entity_id != world_entity_id {
        return Err(ScaffoldContractError::BrainOwnershipMismatch);
    }
    let development = admission.phenotype.development_state_at(admission.age)?;
    let genome = admission.phenotype.brain_genome.clone();
    let (phenotype, compiler_inputs, legacy_nano512_compatibility_receipt) = if let Some(candidate) = admission
        .genome
        .nano512_readout_candidate
        .as_ref()
        .or_else(|| admission.genome.nano512_action_credit_candidate_v2.as_ref().map(|c| c.source()))
    {
        let body = &admission.phenotype;
        let source = &admission.genome;
        if candidate.sensor_profile() != sensor_profile
            || body.foundation != source.foundation
            || body.source_genome_id != source.id
            || body.lineage_id != source.lineage_id
            || body.genetic_provenance != source.provenance
            || body.brain_genome.id != source.id
            || body.brain_genome.lineage_id != Some(source.lineage_id)
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let (phenotype, compiler_inputs) = if let Some(configured) = &source.nano512_action_credit_candidate_v2 {
            PhenotypeCompiler::compile_nano512_action_credit_candidate(configured)?
        } else {
            PhenotypeCompiler::compile_nano512_readout_candidate(&candidate.asset()?)?
        };
        (phenotype, compiler_inputs, None)
    } else if let Some(asset) = &admission.genome.n2048_foundation_candidate {
        if asset.manifest().sensor_profile() != sensor_profile {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let capacity = BrainCapacityClass::n2048();
        let construction = foundation_construction_development(&genome, &capacity, &development)?;
        let (phenotype, compiler_inputs) = if asset.is_n2048_experimental_graph() {
            PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                genome.clone(),
                construction,
                asset.clone(),
            )?
        } else {
            PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), construction, asset.clone())?
        };
        (phenotype, compiler_inputs, None)
    } else if selects_legacy_nano512_compatibility_from_record(&admission)? {
        let foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
        let projection = N512FounderFoundationProjection::compile(&admission.phenotype, sensor_profile, &foundation)?;
        let compiler_inputs = projection.compiler_inputs()?;
        (projection.compiled_phenotype().clone(), compiler_inputs, None)
    } else {
        let (phenotype, compiler_inputs) =
            compile_gpu_components_from_genome(genome.clone(), development.clone(), sensor_profile)?;
        (phenotype, compiler_inputs, None)
    };
    if phenotype.brain_class_id() != brain_class.default_class_id() {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    Ok(ResidentAuthorityPlan {
        organism_id,
        world_tick,
        phenotype,
        compiler_inputs,
        legacy_nano512_compatibility_receipt,
        genome,
        development,
        biochemistry: admission.biochemistry,
    })
}

fn selects_legacy_nano512_compatibility_from_record(
    admission: &WorldOrganismAdmissionSnapshot,
) -> Result<bool, ScaffoldContractError> {
    let expected_foundation = FoundationGeneticIdentity::new(
        FoundationId::N512_V1.raw(),
        FoundationVersion::V1.raw() as u16,
        FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
        BrainCapacityClass::N512_ID,
    )?;
    let genome = &admission.genome;
    let phenotype = &admission.phenotype;
    let is_nano512_record = genome.foundation.brain_class_id == BrainCapacityClass::N512_ID
        || phenotype.foundation.brain_class_id == BrainCapacityClass::N512_ID
        || phenotype.brain_genome.brain_class_id == BrainCapacityClass::N512_ID;
    if !is_nano512_record {
        return Ok(false);
    }
    if genome.foundation != expected_foundation
        || phenotype.foundation != expected_foundation
        || phenotype.source_genome_id != genome.id
        || phenotype.lineage_id != genome.lineage_id
        || phenotype.genetic_provenance != genome.provenance
        || phenotype.brain_genome.id != genome.id
        || phenotype.brain_genome.lineage_id != Some(genome.lineage_id)
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    Ok(true)
}

#[cfg(feature = "gpu-tests")]
pub fn legacy_nano512_compatibility_receipt_for_record_for_test(
    record: &WorldOrganismRecord,
    world_tick: Tick,
    sensor_profile: SensorProfile,
) -> Result<LegacyNano512CompatibilityReceipt, ScaffoldContractError> {
    let plan = resident_authority_plan_from_record(
        record,
        record.organism_id(),
        record.world_entity_id(),
        world_tick,
        BrainScaleTier::Nano512,
        sensor_profile,
    )?;
    plan.legacy_nano512_compatibility_receipt.ok_or(ScaffoldContractError::PhenotypeCompile)
}

// Learning uses biological age at the actual update, not the age encoded in an
// old experience. Derive it from the authoritative record so a just-sealed
// outcome can cross a period boundary before the global tick is advanced.
fn learning_development_at(
    record: &WorldOrganismRecord,
    update_tick: Tick,
) -> Result<DevelopmentState, ScaffoldContractError> {
    record.phenotype().development_state_at(record.age_at(update_tick)?)
}

fn synchronize_resident_from_record(
    resident: &mut ResidentCognition,
    record: &WorldOrganismRecord,
    world_tick: Tick,
) -> Result<(), ScaffoldContractError> {
    // Keep the admission snapshot's validation/error order, but borrow its
    // immutable source data: this path only synchronizes two current views.
    record.validate_contract()?;
    if !record.lifecycle().is_alive() || record.biochemistry().tick != world_tick {
        return Err(ScaffoldContractError::NonMonotonicTick);
    }
    let age = record.age_at(world_tick)?;
    let same_source = resident
        .verified_source_phenotype
        .as_ref()
        .is_some_and(|p| std::ptr::eq(std::sync::Arc::as_ptr(p), record.phenotype() as *const _));
    if !same_source {
        if *resident.genome != record.phenotype().brain_genome {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        resident.verified_source_phenotype = Some(record.phenotype_arc());
    }
    resident.homeostasis = record.biochemistry().homeostasis;
    resident.development = record.phenotype().development_state_at(age)?;
    Ok(())
}

fn synchronize_residents_from_world(
    world: &HeadlessWorld,
    residents: &mut BTreeMap<u64, ResidentCognition>,
    world_tick: Tick,
) -> Result<(), ScaffoldContractError> {
    for (&raw, resident) in residents.iter_mut() {
        let record =
            world.organism_registry().get(OrganismId(raw)).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if !record.lifecycle().is_alive() {
            continue;
        }
        synchronize_resident_from_record(resident, record, world_tick)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AuthorityAdvanceTiming {
    world_advance_ns: u64,
    ecology_ns: u64,
    resident_synchronize_ns: u64,
}

fn advance_and_synchronize_authority(
    world: &mut HeadlessWorld,
    residents: &mut BTreeMap<u64, ResidentCognition>,
    tick_after: Tick,
    body_events: &BTreeMap<u64, BodyEventDelta>,
    sleeping_body_contacts: &BTreeSet<u64>,
    measure: bool,
) -> Result<AuthorityAdvanceTiming, ScaffoldContractError> {
    let world_advance_started = measure.then(Instant::now);
    let mut ecology_ns = 0;
    let advanced_tick = world
        .advance_selected_body_contacts(body_events, sleeping_body_contacts, measure.then_some(&mut ecology_ns))?
        .outcome_tick;
    let world_advance_ns = world_advance_started.map_or(0, elapsed_ns);
    if advanced_tick != tick_after {
        return Err(ScaffoldContractError::NonMonotonicTick);
    }
    let resident_synchronize_started = measure.then(Instant::now);
    synchronize_residents_from_world(world, residents, tick_after)?;
    Ok(AuthorityAdvanceTiming {
        world_advance_ns,
        ecology_ns,
        resident_synchronize_ns: resident_synchronize_started.map_or(0, elapsed_ns),
    })
}

fn compare_resident_checkpoint_metadata(
    plan: &ResidentAuthorityPlan,
    checkpoint: ResidentCheckpointMetadata<'_>,
) -> Result<(), ScaffoldContractError> {
    if checkpoint.organism_id != plan.organism_id {
        return Err(ScaffoldContractError::BrainOwnershipMismatch);
    }
    if checkpoint.checkpoint_tick != plan.world_tick {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    if checkpoint.capacity_class_id != plan.phenotype.brain_class_id()
        || checkpoint.phenotype_hash != plan.phenotype.phenotype_hash()
        || checkpoint.phenotype != &plan.phenotype
        || checkpoint.compiler_inputs != &plan.compiler_inputs
        || checkpoint.legacy_nano512_compatibility_receipt != plan.legacy_nano512_compatibility_receipt.as_ref()
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    Ok(())
}

fn adopt_exact_legacy_nano512_checkpoint(
    plan: &mut ResidentAuthorityPlan,
    checkpoint: ResidentCheckpointMetadata<'_>,
) -> Result<(), ScaffoldContractError> {
    let exact_receipt =
        checkpoint.legacy_nano512_compatibility_receipt.ok_or(ScaffoldContractError::PhenotypeCompile)?;
    if checkpoint.organism_id != plan.organism_id
        || checkpoint.checkpoint_tick != plan.world_tick
        || checkpoint.capacity_class_id != BrainCapacityClass::N512_ID
        || plan.phenotype.brain_class_id() != BrainCapacityClass::N512_ID
        || checkpoint.phenotype_hash != checkpoint.phenotype.phenotype_hash()
        || checkpoint.phenotype.sensor_profile() != plan.phenotype.sensor_profile()
        || checkpoint.compiler_inputs.foundation_abi() != plan.compiler_inputs.foundation_abi()
        || checkpoint.compiler_inputs.foundation_weight_application().is_some()
        || !matches!(
            plan.compiler_inputs.foundation_weight_application(),
            Some(FoundationWeightApplication::Nano512FounderOverlayV1 { .. })
        )
        || plan.legacy_nano512_compatibility_receipt.is_some()
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }

    let capacity = BrainCapacityClass::n512();
    let recompiled = PhenotypeCompiler::compile_validated(checkpoint.compiler_inputs, &capacity)?;
    if recompiled != *checkpoint.phenotype {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    let foundation = FoundationWeightAsset::builtin_nano512_v1(checkpoint.phenotype.sensor_profile())?;
    exact_receipt.validate_against(checkpoint.phenotype, &foundation)?;

    // Preserve old exact saves byte-for-byte. The world record still owns the
    // organism's biological genome and development; only neural authority is
    // adopted from the already validated checkpoint.
    plan.phenotype = checkpoint.phenotype.clone();
    plan.compiler_inputs = checkpoint.compiler_inputs.clone();
    plan.legacy_nano512_compatibility_receipt = Some(exact_receipt.clone());
    Ok(())
}

fn restore_resident_authority_from_record(
    record: &WorldOrganismRecord,
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    world_tick: Tick,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
    checkpoint: Option<ResidentCheckpointMetadata<'_>>,
) -> Result<ResidentAuthorityPlan, ScaffoldContractError> {
    let mut authority = resident_authority_plan_from_record(
        record,
        organism_id,
        world_entity_id,
        world_tick,
        brain_class,
        sensor_profile,
    )?;
    if let Some(checkpoint) = checkpoint {
        if let Err(compare_error) = compare_resident_checkpoint_metadata(&authority, checkpoint) {
            if adopt_exact_legacy_nano512_checkpoint(&mut authority, checkpoint).is_err()
                && live_policy::adopt_exact_live_policy_checkpoint(&mut authority, checkpoint).is_err()
            {
                return Err(compare_error);
            }
        }
    }
    Ok(authority)
}

/// Fast path for restoring an N2048 resident whose checkpoint phenotype was just
/// proven compiled from `checkpoint.compiler_inputs` by `GpuCheckpointRestore`.
/// Avoids compiling the exact same N2048 phenotype a second time when the record's
/// expected compiler inputs match; falls through to the full slow path on any
/// mismatch, legacy adoption, or live-policy successor adoption.
fn restore_verified_resident_authority_from_record(
    record: &WorldOrganismRecord,
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    world_tick: Tick,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
    checkpoint: ResidentCheckpointMetadata<'_>,
) -> Result<ResidentAuthorityPlan, ScaffoldContractError> {
    if let Some(plan) = try_fast_verified_n2048_resident_authority(
        record,
        organism_id,
        world_entity_id,
        world_tick,
        brain_class,
        sensor_profile,
        checkpoint,
    )? {
        return Ok(plan);
    }
    restore_resident_authority_from_record(
        record,
        organism_id,
        world_entity_id,
        world_tick,
        brain_class,
        sensor_profile,
        Some(checkpoint),
    )
}

fn try_fast_verified_n2048_resident_authority(
    record: &WorldOrganismRecord,
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    world_tick: Tick,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
    checkpoint: ResidentCheckpointMetadata<'_>,
) -> Result<Option<ResidentAuthorityPlan>, ScaffoldContractError> {
    let admission = record.authoritative_admission_at(world_tick)?;
    if admission.organism_id != organism_id || admission.world_entity_id != world_entity_id {
        return Err(ScaffoldContractError::BrainOwnershipMismatch);
    }
    if brain_class.default_class_id() != BrainCapacityClass::N2048_ID
        || checkpoint.organism_id != organism_id
        || checkpoint.checkpoint_tick != world_tick
        || checkpoint.capacity_class_id != BrainCapacityClass::N2048_ID
        || checkpoint.phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
        || checkpoint.phenotype.sensor_profile() != sensor_profile
        || checkpoint.phenotype_hash != checkpoint.phenotype.phenotype_hash()
        || checkpoint.legacy_nano512_compatibility_receipt.is_some()
        || admission.genome.nano512_readout_candidate.is_some()
        || admission.genome.nano512_action_credit_candidate_v2.is_some()
    {
        return Ok(None);
    }
    let development = admission.phenotype.development_state_at(admission.age)?;
    let genome = admission.phenotype.brain_genome.clone();
    let capacity = BrainCapacityClass::n2048();
    let Ok(construction) = foundation_construction_development(&genome, &capacity, &development) else {
        return Ok(None);
    };
    let expected_inputs = if let Some(asset) = &admission.genome.n2048_foundation_candidate {
        if asset.manifest().sensor_profile() != sensor_profile {
            return Ok(None);
        }
        if asset.is_n2048_experimental_graph() {
            let selection = if asset.is_n2048_signed_motor_v3() {
                alife_core::N2048ExperimentalGraphV1::for_asset(asset)
                    .map(alife_core::FoundationAbiSelection::N2048ExperimentalGraphV3)
            } else if asset.is_n2048_anchored_v2() {
                alife_core::N2048ExperimentalGraphV1::for_asset(asset)
                    .map(alife_core::FoundationAbiSelection::N2048ExperimentalGraphV2)
            } else {
                alife_core::N2048ExperimentalGraphV1::for_asset(asset)
                    .map(alife_core::FoundationAbiSelection::N2048ExperimentalGraphV1)
            };
            selection.and_then(|sel| {
                PhenotypeCompilerInputs::try_new_with_foundation_selection(
                    genome.clone(),
                    &capacity,
                    construction,
                    asset.manifest().sensor_profile(),
                    sel,
                )
            })
        } else {
            PhenotypeCompilerInputs::try_new_with_n2048_candidate(
                genome.clone(),
                &capacity,
                construction,
                asset.manifest().sensor_profile(),
                asset.clone(),
            )
        }
    } else if genome.brain_class_id == BrainCapacityClass::N2048_ID
        && !selects_legacy_nano512_compatibility_from_record(&admission)?
    {
        FoundationWeightAsset::builtin_n2048_v1(sensor_profile).and_then(|foundation| {
            PhenotypeCompiler::compiler_inputs_for_foundation_asset(
                &genome,
                &capacity,
                &construction,
                sensor_profile,
                &foundation,
            )
        })
    } else {
        return Ok(None);
    };
    let Ok(expected_inputs) = expected_inputs else {
        return Ok(None);
    };
    if *checkpoint.compiler_inputs != expected_inputs
        || checkpoint.phenotype.compiler_inputs_digest() != expected_inputs.canonical_digest()
    {
        return Ok(None);
    }
    Ok(Some(ResidentAuthorityPlan {
        organism_id,
        world_tick,
        phenotype: checkpoint.phenotype.clone(),
        compiler_inputs: expected_inputs,
        legacy_nano512_compatibility_receipt: None,
        genome,
        development,
        biochemistry: admission.biochemistry,
    }))
}

fn cleanup_restored_gpu_handle(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
    pending_eligibility: Option<PendingEligibilityReceipt>,
) -> Result<(), GameAppShellError> {
    let discard_result: Result<(), GameAppShellError> = match pending_eligibility {
        Some(receipt) => {
            backend.discard_pending_eligibility(handle, receipt.identity()).map(|_| ()).map_err(GameAppShellError::from)
        }
        None => Ok(()),
    };
    let remove_result = backend.remove_brain(handle).map_err(GameAppShellError::from);
    discard_result?;
    remove_result
}

impl ResidentAuthorityPlan {
    fn into_fresh_resident(self) -> Result<ResidentCognition, ScaffoldContractError> {
        let sleep_config = sleep_consolidation_config_for(&self.phenotype)?;
        let predictor = predictor_for_phenotype(&self.phenotype)?;
        let neural_receptors = ResidentNeuralReceptors::compile(&self.phenotype)?;
        let factorized_motor_channels =
            self.phenotype.candidate_decoder().factorized_motor_channels(&self.phenotype)?.into();
        Ok(ResidentCognition {
            neural_receptors,
            factorized_motor_channels,
            phenotype: std::sync::Arc::new(self.phenotype),
            compiler_inputs: std::sync::Arc::new(self.compiler_inputs),
            legacy_nano512_compatibility_receipt: self.legacy_nano512_compatibility_receipt,
            genome: std::sync::Arc::new(self.genome),
            verified_source_phenotype: None,
            development: self.development,
            homeostasis: self.biochemistry.homeostasis,
            sleep_scheduler: GpuSleepScheduler::new(sleep_config)?,
            next_sequence: 1,
            language_grounding: LanguageGroundingLedger::default(),
            life_statistics: PassiveLifeStatistics::new(self.organism_id, self.world_tick)?,
            attention_hysteresis: alife_core::HysteresisState::default(),
            predictor,
            approximate_cache: Default::default(),
            last_cognitive_context: None,
            last_selected_motor_bundle: None,
            last_cognitive_work: CognitiveWorkReceipt::zero(),
            last_sleep_work: None,
            last_structural_edit_receipts: Vec::new(),
            last_sleep_report: None,
        })
    }
}

const LIVE_COGNITIVE_ENERGY_PER_WORK_UNIT: f32 = 0.000_001;
const MIN_SLEEP_JOURNAL_PENDING_CAPACITY: usize = 64;

fn sleep_journal_pending_capacity_for_population(population: usize) -> Result<usize, ScaffoldContractError> {
    let reserve = sleep_journal_tick_reserve(population)?;
    // Admission guarantees that both an overlapping tick and a finalization
    // tick fit. This is a resource limit, not an allocation.
    Ok((reserve * 2).max(MIN_SLEEP_JOURNAL_PENDING_CAPACITY))
}

fn sleep_journal_tick_reserve(population: usize) -> Result<usize, ScaffoldContractError> {
    population
        .checked_mul(2)
        .filter(|reserve| *reserve <= alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES / 2)
        .ok_or(ScaffoldContractError::ScalarOutOfRange)
}

fn validate_sleep_journal_population(population: usize, max_hot_brains: u32) -> Result<usize, ScaffoldContractError> {
    if population > max_hot_brains as usize {
        return Err(ScaffoldContractError::NeuralBackendUnavailable);
    }
    sleep_journal_tick_reserve(population)
}

fn exact_sleep_journal_tick_fits(
    pending: usize,
    reserve: usize,
    capacity: usize,
    has_durable_permit: bool,
) -> Result<bool, ScaffoldContractError> {
    // Overlapping ticks leave at least half the nondecreasing capacity free.
    // This covers finalization even after population shrinkage and regrowth.
    let finalization_reserve = if has_durable_permit { 0 } else { reserve.max(capacity / 2) };
    let required = pending
        .checked_add(reserve)
        .and_then(|count| count.checked_add(finalization_reserve))
        .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
    Ok(required <= capacity)
}

fn ordinary_sleep_journal_requires_rollover(
    durable: usize,
    in_flight: usize,
    pending: usize,
    reserve: usize,
    capacity: usize,
) -> Result<bool, ScaffoldContractError> {
    let required = durable
        .checked_add(in_flight)
        .and_then(|count| count.checked_add(pending))
        .and_then(|count| count.checked_add(reserve))
        .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
    Ok(required > capacity)
}

#[derive(Debug)]
struct SleepJournalCapacity {
    high_water: usize,
}

impl Default for SleepJournalCapacity {
    fn default() -> Self {
        Self { high_water: MIN_SLEEP_JOURNAL_PENDING_CAPACITY }
    }
}

impl SleepJournalCapacity {
    fn prospective(&self, population: usize) -> Result<usize, ScaffoldContractError> {
        Ok(self.high_water.max(sleep_journal_pending_capacity_for_population(population)?))
    }

    fn admit_population(&mut self, population: usize) -> Result<(), ScaffoldContractError> {
        // Only successful population admission may raise this high-water mark.
        // Death must not shrink capacity beneath already owned journal entries.
        self.high_water = self.prospective(population)?;
        Ok(())
    }
}

fn append_bounded_sleep_journal_entries(
    pending: &mut Vec<GpuSleepTransactionJournalEntryV2>,
    entries: Vec<GpuSleepTransactionJournalEntryV2>,
    capacity: usize,
) -> Result<(), ScaffoldContractError> {
    let next_len = pending.len().checked_add(entries.len()).ok_or(ScaffoldContractError::InvalidId)?;
    if next_len > capacity {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    for entry in &entries {
        entry.validate()?;
    }
    let mut candidate = pending.clone();
    candidate.extend(entries);
    candidate
        .sort_unstable_by_key(|entry| (entry.organism_id.raw(), entry.transition_tick.raw(), entry.transition_ordinal));
    for pair in candidate.windows(2) {
        if pair[0].organism_id != pair[1].organism_id {
            continue;
        }
        if (pair[0].transition_tick, pair[0].transition_ordinal)
            >= (pair[1].transition_tick, pair[1].transition_ordinal)
            || pair[0].target != pair[1].source
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
    }
    *pending = candidate;
    Ok(())
}

#[derive(Debug, Clone)]
struct GpuLiveCheckpointDurability {
    store: GpuCheckpointAssetStore,
    durable_manifest: GpuDurableSaveManifest,
    published: GpuLoadedSaveManifest,
    // Physical count at the published generation, including any rollback tail.
    sleep_journal_entry_count: usize,
    pending_restore: restore_reconciliation::PendingRestore,
    // Kept only between a direct-file promotion and admission of its receipt.
    legacy_journal_source: Option<Box<GpuLoadedSaveManifest>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GpuLiveSleepJournalPublicationTiming {
    current_journal_load_validation_wall_ns: u64,
    merge_wall_ns: u64,
    sort_wall_ns: u64,
    journal_build_validation_wall_ns: u64,
    durable: GpuSleepJournalPublicationTiming,
    outer_manifest_reload_validation_wall_ns: u64,
    outer_journal_reload_validation_wall_ns: u64,
}

#[derive(Debug, Clone)]
struct ExactPopulationHostSnapshotV1 {
    checkpoint_tick: Tick,
    replacement: PortableSaveFile,
    brains: Vec<ExactBrainHostSnapshotV1>,
    restored_replay_patches: std::sync::Arc<Vec<ExperiencePatch>>,
    sealed_patches: Vec<ExperiencePatch>,
    last_sealed_patches: Vec<ExperiencePatch>,
}

#[derive(Debug, Clone)]
struct ExactBrainHostSnapshotV1 {
    handle: GpuBrainHandle,
    phenotype: std::sync::Arc<alife_core::BrainPhenotype>,
    compiler_inputs: std::sync::Arc<PhenotypeCompilerInputs>,
    sleep: SleepState,
    memory: MemorySidecarState,
    topology: std::sync::Arc<TopologySidecar>,
    tracked_objects: alife_world::TrackedObjectRegistrySaveState,
    language_grounding: LanguageGroundingLedger,
    life_statistics: PassiveLifeStatistics,
    legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
    retained_learning: Option<ExactRetainedLearningHostSnapshotV1>,
    exact_cognitive_state: ExactCognitiveHostSnapshotV1,
}

#[derive(Debug, Clone)]
struct ExactRetainedLearningHostSnapshotV1 {
    sealed_patch: ExperiencePatch,
    neural_receptors: NeuralReceptorFrame,
    attempts: u8,
    last_error_code: &'static str,
}

#[derive(Debug, Clone)]
struct ExactCognitiveHostSnapshotV1 {
    organism_id: OrganismId,
    checkpoint_tick: Tick,
    approximate_cache: std::sync::Arc<approximate_cognition::ApproximateCognitionCache>,
    cognitive_context: CognitiveContextFrame,
    predictor: GroundedSuccessorPredictor,
    selected_motor_bundle: Option<MotorCommandBundle>,
    cognitive_work: CognitiveWorkReceipt,
    sleep_state: SleepState,
    last_sleep_work: Option<SleepWorkReceipt>,
    structural_edit_receipts: Vec<alife_core::StructuralEditBatch>,
    last_sleep_report: Option<alife_core::SleepConsolidationReport>,
    private_semantic_prior: Option<Vec<u8>>,
    private_training_sampling: Option<Vec<u8>>,
}

// On Win64 the final report makes this 912 bytes against 704 for capture.
// There is one owner per runtime. Keep the report inline through worker join
// so completing a save needs no extra allocation on the game thread.
#[cfg_attr(all(windows, target_pointer_width = "64"), expect(clippy::large_enum_variant))]
#[derive(Default)]
enum ExactPopulationCheckpointRuntimeWorkV1 {
    #[default]
    Idle,
    Capture {
        transaction_id: u64,
        expected_base_digest: String,
        host: Box<ExactPopulationHostSnapshotV1>,
        context: GpuExactCheckpointTransactionContextV1,
        ticket: GpuExactPopulationCaptureTicketV1,
    },
    CaptureFailed {
        transaction_id: u64,
        ticket: GpuExactPopulationCaptureTicketV1,
        error: Option<GameAppShellError>,
    },
    Worker {
        transaction_id: u64,
        checkpoint_tick: Tick,
        expected_base_digest: String,
        capture_transaction_generation: u64,
        population_set_digest: [u64; 4],
        worker: ExactPopulationCheckpointWorkerOwnerV1,
    },
    CommitWorker {
        prepared: ExactPopulationCheckpointWorkerPreparedV1,
        permit: DurableGpuCheckpointMonotonicityPermit,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
    },
    AwaitingJournal {
        permit: DurableCompletedCheckpointPermitV1,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
    },
    JournalWorker {
        transaction_id: u64,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
        journal_commit: Option<ExactPopulationCheckpointJournalCommitV1>,
    },
    Finalizing {
        transaction_id: u64,
        report: ExactCheckpointJoinReport,
        join_handle: JoinHandle<()>,
        journal_commit: Option<ExactPopulationCheckpointJournalCommitV1>,
    },
    FailedJoining {
        transaction_id: u64,
        failed: FailedExactPopulationCheckpointWorkerJoinV1,
    },
    Failed,
}

impl ExactPopulationCheckpointRuntimeWorkV1 {
    fn join_worker_on_shutdown(&mut self) {
        // A normal save-and-quit already polled to Idle. On abrupt teardown
        // disconnect both bounded channels before joining. The worker may be
        // waiting for permission or trying to return a result. A commit already
        // authorized must finish before a new owner can reuse the save path.
        let handle = match std::mem::take(self) {
            Self::Worker { worker, .. }
            | Self::CommitWorker { worker, .. }
            | Self::AwaitingJournal { worker, .. }
            | Self::JournalWorker { worker, .. } => Some(worker.into_join_handle()),
            Self::Finalizing { join_handle, .. } => Some(join_handle),
            Self::FailedJoining { failed, .. } => failed.join_handle,
            Self::Idle | Self::Capture { .. } | Self::CaptureFailed { .. } | Self::Failed => None,
        };
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

struct ExactPopulationCheckpointWorkerSuccessV1 {
    transaction_id: u64,
    checkpoint_tick: Tick,
    expected_base_digest: String,
    capture_transaction_generation: u64,
    population_set_digest: [u64; 4],
    durable_reference: DurableGpuCheckpointRef,
    published: GpuLoadedSaveManifest,
    exact_neural_captures: u64,
    captured_journal_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
}

struct RestoredDurableCompletedPermitV1 {
    transaction_id: u64,
    checkpoint_tick: Tick,
    published: GpuLoadedSaveManifest,
    rollback_journal: GpuSleepTransactionJournalV2,
    captured_journal_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
}

enum DurableCompletedCheckpointPermitV1 {
    Captured(ExactPopulationCheckpointWorkerSuccessV1),
    Restored(RestoredDurableCompletedPermitV1),
}

impl DurableCompletedCheckpointPermitV1 {
    fn transaction_id(&self) -> u64 {
        match self {
            Self::Captured(success) => success.transaction_id,
            Self::Restored(permit) => permit.transaction_id,
        }
    }

    fn checkpoint_tick(&self) -> Tick {
        match self {
            Self::Captured(success) => success.checkpoint_tick,
            Self::Restored(permit) => permit.checkpoint_tick,
        }
    }

    fn published(&self) -> &GpuLoadedSaveManifest {
        match self {
            Self::Captured(success) => &success.published,
            Self::Restored(permit) => &permit.published,
        }
    }

    fn captured_journal_authorities(&self) -> &BTreeMap<u64, SleepJournalNeuralAuthority> {
        match self {
            Self::Captured(success) => &success.captured_journal_authorities,
            Self::Restored(permit) => &permit.captured_journal_authorities,
        }
    }

    fn validate_restored_provenance(&self) -> Result<(), ScaffoldContractError> {
        let Self::Restored(permit) = self else {
            return Ok(());
        };
        permit.rollback_journal.validate()?;
        if permit.rollback_journal.exact_base_checkpoint_tick != permit.checkpoint_tick
            || permit.rollback_journal.exact_base_manifest_digest != permit.published.exact_save_anchor_digest()?.0
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ExactPopulationCheckpointWorkerPreparedV1 {
    transaction_id: u64,
    checkpoint_tick: Tick,
    expected_base_digest: String,
    capture_transaction_generation: u64,
    population_set_digest: [u64; 4],
    prospective_durable_reference: DurableGpuCheckpointRef,
    exact_neural_captures: u64,
    captured_journal_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
}

enum ExactPopulationCheckpointWorkerCommandV1 {
    CommitExact,
    Finalize { promotions: Vec<ExactPopulationCheckpointJournalPromotionV1>, manual: Option<ManualCheckpointRequestV1> },
    Abort,
}

struct ExactPopulationCheckpointJournalPromotionV1 {
    entry: GpuSleepTransactionJournalEntryV2,
    authority: SleepJournalNeuralAuthority,
    phenotype: alife_core::BrainPhenotype,
}

struct ExactPopulationCheckpointJournalCommitV1 {
    authorities: Vec<(u64, SleepJournalNeuralAuthority)>,
    entry_count: u64,
    contains_completed_promotion: bool,
}

enum ExactPopulationCheckpointWorkerEventV1 {
    ManifestPrepared(ExactPopulationCheckpointWorkerPreparedV1),
    AssetStageFull(Box<ManualAssetStageFailure>),
    LockBlockedBeforeCommit { transaction_id: u64, durability: GpuLiveCheckpointDurability },
    ExactPublished(ExactPopulationCheckpointWorkerSuccessV1),
    Final(ExactPopulationCheckpointWorkerFinalV1),
}

struct ExactPopulationCheckpointWorkerOwnerV1 {
    command_sender: SyncSender<ExactPopulationCheckpointWorkerCommandV1>,
    event_receiver: Receiver<ExactPopulationCheckpointWorkerEventV1>,
    join_handle: JoinHandle<()>,
}

struct SleepJournalPublicationWorkerFinalV1 {
    result: Result<(GpuLoadedSaveManifest, GpuLiveSleepJournalPublicationTiming), GameAppShellError>,
    expected_base_digest: String,
    expected_base_generation: Option<u64>,
    entry_count: u64,
    worker_wall_ns: u64,
}

struct SleepJournalPublicationWorkerOwnerV1 {
    receiver: Receiver<SleepJournalPublicationWorkerFinalV1>,
    join_handle: Option<JoinHandle<()>>,
    incremental_entry_count: usize,
}

// Polling and shutdown retain ownership of the final worker message.
#[allow(clippy::large_enum_variant)]
enum SleepJournalPublicationWorkerPollV1 {
    Pending,
    Ready(SleepJournalPublicationWorkerFinalV1),
    Panicked,
}

impl SleepJournalPublicationWorkerOwnerV1 {
    fn poll(&mut self) -> SleepJournalPublicationWorkerPollV1 {
        // A final message can precede thread exit. Keep it buffered until
        // joining the worker is known not to wait.
        if self.join_handle.as_ref().is_some_and(|worker| !worker.is_finished()) {
            return SleepJournalPublicationWorkerPollV1::Pending;
        }
        match self.receiver.try_recv() {
            Ok(final_result) => {
                let worker_panicked = self.join_handle.take().is_some_and(|join_handle| join_handle.join().is_err());
                if worker_panicked {
                    SleepJournalPublicationWorkerPollV1::Panicked
                } else {
                    SleepJournalPublicationWorkerPollV1::Ready(final_result)
                }
            }
            Err(TryRecvError::Empty) => SleepJournalPublicationWorkerPollV1::Pending,
            Err(TryRecvError::Disconnected) => {
                let worker_panicked = self.join_handle.take().is_some_and(|join_handle| join_handle.join().is_err());
                let _ = worker_panicked;
                SleepJournalPublicationWorkerPollV1::Panicked
            }
        }
    }

    fn finish(mut self) -> Result<SleepJournalPublicationWorkerFinalV1, ()> {
        let join_handle = self.join_handle.take().ok_or(())?;
        if join_handle.join().is_err() {
            return Err(());
        }
        self.receiver.recv().map_err(|_| ())
    }
}

impl Drop for SleepJournalPublicationWorkerOwnerV1 {
    fn drop(&mut self) {
        if let Some(join_handle) = self.join_handle.take() {
            let _ = join_handle.join();
        }
    }
}

enum FailedExactPopulationCheckpointWorkerJoinPollV1 {
    Pending,
    Ready { error: GameAppShellError, worker_panicked: bool },
}

struct FailedExactPopulationCheckpointWorkerJoinV1 {
    error: Option<GameAppShellError>,
    join_handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    abort_delivery: ExactPopulationCheckpointAbortDeliveryV1,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactPopulationCheckpointAbortDeliveryV1 {
    Enqueued,
    CommandAlreadyQueued,
    WorkerDisconnected,
}

impl ExactPopulationCheckpointWorkerOwnerV1 {
    fn try_recv_event(&self) -> Result<Option<ExactPopulationCheckpointWorkerEventV1>, TryRecvError> {
        match self.event_receiver.try_recv() {
            Ok(event) => Ok(Some(event)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(error @ TryRecvError::Disconnected) => Err(error),
        }
    }

    fn try_send_command(
        &self,
        command: ExactPopulationCheckpointWorkerCommandV1,
    ) -> Result<(), TrySendError<ExactPopulationCheckpointWorkerCommandV1>> {
        self.command_sender.try_send(command)
    }

    fn abort_and_retain(self, error: GameAppShellError) -> FailedExactPopulationCheckpointWorkerJoinV1 {
        let abort_result = self.try_send_command(ExactPopulationCheckpointWorkerCommandV1::Abort);
        #[cfg(test)]
        let abort_delivery = match abort_result {
            Ok(()) => ExactPopulationCheckpointAbortDeliveryV1::Enqueued,
            Err(TrySendError::Full(_)) => ExactPopulationCheckpointAbortDeliveryV1::CommandAlreadyQueued,
            Err(TrySendError::Disconnected(_)) => ExactPopulationCheckpointAbortDeliveryV1::WorkerDisconnected,
        };
        #[cfg(not(test))]
        let _ = abort_result;
        FailedExactPopulationCheckpointWorkerJoinV1 {
            error: Some(error),
            join_handle: Some(self.join_handle),
            #[cfg(test)]
            abort_delivery,
        }
    }

    fn into_join_handle(self) -> JoinHandle<()> {
        self.join_handle
    }
}

impl FailedExactPopulationCheckpointWorkerJoinV1 {
    #[cfg(test)]
    fn abort_delivery(&self) -> ExactPopulationCheckpointAbortDeliveryV1 {
        self.abort_delivery
    }

    fn poll(&mut self) -> FailedExactPopulationCheckpointWorkerJoinPollV1 {
        let join_handle =
            self.join_handle.as_ref().expect("failed checkpoint worker join is terminal after one Ready result");
        if !join_handle.is_finished() {
            return FailedExactPopulationCheckpointWorkerJoinPollV1::Pending;
        }
        let join_handle = self.join_handle.take().expect("finished checkpoint worker join handle");
        let worker_panicked = join_handle.join().is_err();
        FailedExactPopulationCheckpointWorkerJoinPollV1::Ready {
            error: self.error.take().expect("failed checkpoint worker error is consumed once"),
            worker_panicked,
        }
    }
}

struct ExactPopulationCheckpointWorkerFinalV1 {
    durability: GpuLiveCheckpointDurability,
    result: Result<(), GameAppShellError>,
    manual_completion: Option<ManualCheckpointCompletionV1>,
}

enum ExactCheckpointJoinReport {
    Finished(ExactPopulationCheckpointWorkerFinalV1),
    LockBlockedBeforeCommit(GpuLiveCheckpointDurability),
    AssetStageFull(Box<ManualAssetStageFailure>),
}

struct ManualEncodingOwner {
    identity: ExactPopulationCheckpointIdentityV1,
    population_set_digest: [u64; 4],
    destination: PathBuf,
    manifest: GpuDurableSaveManifest,
    journal_count: usize,
    restored_journal: Option<[u64; 4]>,
}

struct ManualAssetStageFailure {
    identity: ExactPopulationCheckpointIdentityV1,
    capture_generation: u64,
    population_set_digest: [u64; 4],
    source: std::io::Error,
    durability: GpuLiveCheckpointDurability,
}

// Capture consumes these records in anticipation of a new durable generation.
// Only a verified, unpublished manual transaction can return them to the same
// live runtime. Never replace the world, GPU state or later player edits.
struct ManualCheckpointPrecommit {
    transaction_id: u64,
    handles: Vec<GpuBrainHandle>,
    encoding: Option<ManualEncodingOwner>,
    base: GpuLoadedSaveManifest,
    paused_permit: Option<Box<DurableCompletedCheckpointPermitV1>>,
    authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
    captured_edges: Vec<(u64, PendingRecoverySleepEdge)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ManualCheckpointCompletionV1 {
    destination: PathBuf,
    checkpoint_tick: Tick,
    copy_error: Option<String>,
}

impl ExactCognitiveHostSnapshotV1 {
    fn with_captured_v11(
        self,
        v11: &alife_gpu_backend::GpuV11Checkpoint,
    ) -> Result<ExactCognitiveCheckpointState, GameAppShellError> {
        let state = ExactCognitiveCheckpointState {
            schema_version: V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
            organism_id: self.organism_id,
            checkpoint_tick: self.checkpoint_tick,
            cognitive_context: self.cognitive_context,
            predictor: self.predictor,
            selected_motor_bundle: self.selected_motor_bundle,
            cognitive_work: self.cognitive_work,
            sleep_state: self.sleep_state,
            last_sleep_work: self.last_sleep_work,
            dendritic_branches: v11.dendritic_branches.clone(),
            structural_plasticity: v11.structural.clone(),
            structural_edit_receipts: self.structural_edit_receipts,
            last_sleep_report: self.last_sleep_report,
            runtime_cognition: self.approximate_cache.checkpoint(),
            private_semantic_prior: self.private_semantic_prior,
            private_training_sampling: self.private_training_sampling,
        };
        state.validate()?;
        Ok(state)
    }
}

fn assemble_checkpointed_save_from_immutable_capture(
    host: ExactPopulationHostSnapshotV1,
    store: &GpuCheckpointAssetStore,
    capture: &GpuExactPopulationCaptureV1,
    context: &GpuExactCheckpointTransactionContextV1,
    manual_encoding: bool,
) -> Result<alife_runtime::ExactPopulationEncoding, GameAppShellError> {
    if capture.checkpoint_tick() != host.checkpoint_tick || capture.rows().len() != host.brains.len() {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
    }
    let mut encoder =
        alife_runtime::ExactPopulationEncoder::new(store, host.replacement, capture, context, manual_encoding)?;
    for (brain, row) in host.brains.into_iter().zip(capture.rows()) {
        let organism_id = brain.handle.organism_id();
        let exact_cognitive_state = brain.exact_cognitive_state.with_captured_v11(&row.identity().v11)?;
        let capacity = BrainCapacityClass::production_for_id(brain.phenotype.brain_class_id())?;
        let replay = decode_exact_population_sleep_replay(row, host.checkpoint_tick, &capacity)?;
        let replay_patches = replay_patches_for_batch(
            &replay,
            organism_id,
            &host.restored_replay_patches,
            &host.sealed_patches,
            &host.last_sealed_patches,
        )?;
        let retained_learning = brain.retained_learning.as_ref().map(|recovery| RetainedLearningCapture {
            sealed_patch: &recovery.sealed_patch,
            neural_receptors: &recovery.neural_receptors,
            attempts: recovery.attempts,
            last_error_code: recovery.last_error_code,
        });
        encoder = encoder.encode_brain(
            brain.handle,
            &brain.phenotype,
            &brain.compiler_inputs,
            brain.sleep,
            &replay_patches,
            GpuBrainSidecarCapture {
                sensor_profile: brain.memory.profile(),
                memory: &brain.memory,
                topology: &brain.topology,
                tracked_objects: brain.tracked_objects,
                language_grounding: &brain.language_grounding,
                life_statistics: &brain.life_statistics,
                legacy_nano512_compatibility_receipt: brain.legacy_nano512_compatibility_receipt.as_ref(),
                retained_learning,
            },
            &exact_cognitive_state,
        )?;
    }
    Ok(encoder.finish()?)
}

#[cfg(windows)]
fn configure_persistence_worker_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};

    // The headless lesson waits for durable completion with no render thread.
    // Keep its worker at normal priority on a contended development machine.
    #[cfg(all(test, feature = "gpu-tests"))]
    if std::env::var_os("QUALIA_LESSON_DIR").is_some() {
        return;
    }

    // Persistence is durable background work. Prefer the render/update thread
    // when both are runnable without skipping or delaying any transaction.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
}

#[cfg(not(windows))]
fn configure_persistence_worker_priority() {}

fn spawn_exact_population_checkpoint_worker(
    identity: ExactPopulationCheckpointIdentityV1,
    manual_encoding: bool,
    host: ExactPopulationHostSnapshotV1,
    capture: GpuExactPopulationCaptureV1,
    context: GpuExactCheckpointTransactionContextV1,
    mut durability: GpuLiveCheckpointDurability,
    #[cfg(all(test, feature = "gpu-tests"))] start_gate: Option<Receiver<()>>,
) -> ExactPopulationCheckpointWorkerOwnerV1 {
    let (event_sender, event_receiver) = mpsc::sync_channel(1);
    let (command_sender, command_receiver) = mpsc::sync_channel(1);
    let join_handle = thread::spawn(move || {
        configure_persistence_worker_priority();
        #[cfg(all(test, feature = "gpu-tests"))]
        if let Some(gate) = start_gate {
            // Disconnect releases normal work, including after a test panic.
            let _ = gate.recv();
        }
        let transaction_id = identity.transaction_id;
        let expected_base_digest = &identity.expected_base_digest;
        let checkpoint_tick = host.checkpoint_tick;
        let capture_transaction_generation = capture.capture_transaction_generation();
        let population_set_digest = capture.population_set_digest();
        let prepared = (|| {
            if durability.published.digest.as_str() != expected_base_digest.as_str()
                || checkpoint_tick != identity.checkpoint_tick
                || transaction_id != capture_transaction_generation
            {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: "exact checkpoint worker base digest changed before assembly".to_string(),
                });
            }
            let exact_neural_captures = capture.rows().len() as u64;
            let captured_journal_authorities = capture
                .rows()
                .iter()
                .map(|row| {
                    Ok((
                        row.identity().organism_id.raw(),
                        SleepJournalNeuralAuthority {
                            compact: row.compact_checkpoint_authority()?,
                            activity: row.activity_snapshot().clone(),
                        },
                    ))
                })
                .collect::<Result<BTreeMap<_, _>, ScaffoldContractError>>()?;
            if captured_journal_authorities.len() != capture.rows().len() {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            let replacement = match assemble_checkpointed_save_from_immutable_capture(
                host,
                &durability.store,
                &capture,
                &context,
                manual_encoding,
            )? {
                alife_runtime::ExactPopulationEncoding::Encoded(save) => *save,
                alife_runtime::ExactPopulationEncoding::NewAssetStageFull(error) => return Ok(Err(error)),
            };
            let prospective_durable_reference = durability.prospective_durable_reference(&replacement)?;
            let prepared = ExactPopulationCheckpointWorkerPreparedV1 {
                transaction_id,
                checkpoint_tick,
                expected_base_digest: expected_base_digest.clone(),
                capture_transaction_generation,
                population_set_digest,
                prospective_durable_reference,
                exact_neural_captures,
                captured_journal_authorities,
            };
            Ok(Ok((replacement, prepared)))
        })();
        let (replacement, prepared) = match prepared {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(source)) => {
                // No ManifestPrepared event, command receipt or publication
                // is possible on this branch. Ownership returns after join.
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::AssetStageFull(Box::new(
                    ManualAssetStageFailure {
                        identity,
                        capture_generation: capture_transaction_generation,
                        population_set_digest,
                        source,
                        durability,
                    },
                )));
                return;
            }
            Err(error) => {
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(
                    ExactPopulationCheckpointWorkerFinalV1 { durability, result: Err(error), manual_completion: None },
                ));
                return;
            }
        };
        if event_sender.send(ExactPopulationCheckpointWorkerEventV1::ManifestPrepared(prepared.clone())).is_err() {
            return;
        }
        match command_receiver.recv() {
            Ok(ExactPopulationCheckpointWorkerCommandV1::CommitExact) => {}
            Ok(ExactPopulationCheckpointWorkerCommandV1::Abort) | Err(_) => {
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(
                    ExactPopulationCheckpointWorkerFinalV1 {
                        durability,
                        result: Err(ScaffoldContractError::NeuralBackendUnavailable.into()),
                        manual_completion: None,
                    },
                ));
                return;
            }
            Ok(ExactPopulationCheckpointWorkerCommandV1::Finalize { .. }) => {
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(
                    ExactPopulationCheckpointWorkerFinalV1 {
                        durability,
                        result: Err(ScaffoldContractError::ConsolidationGenerationMismatch.into()),
                        manual_completion: None,
                    },
                ));
                return;
            }
        }
        let published = (|| {
            let Some(durable_reference) = durability.publish(replacement)? else {
                return Ok(None);
            };
            if durable_reference != prepared.prospective_durable_reference {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            Ok(Some(ExactPopulationCheckpointWorkerSuccessV1 {
                transaction_id: prepared.transaction_id,
                checkpoint_tick: prepared.checkpoint_tick,
                expected_base_digest: prepared.expected_base_digest.clone(),
                capture_transaction_generation: prepared.capture_transaction_generation,
                population_set_digest: prepared.population_set_digest,
                durable_reference,
                published: durability.published.clone(),
                exact_neural_captures: prepared.exact_neural_captures,
                captured_journal_authorities: prepared.captured_journal_authorities.clone(),
            }))
        })();
        let success = match published {
            Ok(Some(success)) => success,
            Ok(None) => {
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::LockBlockedBeforeCommit {
                    transaction_id,
                    durability,
                });
                return;
            }
            Err(error) => {
                let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(
                    ExactPopulationCheckpointWorkerFinalV1 { durability, result: Err(error), manual_completion: None },
                ));
                return;
            }
        };
        if event_sender.send(ExactPopulationCheckpointWorkerEventV1::ExactPublished(success)).is_err() {
            return;
        }
        run_exact_population_checkpoint_finalize_worker(durability, command_receiver, event_sender);
    });
    ExactPopulationCheckpointWorkerOwnerV1 { command_sender, event_receiver, join_handle }
}

fn spawn_exact_population_checkpoint_recommit_worker(
    durability: GpuLiveCheckpointDurability,
) -> ExactPopulationCheckpointWorkerOwnerV1 {
    let (event_sender, event_receiver) = mpsc::sync_channel(1);
    let (command_sender, command_receiver) = mpsc::sync_channel(1);
    let join_handle = thread::spawn(move || {
        configure_persistence_worker_priority();
        run_exact_population_checkpoint_finalize_worker(durability, command_receiver, event_sender);
    });
    ExactPopulationCheckpointWorkerOwnerV1 { command_sender, event_receiver, join_handle }
}

fn spawn_sleep_journal_publication_worker(
    mut durability: GpuLiveCheckpointDurability,
    entries: Vec<GpuSleepTransactionJournalEntryV2>,
    measure: bool,
    #[cfg(all(test, feature = "gpu-tests"))] start_gate: Option<Receiver<()>>,
) -> SleepJournalPublicationWorkerOwnerV1 {
    let incremental_entry_count = entries.len();
    let (sender, receiver) = mpsc::sync_channel(1);
    let join_handle = thread::spawn(move || {
        configure_persistence_worker_priority();
        #[cfg(all(test, feature = "gpu-tests"))]
        if let Some(gate) = start_gate {
            let _ = gate.recv();
        }
        let started = measure.then(Instant::now);
        let entry_count = u64::try_from(entries.len()).unwrap_or(u64::MAX);
        let expected_base_digest = durability.published.digest.as_str().to_string();
        let expected_base_generation = durability.published.authority_generation();
        let result =
            durability.publish_sleep_journal_entries(entries, measure).map(|timing| (durability.published, timing));
        let worker_wall_ns = started.map_or(0, elapsed_ns);
        let _ = sender.send(SleepJournalPublicationWorkerFinalV1 {
            result,
            expected_base_digest,
            expected_base_generation,
            entry_count,
            worker_wall_ns,
        });
    });
    SleepJournalPublicationWorkerOwnerV1 { receiver, join_handle: Some(join_handle), incremental_entry_count }
}

fn run_exact_population_checkpoint_finalize_worker(
    mut durability: GpuLiveCheckpointDurability,
    command_receiver: Receiver<ExactPopulationCheckpointWorkerCommandV1>,
    event_sender: SyncSender<ExactPopulationCheckpointWorkerEventV1>,
) {
    let (result, manual_completion) = match command_receiver.recv() {
        Ok(ExactPopulationCheckpointWorkerCommandV1::Finalize { promotions, manual }) => {
            let validated_entries = (|| {
                let mut entries = Vec::with_capacity(promotions.len());
                let mut current_sleep_by_organism = BTreeMap::new();
                for promotion in promotions {
                    let creature = durability
                        .published
                        .save
                        .creatures
                        .iter()
                        .find(|creature| creature.organism_id == promotion.entry.organism_id)
                        .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                    let exact_base =
                        creature.gpu_brain.as_ref().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                    promotion.entry.validate()?;
                    let current_sleep =
                        current_sleep_by_organism.entry(promotion.entry.organism_id.raw()).or_insert(exact_base.sleep);
                    if promotion.entry.target == *current_sleep {
                        // The exact tick-T capture already includes this same-tick edge.
                        continue;
                    }
                    if promotion.entry.source != *current_sleep
                        || promotion.entry.transition_tick < exact_base.checkpoint_tick
                    {
                        return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                    }
                    durability.store.validate_compact_neural_reuse_evidence(
                        &durability.published.save.assets,
                        exact_base,
                        promotion.entry.organism_id,
                        &promotion.phenotype,
                        &promotion.authority.compact,
                        &promotion.authority.activity,
                    )?;
                    *current_sleep = promotion.entry.target;
                    entries.push(promotion.entry);
                }
                Ok::<_, GameAppShellError>(entries)
            })();
            // Journal publication already validates the immutable artifacts and
            // atomically installs the generation-checked pointer.
            let result = validated_entries.and_then(|entries| durability.publish_sleep_journal_entries(entries, false));
            match result {
                Err(error) => (Err(error), None),
                Ok(_) => match manual {
                    Some(request) => {
                        let mut completion = ManualCheckpointCompletionV1 {
                            destination: request.destination.clone(),
                            checkpoint_tick: durability.published.save.world.tick,
                            copy_error: None,
                        };
                        match durability
                            .durable_manifest
                            .complete_manual_save_for_checkpoint(&request.destination, &durability.published)
                        {
                            Ok(recency_warning) => {
                                if let Some(error) = recency_warning {
                                    use std::io::Write;
                                    // The verified checkpoint is durable even if Continue
                                    // cannot refresh its order or stderr is unavailable.
                                    let _ = writeln!(
                                        std::io::stderr().lock(),
                                        "Saved checkpoint at tick {}. Could not refresh Continue ordering ({error}).",
                                        completion.checkpoint_tick.raw()
                                    );
                                }
                                (Ok(()), Some(completion))
                            }
                            Err(error)
                                if durability.manual_copy_failure_is_recoverable(&request.destination, &error) =>
                            {
                                completion.copy_error = Some(error.to_string());
                                (Ok(()), Some(completion))
                            }
                            Err(error) => (Err(error.into()), None),
                        }
                    }
                    None => (Ok(()), None),
                },
            }
        }
        Ok(ExactPopulationCheckpointWorkerCommandV1::Abort) | Err(_) => {
            (Err(ScaffoldContractError::NeuralBackendUnavailable.into()), None)
        }
        Ok(ExactPopulationCheckpointWorkerCommandV1::CommitExact) => {
            (Err(ScaffoldContractError::ConsolidationGenerationMismatch.into()), None)
        }
    };
    let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(ExactPopulationCheckpointWorkerFinalV1 {
        durability,
        result,
        manual_completion,
    }));
}

#[cfg(test)]
mod manual_checkpoint_tests;

#[derive(Debug, Clone, Copy)]
struct GpuLiveRuntimeConstructionOptions {
    #[cfg(feature = "hot-weight-workbench")]
    force_dormant_prior: bool,
    preserve_disabled_prior_resume: bool,
    audited_cognition: bool,
    #[cfg(feature = "foundation-training")]
    training_sampling: Option<alife_gpu_backend::GpuTrainingSamplingConfig>,
    homeostatic_parameters: HomeostaticParameters,
    schedule_sleep: bool,
    observe_sidecars: bool,
    retain_sealed_patch_history: bool,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
}

impl GpuLiveRuntimeConstructionOptions {
    const fn production() -> Self {
        Self {
            #[cfg(feature = "hot-weight-workbench")]
            force_dormant_prior: false,
            preserve_disabled_prior_resume: false,
            audited_cognition: false,
            #[cfg(feature = "foundation-training")]
            training_sampling: None,
            homeostatic_parameters: HomeostaticParameters::reference(),
            schedule_sleep: true,
            observe_sidecars: true,
            // Full patch history is diagnostic-only. Production keeps the
            // bounded latest-per-organism view and backend replay state.
            retain_sealed_patch_history: false,
            cognitive_work_cost_policy: CognitiveWorkCostPolicy::disabled(),
        }
    }

    const fn benchmark(homeostatic_parameters: HomeostaticParameters) -> Self {
        Self {
            homeostatic_parameters,
            schedule_sleep: false,
            observe_sidecars: false,
            cognitive_work_cost_policy: CognitiveWorkCostPolicy::disabled(),
            ..Self::production()
        }
    }

    const fn causal_acceptance() -> Self {
        Self {
            audited_cognition: true,
            schedule_sleep: false,
            retain_sealed_patch_history: true,
            cognitive_work_cost_policy: CognitiveWorkCostPolicy {
                enabled: true,
                energy_per_work_unit: LIVE_COGNITIVE_ENERGY_PER_WORK_UNIT,
            },
            ..Self::production()
        }
    }

    #[cfg(feature = "gpu-tests")]
    const fn soak() -> Self {
        Self { audited_cognition: true, ..Self::production() }
    }
}

impl GpuLiveCheckpointDurability {
    fn active_sleep_journal_entry_count(&self) -> usize {
        if self.pending_restore.rolled_back_journal.is_some() {
            0
        } else {
            self.sleep_journal_entry_count
        }
    }

    fn verified_sleep_journal(&self) -> Result<GpuSleepTransactionJournalV2, GameAppShellError> {
        let journal = self.durable_manifest.load_sleep_transaction_journal(&self.published)?;
        if journal.entries.len() != self.sleep_journal_entry_count
            || self.pending_restore.rolled_back_journal.is_some_and(|digest| digest != journal.journal_digest)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        Ok(journal)
    }

    fn adopt_published_journal(&mut self, published: GpuLoadedSaveManifest, entry_count: usize) {
        let prior = std::mem::replace(&mut self.published, published);
        if prior.authority_generation().is_none() && prior.digest.as_str() != self.published.digest.as_str() {
            self.legacy_journal_source = Some(Box::new(prior));
        }
        self.sleep_journal_entry_count = entry_count;
        self.pending_restore.rolled_back_journal = None;
    }

    fn publish_sleep_journal_entries(
        &mut self,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
        measure: bool,
    ) -> Result<GpuLiveSleepJournalPublicationTiming, GameAppShellError> {
        let mut timing = GpuLiveSleepJournalPublicationTiming::default();
        if entries.is_empty() {
            return Ok(timing);
        }
        let started = measure.then(Instant::now);
        let current = self.verified_sleep_journal()?;
        let next_count = self
            .active_sleep_journal_entry_count()
            .checked_add(entries.len())
            .filter(|count| *count <= alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES)
            .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        record_optional_elapsed_ns(&mut timing.current_journal_load_validation_wall_ns, started);
        let started = measure.then(Instant::now);
        // Atomically replace the rollback tail with the first new chain. Never
        // expose an intermediate empty generation, even on repeated restarts.
        let mut combined = current.entries;
        if self.pending_restore.rolled_back_journal.is_some() {
            combined.clear();
        }
        combined.extend(entries);
        record_optional_elapsed_ns(&mut timing.merge_wall_ns, started);
        let started = measure.then(Instant::now);
        combined.sort_unstable_by_key(|entry| {
            (entry.organism_id.raw(), entry.transition_tick.raw(), entry.transition_ordinal)
        });
        record_optional_elapsed_ns(&mut timing.sort_wall_ns, started);
        let started = measure.then(Instant::now);
        let journal = GpuSleepTransactionJournalV2::try_new(
            self.published.exact_save_anchor_digest()?.0,
            self.published.save.world.tick,
            combined,
        )?;
        record_optional_elapsed_ns(&mut timing.journal_build_validation_wall_ns, started);
        let receipt =
            self.durable_manifest.publish_sleep_transaction_journal_profiled(&self.published, &journal, measure)?;
        timing.durable = receipt.timing;
        self.adopt_published_journal(receipt.published, next_count);
        Ok(timing)
    }

    fn durable_reference_for(
        save: &PortableSaveFile,
        manifest_digest: &str,
    ) -> Result<DurableGpuCheckpointRef, GameAppShellError> {
        let mut digest = CanonicalDigestBuilder::new(b"alife.runtime.durable-checkpoint-ref.v1");
        digest.write_u64(save.world.tick.raw());
        digest.write_utf8(manifest_digest);
        digest.write_sequence_len(save.creatures.len());
        for creature in &save.creatures {
            digest.write_u64(creature.organism_id.raw());
            match &creature.gpu_brain {
                Some(brain) => {
                    digest.write_some();
                    for word in brain.phenotype_hash.0 {
                        digest.write_u64(word);
                    }
                    digest.write_u64(brain.active_weight_generation);
                    digest.write_u64(brain.learning_transaction_generation);
                    digest.write_u64(brain.replay_journal_generation);
                    digest.write_utf8(&brain.lifetime_weights.digest.0);
                    digest.write_utf8(&brain.fast_weights.digest.0);
                    digest.write_utf8(&brain.eligibility.digest.0);
                    digest.write_utf8(&brain.activation_state.digest.0);
                    digest.write_utf8(&brain.neuron_homeostasis.digest.0);
                }
                None => digest.write_none(),
            }
        }
        Ok(DurableGpuCheckpointRef::try_new(save.world.tick, manifest_digest.to_string(), digest.finish256())?)
    }

    fn durable_reference(&self) -> Result<DurableGpuCheckpointRef, GameAppShellError> {
        Self::durable_reference_for(&self.published.save, self.published.digest.as_str())
    }

    fn prospective_durable_reference(
        &self,
        replacement: &PortableSaveFile,
    ) -> Result<DurableGpuCheckpointRef, GameAppShellError> {
        let digest = self.durable_manifest.replacement_digest(replacement)?;
        Self::durable_reference_for(replacement, digest.as_str())
    }

    fn publish(&mut self, replacement: PortableSaveFile) -> Result<Option<DurableGpuCheckpointRef>, GameAppShellError> {
        let restored_journal =
            self.pending_restore.rolled_back_journal.map(|digest| (self.sleep_journal_entry_count, digest));
        if self.published.authority_generation().is_none()
            && self.sleep_journal_entry_count != 0
            && restored_journal.is_none()
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let cas = self.durable_manifest.compare_and_swap_checkpoint_with_restore(
            &self.published.digest,
            &replacement,
            restored_journal,
        )?;
        let Some((_, published)) = cas else {
            // Only the lock operation can return None. Check the full base
            // again and re-read the pinned tail, including legacy sidecars.
            let current = self.durable_manifest.load()?;
            if current.digest != self.published.digest || !current.same_exact_save(&self.published) {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            self.verified_sleep_journal()?;
            return Ok(None);
        };
        if published.save != replacement {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "published GPU checkpoint save differs from its validated replacement".to_string(),
            });
        }
        let count = self.durable_manifest.published_journal_len(&published)?;
        // A legacy no-op stays unbound. Reject any nonempty sidecar that
        // appeared after CAS released the lock.
        if published.authority_generation().is_none() && count != 0 {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let prior = std::mem::replace(&mut self.published, published);
        self.sleep_journal_entry_count = count;
        self.pending_restore = Default::default();
        if !prior.same_exact_save(&self.published) {
            self.durable_manifest.reclaim_owned_after_publish(&self.store, &prior, &self.published);
        }
        self.durable_reference().map(Some)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    fn refresh_published(&mut self, expected_digest: &str) -> Result<DurableGpuCheckpointRef, GameAppShellError> {
        let published = self.durable_manifest.load()?;
        if published.digest.as_str() != expected_digest {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "curated founder publication reload digest differs from verified result: expected {expected_digest}, actual {}",
                    published.digest.as_str()
                ),
            });
        }
        let count = self.durable_manifest.published_journal_len(&published)?;
        if published.digest != self.published.digest {
            self.pending_restore = Default::default();
        }
        self.published = published;
        self.sleep_journal_entry_count = count;
        self.durable_reference()
    }
}

struct AuthoritativeGpuSleepDriver<'a> {
    backend: &'a mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    sleep_config: Option<SleepConsolidationConfig>,
    context: Option<AuthoritativeSleepContext<'a>>,
    replay_evidence_before_commit: Option<SleepReplayEvidence>,
    last_sleep_work: Option<&'a mut Option<SleepWorkReceipt>>,
    fail_stop_armed: Option<&'a mut bool>,
}

struct AuthoritativeSleepContext<'a> {
    organism_id_raw: u64,
    structural_edits_enabled: bool,
    reserve_structural_edits: bool,
    memory: &'a mut MemorySidecarState,
    staged_memories_rollback: &'a mut StagedMemoriesRollback,
    predictor: &'a mut GroundedSuccessorPredictor,
    topology: &'a mut std::sync::Arc<TopologySidecar>,
    restored_replay_patches: &'a [ExperiencePatch],
    sealed_patches: &'a [ExperiencePatch],
    last_sealed_patches: &'a [ExperiencePatch],
}

#[derive(Debug, Default)]
struct SleepPreparationTiming {
    phase_data_wall_ns: u64,
    replay_progress_wall_ns: u64,
    consolidation_wall_ns: u64,
}

fn build_authoritative_sleep_evidence(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    organism_id: OrganismId,
    restored_replay_patches: &[ExperiencePatch],
    sealed_patches: &[ExperiencePatch],
    last_sealed_patches: &[ExperiencePatch],
) -> Result<SleepReplayEvidence, ScaffoldContractError> {
    let batch = backend.build_sleep_replay_batch(handle)?;
    if batch.events.is_empty() {
        return Err(ScaffoldContractError::MissingPhaseData);
    }
    let prediction_targets = batch
        .events
        .iter()
        .map(|event| {
            restored_replay_patches
                .iter()
                .chain(last_sealed_patches.iter())
                .chain(sealed_patches.iter())
                .find_map(|patch| {
                    patch.prediction_target().and_then(|target| {
                        (target.organism_id == organism_id && target.experience_sequence == event.sequence_id)
                            .then(|| target.clone())
                    })
                })
                .ok_or(ScaffoldContractError::MissingPhaseData)
        })
        .collect::<Result<Vec<_>, _>>()?;
    SleepReplayEvidence::new(batch, prediction_targets)
}

fn replay_patches_for_checkpoint(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    organism_id: OrganismId,
    restored_replay_patches: &[ExperiencePatch],
    sealed_patches: &[ExperiencePatch],
    last_sealed_patches: &[ExperiencePatch],
) -> Result<Vec<ExperiencePatch>, ScaffoldContractError> {
    let batch = backend.build_sleep_replay_batch(handle)?;
    replay_patches_for_batch(&batch, organism_id, restored_replay_patches, sealed_patches, last_sealed_patches)
}

fn replay_patches_for_batch(
    batch: &BoundedReplayBatch,
    organism_id: OrganismId,
    restored_replay_patches: &[ExperiencePatch],
    sealed_patches: &[ExperiencePatch],
    last_sealed_patches: &[ExperiencePatch],
) -> Result<Vec<ExperiencePatch>, ScaffoldContractError> {
    if batch.events.is_empty() {
        return Ok(Vec::new());
    }
    let patches = batch
        .events
        .iter()
        .map(|event| {
            restored_replay_patches
                .iter()
                .chain(last_sealed_patches.iter())
                .chain(sealed_patches.iter())
                .find(|patch| {
                    patch.header().organism_id == organism_id && patch.header().sequence_id == event.sequence_id
                })
                .cloned()
                .ok_or(ScaffoldContractError::MissingPhaseData)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let prediction_targets = patches
        .iter()
        .map(|patch| patch.prediction_target().cloned().ok_or(ScaffoldContractError::MissingPhaseData))
        .collect::<Result<Vec<_>, _>>()?;
    SleepReplayEvidence::new(batch.clone(), prediction_targets)?;
    Ok(patches)
}

fn run_authoritative_sleep_transaction_with_evidence(
    homeostasis: &HomeostaticSnapshot,
    tick: Tick,
    sleep_config: SleepConsolidationConfig,
    state: SleepState,
    context: &mut AuthoritativeSleepContext<'_>,
    evidence: &SleepReplayEvidence,
) -> Result<SleepWorkReceipt, ScaffoldContractError> {
    let consolidator = SleepConsolidator::for_scheduled_work(sleep_config, state, tick)?;
    context.staged_memories_rollback.record_replaced(context.organism_id_raw, Some(context.memory.clone()));
    context.memory.run_bounded_sleep_transaction(
        &consolidator,
        homeostasis,
        tick,
        evidence,
        context.predictor,
        std::sync::Arc::make_mut(context.topology),
    )
}

impl GpuSleepConsolidationDriver for AuthoritativeGpuSleepDriver<'_> {
    fn progress(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> Result<Option<ConsolidationDriverEvent>, ScaffoldContractError> {
        if organism_id != self.handle.organism_id() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        let event = match (state.consolidation, intent) {
            (ConsolidationState::None, Some(intent)) => {
                let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                ConsolidationDriverEvent::ReplayAssetPersisted {
                    intent,
                    replay_digest: replay.canonical_digest,
                    replay_event_count: replay.events.len() as u32,
                    replay_eligibility_sample_count: replay.eligibility_samples.len() as u32,
                }
            }
            (
                ConsolidationState::Pending {
                    intent,
                    replay_digest,
                    replay_event_count,
                    replay_eligibility_sample_count,
                },
                None,
            ) => {
                let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                if replay.canonical_digest != replay_digest
                    || replay.events.len() as u32 != replay_event_count
                    || replay.eligibility_samples.len() as u32 != replay_eligibility_sample_count
                {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
                }
                let request = self.backend.prepare_sleep_consolidation(self.handle, intent, &replay)?;
                ConsolidationDriverEvent::Prepared { request }
            }
            (ConsolidationState::Prepared { request }, None) => {
                let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                if replay.canonical_digest != request.replay_digest {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
                }
                let job_id = self.backend.submit_sleep_consolidation(self.handle, &request, &replay)?;
                ConsolidationDriverEvent::Submitted { request, job_id }
            }
            (ConsolidationState::Submitted { request, job_id }, None) => {
                if self.backend.is_restored_sleep_submission(self.handle, &request, job_id) {
                    let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                    if replay.canonical_digest != request.replay_digest {
                        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
                    }
                    let recovered_job_id =
                        self.backend.recover_submitted_sleep_consolidation(self.handle, &request, &replay, job_id)?;
                    ConsolidationDriverEvent::RecoveredSubmitted { request, lost_job_id: job_id, recovered_job_id }
                } else {
                    let Some(staged) = self.backend.poll_sleep_consolidation(self.handle, job_id)? else {
                        return Ok(None);
                    };
                    ConsolidationDriverEvent::Completed { request, staged: staged.staged }
                }
            }
            (ConsolidationState::Completed { request, staged }, None) => {
                let receipt = self.backend.commit_sleep_consolidation(self.handle, &request, &staged)?;
                ConsolidationDriverEvent::Committed {
                    cycle_id: request.cycle_id,
                    output_generation: receipt.output_generation,
                    output_digest: receipt.output_digest,
                }
            }
            (ConsolidationState::Committed { .. }, None) => return Ok(None),
            _ => return Err(ScaffoldContractError::ConsolidationGenerationMismatch),
        };
        Ok(Some(event))
    }

    fn run_bounded_sleep_transaction(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
        homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        due_work: SleepWorkDue,
    ) -> Result<Option<SleepWorkReceipt>, ScaffoldContractError> {
        if organism_id != self.handle.organism_id() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        let replay_evidence_before_commit = self.replay_evidence_before_commit.take();
        let context = self.context.as_mut().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let evidence = match replay_evidence_before_commit {
            Some(evidence) => Ok(evidence),
            None => build_authoritative_sleep_evidence(
                self.backend,
                self.handle,
                organism_id,
                context.restored_replay_patches,
                context.sealed_patches,
                context.last_sealed_patches,
            ),
        }?;
        let receipt = run_authoritative_sleep_transaction_with_evidence(
            homeostasis,
            tick,
            self.sleep_config.ok_or(ScaffoldContractError::MissingPhaseData)?,
            state,
            context,
            &evidence,
        )?;
        if context.structural_edits_enabled && due_work.contains(SleepWorkDue::STRUCTURAL_GROWTH_PRUNING) {
            if let Some(armed) = self.fail_stop_armed.as_deref_mut() {
                *armed = true;
            }
            self.backend.apply_v11_sleep_structural_phase_with_reserve_scope(
                self.handle,
                &evidence,
                context.reserve_structural_edits,
            )?;
        }
        if let Some(last_sleep_work) = self.last_sleep_work.as_mut() {
            **last_sleep_work = Some(receipt.clone());
        }
        Ok(Some(receipt))
    }

    fn has_bounded_sleep_phase_data(
        &mut self,
        organism_id: OrganismId,
        _state: SleepState,
    ) -> Result<bool, ScaffoldContractError> {
        if organism_id != self.handle.organism_id() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        self.backend.has_bounded_sleep_phase_data(self.handle)
    }
}

type SleepProgressResult = Result<Option<ConsolidationDriverEvent>, ScaffoldContractError>;

#[cfg(all(test, feature = "gpu-tests"))]
type SleepFaultProgress<'a> = dyn FnMut(
        &mut GpuClosedLoopBackend,
        GpuBrainHandle,
        OrganismId,
        SleepState,
        Option<ConsolidationIntent>,
    ) -> SleepProgressResult
    + 'a;

enum SleepProgress<'a> {
    Device,
    DeviceWithRestOnsetV1,
    External(&'a mut dyn GpuSleepConsolidationDriver),
    #[cfg(all(test, feature = "gpu-tests"))]
    Fault(&'a mut SleepFaultProgress<'a>),
}

struct RoutedGpuSleepDriver<'a, 'driver> {
    authoritative: AuthoritativeGpuSleepDriver<'a>,
    progress: &'a mut SleepProgress<'driver>,
    timing: &'a mut SleepPreparationTiming,
    measure: bool,
}

impl GpuSleepConsolidationDriver for RoutedGpuSleepDriver<'_, '_> {
    fn progress(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> SleepProgressResult {
        let started = self.measure.then(Instant::now);
        if matches!(state.consolidation, ConsolidationState::Completed { .. })
            && self.authoritative.has_bounded_sleep_phase_data(organism_id, state)?
        {
            let context = self.authoritative.context.as_mut().ok_or(ScaffoldContractError::MissingPhaseData)?;
            self.authoritative.replay_evidence_before_commit = Some(build_authoritative_sleep_evidence(
                self.authoritative.backend,
                self.authoritative.handle,
                organism_id,
                context.restored_replay_patches,
                context.sealed_patches,
                context.last_sealed_patches,
            )?);
        }
        // A driver can fail after submitting a replacement job during recovery.
        if matches!(
            state.consolidation,
            ConsolidationState::Prepared { .. }
                | ConsolidationState::Submitted { .. }
                | ConsolidationState::Completed { .. }
        ) {
            if let Some(armed) = self.authoritative.fail_stop_armed.as_deref_mut() {
                *armed = true;
            }
        }
        let result = match self.progress {
            SleepProgress::Device | SleepProgress::DeviceWithRestOnsetV1 => {
                self.authoritative.progress(organism_id, state, intent)
            }
            SleepProgress::External(driver) => driver.progress(organism_id, state, intent),
            #[cfg(all(test, feature = "gpu-tests"))]
            SleepProgress::Fault(progress) => {
                progress(self.authoritative.backend, self.authoritative.handle, organism_id, state, intent)
            }
        };
        self.timing.replay_progress_wall_ns =
            self.timing.replay_progress_wall_ns.saturating_add(started.map_or(0, elapsed_ns));
        result
    }

    fn run_bounded_sleep_transaction(
        &mut self,
        organism_id: OrganismId,
        _state: SleepState,
        homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        due_work: SleepWorkDue,
    ) -> Result<Option<SleepWorkReceipt>, ScaffoldContractError> {
        let started = self.measure.then(Instant::now);
        let result = self.authoritative.run_bounded_sleep_transaction(organism_id, _state, homeostasis, tick, due_work);
        self.timing.consolidation_wall_ns =
            self.timing.consolidation_wall_ns.saturating_add(started.map_or(0, elapsed_ns));
        result
    }

    fn has_bounded_sleep_phase_data(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
    ) -> Result<bool, ScaffoldContractError> {
        let started = self.measure.then(Instant::now);
        let result = self.authoritative.has_bounded_sleep_phase_data(organism_id, state);
        self.timing.phase_data_wall_ns = self.timing.phase_data_wall_ns.saturating_add(started.map_or(0, elapsed_ns));
        result
    }
}

struct PreparedLiveSelection {
    handle: GpuBrainHandle,
    world_entity_id: WorldEntityId,
    pending_eligibility: PendingEligibilityReceipt,
    frame: PerceptionFrame,
    memory_recall: FinalizedMemoryRecall,
    work: BrainWorkReceipt,
    v11_work: GpuV11WorkReceipt,
    cognitive_context_digest: [u64; 4],
    sequence_id: ExperienceSequenceId,
    outcome_tick: Tick,
    pre_action: PreActionSnapshot,
    decision: DecisionSnapshot,
    motor_bundle: MotorCommandBundle,
    frozen_prediction: Option<SuccessorPrediction>,
    neural_receptors: NeuralReceptorFrame,
}

struct PreparedSealInput {
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    frame: PerceptionFrame,
    memory: MemoryRecallReceipt,
    social_recognition: Option<NeuralEmission>,
    sequence_id: ExperienceSequenceId,
    outcome_tick: Tick,
    cognitive_context: CognitiveContextFrame,
    cognitive_context_digest: Option<[u64; 4]>,
    work: BrainWorkReceipt,
    v11_work: GpuV11WorkReceipt,
    pre_action: PreActionSnapshot,
    decision: DecisionSnapshot,
    motor_bundle: MotorCommandBundle,
    frozen_prediction: Option<SuccessorPrediction>,
}

struct SealedWorldSelection {
    summary: LiveBrainTickSummary,
    patch: ExperiencePatch,
}

struct SealedLiveSelection {
    handle: GpuBrainHandle,
    pending_eligibility: PendingEligibilityReceipt,
    cognitive_context_digest: [u64; 4],
    summary: LiveBrainTickSummary,
    patch: ExperiencePatch,
    neural_receptors: NeuralReceptorFrame,
}

// Selections arrive in roster order. Borrow disjoint entries directly instead
// of moving large sidecars out of the ownership maps and reinserting them.
fn ordered_sidecars<'a, T>(records: &'a mut BTreeMap<u64, T>) -> impl FnMut(OrganismId) -> Option<&'a mut T> {
    let mut rows = records.iter_mut().peekable();
    move |id| {
        while rows.next_if(|(key, _)| **key < id.raw()).is_some() {}
        rows.next_if(|(key, _)| **key == id.raw()).map(|(_, value)| value)
    }
}

#[allow(clippy::too_many_arguments)]
fn observe_sealed_memory_fields(
    residents: &mut BTreeMap<u64, ResidentCognition>,
    memories: &mut BTreeMap<u64, MemorySidecarState>,
    staged_memories_rollback: &mut StagedMemoriesRollback,
    last_memory_update_receipts: &mut Vec<MemoryUpdateReceipt>,
    last_memory_observation_errors: &mut Vec<(OrganismId, ScaffoldContractError)>,
    audited: bool,
    sealed: &[SealedLiveSelection],
    workers: usize,
) -> Vec<bool> {
    let mut updates = Vec::with_capacity(sealed.len());
    let mut prepare = |selection: &SealedLiveSelection| {
        let id = selection.handle.organism_id();
        if !audited && approximate_cognition::important_outcome(selection.patch.outcome()) {
            if let Some(resident) = residents.get_mut(&id.raw()) {
                std::sync::Arc::make_mut(&mut resident.approximate_cache).force_refresh = true;
            }
        }
        id
    };
    let observe = |memory: Option<&mut MemorySidecarState>, patch: &ExperiencePatch| {
        memory.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?.observe_sealed_patch_with_undo(patch, !audited)
    };
    let mut record = |id: OrganismId, result| {
        updates.push(match result {
            Ok((receipt, undo)) => {
                staged_memories_rollback.record_observation_undo(id.raw(), undo);
                last_memory_update_receipts.push(receipt);
                true
            }
            Err(error) => {
                last_memory_observation_errors.push((id, error));
                false
            }
        });
    };
    if workers == 1 {
        for selection in sealed {
            let id = prepare(selection);
            record(id, observe(memories.get_mut(&id.raw()), &selection.patch));
        }
    } else {
        let mut sidecar = ordered_sidecars(memories);
        let mut work = Vec::with_capacity(sealed.len());
        for selection in sealed {
            let id = prepare(selection);
            work.push((id, sidecar(id), &selection.patch, None));
        }
        cpu_preparation::run_parallel_mut(&mut work, workers, |(_, memory, patch, result)| {
            *result = Some(observe(memory.take(), patch));
        });
        for (id, _, _, result) in work {
            record(id, result.expect("memory observation completed"));
        }
    }
    updates
}

#[allow(clippy::too_many_arguments)]
fn observe_sealed_topology_fields(
    residents: &mut BTreeMap<u64, ResidentCognition>,
    topologies: &mut BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    last_topology_observations: &mut Vec<TopologyObservationDisposition>,
    metrics: &mut GpuLivePerformanceMetrics,
    audited: bool,
    measure: bool,
    sealed: &[SealedLiveSelection],
    workers: usize,
) -> Vec<bool> {
    use TopologyObservationDisposition::{DeferredRuntimeCadence, Observed, RejectedMissingOwner};
    let mut updates = Vec::with_capacity(sealed.len());
    let mut due = |organism_id: OrganismId, patch: &ExperiencePatch| {
        if audited {
            return true;
        }
        let cache =
            &mut residents.get_mut(&organism_id.raw()).expect("sealed resident remains owned").approximate_cache;
        if !approximate_cognition::should_observe_topology(cache, patch.outcome()) {
            return false;
        }
        std::sync::Arc::make_mut(cache).last_topology_tick = Some(patch.outcome().outcome_tick);
        true
    };
    let mut record = |disposition: TopologyObservationDisposition| {
        updates.push(disposition.was_observed());
        last_topology_observations.push(disposition);
    };
    if !audited && workers > 1 {
        let mut sidecar = ordered_sidecars(topologies);
        let mut work = Vec::with_capacity(sealed.len());
        let mut active = 0;
        for selection in sealed {
            let organism_id = selection.handle.organism_id();
            let patch = &selection.patch;
            if due(organism_id, patch) {
                let owner = sidecar(organism_id).filter(|s| s.organism_id() == organism_id);
                active += usize::from(owner.is_some());
                work.push((owner, patch, RejectedMissingOwner { organism_id }));
            } else {
                let tick = patch.outcome().outcome_tick;
                work.push((None, patch, DeferredRuntimeCadence { organism_id, tick }));
            }
        }
        let started = measure.then(Instant::now);
        let workers = if active >= 4 { workers } else { 1 };
        cpu_preparation::run_parallel_mut(&mut work, workers, |(owner, patch, disposition)| {
            if let Some(sidecar) = owner.take() {
                let receipt = std::sync::Arc::make_mut(sidecar)
                    .observe_sealed_patch_and_advance_lifecycle_receipt(patch, patch.outcome().outcome_tick);
                *disposition = Observed(Box::new(receipt));
            }
        });
        if let Some(started) = started {
            metrics.sidecar_topology_observe_wall_ns =
                metrics.sidecar_topology_observe_wall_ns.saturating_add(elapsed_ns(started));
        }
        for (_, _, disposition) in work {
            record(disposition);
        }
    } else {
        for selection in sealed {
            let organism_id = selection.handle.organism_id();
            let patch = &selection.patch;
            let tick = patch.outcome().outcome_tick;
            if !due(organism_id, patch) {
                record(DeferredRuntimeCadence { organism_id, tick });
                continue;
            }
            let Some(sidecar) = topologies.get_mut(&organism_id.raw()).filter(|s| s.organism_id() == organism_id)
            else {
                record(RejectedMissingOwner { organism_id });
                continue;
            };
            let sidecar = std::sync::Arc::make_mut(sidecar);
            let started = measure.then(Instant::now);
            let receipt = if audited {
                sidecar.observe_sealed_patch(patch)
            } else {
                sidecar.observe_sealed_patch_and_advance_lifecycle_receipt(patch, tick)
            };
            if let Some(started) = started {
                metrics.sidecar_topology_observe_wall_ns =
                    metrics.sidecar_topology_observe_wall_ns.saturating_add(elapsed_ns(started));
            }
            if audited {
                let started = measure.then(Instant::now);
                let _ = sidecar.advance_lifecycle(tick);
                if let Some(started) = started {
                    metrics.sidecar_topology_lifecycle_wall_ns =
                        metrics.sidecar_topology_lifecycle_wall_ns.saturating_add(elapsed_ns(started));
                }
            }
            record(Observed(Box::new(receipt)));
        }
    }
    updates
}

// The upload is consumed by inference. Only the frame continues into action
// selection, so training can retain the original upload without cloning it.
type InferenceRow = (PreparedGpuBrainFrame, GpuMemoryContextUpload);

struct PreparedGpuBrainFrame {
    handle: GpuBrainHandle,
    world_entity_id: WorldEntityId,
    frame: PerceptionFrame,
    memory_recall: FinalizedMemoryRecall,
    neural_receptors: NeuralReceptorFrame,
    receptor_effects: NeuralReceptorEffects,
}

// The bank must exceed each 64-record target/family shortlist so production
// recall can remain compute-bounded while reporting genuine capacity pressure.
const MAX_RETAINED_LEARNING_RETRIES: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedLearningErrorCode {
    LearningEvidenceMismatch,
    NeuralBackendUnavailable,
    OtherContractFailure,
}

impl RetainedLearningErrorCode {
    fn from_error(error: &ScaffoldContractError) -> Self {
        match error {
            ScaffoldContractError::LearningEvidenceMismatch => Self::LearningEvidenceMismatch,
            ScaffoldContractError::NeuralBackendUnavailable => Self::NeuralBackendUnavailable,
            _ => Self::OtherContractFailure,
        }
    }

    const fn slug(self) -> &'static str {
        match self {
            Self::LearningEvidenceMismatch => "learning-evidence-mismatch",
            Self::NeuralBackendUnavailable => "neural-backend-unavailable",
            Self::OtherContractFailure => "other-contract-failure",
        }
    }

    fn from_slug(slug: &str) -> Result<Self, ScaffoldContractError> {
        match slug {
            "learning-evidence-mismatch" => Ok(Self::LearningEvidenceMismatch),
            "neural-backend-unavailable" => Ok(Self::NeuralBackendUnavailable),
            "other-contract-failure" => Ok(Self::OtherContractFailure),
            _ => Err(ScaffoldContractError::LearningEvidenceMismatch),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedLearningRecoveryStatus {
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub attempts: u8,
    pub last_error: RetainedLearningErrorCode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreSealDiscardFailure {
    pub organism_id: OrganismId,
    pub identity: PendingEligibilityIdentity,
    pub error: RetainedLearningErrorCode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostSealLearningFailure {
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub pending: PendingEligibilityReceipt,
    pub error: RetainedLearningErrorCode,
    pub retained_for_recovery: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TopologyObservationDisposition {
    DeferredRuntimeCadence { organism_id: OrganismId, tick: Tick },
    Observed(Box<TopologyObservationReceipt>),
    RejectedMissingOwner { organism_id: OrganismId },
}

impl TopologyObservationDisposition {
    pub fn was_observed(&self) -> bool {
        matches!(
            self,
            Self::Observed(receipt) if !receipt.rejected_invalid && !receipt.replay_rejected
        )
    }

    pub fn receipt(&self) -> Option<&TopologyObservationReceipt> {
        match self {
            Self::Observed(receipt) => Some(receipt),
            Self::RejectedMissingOwner { .. } | Self::DeferredRuntimeCadence { .. } => None,
        }
    }
}

#[derive(Clone)]
struct RetainedLearningRecovery {
    handle: GpuBrainHandle,
    pending: PendingEligibilityReceipt,
    sealed_patch: ExperiencePatch,
    neural_receptors: NeuralReceptorFrame,
    attempts: u8,
    last_error: RetainedLearningErrorCode,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GpuLiveBrainEvidenceMetrics {
    pub completed_dispatch_count: u64,
    pub completed_selection_count: u64,
    pub selection_readback_bytes: usize,
    pub pending_eligibility_readback_bytes: usize,
    pub learning_readback_bytes: usize,
    pub compact_readback_bytes: usize,
    pub active_tiles: u32,
    pub active_synapses: u32,
}

macro_rules! define_perf_metrics {
    (
        pub struct $name:ident {
            $( $field:ident $( [$mode:ident] )? ),* $(,)?
        }
    ) => {
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
        pub struct $name {
            $( pub $field: u64, )*
        }
        impl $name {
            pub fn delta_from(self, before: Self) -> Self {
                Self {
                    $( $field: define_perf_metrics!(@delta self, before, $field $( [$mode] )?), )*
                }
            }

            /// Measurement-off tests cover every duration, including newly added timers.
            #[cfg(any(test, feature = "gpu-tests"))]
            pub fn all_timing_fields_zero(&self) -> bool {
                $(
                    if stringify!($field).ends_with("_ns") && self.$field != 0 {
                        return false;
                    }
                )*
                true
            }
        }
    };
    (@delta $self:ident, $before:ident, $field:ident [keep]) => { $self.$field };
    (@delta $self:ident, $before:ident, $field:ident) => { $self.$field.saturating_sub($before.$field) };
}

define_perf_metrics! {
    pub struct GpuLivePerformanceMetrics {
        tick_calls, tick_wall_ns, tick_preamble_wall_ns,
        rollback_clone_calls, rollback_clone_wall_ns,
        rollback_world_clone_task_ns, rollback_residents_clone_task_ns,
        rollback_resident_rows, rollback_world_object_rows,
        rollback_clone_progress_calls, rollback_clone_zero_progress_calls,
        exact_checkpoint_poll_calls, exact_checkpoint_poll_wall_ns,
        exact_checkpoint_transactions_started, exact_checkpoint_transactions_completed,
        exact_checkpoint_transaction_wall_ns,
        perception_sleep_preparation_wall_ns, preparation_sleep_eligibility_replay_wall_ns,
        preparation_sleep_phase_data_wall_ns, preparation_sleep_replay_progress_wall_ns,
        preparation_sleep_consolidation_wall_ns,
        perception_index_wall_ns,
        perception_grounded_organisms, perception_grounded_parallel_batches,
        perception_visibility_task_ns, candidate_enumeration_task_ns, perception_terrain_vision_task_ns,
        preparation_grounded_perception_wall_ns,
        preparation_cpu_wall_ns, preparation_cpu_organisms, preparation_cpu_parallel_batches,
        preparation_episodic_retrieval_task_ns,
        preparation_baseline_recall_task_ns, preparation_baseline_context_task_ns,
        preparation_baseline_attention_evidence_task_ns,
        preparation_routed_recall_task_ns, preparation_routed_context_task_ns,
        preparation_cognitive_projection_task_ns, preparation_routed_finalize_task_ns,
        preparation_routed_validate_task_ns, preparation_attention_context_task_ns,
        preparation_topology_concept_task_ns, preparation_gpu_upload_task_ns,
        preparation_checkpoint_publication_wall_ns, sleep_promotion_wall_ns,
        inference_batches, inference_rows, inference_transaction_wall_ns, inference_submit_wall_ns,
        neural_input_rows_wall_ns, neural_input_batch_validation_wall_ns,
        selection_readback_calls, selection_readback_bytes,
        learning_batches, learning_rows, learning_transaction_wall_ns, learning_submit_wall_ns,
        learning_readback_calls, learning_readback_bytes,
        selection_prepare_wall_ns, seal_world_body_biochemistry_wall_ns,
        sealed_commit_total_wall_ns, sidecar_memory_wall_ns, sidecar_topology_wall_ns,
        sidecar_overlapped_with_learning_wall_ns,
        sidecar_topology_observe_wall_ns, sidecar_topology_lifecycle_wall_ns,
        cognitive_authority_seal_wall_ns,
        ordinary_snapshot_calls, ordinary_snapshot_bytes,
        ordinary_snapshot_poll_wait_ns, ordinary_snapshot_map_receive_wait_ns,
        ordinary_snapshot_wall_ns, state_reference_hash_calls,
        resident_json_bytes, topology_json_bytes, state_reference_hash_wall_ns,
        world_authority_advance_wall_ns, world_ecology_wall_ns,
        resident_synchronize_wall_ns, passive_observation_wall_ns,
        population_reconcile_wall_ns, sleep_persistence_wall_ns, sleep_persistence_calls,
        sleep_journal_current_load_validation_wall_ns, sleep_journal_merge_wall_ns,
        sleep_journal_sort_wall_ns, sleep_journal_build_validation_wall_ns,
        sleep_journal_input_validation_wall_ns, sleep_journal_cas_lock_wait_wall_ns,
        sleep_journal_cas_base_reload_wall_ns, sleep_journal_save_encode_wall_ns,
        sleep_journal_save_artifact_write_wall_ns, sleep_journal_encode_wall_ns,
        sleep_journal_artifact_write_wall_ns, sleep_journal_pointer_build_validation_wall_ns,
        sleep_journal_prepared_reload_validation_wall_ns, sleep_journal_manifest_encode_wall_ns,
        sleep_journal_manifest_write_wall_ns, sleep_journal_manifest_reload_validation_wall_ns,
        sleep_journal_final_reload_validation_wall_ns,
        sleep_journal_outer_manifest_reload_validation_wall_ns,
        sleep_journal_outer_reload_validation_wall_ns,
        sleep_journal_worker_starts, sleep_journal_worker_completions,
        sleep_journal_worker_failures, sleep_journal_worker_poll_calls,
        sleep_journal_worker_poll_wall_ns, sleep_journal_worker_wall_ns,
        sleep_journal_pending_entries_peak [keep],
        sleep_journal_update_thread_enqueue_wall_ns,
        sleep_checkpoint_capture_calls, sleep_exact_neural_capture_organisms,
        sleep_compact_journal_organisms, sleep_checkpoint_capture_wall_ns,
        sleep_checkpoint_readback_calls, sleep_checkpoint_readback_bytes,
        sleep_checkpoint_readback_poll_wait_ns, sleep_checkpoint_readback_map_receive_wait_ns,
        sleep_checkpoint_publish_calls, sleep_checkpoint_publish_wall_ns,
        sleep_promotion_calls, sleep_promotion_publish_calls, sleep_promotion_publish_wall_ns,
        checkpoint_capture_calls, checkpoint_capture_wall_ns,
        checkpoint_snapshot_calls, checkpoint_snapshot_bytes,
        checkpoint_snapshot_poll_wait_ns, checkpoint_snapshot_map_receive_wait_ns,
    }
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ExactCheckpointPerformanceState {
    pub transaction_id: Option<u64>,
    pub checkpoint_tick: Option<u64>,
    pub stage: &'static str,
    pub worker_status: &'static str,
}

impl Default for ExactCheckpointPerformanceState {
    fn default() -> Self {
        Self { transaction_id: None, checkpoint_tick: None, stage: "idle", worker_status: "idle" }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuLiveNoProgressReason {
    CheckpointPublicationPending,
    CheckpointFailed,
}

#[derive(Debug)]
pub enum GpuLiveTickOutcome {
    Progressed(Vec<LiveBrainTickSummary>),
    NoProgress(GpuLiveNoProgressReason),
}

const fn no_progress_reason_for_checkpoint_stage(
    stage: ExactPopulationCheckpointStageV1,
) -> Option<GpuLiveNoProgressReason> {
    match stage {
        ExactPopulationCheckpointStageV1::Failed => Some(GpuLiveNoProgressReason::CheckpointFailed),
        _ => None,
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn span_ns(start: Option<Instant>, end: Option<Instant>) -> u64 {
    match (start, end) {
        (Some(start), Some(end)) => u64::try_from(end.saturating_duration_since(start).as_nanos()).unwrap_or(u64::MAX),
        _ => 0,
    }
}

fn record_optional_elapsed_ns(field: &mut u64, started: Option<Instant>) {
    if let Some(started) = started {
        *field = field.saturating_add(elapsed_ns(started));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) enum CuratedFounderGpuResidencyState {
    NotStarted,
    Pending,
    Committed,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
struct CuratedFounderGpuResidencyPlanEntry {
    final_population_slot: u32,
    world_entity_id: WorldEntityId,
    organism_id: OrganismId,
    lineage_id: LineageId,
    archive_birth_manifest_digest: Blake3Digest,
    projection: N512FounderFoundationProjection,
}

#[derive(Debug, Clone, PartialEq)]
struct CuratedFounderGpuResidencyPlan {
    state: CuratedFounderGpuResidencyState,
    final_save_digest: String,
    candidate_world_signature: HeadlessWorldSignatureDigest,
    world_seed: u64,
    world_tick: Tick,
    source_run_identity: String,
    entries: Vec<CuratedFounderGpuResidencyPlanEntry>,
    fingerprint: [u64; 4],
}

impl CuratedFounderGpuResidencyPlan {
    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    fn from_accepted_operation(
        operation: &CuratedFounderDurableOperation,
        publication: &CuratedFounderDurablePublicationReceipt,
    ) -> Self {
        let archive_identities = publication.archive_receipt_identities();
        let entries = operation
            .accepted_bundle()
            .entries
            .iter()
            .map(|accepted| {
                let archived = archive_identities
                    .iter()
                    .find(|row| row.2 == accepted.plan_entry.organism_id)
                    .expect("validated durable publication contains every accepted founder");
                CuratedFounderGpuResidencyPlanEntry {
                    final_population_slot: accepted.plan_entry.final_population_slot,
                    world_entity_id: accepted.plan_entry.world_entity_id,
                    organism_id: accepted.plan_entry.organism_id,
                    lineage_id: accepted.plan_entry.lineage_id,
                    archive_birth_manifest_digest: archived.4,
                    projection: accepted.projection.clone(),
                }
            })
            .collect::<Vec<_>>();
        let mut plan = Self {
            state: CuratedFounderGpuResidencyState::NotStarted,
            final_save_digest: publication
                .final_save_digest()
                .expect("published curated founder receipt has a final save digest")
                .to_string(),
            candidate_world_signature: publication.candidate_world_signature(),
            world_seed: publication.candidate_world_seed(),
            world_tick: publication.candidate_world_tick(),
            source_run_identity: publication.archive_source_run().to_string(),
            entries,
            fingerprint: [0; 4],
        };
        plan.fingerprint = curated_founder_gpu_residency_plan_fingerprint(&plan);
        plan
    }
}

fn curated_founder_gpu_residency_plan_fingerprint(plan: &CuratedFounderGpuResidencyPlan) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.curated-founder.gpu-residency-plan.v1");
    digest.write_utf8(&plan.final_save_digest);
    digest.write_u16(plan.candidate_world_signature.schema_version);
    for word in plan.candidate_world_signature.words {
        digest.write_u64(word);
    }
    digest.write_u64(plan.world_seed);
    digest.write_u64(plan.world_tick.raw());
    digest.write_utf8(&plan.source_run_identity);
    digest.write_sequence_len(plan.entries.len());
    for entry in &plan.entries {
        digest.write_u32(entry.final_population_slot);
        digest.write_u64(entry.world_entity_id.raw());
        digest.write_u64(entry.organism_id.raw());
        digest.write_u64(entry.lineage_id.raw());
        digest.write_bytes(entry.archive_birth_manifest_digest.bytes());
        let projection = &entry.projection;
        let foundation = projection.foundation();
        digest.write_u64(foundation.foundation_id);
        digest.write_u16(foundation.version);
        digest.write_u64(foundation.compatibility_family_id);
        digest.write_u16(foundation.brain_class_id.raw());
        digest.write_u16(projection.sensor_profile().raw());
        digest.write_bytes(projection.foundation_asset_digest().bytes());
        for word in projection.receipt().phenotype_hash().0 {
            digest.write_u64(word);
        }
        for word in projection.receipt().digest() {
            digest.write_u64(word);
        }
        digest.write_bytes(projection.frozen_abi().address_map_digest().bytes());
    }
    digest.finish256()
}

#[derive(Debug, Error)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) enum CuratedFounderResetRuntimeError {
    #[error("curated founder reset requires the runtime-owned durable save boundary")]
    MissingDurability,
    #[error("curated founder reset requires the already-attached lineage archive")]
    MissingLineageArchive,
    #[error("curated founder reset requires the attached lineage archive source run ID")]
    MissingLineageRunId,
    #[error("no retained curated founder operation is available for same-process retry")]
    NoRetainedOperation,
    #[error("a curated founder operation is retained; retry it before starting another reset")]
    RetainedOperationPending,
    #[error("a curated founder GPU residency plan is retained; recover it before starting another reset")]
    RetainedResidencyPlanPending,
    #[error("the retained curated founder GPU residency plan changed during retry")]
    ResidencyPlanMismatch,
    #[error("curated founder reset plan rejected before archive commit: {0}")]
    Plan(#[from] CuratedFounderResetError),
    #[error("curated founder reset bundle rejected before archive commit: {0}")]
    Materialization(#[from] CuratedFounderMaterializationError),
    #[error("curated founder reset staging rejected before archive commit: {0}")]
    PreCommit(#[from] CuratedFounderStagingError),
    #[error("curated founder reset durable publication refresh failed after publication: {error}")]
    DurableRefresh {
        evidence: CuratedFounderResetRuntimeEvidence,
        #[source]
        error: GameAppShellError,
    },
    #[error("curated founder reset GPU checkpoint notification failed after publication: {error}")]
    DurableCheckpointNotification {
        evidence: CuratedFounderResetRuntimeEvidence,
        #[source]
        error: GameAppShellError,
    },
    #[error("curated founder GPU residency remains retryable before submission: {error}")]
    GpuResidencyPreSubmit {
        #[source]
        error: ScaffoldContractError,
    },
    #[error("curated founder GPU residency is unknown after submission: {error}")]
    GpuResidencyUnknown {
        evidence: Option<CuratedFounderResetRuntimeEvidence>,
        #[source]
        error: ScaffoldContractError,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) struct CuratedFounderResetAttempt {
    publication: CuratedFounderDurableOperationAttempt,
    gpu_residency: CuratedFounderGpuResidencyState,
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
impl CuratedFounderResetAttempt {
    pub(crate) const fn publication_status(&self) -> CuratedFounderPublicationStatus {
        self.publication.status()
    }

    pub(crate) const fn save_state(&self) -> CuratedFounderSaveState {
        self.publication.save_state()
    }

    pub(crate) const fn gpu_residency_state(&self) -> CuratedFounderGpuResidencyState {
        self.gpu_residency
    }

    pub(crate) fn receipt(&self) -> &crate::curated_founder_staging::CuratedFounderDurablePublicationReceipt {
        self.publication.receipt()
    }

    pub(crate) fn expected_save_digest(&self) -> Option<&str> {
        self.publication.expected_save_digest()
    }

    pub(crate) fn actual_save_digest(&self) -> Option<&str> {
        self.publication.actual_save_digest()
    }

    pub(crate) fn proposed_save_digest(&self) -> &str {
        self.publication.proposed_save_digest()
    }

    pub(crate) fn cause(&self) -> Option<&str> {
        self.publication.cause()
    }

    pub(crate) fn archive_receipt_count(&self) -> usize {
        self.receipt().archive_receipt_count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) struct CuratedFounderResetRuntimeEvidence {
    pub(crate) status: CuratedFounderPublicationStatus,
    pub(crate) save_state: CuratedFounderSaveState,
    pub(crate) gpu_residency: CuratedFounderGpuResidencyState,
    pub(crate) expected_save_digest: Option<String>,
    pub(crate) actual_save_digest: Option<String>,
    pub(crate) proposed_save_digest: String,
    pub(crate) cause: Option<String>,
    pub(crate) archive_count: usize,
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
impl CuratedFounderResetRuntimeEvidence {
    fn from_attempt(result: &CuratedFounderResetAttempt) -> Self {
        Self {
            status: result.publication_status(),
            save_state: result.save_state(),
            gpu_residency: result.gpu_residency_state(),
            expected_save_digest: result.expected_save_digest().map(str::to_string),
            actual_save_digest: result.actual_save_digest().map(str::to_string),
            proposed_save_digest: result.proposed_save_digest().to_string(),
            cause: result.cause().map(str::to_string),
            archive_count: result.archive_receipt_count(),
        }
    }
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) type CuratedFounderResetRuntimeResult =
    Result<CuratedFounderResetRuntimeEvidence, CuratedFounderResetRuntimeError>;

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) struct LiveAgentResetIntent {
    pub(crate) final_agents: Vec<CuratedFounderAgentInput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) enum CuratedFounderResetDispatchRejection {
    MultipleCommands,
    RetainedOperationPending,
    RetainedResidencyPlanPending,
    Runtime { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) enum CuratedFounderResetDispatchResult {
    Idle,
    PreCommitRejected {
        rejection: CuratedFounderResetDispatchRejection,
    },
    Published {
        status: CuratedFounderPublicationStatus,
        save_state: CuratedFounderSaveState,
        gpu_residency: CuratedFounderGpuResidencyState,
        proposed_save_digest: String,
        archive_count: usize,
    },
    Conflict {
        expected_save_digest: String,
        actual_save_digest: String,
        proposed_save_digest: String,
        archive_count: usize,
        save_state: CuratedFounderSaveState,
        gpu_residency: CuratedFounderGpuResidencyState,
        retryable: bool,
    },
    Unknown {
        cause: String,
        proposed_save_digest: String,
        archive_count: usize,
        save_state: CuratedFounderSaveState,
        gpu_residency: CuratedFounderGpuResidencyState,
        retryable: bool,
    },
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) trait CuratedFounderResetRuntimePort {
    #[allow(clippy::result_large_err)]
    fn dispatch_attempt(&mut self, intent: LiveAgentResetIntent) -> CuratedFounderResetRuntimeResult;

    #[allow(clippy::result_large_err)]
    fn dispatch_retry(&mut self) -> CuratedFounderResetRuntimeResult;
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) fn project_curated_founder_reset_result(
    result: CuratedFounderResetRuntimeResult,
) -> CuratedFounderResetDispatchResult {
    let result = match result {
        Ok(result) => result,
        Err(error) => return project_curated_founder_reset_runtime_error(error),
    };

    match result.status {
        CuratedFounderPublicationStatus::Published | CuratedFounderPublicationStatus::AlreadyApplied => {
            CuratedFounderResetDispatchResult::Published {
                status: result.status,
                save_state: result.save_state,
                gpu_residency: result.gpu_residency,
                proposed_save_digest: result.proposed_save_digest,
                archive_count: result.archive_count,
            }
        }
        CuratedFounderPublicationStatus::ArchiveCommittedSaveConflict => CuratedFounderResetDispatchResult::Conflict {
            expected_save_digest: result
                .expected_save_digest
                .expect("conflict runtime evidence has an expected save digest"),
            actual_save_digest: result.actual_save_digest.expect("conflict runtime evidence has an actual save digest"),
            proposed_save_digest: result.proposed_save_digest,
            archive_count: result.archive_count,
            save_state: result.save_state,
            gpu_residency: result.gpu_residency,
            retryable: true,
        },
        CuratedFounderPublicationStatus::ArchiveCommittedSaveFailure => CuratedFounderResetDispatchResult::Unknown {
            cause: result.cause.expect("unknown runtime evidence has a publication cause"),
            proposed_save_digest: result.proposed_save_digest,
            archive_count: result.archive_count,
            save_state: result.save_state,
            gpu_residency: result.gpu_residency,
            retryable: true,
        },
    }
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
fn project_curated_founder_reset_runtime_error(
    error: CuratedFounderResetRuntimeError,
) -> CuratedFounderResetDispatchResult {
    match error {
        CuratedFounderResetRuntimeError::RetainedOperationPending => {
            CuratedFounderResetDispatchResult::PreCommitRejected {
                rejection: CuratedFounderResetDispatchRejection::RetainedOperationPending,
            }
        }
        CuratedFounderResetRuntimeError::RetainedResidencyPlanPending => {
            CuratedFounderResetDispatchResult::PreCommitRejected {
                rejection: CuratedFounderResetDispatchRejection::RetainedResidencyPlanPending,
            }
        }
        CuratedFounderResetRuntimeError::DurableRefresh { evidence, error } => project_post_publication_failure(
            evidence,
            "durable publication refresh",
            error,
            CuratedFounderSaveState::Unknown,
            false,
            "manual recovery is required",
        ),
        CuratedFounderResetRuntimeError::DurableCheckpointNotification { evidence, error } => {
            let save_state = evidence.save_state;
            project_post_publication_failure(
                evidence,
                "durable checkpoint notification",
                error,
                save_state,
                false,
                "manual recovery is required",
            )
        }
        error @ (CuratedFounderResetRuntimeError::MissingDurability
        | CuratedFounderResetRuntimeError::MissingLineageArchive
        | CuratedFounderResetRuntimeError::MissingLineageRunId
        | CuratedFounderResetRuntimeError::NoRetainedOperation
        | CuratedFounderResetRuntimeError::ResidencyPlanMismatch
        | CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { .. }
        | CuratedFounderResetRuntimeError::Plan(_)
        | CuratedFounderResetRuntimeError::Materialization(_)
        | CuratedFounderResetRuntimeError::PreCommit(_)) => CuratedFounderResetDispatchResult::PreCommitRejected {
            rejection: CuratedFounderResetDispatchRejection::Runtime { message: error.to_string() },
        },
        CuratedFounderResetRuntimeError::GpuResidencyUnknown { evidence, error } => {
            let (proposed_save_digest, archive_count, save_state) = evidence.map_or_else(
                || (String::new(), 0, CuratedFounderSaveState::Unknown),
                |evidence| (evidence.proposed_save_digest, evidence.archive_count, evidence.save_state),
            );
            CuratedFounderResetDispatchResult::Unknown {
                cause: error.to_string(),
                proposed_save_digest,
                archive_count,
                save_state,
                gpu_residency: CuratedFounderGpuResidencyState::Unknown,
                retryable: false,
            }
        }
    }
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
fn project_post_publication_failure(
    evidence: CuratedFounderResetRuntimeEvidence,
    phase: &str,
    error: GameAppShellError,
    save_state: CuratedFounderSaveState,
    retryable: bool,
    recovery: &str,
) -> CuratedFounderResetDispatchResult {
    let publication = match evidence.status {
        CuratedFounderPublicationStatus::Published => "published",
        CuratedFounderPublicationStatus::AlreadyApplied => "already-applied",
        CuratedFounderPublicationStatus::ArchiveCommittedSaveConflict => "archive-committed-conflict",
        CuratedFounderPublicationStatus::ArchiveCommittedSaveFailure => "archive-committed-save-failure",
    };
    CuratedFounderResetDispatchResult::Unknown {
        cause: format!("{phase} failed after {publication} durable publication: {error}; {recovery}"),
        proposed_save_digest: evidence.proposed_save_digest,
        archive_count: evidence.archive_count,
        save_state,
        gpu_residency: evidence.gpu_residency,
        retryable,
    }
}

impl CuratedFounderResetRuntimePort for GpuLiveBrainRuntime {
    fn dispatch_attempt(&mut self, intent: LiveAgentResetIntent) -> CuratedFounderResetRuntimeResult {
        self.attempt_live_agent_reset(intent).map(|result| CuratedFounderResetRuntimeEvidence::from_attempt(&result))
    }

    fn dispatch_retry(&mut self) -> CuratedFounderResetRuntimeResult {
        self.retry_curated_founder_reset().map(|result| CuratedFounderResetRuntimeEvidence::from_attempt(&result))
    }
}

/// Measured manipulation evidence bound to one sealed patch. App-only and
/// transient: it changes neither the core patch ABI nor neural inputs.
#[cfg(feature = "foundation-training")]
#[derive(Debug, Clone)]
pub struct FoundationActivityEvidence {
    pub organism_id: OrganismId,
    pub source_tick: Tick,
    pub outcome_tick: Tick,
    pub sequence_id: u64,
    pub receipt: alife_world::HeadlessMotorChannelReceipt,
}

#[cfg(feature = "foundation-training")]
impl FoundationActivityEvidence {
    fn from_summary(summary: &LiveBrainTickSummary, patch: &ExperiencePatch) -> Option<Self> {
        let evidence = Self {
            organism_id: summary.organism_id,
            source_tick: summary.world_tick_before,
            outcome_tick: summary.world_tick_after,
            sequence_id: summary.patch_sequence_id?,
            receipt: summary
                .motor_execution
                .as_ref()?
                .channel_receipts
                .iter()
                .find(|receipt| receipt.command.channel == alife_core::MotorChannel::Manipulation)?
                .clone(),
        };
        evidence.matches_patch(patch).then_some(evidence)
    }

    pub(crate) fn matches_patch(&self, patch: &ExperiencePatch) -> bool {
        self.organism_id == patch.header().organism_id
            && self.source_tick == patch.pre_action().perception().tick()
            && self.outcome_tick == patch.outcome().outcome_tick
            && self.sequence_id == patch.header().sequence_id.raw()
    }

    pub(crate) fn completed_play(&self, patch: &ExperiencePatch, target: Option<WorldEntityId>) -> bool {
        self.matches_patch(patch)
            && target.is_some()
            && self.receipt.command.channel == alife_core::MotorChannel::Manipulation
            && self.receipt.command.primitive == alife_world::HeadlessActionIds::PLAY
            && self.receipt.command.target.and_then(|binding| binding.entity) == target
            && patch.selected_bundle().is_some_and(|bundle| {
                bundle.channels.iter().any(|channel| {
                    channel.channel == self.receipt.command.channel
                        && channel.primitive == self.receipt.command.primitive
                        && channel.target == self.receipt.command.target
                })
            })
            && self.receipt.phase == alife_world::ActionPhase::Completed
            && (self.receipt.play_stimulation > 0.0 || self.receipt.investigation > 0.0)
            && self.receipt.physical.contact == alife_core::PhysicalContactKind::Touch
            && self.receipt.physical.target_entity == target
    }
}

/// One captured foundation step, including its matching physical activity receipt.
#[cfg(feature = "foundation-training")]
#[derive(Debug, Clone)]
pub struct FoundationTrainingStep {
    pub outcome_credit: alife_core::OutcomeCreditPacket,
    pub activity_evidence: Option<FoundationActivityEvidence>,
    pub frame: PerceptionFrame,
    pub memory_upload: GpuMemoryContextUpload,
    pub memory_sources: Vec<alife_core::CandidateMemoryContextV1>,
    pub before: alife_gpu_backend::training_rollout::GpuTrainingStateSnapshot,
    pub after_inference: alife_gpu_backend::training_rollout::GpuTrainingStateSnapshot,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    pub work: BrainWorkReceipt,
    pub throttle: alife_core::NeuralThrottleDecision,
    pub patch: ExperiencePatch,
}

#[cfg(feature = "foundation-training")]
type FoundationTrainingDemonstrator = Box<
    dyn FnMut(&PerceptionFrame, u32) -> Result<alife_gpu_backend::GpuTrainingDemonstratorAction, ScaffoldContractError>
        + Send,
>;

/// Optional per-run training state. Saved sampler bytes stay on the runtime
/// so ordinary gameplay can round-trip a training checkpoint without sampling.
#[cfg(feature = "foundation-training")]
#[derive(Default)]
struct LiveTraining {
    sampling: Option<alife_gpu_backend::GpuTrainingSamplingConfig>,
    demonstrator: Option<FoundationTrainingDemonstrator>,
    steps: Vec<FoundationTrainingStep>,
    capture_recall_sources: bool,
    recent_activity: BTreeMap<u64, Vec<FoundationActivityEvidence>>,
    terminal_biology: BTreeMap<u64, BiochemistryState>,
}

pub struct GpuLiveBrainRuntime {
    audited_cognition: bool,
    #[cfg(feature = "hot-reload")]
    next_shader_poll: Option<Instant>,
    semantic_prior: Option<semantic_prior::RuntimeSemanticPrior>,
    #[cfg(feature = "foundation-training")]
    training: LiveTraining,
    // Retained in ordinary gameplay saves without enabling the training sampler.
    training_sampling_resume: BTreeMap<u64, Vec<u8>>,
    sleep_structural_edits_enabled: bool,
    reserve_structural_edits: bool,
    candidate_forecasts_enabled: bool,
    candidate_lookahead_enabled: bool,
    #[cfg(feature = "hot-weight-workbench")]
    qualia_candidate_uploads: Option<
        Vec<(OrganismId, alife_core::PerceptionFrameDigest, Vec<alife_gpu_backend::GpuCognitiveProjectionRecord>)>,
    >,
    backend: GpuAuthoritativeSession,
    handles: BTreeMap<u64, GpuBrainHandle>,
    residents: BTreeMap<u64, ResidentCognition>,
    appearances: CreatureAppearanceCache,
    memories: BTreeMap<u64, MemorySidecarState>,
    staged_memories_rollback: StagedMemoriesRollback,
    topologies: BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    sleep_journal_neural_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
    live_policy_exact_base_required: bool,
    // Process-local transitions made before the staged tick observes the scheduler.
    pending_recovery_sleep_edges: BTreeMap<u64, PendingRecoverySleepEdge>,
    pending_exact_sleep_journal_entries: Vec<GpuSleepTransactionJournalEntryV2>,
    sleep_journal_publication_worker: Option<SleepJournalPublicationWorkerOwnerV1>,
    pending_sleep_journal_entries: Vec<GpuSleepTransactionJournalEntryV2>,
    #[cfg(all(test, feature = "gpu-tests"))]
    sleep_journal_capacity_override: Option<usize>,
    #[cfg(all(test, feature = "gpu-tests"))]
    sleep_journal_durable_capacity_override: Option<usize>,
    sleep_journal_capacity: SleepJournalCapacity,
    #[cfg(all(test, feature = "gpu-tests"))]
    next_checkpoint_worker_start_gate: Option<Receiver<()>>,
    exact_checkpoint_waiting_for_sleep_journal: bool,
    manual_checkpoint_waiting_for_sleep_journal: Option<PathBuf>,
    post_irreversible_gpu_commit_fail_stop_armed: bool,
    retained_learning: BTreeMap<u64, RetainedLearningRecovery>,
    world: HeadlessWorld,
    deterministic_seed: u64,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
    homeostatic_parameters: HomeostaticParameters,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
    schedule_sleep: bool,
    sealed_patches: Vec<ExperiencePatch>,
    sealed_patch_counts: Option<BTreeMap<u64, usize>>,
    staged_sealed_patches_rollback: StagedSealedPatchesRollback,
    sealed_patch_count: usize,
    restored_replay_patches: std::sync::Arc<Vec<ExperiencePatch>>,
    last_sealed_patches: Vec<ExperiencePatch>,
    staged_last_sealed_patches_rollback: StagedLastSealedPatchesRollback,
    observe_sidecars: bool,
    retain_sealed_patch_history: bool,
    last_learning_receipts: Vec<GpuLearningReceipt>,
    last_gpu_authority_receipts: Vec<GpuAuthorityReceiptV1>,
    #[cfg(feature = "world-epoch")]
    pub(crate) epoch_final_ticks: Vec<EpochFinalTick>,
    last_activity_work_receipts: Vec<BrainWorkReceipt>,
    last_throttle_decisions: Vec<alife_core::NeuralThrottleDecision>,
    last_cognitive_work_receipts: Vec<CognitiveWorkReceipt>,
    last_memory_recall_receipts: Vec<MemoryRecallReceipt>,
    last_memory_update_receipts: Vec<MemoryUpdateReceipt>,
    last_cognitive_context_digests: Vec<[u64; 4]>,
    last_memory_compaction_receipts: Vec<MemoryCompactionReceipt>,
    last_memory_preparation_errors: Vec<(OrganismId, ScaffoldContractError)>,
    last_memory_observation_errors: Vec<(OrganismId, ScaffoldContractError)>,
    last_topology_observations: Vec<TopologyObservationDisposition>,
    #[cfg(feature = "gpu-tests")]
    forced_memory_preparation_failures: BTreeSet<u64>,
    #[cfg(feature = "gpu-tests")]
    last_sleep_memory_compaction_preparation_count: usize,
    last_eligibility_discard_receipts: Vec<PendingEligibilityDiscardReceipt>,
    last_pre_seal_discard_failures: Vec<PreSealDiscardFailure>,
    last_post_seal_learning_failures: Vec<PostSealLearningFailure>,
    last_gpu_metrics: GpuLiveBrainEvidenceMetrics,
    performance_metrics: GpuLivePerformanceMetrics,
    performance_measurement_enabled: bool,
    exact_checkpoint_transaction_started_at: Option<Instant>,
    checkpoint_durability: Option<GpuLiveCheckpointDurability>,
    canonical_save_id: Option<String>,
    manual_checkpoint_status: GpuManualCheckpointStatus,
    exact_checkpoint_coordinator: ExactPopulationCheckpointCoordinatorV1,
    manual_checkpoint_precommit: Option<ManualCheckpointPrecommit>,
    exact_checkpoint_work: ExactPopulationCheckpointRuntimeWorkV1,
    paused_completed_sleep_permit: Option<Box<DurableCompletedCheckpointPermitV1>>,
    lineage_library: Option<LineageLibrary>,
    lineage_run_id: Option<String>,
    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    retained_curated_founder_operation: Option<CuratedFounderDurableOperation>,
    retained_curated_founder_gpu_residency_plan: Option<CuratedFounderGpuResidencyPlan>,
    retained_curated_founder_gpu_residency_receipt: Option<GpuCuratedResidencyReceipt>,
    curated_first_tick_pending: bool,
    archive_learned_capture_policy: ArchiveLearnedCapturePolicy,
    archive_birth_manifests: BTreeMap<u64, Blake3Digest>,
    archive_retirement_receipts: BTreeMap<u64, ArchiveRetirementReceipt>,
    presentation_retirements: BTreeSet<u64>,
    #[cfg(test)]
    forced_retirement_post_receipt_failure: bool,
    #[cfg(test)]
    retirement_backend_removal_count: usize,
    #[cfg(any(test, feature = "gpu-tests"))]
    forced_late_advance_failure: bool,
}

pub const PLAYER_RESOURCE_PLACEMENT_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerResourcePlacementRequest {
    pub schema_version: u16,
    pub position: Vec3f,
}

impl PlayerResourcePlacementRequest {
    pub const fn new(position: Vec3f) -> Self {
        Self { schema_version: PLAYER_RESOURCE_PLACEMENT_SCHEMA_VERSION, position }
    }

    fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != PLAYER_RESOURCE_PLACEMENT_SCHEMA_VERSION {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.position.validate().map(|_| ())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlayerResourcePlacementReceipt {
    pub schema_version: u16,
    pub world_entity_id: WorldEntityId,
    pub label: String,
    pub position: Vec3f,
    pub nutrition: f32,
    pub radius: f32,
    pub world_signature: HeadlessWorldSignatureDigest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLiveResidencySummary {
    pub handle_count: usize,
    pub resident_count: usize,
    pub memory_sidecar_count: usize,
    pub topology_sidecar_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuManualCheckpointStatus {
    Idle,
    Queued { destination: PathBuf, checkpoint_tick: Tick },
    Complete { destination: PathBuf, checkpoint_tick: Tick },
    Failed { destination: PathBuf, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuManualCheckpointRequestDisposition {
    Queued,
    Coalesced,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
pub(crate) struct LiveRuntimeSaveAuthorityView {
    pub save_id: String,
    pub deterministic_seed: u64,
    pub sensor_profile: SensorProfile,
    pub organism_ids: Vec<OrganismId>,
}

impl LiveAuthorityOwner for GpuLiveBrainRuntime {
    fn world_and_residents(&mut self) -> (&mut HeadlessWorld, &mut BTreeMap<u64, ResidentCognition>) {
        (&mut self.world, &mut self.residents)
    }
}

#[cfg(feature = "bevy-app")]
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct CuratedFirstGpuActionTestEvidence {
    pub receipt: alife_gpu_backend::GpuCuratedResidencyReceipt,
    pub summary: LiveBrainTickSummary,
    pub post_action_world: HeadlessWorld,
    pub pre_action_position: Vec3f,
    pub selected_world_entity_id: WorldEntityId,
    pub selected_organism_id: OrganismId,
    pub residency_gate_rejections: u8,
    pub gpu_selection_count: u64,
    pub sealed_patch_count: usize,
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
type CuratedFounderDurableRefresh = fn(&mut GpuLiveCheckpointDurability, &str) -> Result<(), GameAppShellError>;

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
fn curated_founder_gpu_residency_state(
    retained_plan: &Option<CuratedFounderGpuResidencyPlan>,
) -> CuratedFounderGpuResidencyState {
    retained_plan.as_ref().map(|plan| plan.state).unwrap_or(CuratedFounderGpuResidencyState::NotStarted)
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
#[allow(clippy::result_large_err)]
fn attempt_curated_founder_reset_with_owned_authorities(
    checkpoint_durability: &mut Option<GpuLiveCheckpointDurability>,
    lineage_library: &mut Option<LineageLibrary>,
    lineage_run_id: Option<&str>,
    world: &mut HeadlessWorld,
    retained_operation: &mut Option<CuratedFounderDurableOperation>,
    retained_plan: &mut Option<CuratedFounderGpuResidencyPlan>,
    request: Option<CuratedFounderResetRequest>,
) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
    attempt_curated_founder_reset_with_owned_authorities_and_refresh(
        checkpoint_durability,
        lineage_library,
        lineage_run_id,
        world,
        retained_operation,
        retained_plan,
        request,
        |durability, expected_digest| durability.refresh_published(expected_digest).map(|_| ()),
    )
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
#[allow(clippy::result_large_err)]
// Keep the separately owned world, persistence, archive, and retry authorities explicit.
#[allow(clippy::too_many_arguments)]
fn attempt_curated_founder_reset_with_owned_authorities_and_refresh(
    checkpoint_durability: &mut Option<GpuLiveCheckpointDurability>,
    lineage_library: &mut Option<LineageLibrary>,
    lineage_run_id: Option<&str>,
    world: &mut HeadlessWorld,
    retained_operation: &mut Option<CuratedFounderDurableOperation>,
    retained_plan: &mut Option<CuratedFounderGpuResidencyPlan>,
    request: Option<CuratedFounderResetRequest>,
    refresh_published: CuratedFounderDurableRefresh,
) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
    if checkpoint_durability.is_none() {
        return Err(CuratedFounderResetRuntimeError::MissingDurability);
    }
    if lineage_library.is_none() {
        return Err(CuratedFounderResetRuntimeError::MissingLineageArchive);
    }
    if retained_operation.is_some() && request.is_some() {
        return Err(CuratedFounderResetRuntimeError::RetainedOperationPending);
    }
    if retained_plan.is_some() && request.is_some() {
        return Err(CuratedFounderResetRuntimeError::RetainedResidencyPlanPending);
    }

    let (operation, operation_was_retained) = match retained_operation.take() {
        Some(operation) => (operation, true),
        None => {
            let request = request.ok_or(CuratedFounderResetRuntimeError::NoRetainedOperation)?;
            let archive_run_id = lineage_run_id.ok_or(CuratedFounderResetRuntimeError::MissingLineageRunId)?;
            let plan = plan_curated_founder_reset(&request)?;
            let bundle = materialize_curated_founder_bundle(&plan)?;
            let durability = checkpoint_durability.as_ref().expect("durability presence was checked above");
            let lineage_library = lineage_library.as_ref().expect("lineage archive presence was checked above");
            let operation = CuratedFounderDurableOperation::bind_and_stage(
                &plan,
                bundle,
                &durability.durable_manifest,
                world,
                lineage_library,
                archive_run_id,
            )?;
            (operation, false)
        }
    };

    let publication = {
        let durability = checkpoint_durability.as_ref().expect("durability presence was checked above");
        let lineage_library = lineage_library.as_ref().expect("lineage archive presence was checked above");
        match operation.attempt(&durability.durable_manifest, lineage_library, world) {
            Ok(publication) => publication,
            Err(error) => {
                if operation_was_retained {
                    *retained_operation = Some(operation);
                }
                return Err(error.into());
            }
        }
    };

    if publication.retains_operation() {
        *retained_operation = Some(operation);
        return Ok(CuratedFounderResetAttempt {
            publication,
            gpu_residency: curated_founder_gpu_residency_state(retained_plan),
        });
    }

    let final_save_digest = match publication.final_save_digest() {
        Some(digest) => digest,
        None => {
            *retained_operation = None;
            let result = CuratedFounderResetAttempt {
                publication,
                gpu_residency: curated_founder_gpu_residency_state(retained_plan),
            };
            return Err(CuratedFounderResetRuntimeError::DurableRefresh {
                evidence: CuratedFounderResetRuntimeEvidence::from_attempt(&result),
                error: GameAppShellError::InvalidProductionFrontend {
                    message: "curated founder success omitted its verified final save digest".to_string(),
                },
            });
        }
    };

    let next_plan = CuratedFounderGpuResidencyPlan::from_accepted_operation(&operation, publication.receipt());
    if let Some(existing_plan) = retained_plan.as_ref() {
        if existing_plan.fingerprint != next_plan.fingerprint {
            *retained_operation = Some(operation);
            return Err(CuratedFounderResetRuntimeError::ResidencyPlanMismatch);
        }
    } else {
        *retained_plan = Some(next_plan);
    }

    if let Err(error) = refresh_published(
        checkpoint_durability.as_mut().expect("durability presence was checked above"),
        final_save_digest,
    ) {
        *retained_operation = None;
        if let Some(plan) = retained_plan.as_mut() {
            plan.state = CuratedFounderGpuResidencyState::Unknown;
        }
        let result =
            CuratedFounderResetAttempt { publication, gpu_residency: CuratedFounderGpuResidencyState::Unknown };
        return Err(CuratedFounderResetRuntimeError::DurableRefresh {
            evidence: CuratedFounderResetRuntimeEvidence::from_attempt(&result),
            error,
        });
    }

    let plan = retained_plan.as_mut().expect("published curated founder reset has an exact GPU residency plan");
    plan.state = CuratedFounderGpuResidencyState::Pending;
    let result = CuratedFounderResetAttempt { publication, gpu_residency: CuratedFounderGpuResidencyState::Pending };
    Ok(result)
}

const LINEAGE_SOURCE_RUN_DOMAIN: &[u8] = b"alife.production.lineage-source-run.v1";
const CANONICAL_DIGEST_TAG_U64: u8 = 0x05;
const CANONICAL_DIGEST_TAG_UTF8: u8 = 0x10;
const CANONICAL_DIGEST_TAG_DOMAIN: u8 = 0xd0;

fn append_canonical_length(bytes: &mut Vec<u8>, length: usize) {
    let length = u64::try_from(length).expect("canonical input length fits in u64");
    bytes.extend_from_slice(&length.to_le_bytes());
}

fn append_canonical_utf8(bytes: &mut Vec<u8>, value: &str) {
    bytes.push(CANONICAL_DIGEST_TAG_UTF8);
    append_canonical_length(bytes, value.len());
    bytes.extend_from_slice(value.as_bytes());
}

fn append_canonical_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.push(CANONICAL_DIGEST_TAG_U64);
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Builds the versioned bytes emitted before `CanonicalDigestBuilder`'s
/// legacy finalizer. The production source-run identity hashes these bytes
/// with BLAKE3 instead of using that finalizer.
fn lineage_source_run_canonical_bytes(
    save_id: &str,
    deterministic_seed: u64,
    world_seed: u64,
    world_tick: u64,
    raw_generation_digest: &str,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.push(CANONICAL_DIGEST_TAG_DOMAIN);
    append_canonical_length(&mut bytes, LINEAGE_SOURCE_RUN_DOMAIN.len());
    bytes.extend_from_slice(LINEAGE_SOURCE_RUN_DOMAIN);
    append_canonical_utf8(&mut bytes, save_id);
    append_canonical_u64(&mut bytes, deterministic_seed);
    append_canonical_u64(&mut bytes, world_seed);
    append_canonical_u64(&mut bytes, world_tick);
    append_canonical_utf8(&mut bytes, raw_generation_digest);
    bytes
}

fn lineage_source_run_id_for_fields(
    save_id: &str,
    deterministic_seed: u64,
    world_seed: u64,
    world_tick: u64,
    raw_generation_digest: &str,
) -> String {
    let digest = Blake3Digest::from_bytes(
        *blake3::hash(&lineage_source_run_canonical_bytes(
            save_id,
            deterministic_seed,
            world_seed,
            world_tick,
            raw_generation_digest,
        ))
        .as_bytes(),
    );
    let digest_hex = digest.to_string();
    format!("runtime-save-v1-{digest_hex}")
}

fn derive_lineage_run_id(published: &GpuLoadedSaveManifest) -> String {
    lineage_source_run_id_for_fields(
        &published.save.save_id,
        published.save.deterministic_seed,
        published.save.world.seed,
        published.save.world.tick.raw(),
        published.digest.as_str(),
    )
}

fn validate_replacement_policy(
    persisted_policy: alife_core::PolicyBackend,
    persisted_seed: u64,
    persisted_brain_class: BrainScaleTier,
    expected_seed: u64,
    expected_brain_class: BrainScaleTier,
) -> Result<(), GameAppShellError> {
    if persisted_policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
        || persisted_seed != expected_seed
        || persisted_brain_class != expected_brain_class
    {
        return Err(GameAppShellError::InvalidGraphicalLaunch {
            message:
                "GPU neural runtime replacement requires persisted GPU policy and matching live seed and brain class",
        });
    }
    Ok(())
}

fn validate_archived_birth(
    lineage_library: &LineageLibrary,
    manifest: &alife_core::CreatureArchiveManifest,
    organism_id: OrganismId,
    birth_tick: Tick,
    sensor_profile: SensorProfile,
    resident: &ResidentCognition,
) -> Result<(), GameAppShellError> {
    if resident.phenotype.sensor_profile() != sensor_profile {
        return Err(ScaffoldContractError::SensorProfileMismatch.into());
    }
    let source_run_id = &manifest.genetic.source_run_id;
    let genetic = &manifest.genetic;
    let abi = resident.phenotype.foundation_abi();
    let language = resident.phenotype.language_codebook();
    let archived_genome = lineage_library.load_brain_genome(manifest)?;
    if manifest.life.is_some()
        || manifest.previous_manifest_digest.is_some()
        || archived_genome != *resident.genome
        || genetic.organism_id != organism_id
        || genetic.genome_id != resident.genome.id
        || genetic.lineage_id != resident.genome.lineage_id
        || genetic.brain_class_id != resident.phenotype.brain_class_id()
        || genetic.birth_tick != birth_tick
        || genetic.sensor_profile != resident.phenotype.sensor_profile()
        || genetic.phenotype_hash != resident.phenotype.phenotype_hash()
        || genetic.foundation_id != abi.foundation_id()
        || genetic.foundation_version != abi.foundation_version()
        || genetic.compatibility_family_id != abi.compatibility_family_id()
        || genetic.foundation_payload_digest != abi.foundation_payload_digest()
        || genetic.persistent_address_map_digest != resident.phenotype.persistent_address_map().digest()
        || genetic.language_codebook_id != language.id()
        || genetic.language_codebook_digest != language.canonical_digest()
    {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!(
                "existing lineage birth target conflicts for source run {source_run_id}, organism {}",
                organism_id.raw()
            ),
        });
    }
    Ok(())
}

fn archive_birth_into_library(
    lineage_library: &mut LineageLibrary,
    source_run_id: &str,
    organism_id: OrganismId,
    birth_tick: Tick,
    sensor_profile: SensorProfile,
    resident: &ResidentCognition,
) -> Result<Blake3Digest, GameAppShellError> {
    if resident.phenotype.sensor_profile() != sensor_profile {
        return Err(ScaffoldContractError::SensorProfileMismatch.into());
    }
    if let Some(existing_digest) = lineage_library.latest_manifest_for(source_run_id, organism_id)? {
        let manifest = lineage_library.load_manifest(existing_digest)?;
        if manifest.genetic.source_run_id != source_run_id {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        validate_archived_birth(lineage_library, &manifest, organism_id, birth_tick, sensor_profile, resident)?;
        return Ok(existing_digest);
    }

    let foundation_asset_bytes = archive_foundation_asset_bytes(resident)?;
    Ok(lineage_library.archive_birth(GeneticArchiveInput {
        source_run_id,
        organism_id,
        birth_tick,
        genome: &resident.genome,
        phenotype: &resident.phenotype,
        foundation_asset_bytes: foundation_asset_bytes.as_deref(),
    })?)
}

fn archive_foundation_asset_bytes(resident: &ResidentCognition) -> Result<Option<Vec<u8>>, GameAppShellError> {
    if let Some(asset) = resident.compiler_inputs.n2048_candidate_asset() {
        asset.validate_against(&resident.phenotype)?;
        return Ok(Some(asset.encode_canonical()?));
    }
    if let Some(recipe) = resident.phenotype.foundation_abi().n2048_experimental_graph() {
        let asset = recipe.asset()?.ok_or(ScaffoldContractError::PhenotypeCompile)?;
        asset.validate_against(&resident.phenotype)?;
        return Ok(Some(asset.encode_canonical()?));
    }
    if let alife_core::FoundationAbiSelection::Nano512ActionCreditCandidateV2(candidate) =
        resident.phenotype.foundation_abi()
    {
        let foundation = candidate.asset()?;
        foundation.validate_against(&resident.phenotype)?;
        return Ok(Some(foundation.encode_canonical()?));
    }
    if let alife_core::FoundationAbiSelection::Nano512ReadoutCandidateV1(candidate) =
        resident.phenotype.foundation_abi()
    {
        let foundation = candidate.asset()?;
        foundation.validate_against(&resident.phenotype)?;
        return Ok(Some(foundation.encode_canonical()?));
    }
    let Some(expected_digest) = resident.phenotype.foundation_abi().foundation_payload_digest() else {
        return Ok(None);
    };
    let sensor_profile = resident.phenotype.sensor_profile();
    let foundation = match resident.phenotype.brain_class_id() {
        id if id == BrainCapacityClass::N512_ID => {
            alife_core::FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?
        }
        id if id == BrainCapacityClass::N2048_ID => {
            alife_core::FoundationWeightAsset::builtin_n2048_v1(sensor_profile)?
        }
        _ => return Err(ScaffoldContractError::UnsupportedProductionBrainClass.into()),
    };
    if foundation.digest() != expected_digest {
        return Err(ScaffoldContractError::PhenotypeCompile.into());
    }
    Ok(Some(foundation.encode_canonical()?))
}

fn validate_restore_checkpoint_coverage(
    world: &HeadlessWorld,
    checkpoint_ids: &BTreeSet<u64>,
) -> Result<(), ScaffoldContractError> {
    for (id, _) in world.organism_entity_ids() {
        if world.organism_registry().get(id).is_none() {
            continue; // External embodied actors have no neural checkpoint.
        }
        if checkpoint_ids.contains(&id.raw()) {
            continue;
        }
        let record = world.organism_registry().get(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        // A new body may precede its first brain admission/checkpoint.
        if record.birth_tick() != world.tick()
            || record.biochemistry().development.age_ticks != Tick::ZERO
            || *record.cognitive_work() != CognitiveWorkReceipt::zero()
            || record.sleep_cycle_id() != 0
        {
            return Err(ScaffoldContractError::MissingPhaseData);
        }
    }
    Ok(())
}

fn cognitive_work_receipt(
    context: &CognitiveContextFrame,
    memory: &MemoryRecallReceipt,
    neural_work: &BrainWorkCounters,
    v11_work: &GpuV11WorkReceipt,
    prediction_ops: u64,
    grip_sensing_work: u64,
) -> Result<CognitiveWorkReceipt, ScaffoldContractError> {
    let memory_ops = u64::from(memory.exact_bucket_reads)
        .saturating_add(u64::from(memory.neighbor_bucket_reads))
        .saturating_add(u64::from(memory.similarity_evaluations))
        .saturating_add(memory.execution_evidence_work);
    cognitive_work_receipt_from_subsystems(
        neural_work,
        v11_work,
        context
            .attention
            .budget_receipt
            .work_units
            .checked_add(grip_sensing_work)
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?,
        memory_ops,
        context.concept.active_concepts.len() as u64,
        context.gap.active_gaps.len() as u64,
        prediction_ops,
        0,
        1,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn cognitive_work_receipt_from_subsystems(
    neural_work: &BrainWorkCounters,
    v11_work: &GpuV11WorkReceipt,
    focal_target_ops: u64,
    memory_ops: u64,
    concept_ops: u64,
    gap_ops: u64,
    prediction_ops: u64,
    replay_ops: u64,
    learning_ops: u64,
    sleep_ops: u64,
) -> Result<CognitiveWorkReceipt, ScaffoldContractError> {
    CognitiveWorkCounters::new(
        neural_work.neuron_updates,
        neural_work.synapse_ops,
        v11_work.cognitive.dendritic_ops,
        focal_target_ops,
        memory_ops,
        concept_ops,
        gap_ops,
        prediction_ops,
        replay_ops,
        v11_work.cognitive.structural_ops,
        learning_ops,
        sleep_ops,
    )?
    .into_receipt()
}

fn sleep_cognitive_work_receipt(sleep_work: &SleepWorkReceipt) -> Result<CognitiveWorkReceipt, ScaffoldContractError> {
    CognitiveWorkCounters::new(
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        u64::from(sleep_work.predictor_update_count),
        u64::from(sleep_work.replay_event_count).saturating_add(u64::from(sleep_work.replay_eligibility_sample_count)),
        0,
        0,
        sleep_work.work_units,
    )?
    .into_receipt()
}

fn apply_cognitive_work_cost(
    world: &mut HeadlessWorld,
    organism_id: OrganismId,
    receipt: CognitiveWorkReceipt,
    policy: CognitiveWorkCostPolicy,
) -> Result<(), GameAppShellError> {
    let record = record_with_cognitive_work_cost(world, organism_id, receipt, policy)?;
    world.replace_organism_record_exact(record)?;
    Ok(())
}

fn record_with_cognitive_work_cost(
    world: &HeadlessWorld,
    organism_id: OrganismId,
    receipt: CognitiveWorkReceipt,
    policy: CognitiveWorkCostPolicy,
) -> Result<WorldOrganismRecord, GameAppShellError> {
    let mut record =
        world.organism_registry().get(organism_id).cloned().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    record
        .account_cognitive_work(receipt, policy)
        .map_err(|error| GameAppShellError::InvalidProductionFrontend { message: error.to_string() })?;
    Ok(record)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorldMutationRollback {
    #[cfg(all(test, feature = "gpu-tests"))]
    Local,
    EnclosingStagedTick,
}

#[expect(
    clippy::large_enum_variant,
    reason = "One stack-local selector per tick avoids a heap allocation on every multi-creature motor batch"
)]
enum MotorSealWorld<'a> {
    Single(&'a mut HeadlessWorld),
    Batch(alife_world::HeadlessMotorBatch<'a>),
}

impl std::ops::Deref for MotorSealWorld<'_> {
    type Target = HeadlessWorld;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Single(world) => world,
            Self::Batch(world) => world,
        }
    }
}

#[cfg(feature = "hot-weight-workbench")]
fn seal_prepared_selection_core(
    world: &mut HeadlessWorld,
    residents: &mut BTreeMap<u64, ResidentCognition>,
    sealed_patch_count: usize,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
    schedule_sleep: bool,
    rollback: WorldMutationRollback,
    prepared: PreparedSealInput,
) -> Result<SealedWorldSelection, GameAppShellError> {
    seal_selection_in_world(
        &mut MotorSealWorld::Single(world),
        residents,
        sealed_patch_count,
        cognitive_work_cost_policy,
        schedule_sleep,
        rollback,
        prepared,
    )
}

fn seal_selection_in_world(
    world: &mut MotorSealWorld<'_>,
    residents: &mut BTreeMap<u64, ResidentCognition>,
    sealed_patch_count: usize,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
    schedule_sleep: bool,
    rollback: WorldMutationRollback,
    prepared: PreparedSealInput,
) -> Result<SealedWorldSelection, GameAppShellError> {
    let PreparedSealInput {
        organism_id,
        world_entity_id,
        frame,
        memory,
        social_recognition,
        sequence_id,
        outcome_tick,
        cognitive_context,
        cognitive_context_digest,
        work,
        v11_work,
        pre_action,
        decision,
        motor_bundle,
        frozen_prediction,
    } = prepared;
    let resident = residents.get_mut(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    if resident.next_sequence != sequence_id.raw() {
        return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
    }
    let source_state = grounded_semantic_state_from_frame(&frame, &resident.predictor)?;
    let motor_condition = JointMotorCondition::from_validated_bundle(&motor_bundle)?;
    let neural_evidence = decision.neural_evidence()?;
    // Regional arousal requires a regional activity sample. A winning action
    // can have an arbitrarily large logit even during routine movement.
    let mut emissions = vec![
        NeuralEmission::new(
            NeuralEmissionClass::MotorCommitment,
            decision.confidence.raw(),
            decision.confidence.raw(),
        )?,
        NeuralEmission::new(NeuralEmissionClass::ExecutiveSustain, decision.confidence.raw(), 1.0)?,
    ];
    // Recognition is frozen personal recall of a currently attended creature.
    // The GPU can choose another action; contact remains a separate body event.
    emissions.extend(social_recognition);
    let neural_emission = NeuralEmissionFrame::new(frame.tick(), neural_evidence.dispatch_generation, emissions)?;
    let object_novelty = motor_bundle
        .channels
        .iter()
        .filter_map(|c| c.target.and_then(|t| t.entity))
        .filter_map(|entity| {
            let key = world.entity(entity)?.tracking_provenance.canonical_key();
            let tracked = world.tracked_objects().records_for(organism_id)?.find(|r| r.tracking_key == key)?;
            cognitive_context
                .peripheral
                .summaries
                .iter()
                .find(|r| r.identity == alife_core::StableFocusIdentity::TrackedObject(tracked.tracked_object_id))
                .map(|r| (entity, r.salience.novelty.raw()))
        })
        .collect::<Vec<_>>();
    let motor_result = match (&mut *world, rollback) {
        #[cfg(all(test, feature = "gpu-tests"))]
        (MotorSealWorld::Single(world), WorldMutationRollback::Local) => {
            let before = (**world).clone();
            let result = world.apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
                &motor_bundle,
                world_entity_id,
                &neural_emission,
                frame.sensory().channels.novelty_signal.raw(),
                &object_novelty,
            );
            if result.is_err() {
                **world = before
            }
            result
        }
        (MotorSealWorld::Single(world), WorldMutationRollback::EnclosingStagedTick) => world
            .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
                &motor_bundle,
                world_entity_id,
                &neural_emission,
                frame.sensory().channels.novelty_signal.raw(),
                &object_novelty,
            ),
        (MotorSealWorld::Batch(world), _) => world.apply_with_perceived_novelty_deferred_digest(
            &motor_bundle,
            world_entity_id,
            &neural_emission,
            frame.sensory().channels.novelty_signal.raw(),
            &object_novelty,
        ),
    };
    let motor_receipt = motor_result.map_err(|error| match error {
        alife_world::HeadlessMotorTransactionError::Contract(error) => GameAppShellError::Core(error),
        alife_world::HeadlessMotorTransactionError::UnsupportedChannel(_) => {
            GameAppShellError::Core(ScaffoldContractError::InvalidActionDecision)
        }
    })?;
    let physical = motor_receipt.joint.execution;
    let succeeded = alife_core::experience::representative_joint_succeeded(
        &decision.selected_action,
        &motor_receipt.joint,
        motor_receipt.succeeded,
    );
    // Both collections are bounded by the validated MAX_MOTOR_CHANNELS contract.
    // Capture existing CPU-side receipts only; this never adds a GPU readback.
    let motor_execution = crate::LiveMotorExecutionTrace {
        requested_channels: motor_receipt.bundle.channels.clone(),
        channel_receipts: motor_receipt.channel_receipts,
    };
    let target_state = grounded_successor_state(
        world,
        world_entity_id,
        &motor_receipt.biology_after,
        frame.sensor_profile(),
        &resident.predictor,
    )?;
    let prediction_target = PredictionTargetReceipt::for_successor(
        organism_id,
        sequence_id,
        decision.selected_action.action_id,
        frame.tick(),
        frame.frame_digest().0,
        source_state,
        motor_condition,
        target_state,
    )?;
    let prediction_update = match frozen_prediction {
        Some(forecast) => resident.predictor.observe_frozen(&prediction_target, &forecast)?,
        None => resident.predictor.observe(&prediction_target)?,
    };
    let (prediction_view, grounded_prediction_error) = alife_runtime::canonical_preparation::build_prediction_evidence(
        &cognitive_context.prediction,
        &prediction_target,
        &prediction_update.error,
        prediction_update.prediction.category_coverage,
    )?;
    let continuation_work = cognitive_context.cognitive_projection.as_ref().map_or(0, |projection| {
        projection
            .candidates
            .iter()
            .filter_map(|candidate| candidate.continuation.as_ref())
            .map(|next| next.prediction.predicted_successor.len() as u64)
            .sum::<u64>()
    });
    let cognitive_work = cognitive_work_receipt(
        &cognitive_context,
        &memory,
        &work.counters,
        &v11_work,
        (prediction_update.error.len() as u64).saturating_add(continuation_work),
        frame.grip_proprioception().map_or(0, |r| r.work_units()),
    )?;
    resident.last_selected_motor_bundle = Some(std::sync::Arc::new(motor_bundle.clone()));
    resident.last_cognitive_work = cognitive_work;
    let combined_prediction_error = grounded_prediction_error;
    match &mut *world {
        MotorSealWorld::Batch(batch) => {
            batch
                .commit_cognitive_work_and_prediction_pulse(
                    organism_id,
                    cognitive_work,
                    cognitive_work_cost_policy,
                    sequence_id,
                    neural_evidence.dispatch_generation,
                    combined_prediction_error,
                    1.0,
                )
                .map_err(|error| GameAppShellError::InvalidProductionFrontend { message: error.to_string() })?;
        }
        MotorSealWorld::Single(single) => {
            let mut record =
                record_with_cognitive_work_cost(single, organism_id, cognitive_work, cognitive_work_cost_policy)?;
            // The outcome error becomes chemistry on the next biology transition.
            // Stage it before the measured receipt so its exact post-state remains
            // world-authoritative. The enclosing tick also rolls back this pulse.
            record
                .stage_prediction_residual_pulse(
                    sequence_id,
                    neural_evidence.dispatch_generation,
                    combined_prediction_error,
                    1.0,
                )
                .map_err(|error| GameAppShellError::InvalidProductionFrontend { message: error.to_string() })?;
            single.replace_organism_record_exact(record)?;
        }
    }
    let biology_after = *world
        .organism_registry()
        .get(organism_id)
        .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
        .biochemistry();
    let physiology = alife_core::MeasuredPhysiologyTransition::new(motor_receipt.biology_before, biology_after)?;
    let mut outcome = PostActionOutcome::new(
        organism_id,
        sequence_id,
        outcome_tick,
        succeeded,
        physical,
        physiology.homeostatic_delta,
        SignedValence::ZERO,
        NormalizedScalar::new(if succeeded { 0.0 } else { 1.0 })?,
        NormalizedScalar::new(physiology.aversive_harm())?,
        physiology.energy_delta,
        NormalizedScalar::new(combined_prediction_error)?,
    )?
    .with_measured_physiology(physiology)?;
    outcome.contradiction_observed = !succeeded;
    outcome = outcome.with_v12_joint(motor_receipt.joint, cognitive_work)?;
    let selected_action_kind = decision.selected_action.kind;
    let selected_action_id = decision.selected_action.action_id;
    let target_entity = decision.selected_action.target_entity;
    let patch = ExperiencePatch::new_v12_with_decision_validated(
        pre_action,
        decision,
        motor_bundle,
        outcome,
        prediction_target,
        cognitive_work,
        cognitive_context,
        cognitive_context_digest,
    )?;
    resident.last_cognitive_context = Some(StoredCognitiveContext::from_sealed_patch(patch.clone(), prediction_view));
    resident.language_grounding.observe_sealed_runtime(&patch)?;
    resident.next_sequence = resident.next_sequence.checked_add(1).ok_or(ScaffoldContractError::InvalidId)?;
    let mut causal_stages = Vec::with_capacity(8);
    if schedule_sleep {
        causal_stages.extend([LiveBrainCausalStage::EvaluateSleep, LiveBrainCausalStage::AdvanceSleep]);
    }
    causal_stages.extend([
        LiveBrainCausalStage::GatherSensory,
        LiveBrainCausalStage::RecallMemory,
        LiveBrainCausalStage::GpuBrainTick,
        LiveBrainCausalStage::ExecuteAction,
        LiveBrainCausalStage::MeasureOutcome,
        LiveBrainCausalStage::SealPatch,
    ]);
    let summary = LiveBrainTickSummary {
        schema: G03_LIVE_BRAIN_LOOP_SCHEMA,
        schema_version: G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
        organism_id,
        tick_before: frame.tick(),
        tick_after: outcome_tick,
        world_tick_before: frame.tick(),
        world_tick_after: outcome_tick,
        status: BrainTickStatus::Normal,
        selected_action_kind: Some(selected_action_kind),
        selected_action_id: Some(selected_action_id),
        target_entity,
        patch_sealed: true,
        patch_sequence_id: Some(sequence_id.raw()),
        patch_success: Some(patch.outcome().success),
        physical_contact: Some(patch.outcome().physical.contact),
        action_failure: None,
        motor_execution: Some(motor_execution),
        sealed_patch_count: sealed_patch_count.saturating_add(1),
        packed_record_count: 0,
        memory_updates: 0,
        topology_updates: 0,
        learning_updates: 0,
        invalid_or_rejected_action_count: u32::from(!succeeded),
        last_diagnostic: None,
        causal_stages,
    };
    Ok(SealedWorldSelection { summary, patch })
}

impl Drop for GpuLiveBrainRuntime {
    fn drop(&mut self) {
        if self.flush_sleep_journal_publication_blocking().is_err() {
            self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
        }
        self.exact_checkpoint_work.join_worker_on_shutdown();
    }
}

impl GpuLiveBrainRuntime {
    fn uses_audited_cognition(&self) -> bool {
        #[cfg(feature = "foundation-training")]
        {
            self.audited_cognition || self.training.sampling.is_some()
        }
        #[cfg(not(feature = "foundation-training"))]
        {
            self.audited_cognition
        }
    }

    /// Creates an ephemeral restore target on the live session's exact GPU
    /// context without exposing adapter selection to the caller.
    pub fn new_staging_like_live(&self) -> Result<GpuClosedLoopBackend, ScaffoldContractError> {
        self.backend.ensure_neural_actions_available()?;
        self.backend.backend().new_staging_like_live()
    }

    pub fn from_p34_launch(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
    ) -> Result<Self, GameAppShellError> {
        let config = RuntimeConfig::from_json_file(&launch.config_path)?;
        Self::from_validated_launch_config(backend, launch, &config)
    }

    /// A resumed world supplies its own configuration, not the scenario template's
    /// seed. The same durable manifest, asset, policy and seed checks apply.
    pub(crate) fn from_validated_launch_config(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
    ) -> Result<Self, GameAppShellError> {
        Self::from_validated_launch_config_at(backend, launch, config, None)
    }

    pub(crate) fn from_validated_launch_config_at(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> Result<Self, GameAppShellError> {
        config.validate()?;
        let manifest = AssetManifest::from_json_file(&launch.asset_manifest_path)?;
        manifest.validate_with_root(&launch.asset_root)?;
        let (durable_manifest, loaded_save) =
            GpuDurableSaveManifest::open_loaded(&launch.save_path, &launch.asset_root)?;
        Self::from_loaded_save_after_manifest_check(backend, launch, config, durable_manifest, loaded_save, expected)
    }

    #[cfg(feature = "bevy-app")]
    pub(crate) fn from_validated_loaded_save_at(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
        durable_manifest: GpuDurableSaveManifest,
        loaded_save: GpuLoadedSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> Result<Self, GameAppShellError> {
        config.validate()?;
        let manifest = AssetManifest::from_json_file(&launch.asset_manifest_path)?;
        manifest.validate_with_root(&launch.asset_root)?;
        let canonical_save = std::fs::canonicalize(&launch.save_path)?;
        let canonical_asset_root = std::fs::canonicalize(&launch.asset_root)?;
        if durable_manifest.save_path() != canonical_save.as_path()
            || durable_manifest.asset_root() != canonical_asset_root.as_path()
        {
            return Err(GameAppShellError::InvalidGraphicalLaunch {
                message: "loaded durable save manifest does not match launch save path and asset root",
            });
        }
        Self::from_loaded_save_after_manifest_check(backend, launch, config, durable_manifest, loaded_save, expected)
    }

    fn from_loaded_save_after_manifest_check(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
        durable_manifest: GpuDurableSaveManifest,
        loaded_save: GpuLoadedSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> Result<Self, GameAppShellError> {
        Self::verify_load_generation(&loaded_save, expected)?;
        // open_loaded has already validated this exact generation under the
        // canonical asset root, including direct file loading.
        let save = &loaded_save.save;
        if launch.brain_policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
            || config.brain_policy.policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
            || save.config.brain_policy.policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
            || config.deterministic_seed != save.deterministic_seed
        {
            return Err(GameAppShellError::InvalidGraphicalLaunch {
                message: "GPU neural runtime requires matching persisted neural policy and seed",
            });
        }
        let (seed, class) = (save.deterministic_seed, save.config.brain_class);
        Self::restore_loaded_save(backend, durable_manifest, loaded_save, seed, class)
    }

    #[cfg(feature = "bevy-app")]
    pub(crate) fn published_save_for_path(&self, save_path: &Path) -> Option<&PortableSaveFile> {
        let durability = self.checkpoint_durability.as_ref()?;
        let matches = durability.durable_manifest.save_path() == save_path
            || std::fs::canonicalize(save_path)
                .ok()
                .is_some_and(|canonical| canonical == durability.durable_manifest.save_path());
        matches.then_some(&durability.published.save)
    }

    fn restore_loaded_save(
        backend: GpuClosedLoopBackend,
        durable_manifest: GpuDurableSaveManifest,
        loaded_save: GpuLoadedSaveManifest,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
    ) -> Result<Self, GameAppShellError> {
        Self::restore_loaded_save_with_options(
            backend,
            durable_manifest,
            loaded_save,
            deterministic_seed,
            brain_class,
            GpuLiveRuntimeConstructionOptions::production(),
        )
    }

    fn restore_loaded_save_with_options(
        backend: GpuClosedLoopBackend,
        mut durable_manifest: GpuDurableSaveManifest,
        loaded_save: GpuLoadedSaveManifest,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        options: GpuLiveRuntimeConstructionOptions,
    ) -> Result<Self, GameAppShellError> {
        let _ = durable_manifest.try_claim_owned_reclamation();
        let save = &loaded_save.save;
        if save.config.deterministic_seed != save.deterministic_seed {
            return Err(GameAppShellError::InvalidGraphicalLaunch {
                message: "GPU neural runtime requires matching persisted configuration and save seed",
            });
        }
        validate_replacement_policy(
            save.config.brain_policy.policy,
            save.deterministic_seed,
            save.config.brain_class,
            deterministic_seed,
            brain_class,
        )?;
        let rollback_journal = durable_manifest.load_sleep_transaction_journal(&loaded_save)?;
        let mut world = save.restore_headless_world()?;
        // An older playable save can carry the parents' sex and coat only in
        // its creature summaries. Import them on admission to live play.
        for saved in &save.creatures {
            if let Some(record) =
                world.organism_registry().get(saved.organism_id).filter(|record| record.birth_appearance().is_none())
            {
                world.replace_organism_record_exact(record.clone().with_missing_birth_appearance(saved.appearance))?;
            }
        }
        let store = GpuCheckpointAssetStore::new(durable_manifest.asset_root().to_path_buf())?;
        let checkpoints = save.creatures.iter().filter_map(|creature| creature.gpu_brain.clone()).collect::<Vec<_>>();
        let requires_checkpoint_reconciliation = restore_reconciliation::population_requires_reconciliation(
            save.creatures.len(),
            checkpoints.iter().map(|state| restore_reconciliation::CheckpointShape {
                pending_eligibility: state.pending_eligibility.is_some(),
                pending_transaction: state.pending_experience_transaction.is_some(),
                retained_credit: state.memory.retained_learning.is_some(),
            }),
        );
        let mut runtime = Self::restore_with_checkpoint_options(
            backend,
            world,
            deterministic_seed,
            brain_class,
            &store,
            &save.assets,
            &checkpoints,
            options,
        )?;
        for creature in &save.creatures {
            if !runtime.residents.contains_key(&creature.organism_id.raw()) {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            if creature.brain_class != brain_class {
                return Err(ScaffoldContractError::PhenotypeCompile.into());
            }
        }
        runtime.canonical_save_id = Some(save.save_id.clone());
        runtime.appearances.seed_saved(&save.creatures)?;
        runtime.checkpoint_durability = Some(GpuLiveCheckpointDurability {
            store,
            durable_manifest,
            published: loaded_save,
            sleep_journal_entry_count: rollback_journal.entries.len(),
            pending_restore: restore_reconciliation::PendingRestore {
                rolled_back_journal: (!rollback_journal.entries.is_empty()).then_some(rollback_journal.journal_digest),
                requires_exact_checkpoint: requires_checkpoint_reconciliation,
            },
            legacy_journal_source: None,
        });
        let durable_reference =
            runtime.checkpoint_durability.as_ref().expect("durability was just installed").durable_reference()?;
        runtime.backend.note_durable_checkpoint(durable_reference)?;
        // The caller may still reject this candidate (for example, missing
        // indexed lineage). Neither restore nor a paused drain may consume the
        // running world's durable generation or its rollback evidence.
        runtime.admit_restored_durable_completed_recommit(rollback_journal)?;
        // Only an ordinary tick may commit sleep. A menu drain can release
        // the writer and keep the validated permit until that tick.
        Ok(runtime)
    }

    fn admit_restored_durable_completed_recommit(
        &mut self,
        rollback_journal: GpuSleepTransactionJournalV2,
    ) -> Result<(), GameAppShellError> {
        rollback_journal.validate()?;
        let promotion_entries = rollback_journal
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    (entry.source.consolidation, entry.target.consolidation),
                    (ConsolidationState::Completed { .. }, ConsolidationState::Committed { .. })
                )
            })
            .collect::<Vec<_>>();
        let durability = self.checkpoint_durability.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
        if rollback_journal.exact_base_manifest_digest != durability.published.exact_save_anchor_digest()?.0
            || rollback_journal.exact_base_checkpoint_tick != durability.published.save.world.tick
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let completed = durability
            .published
            .save
            .creatures
            .iter()
            .filter_map(|creature| {
                let exact_brain = creature.gpu_brain.as_ref()?;
                matches!(exact_brain.sleep.consolidation, ConsolidationState::Completed { .. })
                    .then_some((creature.organism_id, exact_brain))
            })
            .map(|(organism_id, exact_brain)| {
                Ok::<_, GameAppShellError>((
                    organism_id,
                    exact_brain.sleep,
                    exact_brain.promoted_completed_sleep_state()?.sleep,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if completed.is_empty() {
            return Ok(());
        }
        if promotion_entries.iter().any(|entry| !completed.iter().any(|(id, _, _)| *id == entry.organism_id)) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let mut captured_journal_authorities = BTreeMap::new();
        for (organism_id, exact_sleep, promoted_sleep) in completed {
            // load_sleep_transaction_journal already proves that the first
            // entry for each organism starts at the exact base and that every
            // later entry chains byte-for-byte. Select that base-adjacent edge
            // by its complete source state; never overwrite it with a later
            // cycle's Completed -> Committed edge.
            let mut base_adjacent = promotion_entries
                .iter()
                .filter(|entry| entry.organism_id == organism_id && entry.source == exact_sleep);
            if let Some(entry) = base_adjacent.next() {
                if exact_sleep != entry.source || promoted_sleep != entry.target {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                }
            }
            if base_adjacent.next().is_some() {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            let resident =
                self.residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            if resident.sleep_scheduler.state() != exact_sleep {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            let handle =
                self.handles.get(&organism_id.raw()).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let authority = capture_sleep_journal_neural_authority(&mut self.backend, handle)?;
            if captured_journal_authorities.insert(organism_id.raw(), authority).is_some() {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
        }
        let checkpoint_tick = durability.published.save.world.tick;
        let expected_base_digest = durability.published.digest.as_str().to_string();
        let transaction_id =
            self.exact_checkpoint_coordinator.admit_durable_recommit(checkpoint_tick, expected_base_digest)?;
        self.backend.reserve_restored_recommit_generation(transaction_id)?;
        self.exact_checkpoint_transaction_started_at = self.performance_measurement_enabled.then(Instant::now);
        self.performance_metrics.exact_checkpoint_transactions_started =
            self.performance_metrics.exact_checkpoint_transactions_started.saturating_add(1);
        let durability = self.checkpoint_durability.take().expect("durability was validated before recommit admission");
        let published = durability.published.clone();
        let worker = spawn_exact_population_checkpoint_recommit_worker(durability);
        self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal {
            permit: DurableCompletedCheckpointPermitV1::Restored(RestoredDurableCompletedPermitV1 {
                transaction_id,
                checkpoint_tick,
                published,
                rollback_journal,
                captured_journal_authorities,
            }),
            worker,
        };
        Ok(())
    }

    /// Stages a complete durable save in a separate GPU backend, then commits
    /// the replacement only after the world, residents, sidecars, and save
    /// boundary all validate. The caller owns creation and adapter selection
    /// for the staging backend.
    pub fn replace_from_durable_save(
        &mut self,
        backend: GpuClosedLoopBackend,
        durable_manifest: GpuDurableSaveManifest,
    ) -> Result<(), GameAppShellError> {
        self.replace_from_durable_save_at(backend, durable_manifest, None)
    }

    pub(crate) fn verify_load_generation(
        loaded: &GpuLoadedSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> Result<(), GameAppShellError> {
        // The full digest also binds the journal authority. Tick, seed and
        // save-content digest alone cannot identify a paused edit or journal change.
        if expected.is_some_and(|digest| *digest != loaded.digest) {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "The saved world changed during load. Select it again.".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn replace_from_durable_save_at(
        &mut self,
        backend: GpuClosedLoopBackend,
        durable_manifest: GpuDurableSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> Result<(), GameAppShellError> {
        self.flush_sleep_journal_publication_blocking()?;
        let loaded_save = durable_manifest.load()?;
        Self::verify_load_generation(&loaded_save, expected)?;
        let deterministic_seed = self.deterministic_seed;
        let brain_class = self.brain_class;
        let homeostatic_parameters = self.homeostatic_parameters;
        let cognitive_work_cost_policy = self.cognitive_work_cost_policy;
        let schedule_sleep = self.schedule_sleep;
        let observe_sidecars = self.observe_sidecars;
        let retain_sealed_patch_history = self.retain_sealed_patch_history;
        let archive_learned_capture_policy = self.archive_learned_capture_policy;
        let staged = Self::restore_loaded_save(backend, durable_manifest, loaded_save, deterministic_seed, brain_class)
            .and_then(|mut candidate| {
                candidate.homeostatic_parameters = homeostatic_parameters;
                candidate.cognitive_work_cost_policy = cognitive_work_cost_policy;
                candidate.schedule_sleep = schedule_sleep;
                candidate.observe_sidecars = observe_sidecars;
                candidate.retain_sealed_patch_history = retain_sealed_patch_history;
                candidate.archive_learned_capture_policy = archive_learned_capture_policy;
                if let Some(library) = self.lineage_library.as_mut() {
                    candidate.restore_lineage_bindings(library)?;
                }
                Ok(candidate)
            });

        let candidate = staged?;
        let lineage_library = self.lineage_library.take();
        let old_runtime = std::mem::replace(self, candidate);
        // Drop the replaced runtime first so its exclusive owned-store lock is
        // released before the replacement claims reclamation ownership.
        drop(old_runtime);
        self.lineage_library = lineage_library;
        self.activate_owned_checkpoint_reclamation();
        Ok(())
    }

    pub(super) fn activate_owned_checkpoint_reclamation(&mut self) {
        if let Some(durability) = self.checkpoint_durability.as_mut() {
            if !durability.durable_manifest.is_owned_reclamation_active() {
                let _ = durability.durable_manifest.try_claim_owned_reclamation();
            }
        }
    }

    pub fn is_owned_checkpoint_reclamation_active(&self) -> bool {
        self.checkpoint_durability
            .as_ref()
            .is_some_and(|durability| durability.durable_manifest.is_owned_reclamation_active())
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    fn build_live_agent_reset_request(
        &self,
        intent: LiveAgentResetIntent,
    ) -> Result<CuratedFounderResetRequest, CuratedFounderResetRuntimeError> {
        let durability =
            self.checkpoint_durability.as_ref().ok_or(CuratedFounderResetRuntimeError::MissingDurability)?;
        let source_run_identity =
            self.lineage_run_id.clone().ok_or(CuratedFounderResetRuntimeError::MissingLineageRunId)?;
        let target_population = u32::try_from(intent.final_agents.len()).map_err(|_| {
            CuratedFounderResetRuntimeError::Plan(CuratedFounderResetError::AgentCountMismatch {
                expected: u32::MAX,
                actual: intent.final_agents.len(),
            })
        })?;
        let foundation_asset = FoundationWeightAsset::builtin_nano512_v1(self.sensor_profile)
            .map_err(|_| CuratedFounderResetRuntimeError::Plan(CuratedFounderResetError::FoundationMismatch))?;
        let foundation_manifest = foundation_asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            foundation_manifest.foundation_id().raw(),
            foundation_manifest.foundation_version().raw() as u16,
            foundation_manifest.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .map_err(|_| CuratedFounderResetRuntimeError::Plan(CuratedFounderResetError::FoundationMismatch))?;
        let save = &durability.published.save;
        Ok(CuratedFounderResetRequest {
            policy_label: Some(CURATED_FOUNDER_RESET_POLICY.to_string()),
            source_save_identity: save.save_id.clone(),
            source_save_label: format!("durable-save:{}", save.save_id),
            source_save_seed: save.deterministic_seed,
            world_seed: save.world.seed,
            restored_tick: save.world.tick,
            target_population,
            sensor_profile: self.sensor_profile,
            foundation,
            foundation_content_digest: foundation_asset.digest(),
            source_run_identity,
            final_agents: intent.final_agents,
        })
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    pub(crate) fn attempt_live_agent_reset(
        &mut self,
        intent: LiveAgentResetIntent,
    ) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
        let request = self.build_live_agent_reset_request(intent)?;
        self.attempt_curated_founder_reset(request)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    pub(crate) fn attempt_curated_founder_reset(
        &mut self,
        request: CuratedFounderResetRequest,
    ) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
        let result = attempt_curated_founder_reset_with_owned_authorities(
            &mut self.checkpoint_durability,
            &mut self.lineage_library,
            self.lineage_run_id.as_deref(),
            &mut self.world,
            &mut self.retained_curated_founder_operation,
            &mut self.retained_curated_founder_gpu_residency_plan,
            Some(request),
        )?;
        self.note_curated_founder_durable_checkpoint(&result)?;
        if self
            .retained_curated_founder_gpu_residency_plan
            .as_ref()
            .is_some_and(|plan| matches!(plan.state, CuratedFounderGpuResidencyState::Pending))
        {
            let receipt = self.commit_retained_curated_founder_gpu_residency(Some(&result))?;
            self.retained_curated_founder_gpu_residency_receipt = Some(receipt);
            self.curated_first_tick_pending = true;
        }
        Ok(result)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    pub(crate) fn retry_curated_founder_reset(
        &mut self,
    ) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
        let result = attempt_curated_founder_reset_with_owned_authorities(
            &mut self.checkpoint_durability,
            &mut self.lineage_library,
            self.lineage_run_id.as_deref(),
            &mut self.world,
            &mut self.retained_curated_founder_operation,
            &mut self.retained_curated_founder_gpu_residency_plan,
            None,
        )?;
        self.note_curated_founder_durable_checkpoint(&result)?;
        if self
            .retained_curated_founder_gpu_residency_plan
            .as_ref()
            .is_some_and(|plan| matches!(plan.state, CuratedFounderGpuResidencyState::Pending))
        {
            let receipt = self.commit_retained_curated_founder_gpu_residency(Some(&result))?;
            self.retained_curated_founder_gpu_residency_receipt = Some(receipt);
            self.curated_first_tick_pending = true;
        }
        Ok(result)
    }

    /// Publishes prepared resident and sidecar maps after GPU residency completes.
    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    pub(crate) fn commit_retained_curated_founder_gpu_residency(
        &mut self,
        publication: Option<&CuratedFounderResetAttempt>,
    ) -> Result<GpuCuratedResidencyReceipt, CuratedFounderResetRuntimeError> {
        let plan = self
            .retained_curated_founder_gpu_residency_plan
            .as_ref()
            .ok_or(CuratedFounderResetRuntimeError::NoRetainedOperation)?
            .clone();
        if !matches!(plan.state, CuratedFounderGpuResidencyState::Pending)
            || curated_founder_gpu_residency_plan_fingerprint(&plan) != plan.fingerprint
        {
            return Err(CuratedFounderResetRuntimeError::ResidencyPlanMismatch);
        }

        let mut candidate_residents = BTreeMap::new();
        let mut candidate_appearances = CreatureAppearanceCache::default();
        if let Some(durability) = &self.checkpoint_durability {
            candidate_appearances
                .seed_saved(&durability.published.save.creatures)
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
        }
        let mut candidate_memories = BTreeMap::new();
        let mut candidate_topologies = BTreeMap::new();
        let mut candidate_archive_birth_manifests = BTreeMap::new();
        let mut candidate_handle_keys = Vec::with_capacity(plan.entries.len());
        let mut ordered_entries = Vec::with_capacity(plan.entries.len());
        let profile_identity = SensorProfileIdentity {
            profile_id: self.sensor_profile.into(),
            profile_schema_version: 1,
            sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
        };
        for entry in &plan.entries {
            let record = self.world.organism_registry().get(entry.organism_id).ok_or(
                CuratedFounderResetRuntimeError::GpuResidencyPreSubmit {
                    error: ScaffoldContractError::BrainOwnershipMismatch,
                },
            )?;
            candidate_appearances
                .admit(record)
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
            entry
                .projection
                .validate()
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
            if entry.projection.sensor_profile() != self.sensor_profile {
                return Err(CuratedFounderResetRuntimeError::GpuResidencyPreSubmit {
                    error: ScaffoldContractError::SensorProfileMismatch,
                });
            }
            let phenotype = entry.projection.compiled_phenotype().clone();
            let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
            let compiler_inputs = entry
                .projection
                .compiler_inputs()
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
            let verified = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?;
            if verified != phenotype
                || verified.phenotype_hash() != entry.projection.receipt().phenotype_hash()
                || phenotype.foundation_abi().foundation_payload_digest()
                    != Some(entry.projection.foundation_asset_digest())
            {
                return Err(CuratedFounderResetRuntimeError::GpuResidencyPreSubmit {
                    error: ScaffoldContractError::PhenotypeCompile,
                });
            }
            let resident = ResidentCognition {
                neural_receptors: ResidentNeuralReceptors::compile(&phenotype)
                    .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                factorized_motor_channels: phenotype
                    .candidate_decoder()
                    .factorized_motor_channels(&phenotype)
                    .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?
                    .into(),
                phenotype: std::sync::Arc::new(phenotype.clone()),
                genome: std::sync::Arc::new(entry.projection.source_brain_genome().clone()),
                verified_source_phenotype: None,
                development: entry.projection.runtime_development_state().clone(),
                compiler_inputs: std::sync::Arc::new(compiler_inputs),
                legacy_nano512_compatibility_receipt: None,
                homeostasis: HomeostaticSnapshot::baseline(plan.world_tick),
                sleep_scheduler: GpuSleepScheduler::new(
                    sleep_consolidation_config_for(&phenotype)
                        .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                )
                .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                next_sequence: 1,
                language_grounding: LanguageGroundingLedger::default(),
                life_statistics: PassiveLifeStatistics::new(entry.organism_id, plan.world_tick)
                    .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                attention_hysteresis: alife_core::HysteresisState::default(),
                predictor: predictor_for_phenotype(&phenotype)
                    .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                approximate_cache: Default::default(),
                last_cognitive_context: None,
                last_selected_motor_bundle: None,
                last_cognitive_work: CognitiveWorkReceipt::zero(),
                last_sleep_work: None,
                last_structural_edit_receipts: Vec::new(),
                last_sleep_report: None,
            };
            let raw = entry.organism_id.raw();
            if candidate_residents.insert(raw, resident).is_some()
                || candidate_archive_birth_manifests.insert(raw, entry.archive_birth_manifest_digest).is_some()
            {
                return Err(CuratedFounderResetRuntimeError::GpuResidencyPreSubmit {
                    error: ScaffoldContractError::BrainOwnershipMismatch,
                });
            }
            candidate_handle_keys.push(raw);
            candidate_memories.insert(
                raw,
                Self::new_memory_sidecar(entry.organism_id, &candidate_residents[&raw].phenotype)
                    .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
            );
            candidate_topologies.insert(
                raw,
                std::sync::Arc::new(
                    TopologySidecar::new_profiled(entry.organism_id, profile_identity, TopologicalMapConfig::default())
                        .map_err(|error| CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error })?,
                ),
            );
            ordered_entries.push(GpuCuratedResidencyEntry {
                organism_id: entry.organism_id,
                opaque_target_identity: GpuCuratedResidencyTargetIdentity::new(entry.world_entity_id.raw()),
                phenotype,
                exact_phenotype_hash: entry.projection.receipt().phenotype_hash(),
                exact_foundation_hash: entry.projection.foundation_asset_digest(),
            });
        }
        let cohort = GpuCuratedResidencyCohort {
            expected_old_generation: self.backend.curated_residency_generation(),
            new_generation_fingerprint: plan.fingerprint,
            ordered_entries,
        };
        candidate_appearances.retain_organisms(&candidate_handle_keys.iter().copied().collect());
        let outcome = self.backend.replace_curated_cohort(&cohort);
        let receipt = match outcome {
            GpuCuratedResidencyOutcome::Committed(receipt) => receipt,
            GpuCuratedResidencyOutcome::PreSubmitFailure { error, .. } => {
                return Err(CuratedFounderResetRuntimeError::GpuResidencyPreSubmit { error });
            }
            GpuCuratedResidencyOutcome::Unknown { error, .. } => {
                if let Some(plan) = self.retained_curated_founder_gpu_residency_plan.as_mut() {
                    plan.state = CuratedFounderGpuResidencyState::Unknown;
                }
                return Err(CuratedFounderResetRuntimeError::GpuResidencyUnknown {
                    evidence: publication.map(CuratedFounderResetRuntimeEvidence::from_attempt),
                    error,
                });
            }
        };
        let candidate_handles = candidate_handle_keys
            .into_iter()
            .zip(receipt.ordered_residents.iter().map(|resident| resident.handle))
            .collect();
        self.handles = candidate_handles;
        self.residents = candidate_residents;
        self.appearances = candidate_appearances;
        self.memories = candidate_memories;
        self.topologies = candidate_topologies;
        self.retained_learning.clear();
        self.archive_birth_manifests = candidate_archive_birth_manifests;
        if let Some(plan) = self.retained_curated_founder_gpu_residency_plan.as_mut() {
            plan.state = CuratedFounderGpuResidencyState::Committed;
        }
        Ok(receipt)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    #[allow(clippy::result_large_err)]
    fn note_curated_founder_durable_checkpoint(
        &mut self,
        result: &CuratedFounderResetAttempt,
    ) -> Result<(), CuratedFounderResetRuntimeError> {
        if !matches!(
            result.publication_status(),
            CuratedFounderPublicationStatus::Published | CuratedFounderPublicationStatus::AlreadyApplied
        ) {
            return Ok(());
        }
        let durability =
            self.checkpoint_durability.as_ref().ok_or(CuratedFounderResetRuntimeError::MissingDurability)?;
        let durable_reference = match durability.durable_reference() {
            Ok(reference) => reference,
            Err(error) => {
                self.retained_curated_founder_operation = None;
                if let Some(plan) = self.retained_curated_founder_gpu_residency_plan.as_mut() {
                    plan.state = CuratedFounderGpuResidencyState::Unknown;
                }
                let mut evidence = CuratedFounderResetRuntimeEvidence::from_attempt(result);
                evidence.gpu_residency = CuratedFounderGpuResidencyState::Unknown;
                return Err(CuratedFounderResetRuntimeError::DurableCheckpointNotification { evidence, error });
            }
        };
        if let Err(error) = self.backend.note_durable_checkpoint(durable_reference) {
            self.retained_curated_founder_operation = None;
            if let Some(plan) = self.retained_curated_founder_gpu_residency_plan.as_mut() {
                plan.state = CuratedFounderGpuResidencyState::Unknown;
            }
            let mut evidence = CuratedFounderResetRuntimeEvidence::from_attempt(result);
            evidence.gpu_residency = CuratedFounderGpuResidencyState::Unknown;
            return Err(CuratedFounderResetRuntimeError::DurableCheckpointNotification {
                evidence,
                error: error.into(),
            });
        }
        Ok(())
    }

    pub fn new(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
    ) -> Result<Self, GameAppShellError> {
        Self::new_profiled(backend, world, deterministic_seed, brain_class, SensorProfile::PrivilegedAffordanceV1)
    }

    pub fn new_profiled(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
    ) -> Result<Self, GameAppShellError> {
        Self::new_profiled_with_parameters(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::production(),
        )
    }

    #[cfg(feature = "bevy-app")]
    #[doc(hidden)]
    pub fn run_curated_first_gpu_action_for_test(
        save_path: impl AsRef<std::path::Path>,
    ) -> Result<CuratedFirstGpuActionTestEvidence, GameAppShellError> {
        let invalid = |message: &str| GameAppShellError::InvalidProductionFrontend { message: message.to_string() };
        let save = PortableSaveFile::from_json_file(save_path.as_ref())?;
        let world = save.restore_headless_world()?;
        let backend = GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .map_err(|error| GameAppShellError::NeuralBackendUnavailable { message: error.to_string() })?;
        let mut runtime = Self::new_causal_acceptance_profiled(
            backend,
            world,
            save.deterministic_seed,
            save.config.brain_class,
            SensorProfile::PrivilegedAffordanceV1,
        )?;
        let bindings = runtime.world.organism_entity_ids();
        if bindings.len() < 2 {
            return Err(invalid("curated first-tick test seam requires two registered organisms"));
        }
        let foundation_asset = FoundationWeightAsset::builtin_nano512_v1(runtime.sensor_profile)
            .map_err(|error| invalid(&error.to_string()))?;
        let foundation_manifest = foundation_asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            foundation_manifest.foundation_id().raw(),
            foundation_manifest.foundation_version().raw() as u16,
            foundation_manifest.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .map_err(|error| invalid(&error.to_string()))?;
        let final_agents = bindings
            .iter()
            .take(2)
            .enumerate()
            .map(|(slot, (organism_id, world_entity_id))| CuratedFounderAgentInput {
                world_entity_id: *world_entity_id,
                organism_id: Some(*organism_id),
                final_population_slot: u32::try_from(slot).expect("the two-row test cohort fits in a population slot"),
                legacy_genome_id: None,
            })
            .collect::<Vec<_>>();
        let source_run_identity = format!("task-3.2b4c-test-seam:{}", save.save_id);
        let founder_plan = plan_curated_founder_reset(&CuratedFounderResetRequest {
            policy_label: Some(CURATED_FOUNDER_RESET_POLICY.to_string()),
            source_save_identity: save.save_id.clone(),
            source_save_label: format!("test-save:{}", save.save_id),
            source_save_seed: save.deterministic_seed,
            world_seed: save.world.seed,
            restored_tick: runtime.world.tick(),
            target_population: 2,
            sensor_profile: runtime.sensor_profile,
            foundation,
            foundation_content_digest: foundation_asset.digest(),
            source_run_identity: source_run_identity.clone(),
            final_agents,
        })
        .map_err(|error| invalid(&error.to_string()))?;
        let bundle = materialize_curated_founder_bundle(&founder_plan).map_err(|error| invalid(&error.to_string()))?;
        // Mirror durable staging. The CPU biology and the new GPU slots must
        // describe the very same founders when the first tick reconciles them.
        for entry in &bundle.entries {
            runtime.world.replace_organism_record_exact(
                WorldOrganismRecord::newborn(
                    entry.plan_entry.organism_id,
                    entry.plan_entry.world_entity_id,
                    entry.genome.clone(),
                    entry.phenotype.clone(),
                    founder_plan.restored_tick,
                )
                .map_err(|error| invalid(&error.to_string()))?,
            )?;
        }
        let mut plan = CuratedFounderGpuResidencyPlan {
            state: CuratedFounderGpuResidencyState::Pending,
            final_save_digest: format!("test-save-digest:{}", save.save_id),
            candidate_world_signature: runtime.world.canonical_signature_digest()?,
            world_seed: save.world.seed,
            world_tick: runtime.world.tick(),
            source_run_identity,
            entries: bundle
                .entries
                .into_iter()
                .map(|entry| {
                    let mut digest_bytes = [0; 32];
                    digest_bytes[..4].copy_from_slice(&entry.plan_entry.final_population_slot.to_le_bytes());
                    CuratedFounderGpuResidencyPlanEntry {
                        final_population_slot: entry.plan_entry.final_population_slot,
                        world_entity_id: entry.plan_entry.world_entity_id,
                        organism_id: entry.plan_entry.organism_id,
                        lineage_id: entry.plan_entry.lineage_id,
                        archive_birth_manifest_digest: Blake3Digest::from_bytes(digest_bytes),
                        projection: entry.projection,
                    }
                })
                .collect(),
            fingerprint: [0; 4],
        };
        plan.fingerprint = curated_founder_gpu_residency_plan_fingerprint(&plan);

        runtime.curated_first_tick_pending = true;
        let baseline_tick = runtime.world.tick();
        let baseline_handles = runtime.handles.clone();
        let baseline_resident_keys = runtime.residents.keys().copied().collect::<Vec<_>>();
        let baseline_memory_keys = runtime.memories.keys().copied().collect::<Vec<_>>();
        let baseline_topology_keys = runtime.topologies.keys().copied().collect::<Vec<_>>();
        let mut residency_gate_rejections: u8 = 0;
        let mut record_rejection = |runtime: &Self| -> Result<(), GameAppShellError> {
            if runtime.curated_first_tick_residency_gate().is_ok()
                || runtime.world.tick() != baseline_tick
                || runtime.handles != baseline_handles
                || runtime.residents.keys().copied().collect::<Vec<_>>() != baseline_resident_keys
                || runtime.memories.keys().copied().collect::<Vec<_>>() != baseline_memory_keys
                || runtime.topologies.keys().copied().collect::<Vec<_>>() != baseline_topology_keys
            {
                return Err(invalid("curated first-tick residency rejection mutated runtime state"));
            }
            residency_gate_rejections = residency_gate_rejections.saturating_add(1);
            Ok(())
        };

        runtime.retained_curated_founder_gpu_residency_plan = None;
        runtime.retained_curated_founder_gpu_residency_receipt = None;
        record_rejection(&runtime)?;

        let mut invalid_plan = plan.clone();
        runtime.curated_first_tick_pending = false;
        invalid_plan.state = CuratedFounderGpuResidencyState::NotStarted;
        runtime.retained_curated_founder_gpu_residency_plan = Some(invalid_plan.clone());
        record_rejection(&runtime)?;

        invalid_plan.state = CuratedFounderGpuResidencyState::Pending;
        runtime.retained_curated_founder_gpu_residency_plan = Some(invalid_plan.clone());
        record_rejection(&runtime)?;

        invalid_plan.state = CuratedFounderGpuResidencyState::Unknown;
        runtime.retained_curated_founder_gpu_residency_plan = Some(invalid_plan);
        record_rejection(&runtime)?;

        runtime.retained_curated_founder_gpu_residency_plan = Some(plan);
        let receipt =
            runtime.commit_retained_curated_founder_gpu_residency(None).map_err(|error| invalid(&error.to_string()))?;
        runtime.retained_curated_founder_gpu_residency_receipt = Some(receipt.clone());
        runtime.curated_first_tick_pending = true;

        let mut mismatched_receipt = receipt.clone();
        mismatched_receipt.generation_fingerprint[0] ^= 1;
        runtime.retained_curated_founder_gpu_residency_receipt = Some(mismatched_receipt);
        if runtime.curated_first_tick_residency_gate().is_ok() || runtime.world.tick() != baseline_tick {
            return Err(invalid("mismatched curated first-tick receipt was admitted"));
        }
        residency_gate_rejections = residency_gate_rejections.saturating_add(1);
        runtime.retained_curated_founder_gpu_residency_receipt = Some(receipt.clone());

        let first_resident =
            receipt.ordered_residents.first().ok_or_else(|| invalid("curated first-tick receipt is empty"))?;
        let selected_world_entity_id = WorldEntityId(first_resident.opaque_target_identity.raw());
        let selected_organism_id = first_resident.organism_id;
        let pre_action_position = runtime
            .world
            .entity(selected_world_entity_id)
            .ok_or_else(|| invalid("receipt-bound world object is absent"))?
            .position;
        let selection_before = runtime.backend.completed_selection_count();
        let summary =
            runtime.tick()?.into_iter().next().ok_or_else(|| invalid("curated first tick returned no summary"))?;
        let gpu_selection_count = runtime.backend.completed_selection_count().saturating_sub(selection_before);
        let sealed_patch_count = runtime.sealed_patch_count();
        Ok(CuratedFirstGpuActionTestEvidence {
            receipt,
            summary,
            post_action_world: runtime.world_snapshot(),
            pre_action_position,
            selected_world_entity_id,
            selected_organism_id,
            residency_gate_rejections,
            gpu_selection_count,
            sealed_patch_count,
        })
    }

    /// Creates a production GPU runtime whose immutable genetic archives are
    /// committed before each neural slot is allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn new_profiled_archived(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        archive_config: LineageLibraryConfig,
        source_run_id: impl Into<String>,
        learned_capture_policy: ArchiveLearnedCapturePolicy,
    ) -> Result<Self, GameAppShellError> {
        let library = LineageLibrary::open(archive_config)?;
        Self::new_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::production(),
            Some((library, source_run_id.into(), learned_capture_policy)),
        )
    }

    /// Explicit training host over the same world, admission and archival path.
    #[cfg(feature = "foundation-training")]
    #[allow(clippy::too_many_arguments)]
    pub fn new_profiled_foundation_training(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        archive_config: LineageLibraryConfig,
        source_run_id: impl Into<String>,
        learned_capture_policy: ArchiveLearnedCapturePolicy,
        sampling: alife_gpu_backend::GpuTrainingSamplingConfig,
    ) -> Result<Self, GameAppShellError> {
        sampling.validate()?;
        let mut options = GpuLiveRuntimeConstructionOptions::production();
        options.training_sampling = Some(sampling);
        let library = LineageLibrary::open(archive_config)?;
        Self::new_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            options,
            Some((library, source_run_id.into(), learned_capture_policy)),
        )
    }

    /// Only complete successful staged world ticks are exposed. Drain between ticks.
    #[cfg(feature = "foundation-training")]
    pub fn take_foundation_training_steps(&mut self) -> Vec<FoundationTrainingStep> {
        std::mem::take(&mut self.training.steps)
    }

    /// At most two captured manipulation receipts per live organism, retained
    /// for current-action praise and the preceding action's speech label.
    #[cfg(feature = "foundation-training")]
    pub(crate) fn foundation_activity_evidence(&self, patch: &ExperiencePatch) -> Option<&FoundationActivityEvidence> {
        self.training
            .recent_activity
            .get(&patch.header().organism_id.raw())?
            .iter()
            .find(|evidence| evidence.matches_patch(patch))
    }

    /// Explicit lessons attempt hints rather than the training dropout ablation.
    #[cfg(feature = "foundation-training")]
    pub(crate) fn require_foundation_rich_information(&mut self) -> Result<(), GameAppShellError> {
        if !self.sensor_profile.uses_terrain_vision_v1_layout() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "rich-information lesson requires grounded natural senses".into(),
            });
        }
        if let Some(prior) = self.semantic_prior.as_mut() {
            prior.require_rich_information();
        }
        Ok(())
    }

    /// Read the bank identity without initializing a GPU or provider.
    #[cfg(feature = "foundation-training")]
    pub fn semantic_prior_context_contract() -> String {
        semantic_prior::context_contract()
    }

    /// Setup-only priming for max-speed collection. No world tick, neural
    /// dispatch or learned state advances while the provider prepares a hint.
    #[cfg(feature = "foundation-training")]
    pub(crate) fn prime_foundation_semantic_prior(&mut self) -> Result<(), GameAppShellError> {
        let Some(prior) = self.semantic_prior.as_mut() else {
            return Ok(());
        };
        let Some((&raw, resident)) = self.residents.iter().next() else {
            return Ok(());
        };
        let index = self.world.build_perception_batch_index()?;
        let draft = self.world.perception_frame_draft_indexed(
            OrganismId(raw),
            self.world.tick(),
            self.sensor_profile,
            resident.homeostasis,
            &index,
        )?;
        let sequence = ExperienceSequenceId(resident.next_sequence);
        prior.prime_with_receipt(draft, sequence)?;
        Ok(())
    }

    pub fn semantic_prior_metrics(&self) -> Option<&SemanticPriorMetrics> {
        self.semantic_prior.as_ref().map(|prior| &prior.metrics)
    }

    #[cfg(feature = "foundation-training")]
    pub(crate) fn capture_foundation_recall_sources(&mut self, enabled: bool) {
        self.training.capture_recall_sources = enabled;
    }

    #[cfg(feature = "foundation-training")]
    pub(crate) fn set_saved_life_structural_edits(&mut self, enabled: bool) {
        self.sleep_structural_edits_enabled = enabled;
    }

    #[cfg(feature = "foundation-training")]
    pub(crate) fn set_saved_life_reserve_structural_edits(&mut self, enabled: bool) {
        self.reserve_structural_edits = enabled;
    }

    #[cfg(feature = "foundation-training")]
    pub(crate) fn set_saved_life_candidate_forecasts(&mut self, enabled: bool) {
        self.candidate_forecasts_enabled = enabled;
    }

    #[cfg(feature = "foundation-training")]
    pub(crate) fn set_saved_life_candidate_lookahead(&mut self, enabled: bool) {
        self.candidate_lookahead_enabled = enabled;
    }

    /// Read final world-owned biology without consuming the retirement evidence.
    #[cfg(feature = "foundation-training")]
    pub fn foundation_terminal_biology(&self, organism_id: OrganismId) -> Option<BiochemistryState> {
        self.training.terminal_biology.get(&organism_id.raw()).copied()
    }

    /// Final world-owned biology captured by the existing retirement transaction.
    #[cfg(feature = "foundation-training")]
    pub fn take_foundation_terminal_biology(&mut self, organism_id: OrganismId) -> Option<BiochemistryState> {
        self.training.terminal_biology.remove(&organism_id.raw())
    }

    /// An offline teacher sees ordinary perceptions only. Production sessions reject it.
    #[cfg(feature = "foundation-training")]
    pub fn set_foundation_demonstrator<F>(&mut self, teacher: F) -> Result<(), ScaffoldContractError>
    where
        F: FnMut(
                &PerceptionFrame,
                u32,
            ) -> Result<alife_gpu_backend::GpuTrainingDemonstratorAction, ScaffoldContractError>
            + Send
            + 'static,
    {
        if self.training.sampling.is_none() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        self.training.demonstrator = Some(Box::new(teacher));
        Ok(())
    }

    #[cfg(feature = "foundation-training")]
    pub fn clear_foundation_demonstrator(&mut self) {
        self.training.demonstrator = None;
    }

    pub(crate) fn new_benchmark_profiled(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
    ) -> Result<Self, GameAppShellError> {
        let mut parameters = HomeostaticParameters::reference();
        parameters.hunger_drift_per_update = 0.0;
        parameters.fatigue_drift_per_update = 0.0;
        parameters.loneliness_drift_per_update = 0.0;
        parameters.curiosity_drift_per_update = 0.0;
        parameters.reproductive_drift_per_update = 0.0;
        parameters.brain_atp_drain_per_update = 0.0;
        parameters.sleep_pressure_drift_per_update = 0.0;
        parameters.catatonia_brain_atp_threshold = 0.0;
        parameters.fatigue_sleep_threshold = 1.0;
        parameters.sleep_pressure_threshold = 1.0;
        parameters.pain_frustration_threshold = 1.0;
        parameters.validate_contract()?;
        Self::new_profiled_with_parameters(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::benchmark(parameters),
        )
    }

    /// Runs the production neural, memory, action, learning, and work-cost path
    /// as one fixed continuous-wake lab protocol. Natural ATP/sleep behavior is
    /// proven separately by Slice D; this profile prevents sleep from
    /// interrupting an acceptance run's exact sealed causal transactions.
    pub(crate) fn new_causal_acceptance_profiled(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
    ) -> Result<Self, GameAppShellError> {
        Self::new_profiled_with_parameters(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::causal_acceptance(),
        )
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn new_soak_profiled(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
    ) -> Result<Self, GameAppShellError> {
        Self::new_profiled_with_parameters(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::soak(),
        )
    }

    fn new_profiled_with_parameters(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        options: GpuLiveRuntimeConstructionOptions,
    ) -> Result<Self, GameAppShellError> {
        Self::new_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            options,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_profiled_with_parameters_and_archive(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        options: GpuLiveRuntimeConstructionOptions,
        lineage_archive: Option<(LineageLibrary, String, ArchiveLearnedCapturePolicy)>,
    ) -> Result<Self, GameAppShellError> {
        let mut runtime = Self::empty_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            options,
            lineage_archive,
        )?;
        runtime.reconcile_population()?;
        Ok(runtime)
    }

    #[allow(clippy::too_many_arguments)]
    fn empty_profiled_with_parameters_and_archive(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        options: GpuLiveRuntimeConstructionOptions,
        lineage_archive: Option<(LineageLibrary, String, ArchiveLearnedCapturePolicy)>,
    ) -> Result<Self, GameAppShellError> {
        if deterministic_seed == 0 || brain_class.neuron_count().is_none() {
            return Err(GameAppShellError::Core(ScaffoldContractError::PhenotypeCompile));
        }
        options.homeostatic_parameters.validate_contract()?;
        options.cognitive_work_cost_policy.validate_contract()?;
        let (lineage_library, lineage_run_id, archive_learned_capture_policy) = match lineage_archive {
            Some((library, run_id, policy)) => (Some(library), Some(run_id), policy),
            None => (None, None, ArchiveLearnedCapturePolicy::GeneticOnly),
        };
        let consumer = GpuSessionConsumerKind::Gameplay;
        #[cfg(feature = "foundation-training")]
        let consumer = if options.training_sampling.is_some() { GpuSessionConsumerKind::Training } else { consumer };
        #[cfg(feature = "hot-weight-workbench")]
        let dormant = options.force_dormant_prior;
        #[cfg(not(feature = "hot-weight-workbench"))]
        let dormant = false;
        let semantic_prior = if dormant {
            #[cfg(feature = "hot-weight-workbench")]
            {
                Some(semantic_prior::RuntimeSemanticPrior::disabled_dormant())
            }
            #[cfg(not(feature = "hot-weight-workbench"))]
            {
                unreachable!()
            }
        } else {
            semantic_prior::RuntimeSemanticPrior::from_environment(
                deterministic_seed,
                consumer == GpuSessionConsumerKind::Training,
            )?
        };
        let runtime = Self {
            audited_cognition: options.audited_cognition,
            #[cfg(feature = "hot-reload")]
            next_shader_poll: (consumer == GpuSessionConsumerKind::Gameplay).then(Instant::now),
            semantic_prior,
            #[cfg(feature = "foundation-training")]
            training: LiveTraining { sampling: options.training_sampling, ..Default::default() },
            training_sampling_resume: BTreeMap::new(),
            sleep_structural_edits_enabled: true,
            reserve_structural_edits: false,
            candidate_forecasts_enabled: true,
            candidate_lookahead_enabled: false,
            #[cfg(feature = "hot-weight-workbench")]
            qualia_candidate_uploads: None,
            backend: GpuAuthoritativeSession::new(backend, consumer),
            handles: BTreeMap::new(),
            residents: BTreeMap::new(),
            appearances: CreatureAppearanceCache::default(),
            memories: BTreeMap::new(),
            staged_memories_rollback: StagedMemoriesRollback::default(),
            topologies: BTreeMap::new(),
            sleep_journal_neural_authorities: BTreeMap::new(),
            live_policy_exact_base_required: false,
            pending_recovery_sleep_edges: BTreeMap::new(),
            pending_exact_sleep_journal_entries: Vec::new(),
            sleep_journal_publication_worker: None,
            pending_sleep_journal_entries: Vec::new(),
            sleep_journal_capacity: SleepJournalCapacity::default(),
            #[cfg(all(test, feature = "gpu-tests"))]
            sleep_journal_capacity_override: None,
            #[cfg(all(test, feature = "gpu-tests"))]
            sleep_journal_durable_capacity_override: None,
            #[cfg(all(test, feature = "gpu-tests"))]
            next_checkpoint_worker_start_gate: None,
            exact_checkpoint_waiting_for_sleep_journal: false,
            manual_checkpoint_waiting_for_sleep_journal: None,
            post_irreversible_gpu_commit_fail_stop_armed: false,
            retained_learning: BTreeMap::new(),
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            homeostatic_parameters: options.homeostatic_parameters,
            cognitive_work_cost_policy: options.cognitive_work_cost_policy,
            schedule_sleep: options.schedule_sleep,
            sealed_patches: Vec::new(),
            sealed_patch_counts: Some(BTreeMap::new()),
            staged_sealed_patches_rollback: StagedSealedPatchesRollback::Inactive,
            sealed_patch_count: 0,
            restored_replay_patches: Default::default(),
            last_sealed_patches: Vec::new(),
            staged_last_sealed_patches_rollback: StagedLastSealedPatchesRollback::Inactive,
            observe_sidecars: options.observe_sidecars,
            retain_sealed_patch_history: options.retain_sealed_patch_history,
            last_learning_receipts: Vec::new(),
            last_gpu_authority_receipts: Vec::new(),
            #[cfg(feature = "world-epoch")]
            epoch_final_ticks: Vec::new(),
            last_activity_work_receipts: Vec::new(),
            last_throttle_decisions: Vec::new(),
            last_cognitive_work_receipts: Vec::new(),
            last_memory_recall_receipts: Vec::new(),
            last_memory_update_receipts: Vec::new(),
            last_cognitive_context_digests: Vec::new(),
            last_memory_compaction_receipts: Vec::new(),
            last_memory_preparation_errors: Vec::new(),
            last_memory_observation_errors: Vec::new(),
            last_topology_observations: Vec::new(),
            #[cfg(feature = "gpu-tests")]
            forced_memory_preparation_failures: BTreeSet::new(),
            #[cfg(feature = "gpu-tests")]
            last_sleep_memory_compaction_preparation_count: 0,
            last_eligibility_discard_receipts: Vec::new(),
            last_pre_seal_discard_failures: Vec::new(),
            last_post_seal_learning_failures: Vec::new(),
            last_gpu_metrics: GpuLiveBrainEvidenceMetrics::default(),
            performance_metrics: GpuLivePerformanceMetrics::default(),
            performance_measurement_enabled: false,
            exact_checkpoint_transaction_started_at: None,
            checkpoint_durability: None,
            canonical_save_id: None,
            manual_checkpoint_status: GpuManualCheckpointStatus::Idle,
            exact_checkpoint_coordinator: ExactPopulationCheckpointCoordinatorV1::default(),
            manual_checkpoint_precommit: None,
            exact_checkpoint_work: ExactPopulationCheckpointRuntimeWorkV1::Idle,
            paused_completed_sleep_permit: None,
            lineage_library,
            lineage_run_id,
            retained_curated_founder_operation: None,
            retained_curated_founder_gpu_residency_plan: None,
            retained_curated_founder_gpu_residency_receipt: None,
            curated_first_tick_pending: false,
            archive_learned_capture_policy,
            archive_birth_manifests: BTreeMap::new(),
            archive_retirement_receipts: BTreeMap::new(),
            presentation_retirements: BTreeSet::new(),
            #[cfg(test)]
            forced_retirement_post_receipt_failure: false,
            #[cfg(test)]
            retirement_backend_removal_count: 0,
            #[cfg(any(test, feature = "gpu-tests"))]
            forced_late_advance_failure: false,
        };
        Ok(runtime)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_with_checkpoints(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        store: &GpuCheckpointAssetStore,
        manifest: &AssetManifest,
        checkpoints: &[GpuBrainSaveState],
    ) -> Result<Self, GameAppShellError> {
        Self::restore_with_checkpoint_options(
            backend,
            world,
            deterministic_seed,
            brain_class,
            store,
            manifest,
            checkpoints,
            GpuLiveRuntimeConstructionOptions::production(),
        )
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn restore_qualia_population(
        backend: GpuClosedLoopBackend,
        manifest: GpuDurableSaveManifest,
        loaded: GpuLoadedSaveManifest,
    ) -> Result<Self, GameAppShellError> {
        let seed = loaded.save.deterministic_seed;
        let mut options = GpuLiveRuntimeConstructionOptions::production();
        options.audited_cognition = true;
        options.preserve_disabled_prior_resume = true;
        Self::restore_loaded_save_with_options(backend, manifest, loaded, seed, BrainScaleTier::Standard2048, options)
    }

    /// Restores a sealed simulator branch for new on-policy training attempts.
    /// All cognitive/biological state follows the ordinary exact restore path.
    #[cfg(feature = "foundation-training")]
    #[allow(clippy::too_many_arguments)]
    pub fn restore_foundation_rehearsal(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        store: &GpuCheckpointAssetStore,
        manifest: &AssetManifest,
        checkpoints: &[GpuBrainSaveState],
        sampling: alife_gpu_backend::GpuTrainingSamplingConfig,
    ) -> Result<Self, GameAppShellError> {
        sampling.validate()?;
        if sampling.demonstrator.is_some() || checkpoints.iter().any(|state| state.pending_eligibility.is_some()) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let mut options = GpuLiveRuntimeConstructionOptions::production();
        options.training_sampling = Some(sampling);
        options.audited_cognition = true;
        Self::restore_with_checkpoint_options(
            backend,
            world,
            deterministic_seed,
            brain_class,
            store,
            manifest,
            checkpoints,
            options,
        )
    }

    /// Frozen-head observation preserves disabled provider history without delivering it.
    #[cfg(feature = "foundation-training")]
    #[allow(clippy::too_many_arguments)]
    pub fn restore_foundation_observation(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        store: &GpuCheckpointAssetStore,
        manifest: &AssetManifest,
        checkpoints: &[GpuBrainSaveState],
        sampling: alife_gpu_backend::GpuTrainingSamplingConfig,
    ) -> Result<Self, GameAppShellError> {
        sampling.validate()?;
        if sampling.demonstrator.is_some() || checkpoints.iter().any(|state| state.pending_eligibility.is_some()) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let mut options = GpuLiveRuntimeConstructionOptions::production();
        options.training_sampling = Some(sampling);
        options.audited_cognition = true;
        options.preserve_disabled_prior_resume = true;
        Self::restore_with_checkpoint_options(
            backend,
            world,
            deterministic_seed,
            brain_class,
            store,
            manifest,
            checkpoints,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_with_checkpoint_options(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        store: &GpuCheckpointAssetStore,
        manifest: &AssetManifest,
        checkpoints: &[GpuBrainSaveState],
        options: GpuLiveRuntimeConstructionOptions,
    ) -> Result<Self, GameAppShellError> {
        if deterministic_seed == 0 || brain_class.neuron_count().is_none() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let restore = store.begin_restore(manifest)?;
        let checkpoint_index =
            checkpoints.iter().map(|state| (state.organism_id.raw(), state)).collect::<BTreeMap<_, _>>();
        if checkpoint_index.len() != checkpoints.len() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let saved_profile = checkpoints.first().map_or(
            SensorProfileIdentity {
                profile_id: SensorProfile::PrivilegedAffordanceV1.into(),
                profile_schema_version: 1,
                sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
            },
            |state| state.sensor_profile,
        );
        saved_profile.validate_contract()?;
        if checkpoints.iter().any(|state| state.sensor_profile != saved_profile) {
            return Err(ScaffoldContractError::SensorProfileMismatch.into());
        }
        if checkpoints.iter().any(|state| {
            state.memory.summary.profile != state.sensor_profile || state.topology.profile != state.sensor_profile
        }) {
            return Err(ScaffoldContractError::SensorProfileMismatch.into());
        }
        let sensor_profile = saved_profile.profile()?;
        let live_bindings = world
            .organism_entity_ids()
            .into_iter()
            .filter(|(id, _)| world.organism_registry().get(*id).is_some())
            .map(|(organism_id, world_entity_id)| (organism_id.raw(), (organism_id, world_entity_id)))
            .collect::<BTreeMap<_, _>>();
        let live_ids = live_bindings.keys().copied().collect::<BTreeSet<_>>();
        validate_sleep_journal_population(live_ids.len(), backend.runtime_profile().max_hot_brains)?;
        if checkpoint_index.keys().any(|raw| !live_ids.contains(raw)) {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        validate_restore_checkpoint_coverage(&world, &checkpoint_index.keys().copied().collect())?;
        let world_tick = world.tick();
        let mut runtime = Self::empty_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            options,
            None,
        )?;
        const RESTORE_PREPARE_BATCH_SIZE: usize = 8;
        type BatchPostPriorAssets =
            (PassiveLifeStatistics, ResidentNeuralReceptors, std::sync::Arc<[alife_core::MotorChannel]>);
        struct PrecomputedBatchResident {
            organism_id: OrganismId,
            private_semantic_prior: Option<Vec<u8>>,
            authority: ResidentAuthorityPlan,
            next_sequence: u64,
            sleep_scheduler: GpuSleepScheduler,
            post_prior: Option<Result<BatchPostPriorAssets, ScaffoldContractError>>,
            finalized: Option<BatchPostPriorAssets>,
        }
        let is_batchable_state = |state: &GpuBrainSaveState| -> bool {
            !matches!(
                state.sleep.consolidation,
                ConsolidationState::Submitted { .. } | ConsolidationState::Completed { .. }
            ) && state.pending_eligibility.is_none()
        };
        let install_single_sequential = |runtime: &mut Self,
                                         tracked_object_states: &mut Vec<
            alife_world::TrackedObjectRegistrySaveState,
        >,
                                         raw: u64,
                                         world_entity_id: WorldEntityId,
                                         record: WorldOrganismRecord,
                                         state: &GpuBrainSaveState,
                                         prepared: alife_runtime::PreparedExactBrainRestore|
         -> Result<(), GameAppShellError> {
            let organism_id = OrganismId(raw);
            let restored = restore.install_prepared_exact_brain(&mut runtime.backend, state, prepared)?;
            let handle = restored.receipt.handle;
            let mut pending_eligibility_for_cleanup = restored.receipt.pending_eligibility;
            let install_result: Result<_, GameAppShellError> = (|| {
                let authority = restore_verified_resident_authority_from_record(
                    &record,
                    organism_id,
                    world_entity_id,
                    world_tick,
                    brain_class,
                    sensor_profile,
                    ResidentCheckpointMetadata {
                        organism_id: state.organism_id,
                        phenotype_hash: state.phenotype_hash,
                        capacity_class_id: state.capacity_class_id,
                        checkpoint_tick: state.checkpoint_tick,
                        phenotype: &restored.phenotype,
                        compiler_inputs: &restored.compiler_inputs,
                        legacy_nano512_compatibility_receipt: restored.legacy_nano512_compatibility_receipt.as_ref(),
                    },
                )?;
                let retained_sequence =
                    restored.retained_learning.as_ref().map(|recovery| recovery.sealed_patch.pre_action().sequence_id);
                let pending_sequence = restored
                    .pending_transaction
                    .as_ref()
                    .map(|builder| builder.pending_decision().map(|(pre, _)| pre.sequence_id))
                    .transpose()?;
                let mut discarded_eligibility = None;
                if restored.retained_learning.is_none() {
                    if let Some(receipt) = pending_eligibility_for_cleanup.as_ref().cloned() {
                        let discard = runtime.backend.discard_pending_eligibility(handle, receipt.identity())?;
                        pending_eligibility_for_cleanup = None;
                        discarded_eligibility = Some(discard);
                    }
                }
                let next_sequence = match retained_sequence {
                    Some(sequence) => sequence.raw().checked_add(1).ok_or(ScaffoldContractError::ScalarOutOfRange)?,
                    None => match pending_sequence {
                        Some(sequence) => sequence.raw(),
                        None => match state.last_learning_replay_key {
                            Some(key) => {
                                key.sequence_id.raw().checked_add(1).ok_or(ScaffoldContractError::ScalarOutOfRange)?
                            }
                            None => restored
                                .memory
                                .latest_durable_sequence_raw()
                                .checked_add(1)
                                .ok_or(ScaffoldContractError::ScalarOutOfRange)?
                                .max(1),
                        },
                    },
                };
                let exact_cognitive_state =
                    restored.exact_cognitive_state.ok_or(ScaffoldContractError::MissingPhaseData)?;
                if exact_cognitive_state.sleep_state != restored.sleep {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                }
                let v11_checkpoint = runtime.backend.checkpoint_v11(handle)?;
                if v11_checkpoint.dendritic_branches != exact_cognitive_state.dendritic_branches
                    || v11_checkpoint.structural != exact_cognitive_state.structural_plasticity
                {
                    return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
                }
                let sleep_scheduler = GpuSleepScheduler::restore(
                    sleep_consolidation_config_for(&restored.phenotype)?,
                    exact_cognitive_state.sleep_state,
                )?;
                if let (Some(prior), Some(bytes)) =
                    (&mut runtime.semantic_prior, &exact_cognitive_state.private_semantic_prior)
                {
                    if options.preserve_disabled_prior_resume {
                        prior.restore_life_preserving_disabled(organism_id.raw(), world_tick.raw(), bytes)?;
                    } else {
                        prior.restore_life(organism_id.raw(), world_tick.raw(), bytes)?;
                    }
                }
                runtime
                    .restore_private_training_sampling(organism_id, &exact_cognitive_state.private_training_sampling)?;
                let ExactCognitiveCheckpointState {
                    cognitive_context,
                    runtime_cognition,
                    predictor,
                    selected_motor_bundle,
                    cognitive_work,
                    last_sleep_work,
                    structural_edit_receipts,
                    last_sleep_report,
                    ..
                } = exact_cognitive_state;
                let attention_hysteresis = cognitive_context.attention.hysteresis;
                let last_cognitive_context =
                    Some(StoredCognitiveContext::Materialized(std::sync::Arc::new(cognitive_context)));
                let last_selected_motor_bundle = selected_motor_bundle.map(std::sync::Arc::new);
                let last_cognitive_work = cognitive_work;
                let last_structural_edit_receipts = structural_edit_receipts;
                let life_statistics =
                    restored.life_statistics.unwrap_or(PassiveLifeStatistics::new(OrganismId(raw), world_tick)?);
                let retained_learning = if let Some(recovery) = restored.retained_learning {
                    let pending = pending_eligibility_for_cleanup
                        .as_ref()
                        .cloned()
                        .ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
                    Some(RetainedLearningRecovery {
                        handle,
                        pending,
                        sealed_patch: recovery.sealed_patch,
                        neural_receptors: recovery.neural_receptors,
                        attempts: recovery.attempts,
                        last_error: RetainedLearningErrorCode::from_slug(&recovery.last_error_code)?,
                    })
                } else {
                    None
                };
                let neural_receptors = ResidentNeuralReceptors::compile(&authority.phenotype)?;
                let factorized_motor_channels =
                    authority.phenotype.candidate_decoder().factorized_motor_channels(&authority.phenotype)?.into();
                let resident = ResidentCognition {
                    neural_receptors,
                    factorized_motor_channels,
                    approximate_cache: std::sync::Arc::new(runtime_cognition.map(Into::into).unwrap_or_default()),
                    phenotype: std::sync::Arc::new(authority.phenotype),
                    genome: std::sync::Arc::new(authority.genome),
                    verified_source_phenotype: None,
                    development: authority.development,
                    compiler_inputs: std::sync::Arc::new(authority.compiler_inputs),
                    legacy_nano512_compatibility_receipt: authority.legacy_nano512_compatibility_receipt,
                    homeostasis: authority.biochemistry.homeostasis,
                    sleep_scheduler,
                    next_sequence,
                    language_grounding: restored.language_grounding,
                    life_statistics,
                    attention_hysteresis,
                    predictor,
                    last_cognitive_context,
                    last_selected_motor_bundle,
                    last_cognitive_work,
                    last_sleep_work,
                    last_structural_edit_receipts,
                    last_sleep_report,
                };
                Ok((
                    resident,
                    restored.memory,
                    restored.topology,
                    restored.tracked_objects,
                    restored.replay_patches,
                    retained_learning,
                    discarded_eligibility,
                ))
            })();
            let (resident, memory, topology, tracked_objects, replay_patches, retained_learning, discarded_eligibility) =
                match install_result {
                    Ok(install) => install,
                    Err(error) => {
                        let cleanup_result =
                            cleanup_restored_gpu_handle(&mut runtime.backend, handle, pending_eligibility_for_cleanup);
                        if let Err(cleanup_error) = cleanup_result {
                            return Err(GameAppShellError::InvalidProductionFrontend {
                                message: format!("resident restore failed: {error}; cleanup failed: {cleanup_error}"),
                            });
                        }
                        return Err(error);
                    }
                };
            runtime.handles.insert(raw, handle);
            runtime.residents.insert(raw, resident);
            runtime.memories.insert(raw, memory);
            runtime.topologies.insert(raw, std::sync::Arc::new(topology));
            std::sync::Arc::make_mut(&mut runtime.restored_replay_patches).extend(replay_patches);
            tracked_object_states.push(tracked_objects);
            if let Some(discard) = discarded_eligibility {
                runtime.last_eligibility_discard_receipts.push(discard);
            }
            if let Some(recovery) = retained_learning {
                runtime.retained_learning.insert(raw, recovery);
            }
            Ok(())
        };

        let mut tracked_object_states = Vec::new();
        let live_id_list: Vec<u64> = live_ids.into_iter().collect();
        let mut live_cursor = 0usize;
        while live_cursor < live_id_list.len() {
            let raw = live_id_list[live_cursor];
            if checkpoint_index.contains_key(&raw) {
                let first_batchable = is_batchable_state(checkpoint_index[&raw]);
                let mut batch_end = live_cursor + 1;
                if first_batchable {
                    while batch_end < live_id_list.len()
                        && batch_end - live_cursor < RESTORE_PREPARE_BATCH_SIZE
                        && checkpoint_index.get(&live_id_list[batch_end]).is_some_and(|s| is_batchable_state(s))
                    {
                        batch_end += 1;
                    }
                }
                let batch_raws = &live_id_list[live_cursor..batch_end];
                let batch_states: Vec<&GpuBrainSaveState> = batch_raws.iter().map(|id| checkpoint_index[id]).collect();
                let prepared_batch = restore.prepare_exact_brains_ordered(&runtime.backend, &batch_states);
                let mut batch_prefix = Vec::with_capacity(batch_raws.len());
                let mut trailing_sequential = None;
                let mut deferred_prefix_err = None;
                let mut effective_batch_end = batch_end;
                for (offset, ((&raw, &state), prepared)) in
                    batch_raws.iter().zip(&batch_states).zip(prepared_batch).enumerate()
                {
                    let step_result = (|| {
                        let organism_id = OrganismId(raw);
                        let (bound_organism_id, world_entity_id) =
                            live_bindings.get(&raw).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                        if bound_organism_id != organism_id {
                            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                        }
                        let record = runtime
                            .world
                            .organism_registry()
                            .get(organism_id)
                            .cloned()
                            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                        runtime.appearances.admit(&record)?;
                        let prepared =
                            prepared.expect("prepare_exact_brains_ordered completed earlier restore slot")?;
                        Ok::<_, GameAppShellError>((world_entity_id, record, prepared))
                    })();
                    match step_result {
                        Ok((world_entity_id, record, prepared)) => {
                            let requires_single_sequential = !first_batchable
                                || prepared.has_retained_learning()
                                || prepared
                                    .exact_cognitive_state()
                                    .is_some_and(|exact| exact.private_training_sampling.is_some());
                            if requires_single_sequential {
                                trailing_sequential = Some((raw, world_entity_id, record, state, prepared));
                                effective_batch_end = live_cursor + offset + 1;
                                break;
                            }
                            batch_prefix.push((raw, world_entity_id, record, state, prepared));
                        }
                        Err(error) => {
                            deferred_prefix_err = Some(error);
                            break;
                        }
                    }
                }
                if !batch_prefix.is_empty() {
                    let mut prefix_meta = Vec::with_capacity(batch_prefix.len());
                    let mut prefix_states = Vec::with_capacity(batch_prefix.len());
                    let mut prefix_prepared = Vec::with_capacity(batch_prefix.len());
                    for (raw, world_entity_id, record, state, prepared) in batch_prefix {
                        prefix_meta.push((raw, world_entity_id, record));
                        prefix_states.push(state);
                        prefix_prepared.push(prepared);
                    }
                    let semantic_prior = &mut runtime.semantic_prior;
                    let preserve_disabled_prior_resume = options.preserve_disabled_prior_resume;
                    let installed = restore.install_prepared_exact_brains_batch_with_precommit(
                        &mut runtime.backend,
                        &prefix_states,
                        prefix_prepared,
                        |prepared_refs| {
                            let precompute_one = |index: usize| -> Result<PrecomputedBatchResident, GameAppShellError> {
                                let (raw, world_entity_id, ref record) = prefix_meta[index];
                                let organism_id = OrganismId(raw);
                                let state = prefix_states[index];
                                let prepared = prepared_refs[index];
                                let authority = restore_verified_resident_authority_from_record(
                                    record,
                                    organism_id,
                                    world_entity_id,
                                    world_tick,
                                    brain_class,
                                    sensor_profile,
                                    ResidentCheckpointMetadata {
                                        organism_id: state.organism_id,
                                        phenotype_hash: state.phenotype_hash,
                                        capacity_class_id: state.capacity_class_id,
                                        checkpoint_tick: state.checkpoint_tick,
                                        phenotype: prepared.phenotype(),
                                        compiler_inputs: prepared.compiler_inputs(),
                                        legacy_nano512_compatibility_receipt: state
                                            .legacy_nano512_compatibility_receipt
                                            .as_ref(),
                                    },
                                )?;
                                let next_sequence = match state.last_learning_replay_key {
                                    Some(key) => key
                                        .sequence_id
                                        .raw()
                                        .checked_add(1)
                                        .ok_or(ScaffoldContractError::ScalarOutOfRange)?,
                                    None => prepared
                                        .memory_latest_durable_sequence_raw()
                                        .checked_add(1)
                                        .ok_or(ScaffoldContractError::ScalarOutOfRange)?
                                        .max(1),
                                };
                                let exact_cognitive_state =
                                    prepared.exact_cognitive_state().ok_or(ScaffoldContractError::MissingPhaseData)?;
                                if exact_cognitive_state.sleep_state != state.sleep {
                                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                                }
                                let v11_matches = if let Some(v11) = prepared.live_topology_v11() {
                                    v11.dendritic_branches == exact_cognitive_state.dendritic_branches
                                        && v11.structural == exact_cognitive_state.structural_plasticity
                                } else {
                                    let canonical = alife_gpu_backend::GpuV11Checkpoint::canonical_for_phenotype(
                                        prepared.phenotype(),
                                    )?;
                                    canonical.dendritic_branches == exact_cognitive_state.dendritic_branches
                                        && canonical.structural == exact_cognitive_state.structural_plasticity
                                };
                                if !v11_matches {
                                    return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
                                }
                                let sleep_scheduler = GpuSleepScheduler::restore(
                                    sleep_consolidation_config_for(prepared.phenotype())?,
                                    exact_cognitive_state.sleep_state,
                                )?;
                                let post_prior = (|| -> Result<BatchPostPriorAssets, ScaffoldContractError> {
                                    let default_stats = PassiveLifeStatistics::new(organism_id, world_tick)?;
                                    let neural_receptors = ResidentNeuralReceptors::compile(&authority.phenotype)?;
                                    let factorized_motor_channels = authority
                                        .phenotype
                                        .candidate_decoder()
                                        .factorized_motor_channels(&authority.phenotype)?
                                        .into();
                                    Ok((default_stats, neural_receptors, factorized_motor_channels))
                                })();
                                Ok(PrecomputedBatchResident {
                                    organism_id,
                                    private_semantic_prior: exact_cognitive_state.private_semantic_prior.clone(),
                                    authority,
                                    next_sequence,
                                    sleep_scheduler,
                                    post_prior: Some(post_prior),
                                    finalized: None,
                                })
                            };
                            let count = prepared_refs.len();
                            let worker_count =
                                thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(count);
                            if count <= 1 || worker_count <= 1 {
                                let mut out = Vec::with_capacity(count);
                                for index in 0..count {
                                    let outcome = precompute_one(index);
                                    let is_err = outcome.is_err();
                                    out.push(Some(outcome));
                                    if is_err {
                                        out.resize_with(count, || None);
                                        break;
                                    }
                                }
                                return out;
                            }
                            let next_index = AtomicUsize::new(0);
                            let earliest_err = AtomicUsize::new(usize::MAX);
                            let slots: Vec<Mutex<Option<Result<PrecomputedBatchResident, GameAppShellError>>>> =
                                (0..count).map(|_| Mutex::new(None)).collect();
                            {
                                let run_worker = || loop {
                                    let index = next_index.fetch_add(1, Ordering::Relaxed);
                                    if index >= count || index >= earliest_err.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let outcome = precompute_one(index);
                                    let is_err = outcome.is_err();
                                    *slots[index].lock().expect("restore authority slot mutex poisoned") =
                                        Some(outcome);
                                    if is_err {
                                        earliest_err.fetch_min(index, Ordering::Release);
                                    }
                                };
                                thread::scope(|scope| {
                                    for _ in 0..worker_count - 1 {
                                        scope.spawn(run_worker);
                                    }
                                    run_worker();
                                });
                            }
                            slots
                                .into_iter()
                                .map(|slot| slot.into_inner().expect("restore authority slot mutex poisoned"))
                                .collect()
                        },
                        |_index, pre| {
                            if let (Some(prior), Some(bytes)) = (semantic_prior.as_mut(), &pre.private_semantic_prior) {
                                if preserve_disabled_prior_resume {
                                    prior.restore_life_preserving_disabled(
                                        pre.organism_id.raw(),
                                        world_tick.raw(),
                                        bytes,
                                    )?;
                                } else {
                                    prior.restore_life(pre.organism_id.raw(), world_tick.raw(), bytes)?;
                                }
                            }
                            pre.finalized = Some(pre.post_prior.take().expect("batch post-prior assets checked once")?);
                            Ok(())
                        },
                    )?;
                    // Preserve post-commit `checkpoint_v11` verification (zero GPU readbacks when
                    // `kv_scratchpad_enabled` is false; full GPU KV finiteness check when enabled)
                    // before binding any resident in the batch into live runtime maps.
                    let mut post_commit_v11_error = None;
                    for (restored, _) in &installed {
                        let handle = restored.receipt.handle;
                        let check = match restored.exact_cognitive_state.as_ref() {
                            Some(exact) => runtime.backend.checkpoint_v11(handle).and_then(|v11_checkpoint| {
                                if v11_checkpoint.dendritic_branches != exact.dendritic_branches
                                    || v11_checkpoint.structural != exact.structural_plasticity
                                {
                                    Err(ScaffoldContractError::InvalidSparseProjectionSchema)
                                } else {
                                    Ok(())
                                }
                            }),
                            None => Err(ScaffoldContractError::MissingPhaseData),
                        };
                        if let Err(error) = check {
                            post_commit_v11_error = Some(error);
                            break;
                        }
                    }
                    if let Some(error) = post_commit_v11_error {
                        let mut cleanup_err = None;
                        for (restored, _) in installed.iter().rev() {
                            if let Err(err) = cleanup_restored_gpu_handle(
                                &mut runtime.backend,
                                restored.receipt.handle,
                                restored.receipt.pending_eligibility,
                            ) {
                                if cleanup_err.is_none() {
                                    cleanup_err = Some(err);
                                }
                            }
                        }
                        if let Some(cleanup_error) = cleanup_err {
                            return Err(GameAppShellError::InvalidProductionFrontend {
                                message: format!("resident restore failed: {error}; cleanup failed: {cleanup_error}"),
                            });
                        }
                        return Err(error.into());
                    }
                    for ((raw, _, _), (restored, pre)) in prefix_meta.into_iter().zip(installed) {
                        let handle = restored.receipt.handle;
                        let exact_cognitive_state = restored
                            .exact_cognitive_state
                            .expect("validated exact cognitive state for batched resident");
                        let ExactCognitiveCheckpointState {
                            cognitive_context,
                            runtime_cognition,
                            predictor,
                            selected_motor_bundle,
                            cognitive_work,
                            last_sleep_work,
                            structural_edit_receipts,
                            last_sleep_report,
                            ..
                        } = exact_cognitive_state;
                        let attention_hysteresis = cognitive_context.attention.hysteresis;
                        let last_cognitive_context =
                            Some(StoredCognitiveContext::Materialized(std::sync::Arc::new(cognitive_context)));
                        let last_selected_motor_bundle = selected_motor_bundle.map(std::sync::Arc::new);
                        let (default_stats, neural_receptors, factorized_motor_channels) =
                            pre.finalized.expect("sequential precommit finalized batch resident assets");
                        let life_statistics = restored.life_statistics.unwrap_or(default_stats);
                        let resident = ResidentCognition {
                            neural_receptors,
                            factorized_motor_channels,
                            approximate_cache: std::sync::Arc::new(
                                runtime_cognition.map(Into::into).unwrap_or_default(),
                            ),
                            phenotype: std::sync::Arc::new(pre.authority.phenotype),
                            genome: std::sync::Arc::new(pre.authority.genome),
                            verified_source_phenotype: None,
                            development: pre.authority.development,
                            compiler_inputs: std::sync::Arc::new(pre.authority.compiler_inputs),
                            legacy_nano512_compatibility_receipt: pre.authority.legacy_nano512_compatibility_receipt,
                            homeostasis: pre.authority.biochemistry.homeostasis,
                            sleep_scheduler: pre.sleep_scheduler,
                            next_sequence: pre.next_sequence,
                            language_grounding: restored.language_grounding,
                            life_statistics,
                            attention_hysteresis,
                            predictor,
                            last_cognitive_context,
                            last_selected_motor_bundle,
                            last_cognitive_work: cognitive_work,
                            last_sleep_work,
                            last_structural_edit_receipts: structural_edit_receipts,
                            last_sleep_report,
                        };
                        runtime.handles.insert(raw, handle);
                        runtime.residents.insert(raw, resident);
                        runtime.memories.insert(raw, restored.memory);
                        runtime.topologies.insert(raw, std::sync::Arc::new(restored.topology));
                        std::sync::Arc::make_mut(&mut runtime.restored_replay_patches).extend(restored.replay_patches);
                        tracked_object_states.push(restored.tracked_objects);
                    }
                }
                if let Some((raw, world_entity_id, record, state, prepared)) = trailing_sequential {
                    install_single_sequential(
                        &mut runtime,
                        &mut tracked_object_states,
                        raw,
                        world_entity_id,
                        record,
                        state,
                        prepared,
                    )?;
                }
                if let Some(error) = deferred_prefix_err {
                    return Err(error);
                }
                live_cursor = effective_batch_end;
            } else {
                let organism_id = OrganismId(raw);
                let (bound_organism_id, _) =
                    live_bindings.get(&raw).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                if bound_organism_id != organism_id {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
                let record = runtime
                    .world
                    .organism_registry()
                    .get(organism_id)
                    .cloned()
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                runtime.appearances.admit(&record)?;
                let (_, resident) = Self::compile_birth(&runtime.world, brain_class, sensor_profile, organism_id)?;
                let memory = Self::new_memory_sidecar(organism_id, &resident.phenotype)?;
                let topology =
                    TopologySidecar::new_profiled(organism_id, saved_profile, TopologicalMapConfig::default())?;
                let handle = runtime.backend.insert_brain(organism_id, (*resident.phenotype).clone())?;
                runtime.handles.insert(raw, handle);
                runtime.residents.insert(raw, resident);
                runtime.memories.insert(raw, memory);
                runtime.topologies.insert(raw, std::sync::Arc::new(topology));
                live_cursor += 1;
            }
        }
        if let Err(error) = runtime.world.restore_tracked_object_states(tracked_object_states) {
            let cleanup_targets = runtime
                .handles
                .iter()
                .map(|(raw, handle)| (*handle, runtime.retained_learning.get(raw).map(|recovery| recovery.pending)))
                .collect::<Vec<_>>();
            let mut cleanup_error = None;
            for (handle, pending_eligibility) in cleanup_targets {
                if let Err(error) = cleanup_restored_gpu_handle(&mut runtime.backend, handle, pending_eligibility) {
                    if cleanup_error.is_none() {
                        cleanup_error = Some(error);
                    }
                }
            }
            if let Some(cleanup_error) = cleanup_error {
                return Err(cleanup_error);
            }
            return Err(error.into());
        }
        runtime.sleep_journal_capacity.admit_population(runtime.handles.len())?;
        Ok(runtime)
    }

    /// Bind the synthetic soak population to a real, private journal and exact
    /// checkpoint. Sleep may publish a transaction on the very next tick.
    #[cfg(feature = "gpu-tests")]
    pub(crate) fn attach_soak_checkpoint(
        &mut self,
        store: &GpuCheckpointAssetStore,
        name: &str,
    ) -> Result<(), GameAppShellError> {
        let mut config = RuntimeConfig::deterministic_default(self.deterministic_seed, self.brain_class);
        config.features.gpu_backend_enabled = true;
        config.brain_policy.policy = alife_core::PolicyBackend::NeuralClosedLoopGpu;
        let base = PortableSaveFile::from_headless_world(
            name.to_owned(),
            &self.world,
            config,
            AssetManifest::empty(),
            Vec::new(),
        )?;
        let (save, _) = self.capture_checkpointed_save(base, store)?;
        self.attach_durable_checkpoint_boundary(store.root().join(format!("{name}.json")), store.root(), save)
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn restore_soak_with_checkpoints(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        store: &GpuCheckpointAssetStore,
        manifest: &AssetManifest,
        checkpoints: &[GpuBrainSaveState],
    ) -> Result<Self, GameAppShellError> {
        Self::restore_with_checkpoint_options(
            backend,
            world,
            deterministic_seed,
            brain_class,
            store,
            manifest,
            checkpoints,
            GpuLiveRuntimeConstructionOptions::soak(),
        )
    }

    pub fn checkpoint_brain(
        &mut self,
        organism_id: OrganismId,
        store: &GpuCheckpointAssetStore,
    ) -> Result<GpuBrainCheckpointWrite, GameAppShellError> {
        let handle = *self.handles.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = self.residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let memory = self.memories.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let topology = self.topologies.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let exact = self.exact_cognitive_state_for_checkpoint(organism_id, handle, resident, self.world.tick())?;
        let retained_learning =
            self.retained_learning.get(&organism_id.raw()).map(|recovery| RetainedLearningCapture {
                sealed_patch: &recovery.sealed_patch,
                neural_receptors: &recovery.neural_receptors,
                attempts: recovery.attempts,
                last_error_code: recovery.last_error.slug(),
            });
        let replay_patches = replay_patches_for_checkpoint(
            &mut self.backend,
            handle,
            organism_id,
            &self.restored_replay_patches,
            &self.sealed_patches,
            &self.last_sealed_patches,
        )?;
        let mut write = store.capture_brain_with_runtime_replay_state(
            &mut self.backend,
            handle,
            &resident.phenotype,
            &resident.compiler_inputs,
            resident.sleep_scheduler.state(),
            self.world.tick(),
            None,
            &replay_patches,
            GpuBrainSidecarCapture {
                sensor_profile: memory.profile(),
                memory,
                topology,
                tracked_objects: self.world.tracked_objects().save_state(organism_id)?,
                language_grounding: &resident.language_grounding,
                life_statistics: &resident.life_statistics,
                legacy_nano512_compatibility_receipt: resident.legacy_nano512_compatibility_receipt.as_ref(),
                retained_learning,
            },
        )?;
        write.attach_exact_cognitive_state(store, &exact)?;
        Ok(write)
    }

    fn exact_cognitive_state_for_checkpoint(
        &self,
        organism_id: OrganismId,
        handle: GpuBrainHandle,
        resident: &ResidentCognition,
        checkpoint_tick: Tick,
    ) -> Result<ExactCognitiveCheckpointState, GameAppShellError> {
        let v11_checkpoint = self.backend.backend().checkpoint_v11(handle)?;
        self.exact_cognitive_host_snapshot_with_prior(organism_id, resident, checkpoint_tick)?
            .with_captured_v11(&v11_checkpoint)
    }

    fn exact_cognitive_host_snapshot_with_prior(
        &self,
        organism_id: OrganismId,
        resident: &ResidentCognition,
        checkpoint_tick: Tick,
    ) -> Result<ExactCognitiveHostSnapshotV1, GameAppShellError> {
        let mut host = Self::exact_cognitive_host_snapshot(organism_id, resident, checkpoint_tick)?;
        host.private_semantic_prior =
            self.semantic_prior.as_ref().map(|p| p.snapshot(organism_id.raw())).transpose()?.flatten();
        host.private_training_sampling = self.private_training_sampling_for_checkpoint(organism_id)?;
        Ok(host)
    }

    fn exact_cognitive_host_snapshot(
        organism_id: OrganismId,
        resident: &ResidentCognition,
        checkpoint_tick: Tick,
    ) -> Result<ExactCognitiveHostSnapshotV1, GameAppShellError> {
        let mut cognitive_context =
            resident.last_cognitive_context.as_ref().and_then(StoredCognitiveContext::materialize).unwrap_or(
                CognitiveContextFrame::empty(
                    organism_id,
                    ExperienceSequenceId(resident.next_sequence.max(1)),
                    checkpoint_tick,
                )?,
            );
        cognitive_context.world_tick = checkpoint_tick;
        cognitive_context.attention.world_tick = checkpoint_tick;
        cognitive_context.validate_contract()?;

        let mut selected_motor_bundle = resident.last_selected_motor_bundle.as_deref().cloned();
        if let Some(bundle) = &mut selected_motor_bundle {
            bundle.tick = checkpoint_tick;
            bundle.validate_contract()?;
        }

        Ok(ExactCognitiveHostSnapshotV1 {
            organism_id,
            checkpoint_tick,
            approximate_cache: resident.approximate_cache.clone(),
            cognitive_context,
            predictor: resident.predictor.clone(),
            selected_motor_bundle,
            cognitive_work: resident.last_cognitive_work,
            sleep_state: resident.sleep_scheduler.state(),
            last_sleep_work: resident.last_sleep_work.clone(),
            structural_edit_receipts: resident.last_structural_edit_receipts.clone(),
            last_sleep_report: resident.last_sleep_report.clone(),
            private_semantic_prior: None,
            private_training_sampling: None,
        })
    }

    /// Archives each world-authoritative death before retiring its GPU resident.
    fn retire_dead_organisms(&mut self) -> Result<(), GameAppShellError> {
        let mut dead_ids = self
            .world
            .organism_registry()
            .iter()
            .filter(|record| !record.lifecycle().is_alive())
            .map(|record| record.organism_id())
            .collect::<Vec<_>>();
        dead_ids.sort_unstable_by_key(|organism_id| organism_id.raw());
        for organism_id in dead_ids {
            self.retire_organism(organism_id, "world-authoritative death")?;
        }
        Ok(())
    }

    pub fn begin_managed_pregnancy(
        &mut self,
        receipt: HabitatBreedingReceipt,
    ) -> Result<OrganismId, GameAppShellError> {
        if self.lineage_library.is_none() || self.lineage_run_id.is_none() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "Managed breeding requires a lineage archive".into(),
            });
        }
        if self.world.breeding_pair(receipt.first_parent, receipt.second_parent).is_none() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "Choose an adult male and an adult female who is not pregnant".into(),
            });
        }
        Ok(self.world.begin_managed_pregnancy(receipt)?)
    }

    /// Controlled laboratory cross for measuring inheritance and GPU admission.
    /// Player-directed breeding uses begin_managed_pregnancy.
    #[cfg(any(feature = "foundation-training", feature = "gpu-tests"))]
    pub fn execute_managed_breed(&mut self, receipt: HabitatBreedingReceipt) -> Result<OrganismId, GameAppShellError> {
        let max_live_id = self
            .world
            .organism_registry()
            .iter()
            .map(|record| record.organism_id().raw())
            .chain(self.world.organism_entity_ids().into_iter().map(|(organism_id, _)| organism_id.raw()))
            .chain(self.handles.keys().copied())
            .chain(self.residents.keys().copied())
            .chain(self.archive_birth_manifests.keys().copied())
            .max()
            .unwrap_or(0);
        let child_raw = max_live_id.checked_add(1).ok_or(ScaffoldContractError::InvalidId)?;
        let child_organism_id = OrganismId(child_raw);
        let conception_seed = receipt
            .tick
            .raw()
            .rotate_left(17)
            .wrapping_add(receipt.first_parent.raw().rotate_left(31))
            .wrapping_add(receipt.second_parent.raw().rotate_right(11))
            .wrapping_add(receipt.habitat_id.raw().rotate_left(7))
            .wrapping_add(0xC0A1_CE71_4A2D_0001);

        self.apply_managed_breed_receipt(receipt, child_organism_id, conception_seed)?;
        Ok(child_organism_id)
    }

    #[cfg(any(feature = "foundation-training", feature = "gpu-tests"))]
    pub fn apply_managed_breed_receipt(
        &mut self,
        receipt: HabitatBreedingReceipt,
        child_organism_id: OrganismId,
        conception_seed: u64,
    ) -> Result<(), GameAppShellError> {
        let invalid_receipt = |message: String| GameAppShellError::InvalidProductionFrontend { message };
        let expected = self
            .world
            .habitat_authority()
            .authorize_breeding(alife_world::HabitatBreedingRequest {
                habitat_id: receipt.habitat_id,
                first_parent: receipt.first_parent,
                second_parent: receipt.second_parent,
                kind: receipt.kind,
                actor: receipt.actor,
                tick: receipt.tick,
            })
            .map_err(|error| {
                invalid_receipt(format!("managed breeding receipt rejected by the live habitat authority: {error}"))
            })?;
        if receipt != expected
            || receipt.mode != alife_world::HabitatMode::Managed
            || receipt.kind != alife_world::HabitatBreedingKind::Explicit
            || receipt.tick != self.world.tick()
            || receipt.cognition_policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
        {
            return Err(invalid_receipt(
                "managed breeding receipt is stale or does not match the live authority".to_string(),
            ));
        }
        if self.lineage_library.is_none() || self.lineage_run_id.is_none() {
            return Err(invalid_receipt("managed breeding requires an attached lineage archive".to_string()));
        }

        child_organism_id.validate()?;
        let child_raw = child_organism_id.raw();
        if self.world.organism_registry().get(child_organism_id).is_some()
            || self.world.organism_entity_ids().into_iter().any(|(organism_id, _)| organism_id == child_organism_id)
            || self.handles.contains_key(&child_raw)
            || self.residents.contains_key(&child_raw)
            || self.archive_birth_manifests.contains_key(&child_raw)
        {
            return Err(invalid_receipt(format!("managed breeding child organism {child_raw} is already present")));
        }

        let current_tick = self.world.tick();
        let first_record = self
            .world
            .organism_registry()
            .get(receipt.first_parent)
            .cloned()
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let second_record = self
            .world
            .organism_registry()
            .get(receipt.second_parent)
            .cloned()
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let first_admission = first_record.authoritative_admission_at(current_tick)?;
        let second_admission = second_record.authoritative_admission_at(current_tick)?;
        for (organism_id, admission) in
            [(receipt.first_parent, &first_admission), (receipt.second_parent, &second_admission)]
        {
            let resident =
                self.residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let handle = self.handles.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            if *resident.genome != admission.phenotype.brain_genome
                || handle.organism_id() != organism_id
                || handle.phenotype_hash() != resident.phenotype.phenotype_hash()
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
        }

        let first_object =
            self.world.entity(first_admission.world_entity_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let second_object =
            self.world.entity(second_admission.world_entity_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if first_object.kind != WorldObjectKind::Agent
            || first_object.organism_id != Some(receipt.first_parent)
            || second_object.kind != WorldObjectKind::Agent
            || second_object.organism_id != Some(receipt.second_parent)
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }

        let child_genome =
            alife_core::CreatureGenome::reproduce(first_record.genome(), second_record.genome(), conception_seed)?;
        let child_phenotype = child_genome.express()?;
        let child_position = Vec3f::new(
            (first_object.position.x + second_object.position.x) * 0.5,
            (first_object.position.y + second_object.position.y) * 0.5,
            (first_object.position.z + second_object.position.z) * 0.5,
        );
        child_position.validate()?;
        let child_affinity = ((first_object.social_affinity + second_object.social_affinity) * 0.5).clamp(-1.0, 1.0);

        let mut candidate_world = self.world.clone();
        let child_entity_id = candidate_world.spawn_social_agent(
            &format!("organism-{child_raw}"),
            child_organism_id,
            child_position,
            child_affinity,
        )?;
        let child_record = WorldOrganismRecord::newborn(
            child_organism_id,
            child_entity_id,
            child_genome,
            child_phenotype,
            current_tick,
        )
        .map_err(|error| invalid_receipt(format!("managed breeding child record rejected: {error}")))?
        .with_parent_appearances(
            self.appearances
                .get(receipt.first_parent, first_record.genome().id)
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?,
            self.appearances
                .get(receipt.second_parent, second_record.genome().id)
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?,
        );
        candidate_world.register_organism_record(child_record)?;
        let mut authority = candidate_world.habitat_authority().clone();
        authority
            .register_creature(child_organism_id, receipt.habitat_id, current_tick)
            .map_err(|error| invalid_receipt(format!("managed breeding child habitat membership rejected: {error}")))?;
        candidate_world
            .replace_habitat_authority(authority)
            .map_err(|error| invalid_receipt(format!("managed breeding child habitat authority rejected: {error}")))?;
        candidate_world.validate_organism_bindings()?;
        validate_candidate_newborn(&candidate_world, child_organism_id)?;
        Self::compile_birth(&candidate_world, self.brain_class, self.sensor_profile, child_organism_id).map_err(
            |error| invalid_receipt(format!("managed newborn neural dependency cannot be admitted: {error}")),
        )?;

        self.world = candidate_world;
        self.reconcile_population()?;
        Ok(())
    }

    pub fn reconcile_population(&mut self) -> Result<(), GameAppShellError> {
        let live_ids = self.prospective_live_organism_ids();
        let population = live_ids.len();
        validate_sleep_journal_population(population, self.backend.runtime_profile().max_hot_brains)?;
        let resident_set_before = self.handles.keys().copied().collect::<BTreeSet<_>>();
        self.retire_dead_organisms()?;

        let retired = self.handles.keys().copied().filter(|raw| !live_ids.contains(raw)).collect::<Vec<_>>();
        for raw in retired {
            if self.lineage_library.is_some() && !self.archive_retirement_receipts.contains_key(&raw) {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: format!("organism {raw} must retire through the archive transaction before despawn"),
                });
            }
            let handle = *self.handles.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            self.backend.remove_brain(handle)?;
            self.handles.remove(&raw);
            self.residents.remove(&raw);
            let previous_memory = self.memories.remove(&raw);
            self.staged_memories_rollback.record_replaced(raw, previous_memory);
            self.topologies.remove(&raw);
        }

        const RECONCILE_COMPILE_BATCH_SIZE: usize = 8;
        let live_id_list: Vec<u64> = live_ids.into_iter().collect();
        let mut live_cursor = 0usize;
        let mut bindings_validated = false;
        while live_cursor < live_id_list.len() {
            let raw = live_id_list[live_cursor];
            if self.handles.contains_key(&raw) {
                if !self.residents.contains_key(&raw)
                    || !self.memories.contains_key(&raw)
                    || self.topologies.get(&raw).is_none_or(|sidecar| sidecar.organism_id().raw() != raw)
                {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
                live_cursor += 1;
                continue;
            }
            let mut batch_end = live_cursor;
            while batch_end < live_id_list.len()
                && batch_end - live_cursor < RECONCILE_COMPILE_BATCH_SIZE
                && !self.handles.contains_key(&live_id_list[batch_end])
            {
                batch_end += 1;
            }
            let batch_raws = &live_id_list[live_cursor..batch_end];
            let compiled_batch =
                Self::compile_birth_batch(&self.world, self.brain_class, self.sensor_profile, batch_raws);
            for (&raw, compiled) in batch_raws.iter().zip(compiled_batch) {
                let organism_id = OrganismId(raw);
                // Retired parents' cosmetics remain until all births are resolved.
                // Existing residents do not recompute or allocate appearance.
                let record = self
                    .world
                    .organism_registry()
                    .get(organism_id)
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                self.appearances.admit(record)?;
                let (phenotype, resident) = compiled.expect("compile_birth_batch completed earlier resident slot")?;
                let birth_manifest_digest = self.archive_birth_before_gpu_insert(organism_id, &resident)?;
                let linked_record = if let Some(digest) = birth_manifest_digest {
                    if !bindings_validated {
                        self.world.validate_organism_bindings()?;
                        bindings_validated = true;
                    }
                    let mut candidate_record = self
                        .world
                        .organism_registry()
                        .get(organism_id)
                        .cloned()
                        .ok_or(ScaffoldContractError::InvalidId)?;
                    candidate_record.link_birth_manifest(digest).map_err(|error| match error {
                        alife_world::OrganismRegistryError::InvalidRecord(core) => core,
                        _ => ScaffoldContractError::InvalidId,
                    })?;
                    Some(candidate_record)
                } else {
                    None
                };
                validate_candidate_newborn(&self.world, organism_id)?;
                let memory = Self::new_memory_sidecar(organism_id, &phenotype)?;
                let topology = TopologySidecar::new_profiled(
                    organism_id,
                    SensorProfileIdentity {
                        profile_id: self.sensor_profile.into(),
                        profile_schema_version: 1,
                        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
                    },
                    TopologicalMapConfig::default(),
                )?;
                let handle = self.backend.insert_brain(organism_id, phenotype)?;
                if handle.organism_id() != organism_id || handle.phenotype_hash() != resident.phenotype.phenotype_hash()
                {
                    self.backend.remove_brain(handle)?;
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
                if let Some(candidate_record) = linked_record {
                    if let Err(error) = self.world.replace_organism_record_exact(candidate_record) {
                        if let Err(cleanup_error) = self.backend.remove_brain(handle) {
                            return Err(GameAppShellError::InvalidProductionFrontend {
                                message: format!(
                                    "birth manifest link failed: {error}; GPU handle cleanup failed: {cleanup_error}"
                                ),
                            });
                        }
                        return Err(error.into());
                    }
                }
                if let Some(digest) = birth_manifest_digest {
                    self.archive_birth_manifests.insert(raw, digest);
                }
                self.handles.insert(raw, handle);
                self.residents.insert(raw, resident);
                let previous_memory = self.memories.insert(raw, memory);
                self.staged_memories_rollback.record_replaced(raw, previous_memory);
                self.topologies.insert(raw, std::sync::Arc::new(topology));
            }
            live_cursor = batch_end;
        }
        if !self.retain_sealed_patch_history {
            self.retain_bounded_replay_patches(&[]);
        }
        self.retain_live_last_sealed_patches();
        let resident_set_after = self.handles.keys().copied().collect::<BTreeSet<_>>();
        // Every resident was admitted above. Retirements can precede this call,
        // so compare cache size rather than only the before/after resident sets.
        if self.appearances.len() != resident_set_after.len() {
            self.appearances.retain_organisms(&resident_set_after);
        }
        self.sleep_journal_capacity.admit_population(population)?;
        if resident_set_after != resident_set_before {
            if let Err(error) = self.request_exact_population_checkpoint() {
                self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Attaches a lineage library to a restored runtime and backfills genetic
    /// manifests for residents whose original birth predates archive support.
    pub fn attach_lineage_archive(
        &mut self,
        config: LineageLibraryConfig,
        learned_capture_policy: ArchiveLearnedCapturePolicy,
    ) -> Result<(), GameAppShellError> {
        if self.lineage_library.is_some() || self.lineage_run_id.is_some() || !self.archive_birth_manifests.is_empty() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "lineage archive is already attached".to_string(),
            });
        }
        let mut library = LineageLibrary::open(config)?;
        self.restore_lineage_bindings(&mut library)?;
        self.lineage_library = Some(library);
        self.archive_learned_capture_policy = learned_capture_policy;
        Ok(())
    }

    /// Rebind saved births by digest. A later life can already exist for a
    /// resident when the player returns to an earlier save.
    fn restore_lineage_bindings(&mut self, library: &mut LineageLibrary) -> Result<(), GameAppShellError> {
        let published =
            self.published_lineage_boundary().ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: "lineage archive attachment requires the durable save boundary".to_string(),
            })?;
        let mut run = None;
        let mut bindings = BTreeMap::new();
        for (&raw, resident) in &self.residents {
            let id = OrganismId(raw);
            let record = self.world.organism_registry().get(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let Some(digest) = record.archive().birth_manifest_digest() else { continue };
            let Some(birth) = library.load_manifest_if_present(digest)? else { continue };
            validate_archived_birth(library, &birth, id, record.birth_tick(), self.sensor_profile, resident)?;
            // In a branched save the most recently admitted resident owns the
            // current run. Older residents keep their individual birth links.
            run = Some(birth.genetic.source_run_id);
            bindings.insert(raw, digest);
        }
        let mut run = run.unwrap_or_else(|| derive_lineage_run_id(published));
        for (&raw, resident) in &self.residents {
            if bindings.contains_key(&raw) {
                continue;
            }
            let id = OrganismId(raw);
            let record = self.world.organism_registry().get(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let digest =
                archive_birth_into_library(library, &run, id, record.birth_tick(), self.sensor_profile, resident)?;
            bindings.insert(raw, digest);
        }
        // Never overwrite a later branch when this save issues its next ID.
        if library.latest_manifest_for(&run, self.world.next_organism_id())?.is_some() {
            let base = derive_lineage_run_id(published);
            run = base.clone();
            let mut branch = 0u32;
            while library.latest_manifest_for(&run, self.world.next_organism_id())?.is_some() {
                branch = branch.checked_add(1).ok_or(ScaffoldContractError::InvalidId)?;
                run = format!("{base}-{branch}");
            }
        }
        self.lineage_run_id = Some(run);
        self.archive_birth_manifests = bindings;
        Ok(())
    }

    fn published_lineage_boundary(&self) -> Option<&GpuLoadedSaveManifest> {
        if let Some(durability) = &self.checkpoint_durability {
            Some(&durability.published)
        } else if let ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, .. } =
            &self.exact_checkpoint_work
        {
            Some(permit.published())
        } else {
            None
        }
    }

    /// Performs the canonical death transaction. The immutable life manifest
    /// and optional learned checkpoint are committed before GPU retirement,
    /// and the world entity is despawned only after the receipt exists.
    pub fn retire_organism(
        &mut self,
        organism_id: OrganismId,
        death_reason: &str,
    ) -> Result<ArchiveRetirementReceipt, GameAppShellError> {
        organism_id.validate()?;
        if death_reason.trim().is_empty() || death_reason.chars().count() > 160 {
            return Err(ScaffoldContractError::InvalidId.into());
        }
        let raw = organism_id.raw();
        let existing_receipt = self.archive_retirement_receipts.get(&raw).cloned();
        let Some(record) = self.world.organism_registry().get(organism_id).cloned() else {
            return existing_receipt
                .ok_or_else(|| GameAppShellError::Core(ScaffoldContractError::BrainOwnershipMismatch));
        };
        let death_tick = record.lifecycle().death_tick().ok_or(ScaffoldContractError::InvalidId)?;
        let world_entity_id = record.world_entity_id();
        let object = self.world.entity(world_entity_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if object.id != world_entity_id
            || object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(organism_id)
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let handle = self.handles.get(&raw).copied();
        if existing_receipt.is_none() && handle.is_none() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }

        let receipt = if let Some(receipt) = existing_receipt {
            receipt.validate_contract()?;
            receipt
        } else {
            let birth_manifest_digest = *self.archive_birth_manifests.get(&raw).ok_or_else(|| {
                GameAppShellError::InvalidProductionFrontend {
                    message: format!("organism {raw} has no committed genetic archive"),
                }
            })?;
            let archive_root = self
                .lineage_library
                .as_ref()
                .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                    message: "lineage archive is not attached".to_string(),
                })?
                .root()
                .to_path_buf();
            let checkpoint_retention = self.archive_learned_capture_policy.retention();
            let checkpoint_bytes = checkpoint_retention
                .map(|_| {
                    let checkpoint_store = GpuCheckpointAssetStore::new(archive_root)?;
                    let checkpoint = self.checkpoint_brain(organism_id, &checkpoint_store)?;
                    Ok::<_, GameAppShellError>(serde_json::to_vec(&serde_json::json!({
                        "save_state": checkpoint.save_state,
                        "manifest_entries": checkpoint.manifest_entries,
                        "checkpoint_digest": checkpoint.checkpoint_digest,
                    }))?)
                })
                .transpose()?;
            let final_experience_sequence =
                self.latest_sealed_patch_for(organism_id).map(|patch| patch.header().sequence_id);
            let resident = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let mut final_statistics = resident.life_statistics.clone();
            final_statistics.finalize(death_tick, death_reason)?;
            let statistics = serde_json::to_vec(&final_statistics)?;
            let receipt = self
                .lineage_library
                .as_mut()
                .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                    message: "lineage archive is not attached".to_string(),
                })?
                .archive_life(LifeArchiveInput {
                    birth_manifest_digest,
                    death_tick,
                    final_experience_sequence,
                    statistics_bytes: &statistics,
                    learned_checkpoint_bytes: checkpoint_bytes.as_deref(),
                    checkpoint_retention: checkpoint_retention.unwrap_or(ArchiveCheckpointRetention::TemporaryPeak),
                })?;
            receipt.validate_contract()?;
            self.archive_retirement_receipts.insert(raw, receipt.clone());
            receipt
        };

        // Saves predating archive support have no persisted birth link. Adopt
        // the backfill only when retiring, preserving a pristine load exactly.
        if record.archive().birth_manifest_digest().is_none() {
            let birth = self.archive_birth_manifest(organism_id).ok_or(ScaffoldContractError::InvalidId)?;
            self.world.link_birth_manifest(organism_id, birth)?;
        }
        self.world.link_life_manifest(organism_id, receipt.committed_manifest_digest)?;
        #[cfg(test)]
        if self.forced_retirement_post_receipt_failure {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "test-forced post-receipt retirement failure".to_string(),
            });
        }

        if let Some(handle) = handle {
            #[cfg(test)]
            {
                self.retirement_backend_removal_count = self.retirement_backend_removal_count.saturating_add(1);
            }
            self.backend.remove_brain(handle)?;
            self.handles.remove(&raw);
        }
        self.residents.remove(&raw);
        let previous_memory = self.memories.remove(&raw);
        self.staged_memories_rollback.record_replaced(raw, previous_memory);
        self.training_sampling_resume.remove(&raw);
        self.topologies.remove(&raw);
        self.retained_learning.remove(&raw);
        self.pending_recovery_sleep_edges.remove(&raw);
        let (final_record, _) = self.world.retire_dead_organism(organism_id)?;
        #[cfg(feature = "foundation-training")]
        self.training.terminal_biology.insert(raw, *final_record.biochemistry());
        // Archive completion supersedes unpublished live sleep transitions.
        // Workers already publishing an older checkpoint retain their inputs.
        self.pending_sleep_journal_entries.retain(|entry| entry.organism_id != organism_id);
        self.pending_exact_sleep_journal_entries.retain(|entry| entry.organism_id != organism_id);
        self.sleep_journal_neural_authorities.remove(&raw);
        self.presentation_retirements.insert(final_record.world_entity_id().raw());
        if !self.retain_sealed_patch_history {
            self.retain_bounded_replay_patches(&[]);
        }
        self.retain_live_last_sealed_patches();
        Ok(receipt)
    }

    pub fn archive_birth_manifest(&self, organism_id: OrganismId) -> Option<Blake3Digest> {
        self.archive_birth_manifests.get(&organism_id.raw()).copied()
    }

    pub fn archive_retirement_receipt(&self, organism_id: OrganismId) -> Option<&ArchiveRetirementReceipt> {
        self.archive_retirement_receipts.get(&organism_id.raw())
    }

    #[cfg(feature = "bevy-app")]
    pub(crate) fn player_lineage_archive(&self) -> Option<(&LineageLibrary, &str)> {
        Some((self.lineage_library.as_ref()?, self.lineage_run_id.as_deref()?))
    }

    pub fn take_presentation_retirements(&mut self) -> Vec<WorldEntityId> {
        std::mem::take(&mut self.presentation_retirements).into_iter().map(WorldEntityId).collect()
    }

    pub fn lineage_archive_manifest_count(&self) -> Result<Option<u64>, GameAppShellError> {
        self.lineage_library.as_ref().map(LineageLibrary::manifest_count).transpose().map_err(Into::into)
    }

    pub fn passive_life_statistics(&self, organism_id: OrganismId) -> Option<&PassiveLifeStatistics> {
        self.residents.get(&organism_id.raw()).map(|resident| &resident.life_statistics)
    }

    pub fn observe_passive_life_event(
        &mut self,
        organism_id: OrganismId,
        event: PassiveLifeEvent,
    ) -> Result<(), GameAppShellError> {
        self.residents
            .get_mut(&organism_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .life_statistics
            .observe(event)?;
        Ok(())
    }

    fn archive_birth_before_gpu_insert(
        &mut self,
        organism_id: OrganismId,
        resident: &ResidentCognition,
    ) -> Result<Option<Blake3Digest>, GameAppShellError> {
        if self.lineage_library.is_none() {
            return Ok(None);
        }
        if let Some(existing_digest) = self.archive_birth_manifests.get(&organism_id.raw()) {
            return Ok(Some(*existing_digest));
        }
        let source_run_id =
            self.lineage_run_id.as_deref().ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: "lineage archive source run id is missing".to_string(),
            })?;
        let digest = archive_birth_into_library(
            self.lineage_library.as_mut().expect("lineage library presence checked above"),
            source_run_id,
            organism_id,
            self.world.tick(),
            self.sensor_profile,
            resident,
        )?;
        Ok(Some(digest))
    }

    fn new_memory_sidecar(
        organism_id: OrganismId,
        phenotype: &alife_core::BrainPhenotype,
    ) -> Result<MemorySidecarState, ScaffoldContractError> {
        MemorySidecarState::new_profiled(
            organism_id,
            SensorProfileIdentity {
                profile_id: phenotype.sensor_profile().into(),
                profile_schema_version: 1,
                sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
            },
            MemoryBankConfig::for_newborn(phenotype)?,
        )
    }

    fn prepare_memory_compaction_at_sleep_commit(
        &mut self,
        organism_id: OrganismId,
        completed_sleep: SleepState,
    ) -> Result<(MemorySidecarState, MemoryCompactionReceipt), GameAppShellError> {
        let cycle_id = match completed_sleep.consolidation {
            ConsolidationState::Completed { request, .. } if request.cycle_id != 0 => request.cycle_id,
            _ => return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into()),
        };
        #[cfg(feature = "gpu-tests")]
        if self.forced_memory_preparation_failures.remove(&organism_id.raw()) {
            return Err(ScaffoldContractError::InvalidMemoryQuery.into());
        }
        let mut memory =
            self.memories.get(&organism_id.raw()).cloned().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let max_records_after =
            u32::try_from(memory.bank().capacity()).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
        let prepared = memory.prepare_compaction(cycle_id, max_records_after, 1)?;
        let receipt = memory.commit_compaction(prepared)?;
        Ok((memory, receipt))
    }

    fn retry_retained_learning(&mut self, organism_id: OrganismId, tick: Tick) -> Result<bool, GameAppShellError> {
        let raw = organism_id.raw();
        let Some(recovery) = self.retained_learning.get(&raw) else {
            return Ok(false);
        };
        let recovery_handle = recovery.handle;
        let recovery_pending = recovery.pending;
        let recovery_patch = recovery.sealed_patch.clone();
        let recovery_receptors = recovery.neural_receptors.clone();
        let current_handle = self.handles.get(&raw).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let pending_matches = match self.backend.pending_eligibility(current_handle) {
            Ok(pending) => current_handle == recovery_handle && pending == Some(recovery_pending),
            Err(error) => {
                return self.record_retained_retry_failure(
                    organism_id,
                    tick,
                    RetainedLearningErrorCode::from_error(&error),
                );
            }
        };
        let result = if pending_matches {
            self.bind_learning_development(current_handle, tick)
                .and_then(|()| {
                    self.backend.apply_sealed_outcome_batch(&[(current_handle, &recovery_patch, &recovery_receptors)])
                })
                .and_then(|mut receipts| receipts.pop().ok_or(ScaffoldContractError::LearningEvidenceMismatch))
        } else {
            Err(ScaffoldContractError::LearningEvidenceMismatch)
        };
        match result {
            Ok(receipt) => {
                self.post_irreversible_gpu_commit_fail_stop_armed = true;
                self.retained_learning.remove(&raw);
                self.last_learning_receipts.push(receipt);
                if !self.retain_sealed_patch_history {
                    self.retain_bounded_replay_patches(std::slice::from_ref(&recovery_patch));
                }
                Ok(false)
            }
            Err(error) => {
                self.record_retained_retry_failure(organism_id, tick, RetainedLearningErrorCode::from_error(&error))
            }
        }
    }

    fn record_retained_retry_failure(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        error: RetainedLearningErrorCode,
    ) -> Result<bool, GameAppShellError> {
        let raw = organism_id.raw();
        let attempts = {
            let recovery =
                self.retained_learning.get_mut(&raw).ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
            recovery.attempts = recovery.attempts.saturating_add(1);
            recovery.last_error = error;
            recovery.attempts
        };
        if attempts >= MAX_RETAINED_LEARNING_RETRIES
            && self
                .residents
                .get(&raw)
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .sleep_scheduler
                .state()
                .phase
                == SleepPhase::Awake
        {
            self.enter_recovery_sleep(organism_id, tick)?;
        }
        Ok(true)
    }

    fn curated_first_tick_residency_gate(&self) -> Result<Option<&GpuCuratedResidencyReceipt>, GameAppShellError> {
        let reject = || GameAppShellError::InvalidProductionFrontend {
            message: "curated first tick residency receipt is absent or mismatched".to_string(),
        };
        let Some(plan) = self.retained_curated_founder_gpu_residency_plan.as_ref() else {
            return if self.curated_first_tick_pending || self.retained_curated_founder_gpu_residency_receipt.is_some() {
                Err(reject())
            } else {
                Ok(None)
            };
        };
        if plan.state != CuratedFounderGpuResidencyState::Committed {
            return Err(reject());
        }
        if !self.curated_first_tick_pending {
            return Ok(None);
        }
        if curated_founder_gpu_residency_plan_fingerprint(plan) != plan.fingerprint
            || plan.world_tick > self.world.tick()
        {
            return Err(reject());
        }
        let receipt = self.retained_curated_founder_gpu_residency_receipt.as_ref().ok_or_else(reject)?;
        if !receipt.submission_completed
            || receipt.generation_fingerprint != plan.fingerprint
            || receipt.backend_hardware_generation != self.backend.hardware_receipt().generation
            || receipt.ordered_residents.len() != plan.entries.len()
            || self.handles.len() != receipt.ordered_residents.len()
            || self.residents.len() != receipt.ordered_residents.len()
            || self.memories.len() != receipt.ordered_residents.len()
            || self.topologies.len() != receipt.ordered_residents.len()
            || receipt.ordered_residents.is_empty()
        {
            return Err(reject());
        }

        let world_bindings = self.world.organism_entity_ids();
        for (entry, resident) in plan.entries.iter().zip(&receipt.ordered_residents) {
            let world_entity_id = WorldEntityId(resident.opaque_target_identity.raw());
            if world_entity_id.validate().is_err()
                || resident.organism_id != entry.organism_id
                || resident.opaque_target_identity.raw() != entry.world_entity_id.raw()
                || resident.exact_phenotype_hash != entry.projection.receipt().phenotype_hash()
                || resident.exact_foundation_hash != entry.projection.foundation_asset_digest()
                || !world_bindings.iter().any(|(organism_id, bound_entity_id)| {
                    *organism_id == resident.organism_id && *bound_entity_id == world_entity_id
                })
            {
                return Err(reject());
            }
            let Some(handle) = self.handles.get(&resident.organism_id.raw()) else {
                return Err(reject());
            };
            if *handle != resident.handle
                || handle.organism_id() != resident.organism_id
                || handle.phenotype_hash() != resident.exact_phenotype_hash
            {
                return Err(reject());
            }
        }
        Ok(Some(receipt))
    }

    pub fn tick(&mut self) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        Ok(match self.tick_outcome()? {
            GpuLiveTickOutcome::Progressed(summaries) => summaries,
            GpuLiveTickOutcome::NoProgress(_) => Vec::new(),
        })
    }

    pub fn tick_outcome(&mut self) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.timed_device_tick(SleepProgress::Device)
    }

    /// Research opt-in for this tick only. A new, validated Rest bout with
    /// residual pressure can start a normal GPU cycle. Ordinary ticks (also
    /// after reload) finish an admitted cycle without opting into another.
    pub fn tick_outcome_with_rest_onset_v1(&mut self) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.timed_device_tick(SleepProgress::DeviceWithRestOnsetV1)
    }

    fn timed_device_tick(&mut self, progress: SleepProgress<'_>) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        let started = self.performance_measurement_enabled.then(Instant::now);
        let result = self.tick_with_sleep_progress_outcome(progress);
        self.performance_metrics.tick_calls = self.performance_metrics.tick_calls.saturating_add(1);
        record_optional_elapsed_ns(&mut self.performance_metrics.tick_wall_ns, started);
        result
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn live_cognitive_presentation_snapshots(
        &self,
        summaries: &[LiveBrainTickSummary],
    ) -> Vec<LiveCognitivePresentationSnapshot> {
        summaries
            .iter()
            .filter_map(|summary| {
                let organism_id = summary.organism_id;
                let resident = self.residents.get(&organism_id.raw())?;
                let memory = self.memories.get(&organism_id.raw());
                let topology = self.topologies.get(&organism_id.raw());
                let sleep = resident.sleep_scheduler.state();
                let learning_active = if self
                    .last_learning_receipts
                    .iter()
                    .any(|receipt| receipt.handle.organism_id() == organism_id)
                {
                    Some(true)
                } else if self.last_post_seal_learning_failures.iter().any(|failure| failure.organism_id == organism_id)
                    || self.retained_learning.contains_key(&organism_id.raw())
                {
                    Some(false)
                } else {
                    None
                };
                let last_consolidated_tick = resident
                    .last_sleep_work
                    .as_ref()
                    .filter(|work| matches!(work.status, alife_core::sleep::SleepWorkStatus::Consolidated))
                    .map(|work| work.tick.raw());
                let topology_counts = topology.map(|sidecar| sidecar.counts());

                Some(LiveCognitivePresentationSnapshot {
                    organism_id,
                    brain_class_id: Some(resident.phenotype.brain_class_id().raw()),
                    brain_neuron_count: Some(resident.phenotype.neuron_count()),
                    fast_memory_count: memory.and_then(|memory| u32::try_from(memory.bank().fast_len()).ok()),
                    lifetime_memory_count: memory.and_then(|memory| u32::try_from(memory.bank().lifetime_len()).ok()),
                    concept_count: topology_counts.map(|counts| counts.concepts),
                    unresolved_gap_count: topology_counts.map(|counts| counts.unresolved_gaps),
                    learning_active,
                    sleep_phase_raw: Some(sleep.phase.raw()),
                    consolidation_state_raw: Some(sleep.consolidation.kind_raw()),
                    last_consolidated_tick,
                    topology_update_count: Some(summary.topology_updates),
                })
            })
            .collect()
    }

    pub fn request_recovery_sleep(&mut self, organism_id: OrganismId) -> Result<SleepTransition, GameAppShellError> {
        let world_tick = self.world.tick();
        let record =
            self.world.organism_registry().get(organism_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if !record.lifecycle().is_alive() {
            return Err(ScaffoldContractError::InvalidId.into());
        }
        self.enter_recovery_sleep(organism_id, world_tick)
    }

    fn enter_recovery_sleep(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
    ) -> Result<SleepTransition, GameAppShellError> {
        let resident =
            self.residents.get_mut(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let source = resident.sleep_scheduler.state();
        if source.phase != SleepPhase::Awake {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "recovery sleep requires an Awake organism; an existing sleep cycle cannot be restarted"
                    .to_string(),
            });
        }
        let transition = resident.sleep_scheduler.force_recovery_sleep(tick)?;
        self.pending_recovery_sleep_edges
            .entry(organism_id.raw())
            .or_insert(PendingRecoverySleepEdge { source, target: resident.sleep_scheduler.state() });
        Ok(transition)
    }

    pub fn tick_with_sleep_driver<D: GpuSleepConsolidationDriver>(
        &mut self,
        driver: &mut D,
    ) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        Ok(match self.tick_with_sleep_progress_outcome(SleepProgress::External(driver))? {
            GpuLiveTickOutcome::Progressed(summaries) => summaries,
            GpuLiveTickOutcome::NoProgress(_) => Vec::new(),
        })
    }

    fn tick_with_sleep_progress_outcome(
        &mut self,
        progress: SleepProgress<'_>,
    ) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.try_tick_with_sleep_progress(progress).inspect_err(|error| {
            // A terminal gameplay error can stop every subsequent poll even
            // when the persistence worker itself has not reported an error.
            if self.backend.authority().ensure_neural_actions_available().is_err() {
                self.fail_queued_manual_checkpoint(error);
            }
        })
    }

    fn try_tick_with_sleep_progress(
        &mut self,
        mut progress: SleepProgress<'_>,
    ) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.backend.ensure_neural_actions_available()?;
        self.post_irreversible_gpu_commit_fail_stop_armed = false;
        self.poll_sleep_journal_publication()?;
        if self.checkpoint_waits_for_journal() {
            return Ok(GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending));
        }
        let checkpoint_poll_started = self.performance_measurement_enabled.then(Instant::now);
        self.poll_exact_population_checkpoint()?;
        self.performance_metrics.exact_checkpoint_poll_calls =
            self.performance_metrics.exact_checkpoint_poll_calls.saturating_add(1);
        self.performance_metrics.exact_checkpoint_poll_wall_ns = self
            .performance_metrics
            .exact_checkpoint_poll_wall_ns
            .saturating_add(checkpoint_poll_started.map_or(0, elapsed_ns));
        self.backend.ensure_neural_actions_available()?;
        if let Some(reason) = no_progress_reason_for_checkpoint_stage(self.exact_checkpoint_coordinator.stage()) {
            return Ok(GpuLiveTickOutcome::NoProgress(reason));
        }
        match self.preflight_sleep_journal_tick() {
            Ok(Some(reason)) => return Ok(GpuLiveTickOutcome::NoProgress(reason)),
            Ok(None) => {}
            Err(error) => {
                if self.post_irreversible_gpu_commit_fail_stop_armed
                    || self.exact_checkpoint_coordinator.stage() == ExactPopulationCheckpointStageV1::Failed
                {
                    self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                }
                self.post_irreversible_gpu_commit_fail_stop_armed = false;
                return Err(error);
            }
        }
        // A retained learning retry must finish on the kernels that produced
        // its pending eligibility. Swap only before staging a fresh tick.
        #[cfg(feature = "hot-reload")]
        if self.retained_learning.is_empty() && self.next_shader_poll.is_some_and(|deadline| Instant::now() >= deadline)
        {
            use std::io::Write as _;
            let delay_ms = match self.backend.reload_shaders_from_disk_if_changed() {
                Ok(changed) => {
                    if changed {
                        let _ = writeln!(std::io::stderr(), "Reloaded GPU cognition shaders.");
                    }
                    250
                }
                Err(error) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "Keeping previous GPU cognition shaders after reload failed: {error}"
                    );
                    2000
                }
            };
            self.next_shader_poll = Some(Instant::now() + std::time::Duration::from_millis(delay_ms));
        }
        let world_tick_before = self.world.tick().raw();
        let measure_clone_wall_time = self.performance_measurement_enabled;
        let staged_sleep = StagedSleepAuthority::capture(self);
        let (result, clone_sample) = tick_with_sleep_progress_inner(self, measure_clone_wall_time, |runtime| {
            runtime.tick_with_sleep_progress_staged(&mut progress)
        });
        if result.is_err() {
            #[cfg(feature = "foundation-training")]
            {
                self.training.steps.clear();
                self.training.recent_activity.clear();
                self.training.terminal_biology.clear();
            }
            #[cfg(feature = "world-epoch")]
            self.epoch_final_ticks.clear();
            staged_sleep.restore(self);
        } else {
            self.staged_sealed_patches_rollback = StagedSealedPatchesRollback::Inactive;
            self.staged_memories_rollback.commit();
            self.staged_last_sealed_patches_rollback = StagedLastSealedPatchesRollback::Inactive;
        }
        self.performance_metrics.rollback_clone_calls = self.performance_metrics.rollback_clone_calls.saturating_add(1);
        if measure_clone_wall_time {
            self.performance_metrics.rollback_clone_wall_ns =
                self.performance_metrics.rollback_clone_wall_ns.saturating_add(clone_sample.total_wall_ns);
            self.performance_metrics.rollback_world_clone_task_ns =
                self.performance_metrics.rollback_world_clone_task_ns.saturating_add(clone_sample.world_task_ns);
            self.performance_metrics.rollback_residents_clone_task_ns = self
                .performance_metrics
                .rollback_residents_clone_task_ns
                .saturating_add(clone_sample.residents_task_ns);
        }
        self.performance_metrics.rollback_resident_rows =
            self.performance_metrics.rollback_resident_rows.saturating_add(clone_sample.resident_rows);
        self.performance_metrics.rollback_world_object_rows =
            self.performance_metrics.rollback_world_object_rows.saturating_add(clone_sample.world_object_rows);
        if result.is_ok() && self.world.tick().raw() > world_tick_before {
            self.performance_metrics.rollback_clone_progress_calls =
                self.performance_metrics.rollback_clone_progress_calls.saturating_add(1);
        } else {
            self.performance_metrics.rollback_clone_zero_progress_calls =
                self.performance_metrics.rollback_clone_zero_progress_calls.saturating_add(1);
        }
        // Host staging can restore the world and resident maps, but it cannot
        // undo a committed GPU learning or sleep-promotion transaction.
        if result.is_err() && self.post_irreversible_gpu_commit_fail_stop_armed {
            self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
        }
        self.post_irreversible_gpu_commit_fail_stop_armed = false;
        if let Err(error) = &result {
            let contract_error = match error {
                GameAppShellError::Core(error)
                | GameAppShellError::GpuRuntime(alife_runtime::GpuRuntimeError::Core(error)) => Some(error),
                _ => None,
            };
            if let Some(error) = contract_error {
                self.backend.record_contract_failure(error);
            }
        }
        result.map(GpuLiveTickOutcome::Progressed)
    }

    /// Shared neural-session authority used by gameplay and laboratory hosts.
    pub const fn session_authority(&self) -> &GpuSessionAuthority {
        self.backend.authority()
    }

    pub fn request_manual_checkpoint(
        &mut self,
        destination: PathBuf,
    ) -> Result<GpuManualCheckpointRequestDisposition, GameAppShellError> {
        self.backend.ensure_neural_actions_available()?;
        if destination.as_os_str().is_empty() {
            return Err(ScaffoldContractError::InvalidId.into());
        }
        // Take the lower bound before starting a capture. A pre-existing one
        // can predate edits made while the simulation clock was paused.
        let earliest_transaction = self.exact_checkpoint_coordinator.next_transaction_id();
        let checkpoint_tick = self.world.tick();
        if self.sleep_journal_publication_worker.is_some() || !self.pending_sleep_journal_entries.is_empty() {
            if let Some(pending) = &self.manual_checkpoint_waiting_for_sleep_journal {
                return if pending == &destination {
                    self.manual_checkpoint_status = GpuManualCheckpointStatus::Queued { destination, checkpoint_tick };
                    Ok(GpuManualCheckpointRequestDisposition::Coalesced)
                } else {
                    Err(ScaffoldContractError::ConsolidationGenerationMismatch.into())
                };
            }
            self.manual_checkpoint_waiting_for_sleep_journal = Some(destination.clone());
            self.manual_checkpoint_status = GpuManualCheckpointStatus::Queued { destination, checkpoint_tick };
            return Ok(GpuManualCheckpointRequestDisposition::Queued);
        }
        if !self.exact_checkpoint_coordinator.is_active() {
            let origin = if self.exact_checkpoint_waiting_for_sleep_journal {
                ExactCheckpointOrigin::Automatic
            } else {
                ExactCheckpointOrigin::Manual
            };
            self.start_population_checkpoint(origin)?;
        }
        self.exact_checkpoint_coordinator.active_identity().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let disposition = self.exact_checkpoint_coordinator.request_manual(ManualCheckpointRequestV1 {
            earliest_transaction,
            checkpoint_tick,
            destination: destination.clone(),
        });
        match disposition {
            ExactCheckpointRequestDispositionV1::ManualQueued => {
                self.manual_checkpoint_status = GpuManualCheckpointStatus::Queued { destination, checkpoint_tick };
                Ok(GpuManualCheckpointRequestDisposition::Queued)
            }
            ExactCheckpointRequestDispositionV1::ManualCoalesced => {
                self.manual_checkpoint_status = GpuManualCheckpointStatus::Queued { destination, checkpoint_tick };
                Ok(GpuManualCheckpointRequestDisposition::Coalesced)
            }
            _ => Err(ScaffoldContractError::ConsolidationGenerationMismatch.into()),
        }
    }

    pub const fn manual_checkpoint_status(&self) -> &GpuManualCheckpointStatus {
        &self.manual_checkpoint_status
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn live_save_authority_view(&self) -> Result<LiveRuntimeSaveAuthorityView, GameAppShellError> {
        let save_id = self.canonical_save_id.clone().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let mut organism_ids =
            self.world.organism_registry().iter().map(|record| record.organism_id()).collect::<Vec<_>>();
        organism_ids.sort_unstable_by_key(|organism_id| organism_id.raw());
        let resident_ids = self.handles.keys().copied().map(OrganismId).collect::<Vec<_>>();
        if organism_ids != resident_ids {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        for memory in self.memories.values() {
            if memory.profile().profile()? != self.sensor_profile {
                return Err(ScaffoldContractError::SensorProfileMismatch.into());
            }
        }
        Ok(LiveRuntimeSaveAuthorityView {
            save_id,
            deterministic_seed: self.deterministic_seed,
            sensor_profile: self.sensor_profile,
            organism_ids,
        })
    }

    pub fn sealed_patches(&self) -> &[ExperiencePatch] {
        &self.sealed_patches
    }

    fn retain_bounded_replay_patches(&mut self, additions: &[ExperiencePatch]) {
        retain_bounded_replay_patches(
            &self.residents,
            &mut self.sealed_patches,
            &mut self.sealed_patch_counts,
            &mut self.staged_sealed_patches_rollback,
            additions,
        );
    }

    pub(super) fn retain_live_last_sealed_patches(&mut self) {
        if self.last_sealed_patches.iter().all(|patch| self.handles.contains_key(&patch.header().organism_id.raw())) {
            return;
        }
        materialize_staged_last_sealed_patches_rollback(
            &mut self.staged_last_sealed_patches_rollback,
            &self.last_sealed_patches,
        );
        self.last_sealed_patches.retain(|patch| self.handles.contains_key(&patch.header().organism_id.raw()));
    }

    /// Returns the canonical latest sealed patch for one live organism.
    fn latest_sealed_patch_for(&self, organism_id: OrganismId) -> Option<&ExperiencePatch> {
        self.last_sealed_patches.iter().find(|patch| patch.header().organism_id == organism_id)
    }

    /// Returns the canonical latest sealed patch across the live population.
    fn latest_sealed_patch(&self) -> Option<&ExperiencePatch> {
        self.last_sealed_patches
            .iter()
            .max_by_key(|patch| (patch.header().world_tick.raw(), patch.header().sequence_id.raw()))
    }

    pub(crate) const fn sealed_patch_count(&self) -> usize {
        self.sealed_patch_count
    }

    pub(crate) fn last_sealed_patches(&self) -> &[ExperiencePatch] {
        &self.last_sealed_patches
    }

    /// Switches an explicit no-sleep benchmark fixture from its populated
    /// stimulus phase to an isolated phase. The world still owns the resulting
    /// unscored candidate set; this method never supplies a score or action.
    pub(crate) fn enter_isolated_benchmark_phase(&mut self) -> Result<(), GameAppShellError> {
        if self.schedule_sleep {
            return Err(ScaffoldContractError::InvalidPerceptionFrame.into());
        }
        let mut agent_ordinal = 0_u32;
        let mut stimulus_ordinal = 0_u32;
        for object in self.world.object_snapshots() {
            let position = if object.organism_id.is_some() {
                let position = Vec3f::new(agent_ordinal as f32 * 1_024.0, 0.0, 0.0);
                agent_ordinal = agent_ordinal.checked_add(1).ok_or(ScaffoldContractError::ScalarOutOfRange)?;
                position
            } else {
                let position = Vec3f::new(-1_000_000.0 - stimulus_ordinal as f32 * 1_024.0, 0.0, 0.0);
                stimulus_ordinal = stimulus_ordinal.checked_add(1).ok_or(ScaffoldContractError::ScalarOutOfRange)?;
                position
            };
            self.world.editor_move_object(object.id, position)?;
        }
        Ok(())
    }

    /// Resets the one populated benchmark observer after warmup and creates a
    /// fresh ordinary food object, so measured causal work cannot depend on a
    /// stimulus consumed during the unmeasured phase.
    pub(crate) fn prepare_measured_benchmark_phase(&mut self) -> Result<(), GameAppShellError> {
        if self.schedule_sleep {
            return Err(ScaffoldContractError::InvalidPerceptionFrame.into());
        }
        let observer_entity = self
            .world
            .organism_entity_ids()
            .into_iter()
            .find_map(|(organism_id, entity_id)| (organism_id == OrganismId(1)).then_some(entity_id))
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.world.editor_move_object(observer_entity, Vec3f::ZERO)?;
        self.world.editor_spawn_object(WorldEditorSpawnSpec {
            label: "benchmark-measured-food".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: Vec3f::new(1.5, 0.0, 0.0),
            nutrition: 0.2,
            hazard_pain: 0.0,
            radius: 0.2,
            token_id: None,
        })?;
        Ok(())
    }

    /// Engine-neutral world snapshot paired with an explicit GPU checkpoint.
    /// It contains no GPU handles or neural payloads.
    pub fn world_snapshot(&self) -> HeadlessWorld {
        self.world.clone()
    }

    // Both the desktop host and offline training host borrow this view.
    #[cfg_attr(not(any(feature = "bevy-app", feature = "foundation-training")), allow(dead_code))]
    pub(crate) const fn world(&self) -> &HeadlessWorld {
        &self.world
    }

    #[cfg(feature = "bevy-app")]
    pub(crate) fn set_island_hatch_limit(&mut self, limit: u8) {
        self.world.set_island_hatch_limit(limit);
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn seed_clay_forms(
        &mut self,
        forms: &[std::sync::Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>],
    ) {
        self.world.seed_clay_forms(forms);
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn shape_island(
        &mut self,
        action: alife_world::Shape,
    ) -> Result<std::sync::Arc<alife_world::Village>, &'static str> {
        self.world.shape_island(action)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn restore_village(&mut self, design: std::sync::Arc<alife_world::Village>) -> Result<(), &'static str> {
        self.world.restore_village(design)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn advance_shaping(
        &mut self,
        seconds: f32,
        held: Option<u64>,
        growth: Option<([f32; 2], f32)>,
    ) -> Result<(), ScaffoldContractError> {
        self.world.advance_shaping(seconds, held, growth)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn set_studio_drafts(
        &mut self,
        forms: Vec<std::sync::Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>>,
    ) {
        self.world.set_studio_drafts(forms);
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn reserve_clay_ball(&mut self, id: Option<WorldEntityId>) -> bool {
        self.world.reserve_clay_ball(id)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn dock_held_clay(&mut self, id: WorldEntityId, piece: u64) -> bool {
        self.world.dock_held_clay(id, piece)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn load_station_ball(&mut self, id: WorldEntityId, piece_id: u64) -> bool {
        self.world.load_station_ball(id, piece_id)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn create_studio_ball(
        &mut self,
        piece_id: u64,
        form: std::sync::Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        self.world.create_studio_ball(piece_id, form)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn fire_clay_ball(&mut self, ball: WorldEntityId) -> Result<bool, ScaffoldContractError> {
        self.world.fire_clay_ball(ball)
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn accept_clay_form(
        &mut self,
        ball: WorldEntityId,
        form: bevy_ferracotta::ferracotta_core::CreatureBlueprint,
    ) -> Result<(), ScaffoldContractError> {
        self.world.accept_clay_form(ball, form)
    }

    pub fn world_seed(&self) -> u64 {
        self.world.seed()
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn creature_appearance(
        &self,
        organism_id: OrganismId,
        genome_id: alife_core::GenomeId,
        world_entity_id: WorldEntityId,
    ) -> Option<CreatureAppearanceGenome> {
        let record = self.world.organism_registry().get(organism_id)?;
        if record.genome().id != genome_id || record.world_entity_id() != world_entity_id {
            return None;
        }
        self.appearances.get(organism_id, genome_id)
    }

    /// Change only canonical identity metadata; GPU learning and ownership stay resident.
    pub fn rename_player_creature(
        &mut self,
        id: WorldEntityId,
        name: &str,
    ) -> Result<(), alife_world::RenameAgentError> {
        rename_player_creature_in_world(&mut self.world, id, name)
    }

    /// Places one bounded food resource through canonical world authority.
    /// The candidate world is fully validated before it replaces live state.
    pub fn place_player_food(&mut self, position: Vec3f) -> Result<PlayerResourcePlacementReceipt, GameAppShellError> {
        place_food_in_world(&mut self.world, position)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn place_player_food_variety(
        &mut self,
        position: Vec3f,
        variety: alife_world::FoodVariety,
    ) -> Result<PlayerResourcePlacementReceipt, GameAppShellError> {
        place_food_variety_in_world(&mut self.world, position, variety)
    }

    /// The Hand acts on a world-owned garden bed; no organism is instructed to eat.
    pub fn tend_player_orchard(
        &mut self,
        tile: alife_world::VoxelTileCoord,
    ) -> Result<alife_world::orchard::OrchardReceipt, GameAppShellError> {
        Ok(self.world.tend_orchard(tile)?)
    }

    pub fn reseat_player_orchard_planter(
        &mut self,
        source: alife_world::orchard::OrchardBed,
        to: alife_world::VoxelTileCoord,
    ) -> Result<alife_world::orchard::OrchardBed, GameAppShellError> {
        Ok(self.world.reseat_orchard_planter(source, to)?)
    }

    pub fn offer_orchard_fruit(
        &mut self,
        recipient: WorldEntityId,
        tile: alife_world::VoxelTileCoord,
    ) -> Result<WorldEntityId, GameAppShellError> {
        Ok(self.world.offer_orchard_fruit(recipient, tile)?)
    }

    /// Reposition loose food without changing its identity or creature state.
    pub fn move_player_food(&mut self, source: WorldEntityId, position: Vec3f) -> Result<Vec3f, GameAppShellError> {
        move_food_in_world(&mut self.world, source, position)
    }

    pub fn roll_player_toy(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> {
        Ok(self.world.roll_player_toy(id, offset)?)
    }

    pub fn nudge_player_ball(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> {
        Ok(self.world.nudge_player_ball(id, offset)?)
    }

    pub fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
        self.world.lead_by_hand(id, target)
    }

    pub fn stop_leading(&mut self) {
        self.world.stop_leading();
    }

    pub fn begin_player_hold(&mut self, source: WorldEntityId) -> Result<Vec3f, GameAppShellError> {
        Ok(self.world.begin_player_hold(source)?)
    }

    pub fn move_player_hold(&mut self, ground: Vec3f) -> Result<Vec3f, GameAppShellError> {
        Ok(self.world.move_player_hold(ground)?)
    }

    pub fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, GameAppShellError> {
        Ok(self.world.release_player_hold()?)
    }

    pub fn store_held_item(&mut self, id: WorldEntityId) -> Result<(), GameAppShellError> {
        Ok(self.world.store_held_item(id)?)
    }

    pub fn take_stored_item(&mut self, id: WorldEntityId, ground: Option<Vec3f>) -> Result<(), GameAppShellError> {
        Ok(self.world.take_stored_item(id, ground)?)
    }

    pub fn provide_player_care(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        praise: bool,
    ) -> Result<(), GameAppShellError> {
        self.world.queue_player_care(organism, source, praise)?;
        Ok(())
    }

    /// Queue one of the four player interactions (praise, scold, pet, slap)
    /// through canonical world authority. Returns the queue outcome: unperceived
    /// cues (e.g. zero hearing or sleeping non-damaging care) receive no dose,
    /// and callers must not present them as queued.
    pub fn provide_player_interaction_v1(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError> {
        if !kind.is_damaging()
            && self
                .residents
                .get(&organism.raw())
                .is_some_and(|resident| resident.sleep_scheduler.state().phase != SleepPhase::Awake)
        {
            // Validate target and source reachability first so invalid or
            // out-of-range calls still reject cleanly.
            let mut probe = self.world.clone();
            probe.queue_player_interaction_v1(organism, source, kind)?;
            return Ok(alife_world::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
        }
        Ok(self.world.queue_player_interaction_v1(organism, source, kind)?)
    }

    /// A bounded pool of reusable physical playthings. Offers inspection and
    /// contact without stealing a toy from another creature or setting intent,
    /// chemical reward, or social relationship.
    pub fn offer_player_play(&mut self, organism: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
        Ok(self.world.offer_player_play(organism)?)
    }

    pub fn residency_summary(&self) -> GpuLiveResidencySummary {
        GpuLiveResidencySummary {
            handle_count: self.handles.len(),
            resident_count: self.residents.len(),
            memory_sidecar_count: self.memories.len(),
            topology_sidecar_count: self.topologies.len(),
        }
    }

    /// Authorizes structured education against the live world's habitat authority.
    pub fn authorize_structured_education(
        &self,
        organism_id: OrganismId,
        habitat_id: HabitatId,
        actor: HabitatActor,
    ) -> Result<HabitatPermissionReceipt, HabitatAuthorityError> {
        self.world.habitat_authority().authorize_operation(HabitatOperationRequest {
            habitat_id,
            organism_id,
            operation: HabitatOperation::StructuredEducation,
            actor,
            tick: self.world.tick(),
        })
    }

    /// Executes an authorized school action against the live learner and GPU
    /// cognition. The teacher cue is ordinary spatial perception, and the
    /// resulting sealed tick is published by the existing production loop.
    pub fn execute_structured_education(
        &mut self,
        receipt: HabitatPermissionReceipt,
    ) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        let expected = self
            .authorize_structured_education(receipt.organism_id, receipt.habitat_id, receipt.actor)
            .map_err(|error| GameAppShellError::InvalidProductionFrontend {
                message: format!("structured education receipt rejected by the live habitat authority: {error}"),
            })?;
        if receipt != expected || receipt.tick != self.world.tick() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "structured education receipt is stale or does not match the live authority".to_string(),
            });
        }
        if !self.residents.contains_key(&receipt.organism_id.raw()) {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "structured education learner {} is not admitted to live GPU cognition",
                    receipt.organism_id.raw()
                ),
            });
        }
        let sensory = self.world.sensory_report(receipt.organism_id, receipt.tick)?;
        if sensory.core_snapshot.language_context.teacher_channel_marker.is_none() {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "structured education requires a grounded teacher perception".to_string(),
            });
        }

        let summaries = self.tick()?;
        let learner_summary =
            summaries.iter().find(|summary| summary.organism_id == receipt.organism_id).ok_or_else(|| {
                GameAppShellError::InvalidProductionFrontend {
                    message: format!(
                        "structured education learner {} did not receive a live GPU summary",
                        receipt.organism_id.raw()
                    ),
                }
            })?;
        if !learner_summary.patch_sealed {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "structured education learner {} did not seal a live experience patch",
                    receipt.organism_id.raw()
                ),
            });
        }
        Ok(summaries)
    }

    #[cfg(feature = "bevy-app")]
    pub(crate) fn replace_habitat_authority(
        &mut self,
        authority: alife_world::HabitatAuthority,
    ) -> Result<(), alife_world::HabitatAuthorityError> {
        self.world.replace_habitat_authority(authority)
    }

    pub fn emit_player_tokens(
        &mut self,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<alife_core::LanguageTokenId>,
    ) -> Result<alife_world::AudibleUtterance, GameAppShellError> {
        Ok(self.world.emit_player_tokens(addressee, source_position, tokens)?)
    }

    pub fn active_utterances(&self) -> Vec<alife_world::AudibleUtterance> {
        self.world.audible_utterances()
    }

    /// Bitmask over the 64 `LearnedAliasDialect` novel token slots (`129..=192`) that are already
    /// recorded in any resident creature's `LanguageGroundingLedger`, so UI speech translation
    /// never reuses a learned token ID for an unrelated new word.
    pub fn reserved_learned_alias_token_mask(&self) -> u64 {
        let mut mask = 0_u64;
        for resident in self.residents.values() {
            for entry in resident.language_grounding.entries() {
                let raw = entry.token.raw();
                if (129..=192).contains(&raw) {
                    mask |= 1_u64 << (raw - 129);
                }
            }
            for receipt in resident.language_grounding.utterance_receipts_v2() {
                let raw = receipt.token.raw();
                if (129..=192).contains(&raw) {
                    mask |= 1_u64 << (raw - 129);
                }
            }
        }
        mask
    }

    /// Compact receipts from the most recently attempted world tick. Receipts
    /// contain generation and causal identity only, never weight payloads.
    pub fn last_learning_receipts(&self) -> &[GpuLearningReceipt] {
        &self.last_learning_receipts
    }

    /// Backend-issued compact authority receipts from the most recent seal.
    pub fn last_gpu_authority_receipts(&self) -> &[GpuAuthorityReceiptV1] {
        &self.last_gpu_authority_receipts
    }

    /// Exact fixed-point neural work receipts from the most recent world tick.
    /// These are audit and persistence inputs only; they never influence world
    /// candidate enumeration or action legality.
    pub fn last_activity_work_receipts(&self) -> &[BrainWorkReceipt] {
        &self.last_activity_work_receipts
    }

    pub fn last_throttle_decisions(&self) -> &[alife_core::NeuralThrottleDecision] {
        &self.last_throttle_decisions
    }

    /// Hardware-independent cognitive work sealed by the most recent world
    /// tick. A cost policy can consume these receipts without changing action
    /// legality or world candidate enumeration.
    pub fn last_cognitive_work_receipts(&self) -> &[CognitiveWorkReceipt] {
        &self.last_cognitive_work_receipts
    }

    pub fn cognitive_work_cost_policy(&self) -> CognitiveWorkCostPolicy {
        self.cognitive_work_cost_policy
    }

    pub fn set_cognitive_work_cost_policy(
        &mut self,
        policy: CognitiveWorkCostPolicy,
    ) -> Result<(), ScaffoldContractError> {
        policy.validate_contract()?;
        self.cognitive_work_cost_policy = policy;
        Ok(())
    }

    /// Candidate-conditioned recall receipts consumed by the most recent GPU
    /// dispatch. The records bind organism, bank generation, frame, and every
    /// candidate query without exposing memory payloads as host policy.
    pub fn last_memory_recall_receipts(&self) -> &[MemoryRecallReceipt] {
        &self.last_memory_recall_receipts
    }

    /// Successful post-learning observations from the most recent world tick.
    pub fn last_memory_update_receipts(&self) -> &[MemoryUpdateReceipt] {
        &self.last_memory_update_receipts
    }

    /// v1.1 context digests whose corresponding sealed GPU outcome reached
    /// fast plasticity in the most recent world tick.
    pub fn last_cognitive_context_digests(&self) -> &[[u64; 4]] {
        &self.last_cognitive_context_digests
    }

    pub fn last_memory_compaction_receipts(&self) -> &[MemoryCompactionReceipt] {
        &self.last_memory_compaction_receipts
    }

    pub fn memory_compaction_checkpoint(&self, organism_id: OrganismId) -> Option<MemoryCompactionCheckpoint> {
        self.memories.get(&organism_id.raw()).map(|memory| *memory.compaction_checkpoint())
    }

    /// Typed per-organism recall/finalization/upload failures. Other prepared
    /// organisms remain eligible for the same world-tick GPU submission.
    pub fn last_memory_preparation_errors(&self) -> &[(OrganismId, ScaffoldContractError)] {
        &self.last_memory_preparation_errors
    }

    /// Typed post-seal memory failures. A failed sidecar update never rewrites
    /// the already measured world outcome or the committed GPU learning step.
    pub fn last_memory_observation_errors(&self) -> &[(OrganismId, ScaffoldContractError)] {
        &self.last_memory_observation_errors
    }

    /// Diagnostic-only topology dispositions from the most recent sealed
    /// transaction batch. These receipts are never uploaded to candidate
    /// memory, neural inputs, or arbitration.
    pub fn last_topology_observations(&self) -> &[TopologyObservationDisposition] {
        &self.last_topology_observations
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn sealed_cognitive_context(
        &self,
        organism: OrganismId,
        sequence: ExperienceSequenceId,
    ) -> Option<&CognitiveContextFrame> {
        self.residents
            .get(&organism.raw())?
            .last_cognitive_context
            .as_ref()?
            .as_projection_context()
            .filter(|context| context.sequence_id == sequence)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn capture_qualia_candidate_uploads(&mut self) {
        self.qualia_candidate_uploads = Some(Vec::new());
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn clear_qualia_candidate_uploads(&mut self) {
        if let Some(uploads) = &mut self.qualia_candidate_uploads {
            uploads.clear();
        }
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn qualia_candidate_upload(
        &self,
        organism: OrganismId,
        frame: alife_core::PerceptionFrameDigest,
    ) -> &[alife_gpu_backend::GpuCognitiveProjectionRecord] {
        self.qualia_candidate_uploads
            .as_ref()
            .and_then(|uploads| uploads.iter().find(|(id, digest, _)| *id == organism && *digest == frame))
            .map_or(&[], |(_, _, rows)| rows.as_slice())
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn sealed_language_grounding(
        &self,
        organism: OrganismId,
        sequence: ExperienceSequenceId,
    ) -> Option<&alife_core::UtteranceGroundingReceiptV2> {
        self.residents
            .get(&organism.raw())?
            .language_grounding
            .utterance_receipts_v2()
            .last()
            .filter(|receipt| receipt.sequence_id == sequence)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn observed_alias_similarity(&self, frame: &PerceptionFrame) -> Vec<(alife_core::TrackedObjectId, f32)> {
        let Some(resident) = self.residents.get(&frame.organism_id().raw()) else {
            return Vec::new();
        };
        let words = &frame.sensory().language_context;
        frame
            .grounded_object_slots()
            .iter()
            .filter_map(|slot| {
                let confidence = resident.language_grounding.alias_material_match(words, slot, frame.tick());
                (confidence > 0.0).then_some((slot.tracked_object_id, confidence))
            })
            .collect()
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn qualia_compact_development_prior(
        &self,
        organism: OrganismId,
    ) -> Result<Option<alife_core::CompactDevelopmentPriorV1>, ScaffoldContractError> {
        alife_core::CompactDevelopmentPriorV1::derive(
            organism,
            self.restored_replay_patches.iter().chain(self.last_sealed_patches.iter()),
        )
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn qualia_private_inventory(
        &mut self,
        organism: OrganismId,
    ) -> Result<serde_json::Value, ScaffoldContractError> {
        let handle = self.evidence_handle(organism)?;
        let tick = self.world.tick();
        let snapshot = self.backend.snapshot_brain(handle, tick)?;
        let digest = snapshot.canonical_digest();
        let parts = snapshot.into_parts();
        let key = organism.raw();
        let resident = self.residents.get(&key).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let memory = self.memories.get(&key).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let topology = self.topologies.get(&key).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        Ok(serde_json::json!({
            "organism":organism,"tick":tick,"snapshot_digest":digest,"next_sequence":resident.next_sequence,
            "memory_entries":memory.bank().len(),"concepts":topology.map().concepts().len(),
            "language_groundings":resident.language_grounding.utterance_receipts_v2().len(),
            "pending_eligibility":parts.pending_eligibility.is_some(),
            "replay_events":parts.replay_journal_event_count,"learning_key":parts.last_learning_replay_key.is_some(),
            "active_state_words":parts.activation_a_bits.iter().chain(&parts.activation_b_bits).filter(|&&w| w != 0).count(),
            "fast_state_words":parts.fast_bank_0_bits.iter().chain(&parts.fast_bank_1_bits).filter(|&&w| w != 0).count(),
            "lifetime_state_words":parts.lifetime_bank_0_bits.iter().chain(&parts.lifetime_bank_1_bits).filter(|&&w| w != 0).count(),
            "has_retained_sampler":self.training_sampling_resume.contains_key(&key),
        }))
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn observe_sleep_structure(&self, organism: OrganismId) -> Option<serde_json::Value> {
        let resident = self.residents.get(&organism.raw())?;
        let handle = self.evidence_handle(organism).ok()?;
        let work = self.backend.v11_work(handle).ok()?;
        Some(serde_json::json!({
            "state": resident.sleep_scheduler.state(),
            "replay_work": resident.last_sleep_work,
            "phenotype": handle.phenotype_hash(),
            "structural_edits_enabled": self.sleep_structural_edits_enabled,
            "device": work,
        }))
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn readback_sleep_topology(
        &self,
        organism: OrganismId,
    ) -> Result<serde_json::Value, ScaffoldContractError> {
        let handle = self.evidence_handle(organism)?;
        let topology = self.backend.checkpoint_live_topology(handle)?;
        let resident = self.residents.get(&organism.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        // Work counters legitimately change on an awake tick. Publish the
        // validated device digest and the connectivity they describe.
        Ok(serde_json::json!({
            "device_digest": topology.canonical_digest,
            "phenotype": topology.phenotype_hash,
            "lobe_interfaces": resident.phenotype.lobe_layout().regions,
            "sparse_spans": topology.v11_checkpoint.sparse_spans,
            "branch_set": topology.v11_checkpoint.dendritic_branches,
        }))
    }

    pub fn retained_learning_recovery(&self, organism_id: OrganismId) -> Option<RetainedLearningRecoveryStatus> {
        self.retained_learning.get(&organism_id.raw()).map(|recovery| RetainedLearningRecoveryStatus {
            organism_id,
            sequence_id: recovery.sealed_patch.header().sequence_id,
            attempts: recovery.attempts,
            last_error: recovery.last_error,
        })
    }

    /// Compact receipts for pending eligibility transactions explicitly
    /// abandoned during the most recently attempted world tick.
    pub fn last_eligibility_discard_receipts(&self) -> &[PendingEligibilityDiscardReceipt] {
        &self.last_eligibility_discard_receipts
    }

    pub fn last_pre_seal_discard_failures(&self) -> &[PreSealDiscardFailure] {
        &self.last_pre_seal_discard_failures
    }

    pub fn last_post_seal_learning_failures(&self) -> &[PostSealLearningFailure] {
        &self.last_post_seal_learning_failures
    }

    pub(crate) const fn evidence_metrics(&self) -> GpuLiveBrainEvidenceMetrics {
        self.last_gpu_metrics
    }

    fn record_sleep_journal_publication_timing(&mut self, timing: GpuLiveSleepJournalPublicationTiming) {
        macro_rules! add {
            ($field:ident, $value:expr) => {
                self.performance_metrics.$field = self.performance_metrics.$field.saturating_add($value)
            };
        }
        add!(sleep_journal_current_load_validation_wall_ns, timing.current_journal_load_validation_wall_ns);
        add!(sleep_journal_merge_wall_ns, timing.merge_wall_ns);
        add!(sleep_journal_sort_wall_ns, timing.sort_wall_ns);
        add!(sleep_journal_build_validation_wall_ns, timing.journal_build_validation_wall_ns);
        add!(sleep_journal_input_validation_wall_ns, timing.durable.input_validation_wall_ns);
        add!(sleep_journal_cas_lock_wait_wall_ns, timing.durable.cas_lock_wait_wall_ns);
        add!(sleep_journal_cas_base_reload_wall_ns, timing.durable.cas_base_reload_wall_ns);
        add!(sleep_journal_save_encode_wall_ns, timing.durable.save_encode_wall_ns);
        add!(sleep_journal_save_artifact_write_wall_ns, timing.durable.save_artifact_write_wall_ns);
        add!(sleep_journal_encode_wall_ns, timing.durable.journal_encode_wall_ns);
        add!(sleep_journal_artifact_write_wall_ns, timing.durable.journal_artifact_write_wall_ns);
        add!(sleep_journal_pointer_build_validation_wall_ns, timing.durable.pointer_build_validation_wall_ns);
        add!(
            sleep_journal_prepared_reload_validation_wall_ns,
            timing.durable.prepared_artifact_reload_validation_wall_ns
        );
        add!(sleep_journal_manifest_encode_wall_ns, timing.durable.manifest_encode_wall_ns);
        add!(sleep_journal_manifest_write_wall_ns, timing.durable.manifest_write_wall_ns);
        add!(sleep_journal_manifest_reload_validation_wall_ns, timing.durable.manifest_reload_validation_wall_ns);
        add!(sleep_journal_final_reload_validation_wall_ns, timing.durable.final_journal_reload_validation_wall_ns);
        add!(sleep_journal_outer_manifest_reload_validation_wall_ns, timing.outer_manifest_reload_validation_wall_ns);
        add!(sleep_journal_outer_reload_validation_wall_ns, timing.outer_journal_reload_validation_wall_ns);
    }

    pub const fn performance_metrics(&self) -> GpuLivePerformanceMetrics {
        self.performance_metrics
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn exact_checkpoint_performance_state(&self) -> ExactCheckpointPerformanceState {
        let identity = self.exact_checkpoint_coordinator.active_identity();
        let stage = match self.exact_checkpoint_coordinator.stage() {
            ExactPopulationCheckpointStageV1::Idle => "idle",
            ExactPopulationCheckpointStageV1::CaptureSubmitted => "capture_submitted",
            ExactPopulationCheckpointStageV1::MappingPending => "mapping_pending",
            ExactPopulationCheckpointStageV1::CpuBytesReady => "cpu_bytes_ready",
            ExactPopulationCheckpointStageV1::Encoding => "encoding",
            ExactPopulationCheckpointStageV1::ManifestPrepared => "manifest_prepared",
            ExactPopulationCheckpointStageV1::CasCommitted => "cas_committed",
            ExactPopulationCheckpointStageV1::ReloadValidated => "reload_validated",
            ExactPopulationCheckpointStageV1::DurablePermitInstalled => "durable_permit_installed",
            ExactPopulationCheckpointStageV1::DeferredJournalPublishing => "deferred_journal_publishing",
            ExactPopulationCheckpointStageV1::Complete => "complete",
            ExactPopulationCheckpointStageV1::Failed => "failed",
        };
        let worker_status = match &self.exact_checkpoint_work {
            ExactPopulationCheckpointRuntimeWorkV1::Idle => "idle",
            ExactPopulationCheckpointRuntimeWorkV1::Capture { .. } => "capture",
            ExactPopulationCheckpointRuntimeWorkV1::CaptureFailed { .. } => "capture_failed",
            ExactPopulationCheckpointRuntimeWorkV1::Worker { .. } => "worker",
            ExactPopulationCheckpointRuntimeWorkV1::CommitWorker { .. } => "commit_worker",
            ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. } => "awaiting_journal",
            ExactPopulationCheckpointRuntimeWorkV1::JournalWorker { .. } => "journal_worker",
            ExactPopulationCheckpointRuntimeWorkV1::Finalizing { .. } => "finalizing",
            ExactPopulationCheckpointRuntimeWorkV1::FailedJoining { .. } => "failed_joining",
            ExactPopulationCheckpointRuntimeWorkV1::Failed => "failed",
        };
        ExactCheckpointPerformanceState {
            transaction_id: identity.map(|identity| identity.transaction_id),
            checkpoint_tick: identity.map(|identity| identity.checkpoint_tick.raw()),
            stage,
            worker_status,
        }
    }

    pub fn set_performance_measurement_enabled(&mut self, enabled: bool) {
        self.performance_measurement_enabled = enabled;
        self.exact_checkpoint_transaction_started_at =
            if enabled && self.exact_checkpoint_coordinator.is_active() { Some(Instant::now()) } else { None };
    }

    pub(crate) const fn hardware_receipt(&self) -> &alife_gpu_backend::GpuHardwareReceipt {
        self.backend.backend().hardware_receipt()
    }

    /// Identify the adapter actually running this session, including in gameplay-only builds.
    pub fn live_hardware_receipt(&self) -> alife_gpu_backend::GpuHardwareReceipt {
        self.hardware_receipt().clone()
    }

    pub(crate) fn take_completed_neural_timing_sample(&mut self) -> Option<alife_gpu_backend::GpuNeuralTimingSample> {
        self.backend.take_completed_neural_timing_sample()
    }

    pub(crate) const fn admission_receipt(&self) -> &alife_gpu_backend::GpuAdmissionReceipt {
        self.backend.backend().admission_receipt()
    }

    pub(crate) fn runtime_profile_digest(&self) -> Result<[u64; 4], GameAppShellError> {
        Ok(self.backend.runtime_profile().canonical_digest()?)
    }

    pub(crate) const fn activity_policy_digest(&self) -> [u64; 4] {
        self.backend.backend().activity_policy().policy_digest
    }

    pub(crate) fn evidence_activity_snapshot(
        &self,
        organism_id: OrganismId,
    ) -> Result<alife_gpu_backend::GpuActivityRuntimeSnapshot, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.snapshot_activity_state(handle)
    }

    pub(crate) fn install_recorded_pressure_replay(
        &mut self,
        samples: Vec<alife_core::GpuPressureSample>,
    ) -> Result<(), ScaffoldContractError> {
        self.backend.install_recorded_pressure_replay(samples)
    }

    pub(crate) fn recorded_pressure_replay_remaining(&self) -> usize {
        self.backend.recorded_pressure_replay_remaining()
    }

    pub fn gpu_compute_priority_gate(&self) -> alife_gpu_backend::GpuComputePriorityGate {
        self.backend.priority_gate()
    }

    pub fn authority_telemetry(&self) -> GpuBrainAuthorityTelemetry {
        let mut telemetry = GpuBrainAuthorityTelemetry::pending(
            self.brain_class.neuron_count().map_or_else(|| "unknown".to_string(), |count| format!("N{count}")),
        );
        telemetry.authoritative = true;
        telemetry.adapter = self.backend.hardware_receipt().adapter_name.clone();
        telemetry.compact_readback_bytes = self.last_gpu_metrics.compact_readback_bytes;
        telemetry.sealed_patches = self.sealed_patch_count;
        telemetry.learning_updates = u32::try_from(self.last_learning_receipts.len()).unwrap_or(u32::MAX);
        telemetry.last_learning_delta =
            self.last_learning_receipts.iter().map(|receipt| receipt.max_abs_delta).fold(0.0_f32, f32::max);
        telemetry.active_ticks = u32::try_from(self.sealed_patch_count).unwrap_or(u32::MAX);
        if let Some((&organism_raw, resident)) = self.residents.first_key_value() {
            telemetry.phenotype_hash_prefix = format!("{:08x}", resident.phenotype.phenotype_hash().0[0]);
            let live_sleep = resident.sleep_scheduler.state();
            telemetry.checkpoint_sleep_phase = gpu_sleep_phase_overlay_label(live_sleep.phase).to_string();
            telemetry.checkpoint_consolidation_state =
                gpu_consolidation_overlay_label(&live_sleep.consolidation).to_string();
            if let Some(saved) = self
                .checkpoint_durability
                .as_ref()
                .and_then(|durability| {
                    durability
                        .published
                        .save
                        .creatures
                        .iter()
                        .find(|creature| creature.organism_id.raw() == organism_raw)
                })
                .and_then(|creature| creature.gpu_brain.as_ref())
            {
                telemetry.checkpoint_tick = Some(saved.checkpoint_tick.raw());
                telemetry.checkpoint_sleep_phase = gpu_sleep_phase_overlay_label(saved.sleep.phase).to_string();
                telemetry.checkpoint_consolidation_state =
                    gpu_consolidation_overlay_label(&saved.sleep.consolidation).to_string();
            }
        }
        if let Some(patch) = self.latest_sealed_patch() {
            if let Ok(evidence) = patch.decision().neural_evidence() {
                telemetry.selected_candidate = Some(evidence.candidate_index);
                telemetry.selected_logit = Some(evidence.logit);
                telemetry.phenotype_hash_prefix = format!("{:08x}", evidence.phenotype_hash.0[0]);
            }
        }
        telemetry
    }

    #[cfg(all(test, feature = "foundation-training"))]
    pub(crate) fn validate_foundation_birth_for_test(
        world: &HeadlessWorld,
        sensor_profile: SensorProfile,
        organism_id: OrganismId,
    ) -> Result<(), GameAppShellError> {
        let (_, resident) = Self::compile_birth(world, BrainScaleTier::Standard2048, sensor_profile, organism_id)?;
        archive_foundation_asset_bytes(&resident)?;
        Ok(())
    }

    fn compile_birth_batch(
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        organism_ids: &[u64],
    ) -> Vec<Option<CompiledBirthResult>> {
        let worker_count = thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(organism_ids.len());
        if organism_ids.len() <= 1 || worker_count <= 1 {
            let mut out = Vec::with_capacity(organism_ids.len());
            for &raw in organism_ids {
                let outcome = Self::compile_birth(world, brain_class, sensor_profile, OrganismId(raw));
                let is_err = outcome.is_err();
                out.push(Some(outcome));
                if is_err {
                    out.resize_with(organism_ids.len(), || None);
                    break;
                }
            }
            return out;
        }
        let next_index = AtomicUsize::new(0);
        let earliest_err = AtomicUsize::new(usize::MAX);
        let slots: Vec<Mutex<Option<CompiledBirthResult>>> =
            (0..organism_ids.len()).map(|_| Mutex::new(None)).collect();
        {
            let run_worker = || loop {
                let index = next_index.fetch_add(1, Ordering::Relaxed);
                if index >= organism_ids.len() || index >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                let outcome = Self::compile_birth(world, brain_class, sensor_profile, OrganismId(organism_ids[index]));
                let is_err = outcome.is_err();
                *slots[index].lock().expect("compile_birth_batch slot mutex poisoned") = Some(outcome);
                if is_err {
                    earliest_err.fetch_min(index, Ordering::Release);
                }
            };
            thread::scope(|scope| {
                for _ in 0..worker_count - 1 {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
        }
        slots.into_iter().map(|slot| slot.into_inner().expect("compile_birth_batch slot mutex poisoned")).collect()
    }

    fn compile_birth(
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        organism_id: OrganismId,
    ) -> Result<(alife_core::BrainPhenotype, ResidentCognition), GameAppShellError> {
        let record = world.organism_registry().get(organism_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let authority = restore_resident_authority_from_record(
            record,
            organism_id,
            record.world_entity_id(),
            world.tick(),
            brain_class,
            sensor_profile,
            None,
        )?;
        let phenotype = authority.phenotype.clone();
        let resident = authority.into_fresh_resident()?;
        Ok((phenotype, resident))
    }

    fn preparation_failure_summary(
        organism_id: OrganismId,
        tick_before: Tick,
        tick_after: Tick,
        sealed_patch_count: usize,
    ) -> LiveBrainTickSummary {
        let mut summary = Self::sleeping_tick_summary(organism_id, tick_before, tick_after, sealed_patch_count);
        summary.status = BrainTickStatus::TerminalInvalidState;
        summary.invalid_or_rejected_action_count = 1;
        summary.causal_stages = vec![LiveBrainCausalStage::GatherSensory, LiveBrainCausalStage::RecallMemory];
        summary
    }

    fn retained_learning_summary(
        organism_id: OrganismId,
        tick_before: Tick,
        tick_after: Tick,
        sealed_patch_count: usize,
    ) -> LiveBrainTickSummary {
        let mut summary = Self::sleeping_tick_summary(organism_id, tick_before, tick_after, sealed_patch_count);
        summary.causal_stages = vec![LiveBrainCausalStage::ApplyLearning];
        summary
    }

    fn sleeping_tick_summary(
        organism_id: OrganismId,
        tick_before: Tick,
        tick_after: Tick,
        sealed_patch_count: usize,
    ) -> LiveBrainTickSummary {
        LiveBrainTickSummary {
            schema: G03_LIVE_BRAIN_LOOP_SCHEMA,
            schema_version: G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
            organism_id,
            tick_before,
            tick_after,
            world_tick_before: tick_before,
            world_tick_after: tick_after,
            status: BrainTickStatus::SafeIdle,
            selected_action_kind: None,
            selected_action_id: None,
            target_entity: None,
            patch_sealed: false,
            patch_sequence_id: None,
            patch_success: None,
            physical_contact: None,
            action_failure: None,
            motor_execution: None,
            sealed_patch_count,
            packed_record_count: 0,
            memory_updates: 0,
            topology_updates: 0,
            learning_updates: 0,
            invalid_or_rejected_action_count: 0,
            last_diagnostic: None,
            causal_stages: vec![LiveBrainCausalStage::EvaluateSleep, LiveBrainCausalStage::AdvanceSleep],
        }
    }

    fn record_gpu_tick_metrics(&mut self, gpu_ticks: &[GpuClosedLoopTick]) -> Result<(), ScaffoldContractError> {
        self.last_activity_work_receipts.extend(gpu_ticks.iter().map(|tick| tick.work.clone()));
        self.last_throttle_decisions.extend(gpu_ticks.iter().map(|tick| tick.throttle.clone()));
        let compact_readback_bytes = gpu_ticks
            .iter()
            .try_fold(0_usize, |total, tick| total.checked_add(tick.compact_readback_bytes))
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let selection_readback_bytes = gpu_ticks
            .len()
            .checked_mul(GPU_CLOSED_LOOP_TICK_READBACK_BYTES)
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let pending_eligibility_readback_bytes = 0;
        if selection_readback_bytes != compact_readback_bytes {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        self.last_gpu_metrics = GpuLiveBrainEvidenceMetrics {
            completed_dispatch_count: self.backend.completed_dispatch_count(),
            completed_selection_count: self.backend.completed_selection_count(),
            selection_readback_bytes,
            pending_eligibility_readback_bytes,
            learning_readback_bytes: 0,
            compact_readback_bytes,
            active_tiles: gpu_ticks.iter().map(|tick| tick.selection.active_tiles).max().unwrap_or(0),
            active_synapses: gpu_ticks.iter().map(|tick| tick.selection.active_synapses).max().unwrap_or(0),
        };
        if !gpu_ticks.is_empty() {
            self.performance_metrics.selection_readback_calls =
                self.performance_metrics.selection_readback_calls.saturating_add(1);
            self.performance_metrics.selection_readback_bytes = self
                .performance_metrics
                .selection_readback_bytes
                .saturating_add(u64::try_from(selection_readback_bytes).unwrap_or(u64::MAX));
        }
        Ok(())
    }

    fn observe_passive_tick(&mut self, tick_before: Tick, tick_after: Tick) -> Result<(), ScaffoldContractError> {
        let mut movement_by_organism = BTreeMap::<u64, u32>::new();
        let throttled_by_organism = self
            .last_activity_work_receipts
            .iter()
            .filter(|receipt| receipt.tick == tick_before.raw())
            .map(|receipt| {
                let resident = self.residents.get(&receipt.organism_id_raw);
                let throttled = resident.is_some_and(|resident| {
                    receipt.counters.microsteps < u32::from(resident.phenotype.microstep_count())
                });
                (receipt.organism_id_raw, throttled)
            })
            .collect::<BTreeMap<_, _>>();
        let (residents, recent) = (&mut self.residents, &self.last_sealed_patches);
        for patch in recent
            .iter()
            .filter(|patch| patch.header().world_tick == tick_before && patch.outcome().outcome_tick == tick_after)
        {
            let raw = patch.header().organism_id.raw();
            let displacement = patch.outcome().physical.displacement;
            let distance =
                (displacement.x * displacement.x + displacement.y * displacement.y + displacement.z * displacement.z)
                    .sqrt()
                    .clamp(0.0, 1.0);
            movement_by_organism.insert(raw, unit_f32_to_q16(distance));
            residents
                .get_mut(&raw)
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .life_statistics
                .observe_sealed_patch_runtime(patch)?;
        }
        for (&raw, resident) in residents {
            let gpu_dispatched = throttled_by_organism.contains_key(&raw);
            let gpu_throttled = throttled_by_organism.get(&raw).copied().unwrap_or(false);
            resident.life_statistics.observe(PassiveLifeEvent::SurvivalTick {
                tick: tick_after,
                regime: EnvironmentalRegime::Unknown,
                energy_q16: unit_f32_to_q16(resident.homeostasis.drives.brain_atp),
                movement_distance_q16: movement_by_organism.get(&raw).copied().unwrap_or(0),
                gpu_dispatched,
                gpu_throttled,
            })?;
        }
        Ok(())
    }

    fn process_selection_batch_with_rollback(
        &mut self,
        rows: impl ExactSizeIterator<Item = (PreparedGpuBrainFrame, GpuClosedLoopTick)>,
        rollback: WorldMutationRollback,
    ) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        let measure = self.performance_measurement_enabled;
        let selection_prepare_started = measure.then(Instant::now);
        let row_vec: Vec<_> = rows.collect();
        let pending: Vec<_> =
            row_vec.iter().map(|(frame, gpu_tick)| (frame.handle, *gpu_tick.pending_eligibility.identity())).collect();
        let sel_workers =
            preparation_worker_count(row_vec.len(), thread::available_parallelism().map_or(1, usize::from));
        let mut prepared = Vec::with_capacity(row_vec.len());
        if sel_workers > 1 {
            let residents_ref = &self.residents;
            let hardware_generation = self.backend.hardware_receipt().generation;
            let mut work_slots: Vec<_> = row_vec
                .into_iter()
                .map(|pair| (Some(pair), None::<Result<PreparedLiveSelection, GameAppShellError>>))
                .collect();
            cpu_preparation::run_parallel_mut(&mut work_slots, sel_workers, |(pair, out)| {
                let (frame, gpu_tick) = pair.take().expect("selection work item present");
                *out = Some(Self::prepare_selection_core(residents_ref, hardware_generation, frame, gpu_tick));
            });
            for (_, out) in work_slots {
                match out.expect("selection prepared") {
                    Ok(selection) => prepared.push(selection),
                    Err(error) => {
                        self.discard_pending_transactions(&pending);
                        return Err(error);
                    }
                }
            }
        } else {
            for (frame, gpu_tick) in row_vec {
                match self.prepare_selection(frame, gpu_tick) {
                    Ok(selection) => prepared.push(selection),
                    Err(error) => {
                        self.discard_pending_transactions(&pending);
                        return Err(error);
                    }
                }
            }
        }
        record_optional_elapsed_ns(&mut self.performance_metrics.selection_prepare_wall_ns, selection_prepare_started);

        self.last_memory_recall_receipts
            .extend(prepared.iter().map(|selection| selection.memory_recall.receipt().clone()));

        let seal_started = measure.then(Instant::now);
        let mut sealed = Vec::with_capacity(prepared.len());
        let seal_result = (|| -> Result<(), GameAppShellError> {
            if prepared.len() >= 4 && rollback == WorldMutationRollback::EnclosingStagedTick {
                let mut batch = self.world.begin_registered_motor_batch()?;
                let sealed_patch_count = self.sealed_patch_count;
                let cognitive_work_cost_policy = self.cognitive_work_cost_policy;
                let schedule_sleep = self.schedule_sleep;
                type PostMotorSealOutput =
                    (SealedLiveSelection, CognitiveWorkReceipt, f32, BiochemistryState, [u64; 4]);
                struct PostMotorSealWorkItem {
                    handle: GpuBrainHandle,
                    pending_eligibility: Option<PendingEligibilityReceipt>,
                    cognitive_context_digest: [u64; 4],
                    neural_receptors: Option<NeuralReceptorFrame>,
                    resident: ResidentCognition,
                    frame: PerceptionFrame,
                    memory: MemoryRecallReceipt,
                    sequence_id: ExperienceSequenceId,
                    outcome_tick: Tick,
                    cognitive_context: Option<CognitiveContextFrame>,
                    work: BrainWorkReceipt,
                    v11_work: GpuV11WorkReceipt,
                    pre_action: Option<PreActionSnapshot>,
                    decision: Option<DecisionSnapshot>,
                    motor_bundle: Option<MotorCommandBundle>,
                    frozen_prediction: Option<SuccessorPrediction>,
                    motor_receipt: Option<alife_world::HeadlessMotorTransactionReceipt>,
                    target_state: Option<alife_core::predictive::SemanticStateVector>,
                    dispatch_generation: u64,
                    metabolic_turnover: f32,
                    brain_atp_efficiency: f32,
                    output: Option<Result<PostMotorSealOutput, GameAppShellError>>,
                }
                // Phase 1 (strictly sequential in roster order): apply world
                // physical motor actions and biological interval advance.
                let mut work_items = Vec::with_capacity(prepared.len());
                for selection in prepared {
                    let PreparedLiveSelection {
                        handle,
                        world_entity_id,
                        pending_eligibility,
                        frame,
                        mut memory_recall,
                        work,
                        v11_work,
                        cognitive_context_digest,
                        sequence_id,
                        outcome_tick,
                        pre_action,
                        decision,
                        motor_bundle,
                        frozen_prediction,
                        neural_receptors,
                    } = selection;
                    let organism_id = handle.organism_id();
                    let social_recognition = memory_recall.recognized_social_emission();
                    let cognitive_context =
                        memory_recall.take_cognitive_context().ok_or(ScaffoldContractError::MissingPhaseData)?;
                    let resident = self
                        .residents
                        .remove(&organism_id.raw())
                        .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                    if resident.next_sequence != sequence_id.raw() {
                        self.residents.insert(organism_id.raw(), resident);
                        return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
                    }
                    let dispatch_generation = decision.neural_evidence()?.dispatch_generation;
                    let mut emissions = vec![
                        NeuralEmission::new(
                            NeuralEmissionClass::MotorCommitment,
                            decision.confidence.raw(),
                            decision.confidence.raw(),
                        )?,
                        NeuralEmission::new(NeuralEmissionClass::ExecutiveSustain, decision.confidence.raw(), 1.0)?,
                    ];
                    emissions.extend(social_recognition);
                    let neural_emission = NeuralEmissionFrame::new(frame.tick(), dispatch_generation, emissions)?;
                    let object_novelty = motor_bundle
                        .channels
                        .iter()
                        .filter_map(|c| c.target.and_then(|t| t.entity))
                        .filter_map(|entity| {
                            let key = batch.entity(entity)?.tracking_provenance.canonical_key();
                            let tracked =
                                batch.tracked_objects().records_for(organism_id)?.find(|r| r.tracking_key == key)?;
                            cognitive_context
                                .peripheral
                                .summaries
                                .iter()
                                .find(|r| {
                                    r.identity
                                        == alife_core::StableFocusIdentity::TrackedObject(tracked.tracked_object_id)
                                })
                                .map(|r| (entity, r.salience.novelty.raw()))
                        })
                        .collect::<Vec<_>>();
                    let motor_receipt = batch
                        .apply_with_perceived_novelty_deferred_digest(
                            &motor_bundle,
                            world_entity_id,
                            &neural_emission,
                            frame.sensory().channels.novelty_signal.raw(),
                            &object_novelty,
                        )
                        .map_err(|error| match error {
                            alife_world::HeadlessMotorTransactionError::Contract(error) => {
                                GameAppShellError::Core(error)
                            }
                            alife_world::HeadlessMotorTransactionError::UnsupportedChannel(_) => {
                                GameAppShellError::Core(ScaffoldContractError::InvalidActionDecision)
                            }
                        })?;
                    let target_state = grounded_successor_state(
                        &batch,
                        world_entity_id,
                        &motor_receipt.biology_after,
                        frame.sensor_profile(),
                        &resident.predictor,
                    )?;
                    let record = batch
                        .organism_registry()
                        .get(organism_id)
                        .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                    let metabolic_turnover = record.phenotype().body.metabolic_turnover;
                    let brain_atp_efficiency = record.phenotype().chemistry.brain_atp_efficiency;
                    work_items.push(PostMotorSealWorkItem {
                        handle,
                        pending_eligibility: Some(pending_eligibility),
                        cognitive_context_digest,
                        neural_receptors: Some(neural_receptors),
                        resident,
                        frame,
                        memory: memory_recall.receipt().clone(),
                        sequence_id,
                        outcome_tick,
                        cognitive_context: Some(cognitive_context),
                        work,
                        v11_work,
                        pre_action: Some(pre_action),
                        decision: Some(decision),
                        motor_bundle: Some(motor_bundle),
                        frozen_prediction,
                        motor_receipt: Some(motor_receipt),
                        target_state: Some(target_state),
                        dispatch_generation,
                        metabolic_turnover,
                        brain_atp_efficiency,
                        output: None,
                    });
                }
                // Phase 2 (parallel per-organism): predictor learning, biochemistry
                // JSON digest, outcome/patch sealing, and language grounding.
                let available = thread::available_parallelism().map_or(1, usize::from);
                let workers = preparation_worker_count(work_items.len(), available);
                cpu_preparation::run_parallel_mut(&mut work_items, workers, |item| {
                    let organism_id = item.handle.organism_id();
                    item.output = Some((|| -> Result<_, GameAppShellError> {
                        let cognitive_context =
                            item.cognitive_context.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let pre_action = item.pre_action.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let decision = item.decision.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let motor_bundle = item.motor_bundle.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let motor_receipt = item.motor_receipt.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let target_state = item.target_state.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let pending_eligibility =
                            item.pending_eligibility.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let neural_receptors =
                            item.neural_receptors.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                        let source_state = grounded_semantic_state_from_frame(&item.frame, &item.resident.predictor)?;
                        let motor_condition = JointMotorCondition::from_validated_bundle(&motor_bundle)?;
                        let physical = motor_receipt.joint.execution;
                        let succeeded = alife_core::experience::representative_joint_succeeded(
                            &decision.selected_action,
                            &motor_receipt.joint,
                            motor_receipt.succeeded,
                        );
                        let motor_execution = crate::LiveMotorExecutionTrace {
                            requested_channels: motor_receipt.bundle.channels,
                            channel_receipts: motor_receipt.channel_receipts,
                        };
                        let prediction_target = PredictionTargetReceipt::for_successor(
                            organism_id,
                            item.sequence_id,
                            decision.selected_action.action_id,
                            item.frame.tick(),
                            item.frame.frame_digest().0,
                            source_state,
                            motor_condition,
                            target_state,
                        )?;
                        let prediction_update = match item.frozen_prediction.take() {
                            Some(forecast) => item.resident.predictor.observe_frozen(&prediction_target, &forecast)?,
                            None => item.resident.predictor.observe(&prediction_target)?,
                        };
                        let (prediction_view, grounded_prediction_error) =
                            alife_runtime::canonical_preparation::build_prediction_evidence(
                                &cognitive_context.prediction,
                                &prediction_target,
                                &prediction_update.error,
                                prediction_update.prediction.category_coverage,
                            )?;
                        let continuation_work =
                            cognitive_context.cognitive_projection.as_ref().map_or(0, |projection| {
                                projection
                                    .candidates
                                    .iter()
                                    .filter_map(|candidate| candidate.continuation.as_ref())
                                    .map(|next| next.prediction.predicted_successor.len() as u64)
                                    .sum::<u64>()
                            });
                        let cognitive_work = cognitive_work_receipt(
                            &cognitive_context,
                            &item.memory,
                            &item.work.counters,
                            &item.v11_work,
                            (prediction_update.error.len() as u64).saturating_add(continuation_work),
                            item.frame.grip_proprioception().map_or(0, |r| r.work_units()),
                        )?;
                        let requested_debit = cognitive_work_cost_policy.energy_debit(&cognitive_work)?
                            * item.metabolic_turnover
                            * (alife_core::ContinuousLocus::midpoint_value(0.52, 0.60) - item.brain_atp_efficiency)
                                .exp2();
                        let mut biology_after = motor_receipt.biology_after;
                        let applied_debit = biology_after.body.debit_energy_pro_rata(requested_debit)?;
                        biology_after = biology_after.with_prediction_residual_pulse(
                            item.sequence_id,
                            item.dispatch_generation,
                            grounded_prediction_error,
                            1.0,
                        )?;
                        let body_digest = alife_world::body_biochemistry_digest_for_runtime(&biology_after)?;
                        let physiology =
                            alife_core::MeasuredPhysiologyTransition::new(motor_receipt.biology_before, biology_after)?;
                        let mut outcome = PostActionOutcome::new(
                            organism_id,
                            item.sequence_id,
                            item.outcome_tick,
                            succeeded,
                            physical,
                            physiology.homeostatic_delta,
                            SignedValence::ZERO,
                            NormalizedScalar::new(if succeeded { 0.0 } else { 1.0 })?,
                            NormalizedScalar::new(physiology.aversive_harm())?,
                            physiology.energy_delta,
                            NormalizedScalar::new(grounded_prediction_error)?,
                        )?
                        .with_measured_physiology(physiology)?;
                        outcome.contradiction_observed = !succeeded;
                        outcome = outcome.with_v12_joint(motor_receipt.joint, cognitive_work)?;
                        let selected_action_kind = decision.selected_action.kind;
                        let selected_action_id = decision.selected_action.action_id;
                        let target_entity = decision.selected_action.target_entity;
                        item.resident.last_selected_motor_bundle = Some(std::sync::Arc::new(motor_bundle.clone()));
                        item.resident.last_cognitive_work = cognitive_work;
                        let patch = ExperiencePatch::new_v12_with_decision_validated(
                            pre_action,
                            decision,
                            motor_bundle,
                            outcome,
                            prediction_target,
                            cognitive_work,
                            cognitive_context,
                            Some(item.cognitive_context_digest),
                        )?;
                        item.resident.last_cognitive_context =
                            Some(StoredCognitiveContext::from_sealed_patch(patch.clone(), prediction_view));
                        item.resident.language_grounding.observe_sealed_runtime(&patch)?;
                        item.resident.next_sequence =
                            item.resident.next_sequence.checked_add(1).ok_or(ScaffoldContractError::InvalidId)?;
                        let mut causal_stages = Vec::with_capacity(8);
                        if schedule_sleep {
                            causal_stages
                                .extend([LiveBrainCausalStage::EvaluateSleep, LiveBrainCausalStage::AdvanceSleep]);
                        }
                        causal_stages.extend([
                            LiveBrainCausalStage::GatherSensory,
                            LiveBrainCausalStage::RecallMemory,
                            LiveBrainCausalStage::GpuBrainTick,
                            LiveBrainCausalStage::ExecuteAction,
                            LiveBrainCausalStage::MeasureOutcome,
                            LiveBrainCausalStage::SealPatch,
                        ]);
                        let summary = LiveBrainTickSummary {
                            schema: G03_LIVE_BRAIN_LOOP_SCHEMA,
                            schema_version: G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
                            organism_id,
                            tick_before: item.frame.tick(),
                            tick_after: item.outcome_tick,
                            world_tick_before: item.frame.tick(),
                            world_tick_after: item.outcome_tick,
                            status: BrainTickStatus::Normal,
                            selected_action_kind: Some(selected_action_kind),
                            selected_action_id: Some(selected_action_id),
                            target_entity,
                            patch_sealed: true,
                            patch_sequence_id: Some(item.sequence_id.raw()),
                            patch_success: Some(patch.outcome().success),
                            physical_contact: Some(patch.outcome().physical.contact),
                            action_failure: None,
                            motor_execution: Some(motor_execution),
                            sealed_patch_count: sealed_patch_count.saturating_add(1),
                            packed_record_count: 0,
                            memory_updates: 0,
                            topology_updates: 0,
                            learning_updates: 0,
                            invalid_or_rejected_action_count: u32::from(!succeeded),
                            last_diagnostic: None,
                            causal_stages,
                        };
                        Ok((
                            SealedLiveSelection {
                                handle: item.handle,
                                pending_eligibility,
                                cognitive_context_digest: item.cognitive_context_digest,
                                summary,
                                patch,
                                neural_receptors,
                            },
                            cognitive_work,
                            applied_debit,
                            biology_after,
                            body_digest,
                        ))
                    })());
                });
                // Phase 3 (strictly sequential in roster order): restore resident
                // ownership and seal the precomputed biochemistry state into world.
                let mut outputs = Vec::with_capacity(work_items.len());
                for item in work_items {
                    let organism_id = item.handle.organism_id();
                    self.residents.insert(organism_id.raw(), item.resident);
                    outputs.push((organism_id, item.output.expect("post-motor seal completed")));
                }
                for (organism_id, output) in outputs {
                    let (selection, cognitive_work, applied_debit, biology_after, body_digest) = output?;
                    batch
                        .commit_precomputed_cognitive_work_and_prediction_pulse(
                            organism_id,
                            cognitive_work,
                            applied_debit,
                            biology_after,
                            body_digest,
                        )
                        .map_err(|error| GameAppShellError::InvalidProductionFrontend { message: error.to_string() })?;
                    sealed.push(selection);
                }
                return Ok(());
            }
            let mut world = if prepared.len() > 1 && rollback == WorldMutationRollback::EnclosingStagedTick {
                MotorSealWorld::Batch(self.world.begin_registered_motor_batch()?)
            } else {
                MotorSealWorld::Single(&mut self.world)
            };
            for selection in prepared {
                sealed.push(Self::seal_prepared_selection(
                    &mut world,
                    &mut self.residents,
                    self.sealed_patch_count,
                    self.cognitive_work_cost_policy,
                    self.schedule_sleep,
                    selection,
                    rollback,
                )?);
            }
            Ok(())
        })();
        if let Err(error) = seal_result {
            match rollback {
                #[cfg(all(test, feature = "gpu-tests"))]
                WorldMutationRollback::Local => {
                    let first_unsealed = sealed.len();
                    if !sealed.is_empty() {
                        self.commit_sealed_batch(sealed)?;
                    }
                    self.discard_pending_transactions(&pending[first_unsealed..]);
                }
                WorldMutationRollback::EnclosingStagedTick => {
                    self.discard_pending_transactions(&pending);
                }
            }
            return Err(error);
        }
        record_optional_elapsed_ns(&mut self.performance_metrics.seal_world_body_biochemistry_wall_ns, seal_started);
        let commit_started = measure.then(Instant::now);
        let result = self.commit_sealed_batch(sealed);
        record_optional_elapsed_ns(&mut self.performance_metrics.sealed_commit_total_wall_ns, commit_started);
        result
    }

    fn prepare_selection(
        &self,
        prepared: PreparedGpuBrainFrame,
        gpu_tick: GpuClosedLoopTick,
    ) -> Result<PreparedLiveSelection, GameAppShellError> {
        Self::prepare_selection_core(&self.residents, self.backend.hardware_receipt().generation, prepared, gpu_tick)
    }

    fn prepare_selection_core(
        residents: &BTreeMap<u64, ResidentCognition>,
        hardware_generation: u64,
        prepared: PreparedGpuBrainFrame,
        gpu_tick: GpuClosedLoopTick,
    ) -> Result<PreparedLiveSelection, GameAppShellError> {
        let PreparedGpuBrainFrame { handle, world_entity_id, frame, memory_recall, neural_receptors, receptor_effects } =
            prepared;
        let memory_binding = gpu_tick.memory_context_binding.ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if gpu_tick.handle != handle
            || gpu_tick.base_digest != frame.base_digest()
            || gpu_tick.frame_digest != frame.frame_digest()
            || gpu_tick.hardware_receipt_generation != hardware_generation
            || memory_binding.slot != handle.slot()
            || memory_binding.slot_generation != handle.generation()
            || memory_binding.base_frame_digest != memory_recall.base_frame_digest()
            || memory_binding.context_digest != memory_recall.context_digest()
            || memory_binding.final_frame_digest != memory_recall.final_frame_digest()
            || usize::from(memory_binding.candidate_count) != frame.candidates().len()
            || neural_receptors.source_tick != frame.tick()
            || receptor_effects.source_tick != frame.tick()
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        memory_recall.validate_for_frame(&frame)?;
        memory_recall.cognitive_context().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let cognitive_context_digest = memory_recall.cognitive_context_digest()?;
        let organism_id = handle.organism_id();
        let resident = residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let sequence_id = ExperienceSequenceId(resident.next_sequence);
        sequence_id.validate()?;
        let candidate = *frame
            .candidates()
            .get(usize::from(gpu_tick.selection.candidate_index))
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let pending_identity = gpu_tick.pending_eligibility.identity();
        if pending_identity.handle_generation() != handle.generation()
            || pending_identity.phenotype_hash() != handle.phenotype_hash()
            || pending_identity.dispatch_generation() != gpu_tick.dispatch_generation
            || pending_identity.originating_tick() != frame.tick()
            || pending_identity.frame_digest() != frame.frame_digest()
            || pending_identity.active_activation_side() != gpu_tick.active_activation_side
            || pending_identity.candidate_index() != gpu_tick.selection.candidate_index
            || pending_identity.action_id() != candidate.action_id
            || pending_identity.action_family() != candidate.family
            || pending_identity.candidate_feature_digest() != candidate.feature_digest()?
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let command = candidate.to_command(organism_id, gpu_tick.selection.confidence)?;
        let speech_flags = speech_prompt_flags_for_frame(organism_id, &frame);
        let motor_bundle = factorized_motor_bundle_for_candidates_with_speech_flags(
            organism_id,
            sequence_id,
            frame.tick(),
            &frame,
            gpu_tick.factorized_motor_candidates,
            &resident.factorized_motor_channels,
            &command,
            gpu_tick.selection.candidate_index,
            gpu_tick.speech_payload.as_ref(),
            speech_flags,
        )?;
        let pre_action = PreActionSnapshot::from_neural_frame(
            sequence_id,
            handle.class_id(),
            handle.phenotype_hash(),
            resident.genome.id,
            resident.genome.schema_version,
            resident.development.clone(),
            frame.clone(),
        )?;
        let decision = DecisionSnapshot::from_neural_selection(
            sequence_id,
            handle.phenotype_hash(),
            gpu_tick.dispatch_generation,
            gpu_tick.active_activation_side,
            &frame,
            NeuralActionSelection {
                candidate_index: gpu_tick.selection.candidate_index,
                logit: gpu_tick.selection.logit,
                confidence: gpu_tick.selection.confidence,
                active_tiles: gpu_tick.selection.active_tiles,
                active_synapses: gpu_tick.selection.active_synapses,
            },
            command,
        )?
        .with_finalized_memory_recall(&frame, &memory_recall, gpu_tick.selection.candidate_index)?;
        let resident = residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let source_state = grounded_semantic_state_from_frame(&frame, &resident.predictor)?;
        let motor_condition = JointMotorCondition::from_validated_bundle(&motor_bundle)?;
        let mut prediction = resident.predictor.predict(&source_state, &motor_condition)?;
        prediction.source_digest = frame.frame_digest().0;
        let frozen_prediction = Some(prediction);
        let outcome_tick = Tick::new(frame.tick().raw().saturating_add(1));
        Ok(PreparedLiveSelection {
            handle,
            world_entity_id,
            pending_eligibility: gpu_tick.pending_eligibility,
            frame,
            memory_recall,
            work: gpu_tick.work,
            v11_work: gpu_tick.v11_work,
            cognitive_context_digest,
            sequence_id,
            outcome_tick,
            pre_action,
            decision,
            motor_bundle,
            frozen_prediction,
            neural_receptors,
        })
    }

    fn seal_prepared_selection(
        world: &mut MotorSealWorld<'_>,
        residents: &mut BTreeMap<u64, ResidentCognition>,
        sealed_patch_count: usize,
        cognitive_work_cost_policy: CognitiveWorkCostPolicy,
        schedule_sleep: bool,
        prepared: PreparedLiveSelection,
        rollback: WorldMutationRollback,
    ) -> Result<SealedLiveSelection, GameAppShellError> {
        let PreparedLiveSelection {
            handle,
            world_entity_id,
            pending_eligibility,
            frame,
            mut memory_recall,
            work,
            v11_work,
            cognitive_context_digest,
            sequence_id,
            outcome_tick,
            pre_action,
            decision,
            motor_bundle,
            frozen_prediction,
            neural_receptors,
        } = prepared;
        let organism_id = handle.organism_id();
        let social_recognition = memory_recall.recognized_social_emission();
        let cognitive_context =
            memory_recall.take_cognitive_context().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let sealed = seal_selection_in_world(
            world,
            residents,
            sealed_patch_count,
            cognitive_work_cost_policy,
            schedule_sleep,
            rollback,
            PreparedSealInput {
                organism_id,
                world_entity_id,
                frame,
                memory: memory_recall.receipt().clone(),
                social_recognition,
                sequence_id,
                outcome_tick,
                cognitive_context,
                cognitive_context_digest: Some(cognitive_context_digest),
                work,
                v11_work,
                pre_action,
                decision,
                motor_bundle,
                frozen_prediction,
            },
        )?;
        Ok(SealedLiveSelection {
            handle,
            pending_eligibility,
            cognitive_context_digest,
            summary: sealed.summary,
            patch: sealed.patch,
            neural_receptors,
        })
    }

    fn bind_learning_development(
        &mut self,
        handle: GpuBrainHandle,
        update_tick: Tick,
    ) -> Result<(), ScaffoldContractError> {
        let raw = handle.organism_id().raw();
        let record = self
            .world
            .organism_registry()
            .get(handle.organism_id())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let development = learning_development_at(record, update_tick)?;
        let resident = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        self.backend.set_developmental_plasticity(
            handle,
            &development,
            resident.compiler_inputs.genome().plasticity_parameters(),
        )
    }

    fn commit_sealed_batch(
        &mut self,
        mut sealed: Vec<SealedLiveSelection>,
    ) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        if sealed.is_empty() {
            return Ok(Vec::new());
        }
        let curated_first_tick_succeeded =
            self.curated_first_tick_pending && sealed.len() == 1 && sealed[0].patch.outcome().success;
        let learning_batch = sealed
            .iter()
            .map(|selection| (selection.handle, &selection.patch, &selection.neural_receptors))
            .collect::<Vec<_>>();
        let observe_sidecars = self.observe_sidecars;
        let audited = self.uses_audited_cognition();
        let measure = self.performance_measurement_enabled;
        let sidecar_workers = if observe_sidecars
            && sealed.len() >= 4
            && sealed.windows(2).all(|pair| pair[0].handle.organism_id().raw() < pair[1].handle.organism_id().raw())
        {
            preparation_worker_count(sealed.len(), thread::available_parallelism().map_or(1, usize::from))
        } else {
            1
        };
        let learning_started = measure.then(Instant::now);
        let submit_before = measure.then(|| self.backend.learning_submit_wall_ns());
        // Developmental binding is part of the fallible learning attempt:
        // failures must retain eligibility and still reach both post-seal
        // sidecars, just like a rejected GPU learning dispatch.
        let bind_result = sealed.iter().try_for_each(|selection| {
            self.bind_learning_development(selection.handle, selection.patch.outcome().outcome_tick)
        });
        let mut sidecar_outcomes: Option<(Vec<bool>, Vec<bool>)> = None;
        let learning_result = match bind_result {
            Ok(()) => {
                let backend = &mut self.backend;
                let residents = &mut self.residents;
                let memories = &mut self.memories;
                let topologies = &mut self.topologies;
                let staged_memories_rollback = &mut self.staged_memories_rollback;
                let last_memory_update_receipts = &mut self.last_memory_update_receipts;
                let last_memory_observation_errors = &mut self.last_memory_observation_errors;
                let last_topology_observations = &mut self.last_topology_observations;
                let performance_metrics = &mut self.performance_metrics;
                backend.apply_sealed_outcome_batch_runtime_with_overlap(&learning_batch, || {
                    if observe_sidecars {
                        let memory_started = measure.then(Instant::now);
                        let mem = observe_sealed_memory_fields(
                            residents,
                            memories,
                            staged_memories_rollback,
                            last_memory_update_receipts,
                            last_memory_observation_errors,
                            audited,
                            &sealed,
                            sidecar_workers,
                        );
                        let mem_ns = memory_started.map_or(0, elapsed_ns);
                        let topology_started = measure.then(Instant::now);
                        let top = observe_sealed_topology_fields(
                            residents,
                            topologies,
                            last_topology_observations,
                            performance_metrics,
                            audited,
                            measure,
                            &sealed,
                            sidecar_workers,
                        );
                        let top_ns = topology_started.map_or(0, elapsed_ns);
                        if measure {
                            performance_metrics.sidecar_memory_wall_ns =
                                performance_metrics.sidecar_memory_wall_ns.saturating_add(mem_ns);
                            performance_metrics.sidecar_topology_wall_ns =
                                performance_metrics.sidecar_topology_wall_ns.saturating_add(top_ns);
                            performance_metrics.sidecar_overlapped_with_learning_wall_ns = performance_metrics
                                .sidecar_overlapped_with_learning_wall_ns
                                .saturating_add(mem_ns.saturating_add(top_ns));
                        }
                        sidecar_outcomes = Some((mem, top));
                    }
                })
            }
            Err(error) => Err(error),
        };
        self.performance_metrics.learning_batches = self.performance_metrics.learning_batches.saturating_add(1);
        self.performance_metrics.learning_rows = self
            .performance_metrics
            .learning_rows
            .saturating_add(u64::try_from(learning_batch.len()).unwrap_or(u64::MAX));
        record_optional_elapsed_ns(&mut self.performance_metrics.learning_transaction_wall_ns, learning_started);
        if let Some(before) = submit_before {
            let elapsed = self.backend.learning_submit_wall_ns().saturating_sub(before);
            let total = &mut self.performance_metrics.learning_submit_wall_ns;
            *total = total.saturating_add(elapsed);
        }
        let learning = match learning_result {
            Ok(receipts) if receipts.len() == sealed.len() => {
                self.post_irreversible_gpu_commit_fail_stop_armed = true;
                Some(receipts)
            }
            Ok(_) => {
                self.post_irreversible_gpu_commit_fail_stop_armed = true;
                self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
            }
            Err(error) => {
                let error_code = RetainedLearningErrorCode::from_error(&error);
                for selection in &sealed {
                    let organism_id = selection.handle.organism_id();
                    let retained_for_recovery = !self.retained_learning.contains_key(&organism_id.raw());
                    if retained_for_recovery {
                        self.retained_learning.insert(
                            organism_id.raw(),
                            RetainedLearningRecovery {
                                handle: selection.handle,
                                pending: selection.pending_eligibility,
                                sealed_patch: selection.patch.clone(),
                                neural_receptors: selection.neural_receptors.clone(),
                                attempts: 0,
                                last_error: error_code,
                            },
                        );
                    }
                    self.last_post_seal_learning_failures.push(PostSealLearningFailure {
                        organism_id,
                        sequence_id: selection.patch.header().sequence_id,
                        pending: selection.pending_eligibility,
                        error: error_code,
                        retained_for_recovery,
                    });
                }
                None
            }
        };
        let learning_committed = learning.is_some();
        if let Some(ref receipts) = learning {
            let learning_readback = receipts.len().saturating_mul(GPU_FAST_PLASTICITY_COMMIT_BYTES);
            self.last_gpu_metrics.compact_readback_bytes =
                self.last_gpu_metrics.compact_readback_bytes.max(learning_readback);
            self.last_gpu_metrics.learning_readback_bytes =
                self.last_gpu_metrics.learning_readback_bytes.saturating_add(learning_readback);
            self.performance_metrics.learning_readback_calls =
                self.performance_metrics.learning_readback_calls.saturating_add(1);
            self.performance_metrics.learning_readback_bytes = self
                .performance_metrics
                .learning_readback_bytes
                .saturating_add(u64::try_from(learning_readback).unwrap_or(u64::MAX));
        }

        let (memory_updates, topology_updates) = if let Some(outcomes) = sidecar_outcomes {
            outcomes
        } else if observe_sidecars {
            let memory_started = measure.then(Instant::now);
            let memory_updates = observe_sealed_memory_fields(
                &mut self.residents,
                &mut self.memories,
                &mut self.staged_memories_rollback,
                &mut self.last_memory_update_receipts,
                &mut self.last_memory_observation_errors,
                audited,
                &sealed,
                sidecar_workers,
            );
            record_optional_elapsed_ns(&mut self.performance_metrics.sidecar_memory_wall_ns, memory_started);
            let topology_started = measure.then(Instant::now);
            let topology_updates = observe_sealed_topology_fields(
                &mut self.residents,
                &mut self.topologies,
                &mut self.last_topology_observations,
                &mut self.performance_metrics,
                audited,
                measure,
                &sealed,
                sidecar_workers,
            );
            record_optional_elapsed_ns(&mut self.performance_metrics.sidecar_topology_wall_ns, topology_started);
            (memory_updates, topology_updates)
        } else {
            (vec![false; sealed.len()], vec![false; sealed.len()])
        };

        let cognitive_authority_seal_started = measure.then(Instant::now);
        let audited_cognition = self.uses_audited_cognition();
        let mut authority_receipts = Vec::with_capacity(sealed.len());
        for (index, selection) in sealed.iter().enumerate() {
            let organism_id = selection.handle.organism_id();
            let hash_started = measure.then(Instant::now);
            let authority_receipt = if audited_cognition {
                self.backend.authority_receipt_for_sealed_outcome(
                    selection.handle,
                    &selection.pending_eligibility,
                    learning.as_ref().and_then(|receipts| receipts.get(index)),
                    &selection.patch,
                )?
            } else {
                self.backend.authority_receipt_for_sealed_outcome_runtime(
                    selection.handle,
                    &selection.pending_eligibility,
                    learning.as_ref().and_then(|receipts| receipts.get(index)),
                    &selection.patch,
                )?
            };
            authority_receipt.validate()?;
            let topology_digest = self
                .topologies
                .get(&organism_id.raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .diagnostics()
                .canonical_digest;
            let mut brain_authority = CanonicalDigestBuilder::new(b"alife.live-brain-authority.v4");
            for word in authority_receipt.receipt_digest() {
                brain_authority.write_u64(word);
            }
            for word in topology_digest {
                brain_authority.write_u64(word);
            }
            let brain_digest = brain_authority.finish256();
            authority_receipts.push(authority_receipt);
            self.performance_metrics.state_reference_hash_calls =
                self.performance_metrics.state_reference_hash_calls.saturating_add(1);
            record_optional_elapsed_ns(&mut self.performance_metrics.state_reference_hash_wall_ns, hash_started);
            let memory = self.memories.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let memory_digest = if self.uses_audited_cognition() {
                memory.compaction_checkpoint().active_digest
            } else {
                memory.runtime_generation_binding()
            };
            self.world.seal_cognitive_subsystems_in_place(
                organism_id,
                selection.patch.outcome().outcome_tick,
                brain_digest,
                memory_digest,
            )?;
        }
        self.last_gpu_authority_receipts.extend(authority_receipts);
        record_optional_elapsed_ns(
            &mut self.performance_metrics.cognitive_authority_seal_wall_ns,
            cognitive_authority_seal_started,
        );

        let first_patch_count = self.sealed_patch_count;
        let mut summaries = Vec::with_capacity(sealed.len());
        for (index, selection) in sealed.iter_mut().enumerate() {
            selection.summary.sealed_patch_count = first_patch_count + index + 1;
            selection.summary.learning_updates = u32::from(learning.is_some());
            selection.summary.memory_updates = u32::from(memory_updates[index]);
            selection.summary.topology_updates = u32::from(topology_updates[index]);
            if learning.is_none() {
                selection.summary.status = BrainTickStatus::RecoverableActionFailure;
            }
            selection.summary.causal_stages.push(LiveBrainCausalStage::ApplyLearning);
            selection.summary.causal_stages.push(LiveBrainCausalStage::ObserveMemory);
            selection.summary.causal_stages.push(LiveBrainCausalStage::ObserveTopology);
            selection.summary.causal_stages.push(LiveBrainCausalStage::UpdateLogs);
            summaries.push(selection.summary.clone());
        }
        if let Some(learning) = learning {
            self.last_cognitive_context_digests
                .extend(sealed.iter().map(|selection| selection.cognitive_context_digest));
            self.last_learning_receipts.extend(learning);
        }
        self.last_cognitive_work_receipts
            .extend(sealed.iter().filter_map(|selection| selection.patch.cognitive_work().copied()));
        let committed_patches = sealed.into_iter().map(|selection| selection.patch).collect::<Vec<_>>();
        self.sealed_patch_count = self
            .sealed_patch_count
            .checked_add(committed_patches.len())
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if self.retain_sealed_patch_history {
            self.sealed_patches.extend(committed_patches.iter().cloned());
            self.sealed_patch_counts = None;
        } else if learning_committed {
            self.retain_bounded_replay_patches(&committed_patches);
        }
        let mut last_patch_index_by_organism = self
            .last_sealed_patches
            .iter()
            .enumerate()
            .map(|(index, patch)| (patch.header().organism_id.raw(), index))
            .collect::<BTreeMap<_, _>>();
        for patch in committed_patches {
            let organism_id = patch.header().organism_id;
            if let Some(index) = last_patch_index_by_organism.get(&organism_id.raw()).copied() {
                let previous = std::mem::replace(&mut self.last_sealed_patches[index], patch);
                if let StagedLastSealedPatchesRollback::Clean { original_len, replaced } =
                    &mut self.staged_last_sealed_patches_rollback
                {
                    if index < *original_len {
                        replaced.push((index, previous));
                    }
                }
            } else {
                last_patch_index_by_organism.insert(organism_id.raw(), self.last_sealed_patches.len());
                self.last_sealed_patches.push(patch);
            }
        }
        if curated_first_tick_succeeded {
            self.curated_first_tick_pending = false;
        }
        Ok(summaries)
    }

    fn discard_pending_transactions(&mut self, pending: &[(GpuBrainHandle, PendingEligibilityIdentity)]) {
        for (handle, identity) in pending {
            match self.backend.discard_pending_eligibility(*handle, identity) {
                Ok(receipt) => self.last_eligibility_discard_receipts.push(receipt),
                Err(error) => self.last_pre_seal_discard_failures.push(PreSealDiscardFailure {
                    organism_id: handle.organism_id(),
                    identity: *identity,
                    error: RetainedLearningErrorCode::from_error(&error),
                }),
            }
        }
    }

    fn evidence_handle(&self, organism_id: OrganismId) -> Result<GpuBrainHandle, ScaffoldContractError> {
        self.handles.get(&organism_id.raw()).copied().ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn evidence_world_tick(&self) -> Tick {
        self.world.tick()
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn evidence_completed_dispatch_count(&self) -> u64 {
        self.backend.completed_dispatch_count()
    }

    #[cfg(any(feature = "gpu-tests", feature = "world-epoch"))]
    pub(crate) fn evidence_sleep_state(&self, organism_id: OrganismId) -> Result<SleepState, ScaffoldContractError> {
        self.residents
            .get(&organism_id.raw())
            .map(|resident| resident.sleep_scheduler.state())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    /// The soak and timestamp benchmark rotate test objects without a food
    /// supply. Refill low reserves outside the measured dispatch. Brain ATP,
    /// sleep, and each protocol's work accounting stay under runtime control.
    pub(crate) fn replenish_lab_energy(&mut self) -> Result<(), ScaffoldContractError> {
        for &raw in self.handles.keys() {
            let id = OrganismId(raw);
            let record = self.world.organism_registry().get(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            if record.biochemistry().body.energy < 0.25 {
                self.world.apply_organism_chemical_overrides(
                    id,
                    &alife_core::ChemicalOverrides { energy: Some(0.75), ..Default::default() },
                )?;
            }
        }
        Ok(())
    }

    /// Slice A holds the organism awake to compare sealed neural transactions.
    /// Supply energy between ticks, leaving each tick's work and debit intact.
    /// Gameplay and the natural sleep protocol never use this intervention.
    pub(crate) fn prepare_fixed_waking_probe(
        &mut self,
        organism_id: OrganismId,
        birth_energy: f32,
    ) -> Result<(), ScaffoldContractError> {
        if self.world.tick() != Tick::ZERO {
            self.world.apply_organism_chemical_overrides(
                organism_id,
                &alife_core::ChemicalOverrides { energy: Some(birth_energy), ..Default::default() },
            )?;
        }
        self.evidence_set_homeostasis(organism_id, HomeostaticSnapshot::baseline(self.world.tick()))
    }

    pub(crate) fn evidence_set_homeostasis(
        &mut self,
        organism_id: OrganismId,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<(), ScaffoldContractError> {
        homeostasis.validate_contract()?;
        if homeostasis.tick != self.world.tick() {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        let resident =
            self.residents.get_mut(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        // The next tick refreshes the resident from the authoritative world record.
        self.world.apply_homeostasis_for_evidence(organism_id, homeostasis)?;
        resident.homeostasis = homeostasis;
        Ok(())
    }

    /// Offline acceptance access to the exact world owned by this runtime.
    /// Production gameplay never routes neural scores through this boundary.
    pub(crate) const fn evidence_world(&self) -> &HeadlessWorld {
        &self.world
    }

    /// Offline challenge-world mutation between sealed ticks. This cannot
    /// mutate candidates or outcomes during an active neural transaction.
    #[cfg(feature = "gpu-tests")]
    pub(crate) fn evidence_world_mut(&mut self) -> &mut HeadlessWorld {
        &mut self.world
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn evidence_memory_sidecar(&self, organism_id: OrganismId) -> Option<&MemorySidecarState> {
        self.memories.get(&organism_id.raw())
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn evidence_topology_sidecar(&self, organism_id: OrganismId) -> Option<&TopologySidecar> {
        self.topologies.get(&organism_id.raw()).map(std::sync::Arc::as_ref)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn world_tick_for_test(&self) -> Tick {
        self.evidence_world_tick()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn completed_dispatch_count_for_test(&self) -> u64 {
        self.evidence_completed_dispatch_count()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn sleep_state_for_test(&self, organism_id: OrganismId) -> Result<SleepState, ScaffoldContractError> {
        self.evidence_sleep_state(organism_id)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn brain_atp_q16_for_test(&self, organism_id: OrganismId) -> Result<u32, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.brain_atp_q16(handle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn set_brain_atp_q16_for_test(
        &mut self,
        organism_id: OrganismId,
        brain_atp_q16: u32,
    ) -> Result<(), ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.set_brain_atp_q16_for_test(handle, brain_atp_q16)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn set_homeostasis_for_test(
        &mut self,
        organism_id: OrganismId,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<(), ScaffoldContractError> {
        self.evidence_set_homeostasis(organism_id, homeostasis)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn homeostasis_for_test(&self, organism_id: OrganismId) -> Result<HomeostaticSnapshot, ScaffoldContractError> {
        self.residents
            .get(&organism_id.raw())
            .map(|resident| resident.homeostasis)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn learning_state_for_test(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<alife_gpu_backend::GpuLearningStateSnapshot, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.learning_state_snapshot_for_test(handle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_device_lost_after_next_submit_for_test(&mut self) {
        self.backend.force_device_lost_after_next_submit_for_test();
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_exact_checkpoint_pre_worker_transition_failure_for_test(&mut self) -> Result<(), GameAppShellError> {
        self.request_exact_population_checkpoint()?;
        self.exact_checkpoint_coordinator.force_pre_worker_transition_failure_for_test();
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_exact_checkpoint_permit_prevalidation_failure_for_test(&mut self) -> Result<(), GameAppShellError> {
        self.backend.note_durable_checkpoint(DurableGpuCheckpointRef::try_new(
            Tick::new(u64::MAX),
            "fnv1a64:ffffffffffffffff".to_string(),
            [u64::MAX; 4],
        )?)?;
        self.request_exact_population_checkpoint()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_failed_for_test(&self) -> bool {
        self.exact_checkpoint_coordinator.stage() == ExactPopulationCheckpointStageV1::Failed
            && !matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn request_exact_checkpoint_for_test(&mut self) -> Result<(), GameAppShellError> {
        self.request_exact_population_checkpoint()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn poll_exact_checkpoint_for_test(&mut self) -> Result<(), GameAppShellError> {
        self.poll_exact_population_checkpoint()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_stranded_exact_journal_wait_for_test(&mut self) {
        assert!(self.sleep_journal_publication_worker.is_none());
        assert!(self.pending_sleep_journal_entries.is_empty());
        assert!(!self.exact_checkpoint_coordinator.is_active());
        self.exact_checkpoint_waiting_for_sleep_journal = true;
    }

    #[cfg(feature = "gpu-tests")]
    pub fn poll_persistence_for_shutdown_for_test(&mut self) -> Result<(), GameAppShellError> {
        self.poll_persistence_for_shutdown()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn persistence_idle_for_shutdown_for_test(&self) -> bool {
        self.persistence_idle_for_shutdown()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_active_tick_for_test(&self) -> Option<Tick> {
        self.exact_checkpoint_coordinator.active_identity().map(|identity| identity.checkpoint_tick)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_state_for_test(&self) -> (String, &'static str) {
        let work = match self.exact_checkpoint_work {
            ExactPopulationCheckpointRuntimeWorkV1::Idle => "Idle",
            ExactPopulationCheckpointRuntimeWorkV1::Capture { .. } => "Capture",
            ExactPopulationCheckpointRuntimeWorkV1::CaptureFailed { .. } => "CaptureFailed",
            ExactPopulationCheckpointRuntimeWorkV1::Worker { .. } => "Worker",
            ExactPopulationCheckpointRuntimeWorkV1::CommitWorker { .. } => "CommitWorker",
            ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. } => "AwaitingJournal",
            ExactPopulationCheckpointRuntimeWorkV1::JournalWorker { .. } => "JournalWorker",
            ExactPopulationCheckpointRuntimeWorkV1::Finalizing { .. } => "Finalizing",
            ExactPopulationCheckpointRuntimeWorkV1::FailedJoining { .. } => "FailedJoining",
            ExactPopulationCheckpointRuntimeWorkV1::Failed => "Failed",
        };
        (format!("{:?}", self.exact_checkpoint_coordinator.stage()), work)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_follow_up_queued_for_test(&self) -> bool {
        self.exact_checkpoint_coordinator.checkpoint_needed_after_current()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_accepts_journal_entries_for_test(&self) -> bool {
        self.exact_checkpoint_accepts_journal_entries()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn durable_completed_sleep_permitted_ids_for_test(&self) -> Vec<OrganismId> {
        let ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, .. } = &self.exact_checkpoint_work else {
            return Vec::new();
        };
        permit
            .published()
            .save
            .creatures
            .iter()
            .filter_map(|creature| {
                let brain = creature.gpu_brain.as_ref()?;
                (matches!(brain.sleep.consolidation, ConsolidationState::Completed { .. })
                    && self
                        .residents
                        .get(&creature.organism_id.raw())
                        .is_some_and(|resident| resident.sleep_scheduler.state() == brain.sleep))
                .then_some(creature.organism_id)
            })
            .collect()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_population_capture_metrics_for_test(&self) -> GpuExactPopulationCaptureMetricsV1 {
        self.backend.backend().exact_population_capture_metrics()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn pending_exact_sleep_journal_entries_for_test(&self) -> &[GpuSleepTransactionJournalEntryV2] {
        &self.pending_exact_sleep_journal_entries
    }

    #[cfg(feature = "gpu-tests")]
    pub fn queue_exact_sleep_journal_entries_for_test(
        &mut self,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
    ) -> Result<(), GameAppShellError> {
        self.queue_exact_checkpoint_journal_entries(entries)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_compact_checkpoint_identity_drift_for_test(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<(), ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.force_activity_sequence_cursor_for_test(handle, u64::MAX - 1)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn restored_clone_from_durability_for_test(&self) -> Result<Self, GameAppShellError> {
        let durability = self.checkpoint_durability.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
        Self::restore_loaded_save(
            self.new_staging_like_live()?,
            durability.durable_manifest.clone(),
            durability.published.clone(),
            self.deterministic_seed,
            self.brain_class,
        )
    }

    /// Replay just the measured pressure inputs. Both worlds still execute
    /// inference, choose actions, learn, and seal their own receipts on GPU.
    #[cfg(feature = "gpu-tests")]
    pub fn tick_with_recorded_pressure_for_test(
        &mut self,
        samples: Vec<alife_core::GpuPressureSample>,
    ) -> Result<Vec<LiveBrainTickSummary>, GameAppShellError> {
        self.install_recorded_pressure_replay(samples)?;
        let summaries = self.tick()?;
        if self.recorded_pressure_replay_remaining() != 0 {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch.into());
        }
        Ok(summaries)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn active_fast_weights_for_test(&mut self, organism_id: OrganismId) -> Result<Vec<f32>, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.read_active_fast_weights_for_test(handle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn active_lifetime_weights_for_test(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<Vec<f32>, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.read_active_lifetime_weights_for_test(handle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn sleep_replay_for_test(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<alife_core::BoundedReplayBatch, ScaffoldContractError> {
        let handle = self.evidence_handle(organism_id)?;
        self.backend.build_sleep_replay_batch(handle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_memory_preparation_failure_for_test(&mut self, organism_id: OrganismId) {
        self.forced_memory_preparation_failures.insert(organism_id.raw());
    }

    #[cfg(feature = "gpu-tests")]
    pub fn last_sleep_memory_compaction_preparation_count_for_test(&self) -> usize {
        self.last_sleep_memory_compaction_preparation_count
    }

    #[cfg(feature = "gpu-tests")]
    pub fn memory_sidecar_for_test(&self, organism_id: OrganismId) -> Option<&MemorySidecarState> {
        self.evidence_memory_sidecar(organism_id)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn topology_sidecar_for_test(&self, organism_id: OrganismId) -> Option<&TopologySidecar> {
        self.evidence_topology_sidecar(organism_id)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn restored_replay_patches_for_test(&self) -> &[ExperiencePatch] {
        &self.restored_replay_patches
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_learning_rejections_for_test(&mut self, rejection_count: u8) {
        self.backend.force_learning_rejections_for_test(rejection_count);
    }

    #[cfg(all(test, feature = "gpu-tests"))]
    pub(crate) fn handle_for(&self, organism_id: OrganismId) -> Option<GpuBrainHandle> {
        self.handles.get(&organism_id.raw()).copied()
    }

    #[cfg(any(
        all(test, any(feature = "gpu-tests", feature = "production-voxel-frontend", feature = "world-epoch")),
        feature = "foundation-training"
    ))]
    pub(crate) fn world_mut(&mut self) -> &mut HeadlessWorld {
        &mut self.world
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn force_late_advance_failure_for_test(&mut self) {
        self.forced_late_advance_failure = true;
    }
}

fn validate_candidate_newborn(
    world: &HeadlessWorld,
    organism_id: OrganismId,
) -> Result<WorldEntityId, GameAppShellError> {
    let record = world.organism_registry().get(organism_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    if record.organism_id() != organism_id {
        return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
    }
    let world_entity_id = record.world_entity_id();
    let object = world.entity(world_entity_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    if object.id != world_entity_id || object.kind != WorldObjectKind::Agent || object.organism_id != Some(organism_id)
    {
        return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
    }
    Ok(world_entity_id)
}

fn checkpoint_creature_save_state(
    appearance: CreatureAppearanceGenome,
    record: &WorldOrganismRecord,
    resident: &ResidentCognition,
    brain_class: BrainScaleTier,
) -> Result<CreatureSaveState, GameAppShellError> {
    if record.genome().foundation.brain_class_id != brain_class.default_class_id() {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "live organism genome class differs from GPU runtime class".to_string(),
        });
    }
    let biochemistry = record.biochemistry();
    Ok(CreatureSaveState {
        organism_id: record.organism_id(),
        genome_id: record.genome().id,
        brain_class,
        development_tick: biochemistry.development.last_update_tick,
        appearance,
        mind: CreatureMindSaveSummary {
            tick: biochemistry.tick,
            homeostasis: biochemistry.homeostasis,
            memory_record_count: 0,
            memory_source_ids: Vec::new(),
            concept_count: 0,
            edge_count: 0,
            simplex_count: 0,
            unresolved_gap_count: 0,
            sleep_state_label: gpu_sleep_state_label(resident.sleep_scheduler.state()),
            diagnostics: vec!["live canonical organism admitted".to_string()],
        },
        weights: WeightLayerSaveSummary {
            generated_weight_asset_id: None,
            genetic_fixed_digest: PortableAssetDigest::for_bytes(&serde_json::to_vec(record.genome())?).0,
            genetic_layer_mutable: false,
            lifetime_consolidated_entries: 0,
            h_operational_entries: 0,
            h_shadow_entries: 0,
        },
        learning: LearningTraceSaveSummary {
            lifetime_learning_enabled: true,
            lamarckian_mode_enabled: false,
            last_consolidated_tick: None,
        },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    })
}

fn gpu_sleep_state_label(state: SleepState) -> String {
    format!(
        "gpu:{:?}:consolidation-{}:cycle-{}",
        state.phase,
        state.consolidation.kind_raw(),
        if state.active_cycle_id == 0 { state.last_consolidated_cycle_id } else { state.active_cycle_id }
    )
}

fn unit_f32_to_q16(value: f32) -> u32 {
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u32
}

const fn gpu_sleep_phase_overlay_label(phase: SleepPhase) -> &'static str {
    match phase {
        SleepPhase::Awake => "Awake",
        SleepPhase::EnteringSleep => "Entering sleep",
        SleepPhase::Consolidating => "Consolidating",
        SleepPhase::Waking => "Waking",
        SleepPhase::ForcedRecoverySleep => "Forced recovery sleep",
    }
}

const fn gpu_consolidation_overlay_label(state: &ConsolidationState) -> &'static str {
    match state {
        ConsolidationState::None => "None",
        ConsolidationState::Pending { .. } => "Pending",
        ConsolidationState::Prepared { .. } => "Prepared",
        ConsolidationState::Submitted { .. } => "Submitted",
        ConsolidationState::Completed { .. } => "Completed",
        ConsolidationState::Committed { .. } => "Committed",
    }
}

pub(crate) use alife_runtime::canonical_preparation::foundation_construction_development;

pub(crate) fn compile_gpu_components_from_genome(
    genome: BrainGenome,
    development: DevelopmentState,
    sensor_profile: SensorProfile,
) -> Result<(alife_core::BrainPhenotype, PhenotypeCompilerInputs), ScaffoldContractError> {
    let capacity = BrainCapacityClass::production_for_id(genome.brain_class_id)?;
    let construction_development = foundation_construction_development(&genome, &capacity, &development)?;
    let (phenotype, compiler_inputs) = match capacity.id() {
        BrainCapacityClass::N512_ID => {
            let foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
            let (phenotype, compiler_inputs, _) = PhenotypeCompiler::compile_from_legacy_nano512_compatibility_asset(
                &genome,
                &capacity,
                &construction_development,
                sensor_profile,
                &foundation,
            )?
            .into_runtime_parts();
            (phenotype, compiler_inputs)
        }
        BrainCapacityClass::N1024_ID => {
            let compiler_inputs =
                PhenotypeCompilerInputs::try_new(genome, &capacity, construction_development, sensor_profile)?;
            let phenotype = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)?;
            (phenotype, compiler_inputs)
        }
        BrainCapacityClass::N2048_ID => {
            let foundation = FoundationWeightAsset::builtin_n2048_v1(sensor_profile)?;
            let compiler_inputs = PhenotypeCompiler::compiler_inputs_for_foundation_asset(
                &genome,
                &capacity,
                &construction_development,
                sensor_profile,
                &foundation,
            )?;
            let phenotype = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)?;
            (phenotype, compiler_inputs)
        }
        _ => return Err(ScaffoldContractError::UnsupportedProductionBrainClass),
    };
    if capacity.id() == BrainCapacityClass::N512_ID {
        let verified_phenotype = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)?;
        if verified_phenotype != phenotype {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
    }
    Ok((phenotype, compiler_inputs))
}

/// Derive evidence from the same world record and compiler used at admission.
pub(crate) fn registered_birth_components(
    world: &HeadlessWorld,
    organism_id: OrganismId,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
) -> Result<(alife_core::BrainPhenotype, BrainGenome, DevelopmentState), ScaffoldContractError> {
    let record = world.organism_registry().get(organism_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    let plan = resident_authority_plan_from_record(
        record,
        organism_id,
        record.world_entity_id(),
        world.tick(),
        brain_class,
        sensor_profile,
    )?;
    Ok((plan.phenotype, plan.genome, plan.development))
}

// Only low-level compiler and legacy migration probes use a standalone scaffold.
#[cfg(any(test, feature = "gpu-tests"))]
pub(crate) fn compile_gpu_birth_components(
    deterministic_seed: u64,
    brain_class: BrainScaleTier,
    organism_id: OrganismId,
    tick: Tick,
    sensor_profile: SensorProfile,
) -> Result<(alife_core::BrainPhenotype, BrainGenome, DevelopmentState), ScaffoldContractError> {
    if deterministic_seed == 0 {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    organism_id.validate()?;
    let capacity = BrainCapacityClass::production_for_id(brain_class.default_class_id())?;
    let (birth_seed, maturation) = match capacity.id() {
        BrainCapacityClass::N512_ID => (alife_core::LEGACY_NANO512_V1_COORDINATE_SEED, 1.0),
        BrainCapacityClass::N1024_ID | BrainCapacityClass::N2048_ID => {
            (deterministic_seed ^ organism_id.raw().rotate_left(17), 0.35)
        }
        _ => return Err(ScaffoldContractError::UnsupportedProductionBrainClass),
    };
    let genome = BrainGenome::scaffold(birth_seed, capacity.id());
    let development = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(maturation)?);
    let (phenotype, _) = compile_gpu_components_from_genome(genome.clone(), development.clone(), sensor_profile)?;
    Ok((phenotype, genome, development))
}

fn validate_player_resource_position(world: &HeadlessWorld, position: Vec3f) -> Result<(), ScaffoldContractError> {
    let request = PlayerResourcePlacementRequest::new(position);
    request.validate()?;
    // Terrain worlds are Y-up; only legacy flat worlds require Z = 0.
    // Ground height and terrain bounds remain owned by world insertion below.
    if position.x.abs() > 512.0 || position.y.abs() > 512.0 || position.z.abs() > 512.0 {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    if world.terrain().is_none() && position.z != 0.0 {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    Ok(())
}

fn move_food_in_world(
    world: &mut HeadlessWorld,
    source: WorldEntityId,
    position: Vec3f,
) -> Result<Vec3f, GameAppShellError> {
    validate_player_resource_position(world, position)?;
    world
        .entity(source)
        .filter(|object| object.kind == WorldObjectKind::Food && !object.consumed && object.carried_by.is_none())
        .ok_or(ScaffoldContractError::InvalidId)?;
    // Moving food cannot change an organism binding. Validate first, since moving
    // the object back would change its velocity and pressure gate state.
    world.validate_organism_bindings()?;
    world.editor_move_object(source, position)?;
    Ok(world.entity(source).ok_or(ScaffoldContractError::InvalidId)?.position)
}

pub(crate) fn rename_player_creature_in_world(
    world: &mut HeadlessWorld,
    id: WorldEntityId,
    name: &str,
) -> Result<(), alife_world::RenameAgentError> {
    // These labels are used to find the player's persistent physical toys.
    if alife_world::is_player_plaything_label(name) || name.trim().eq_ignore_ascii_case("player-activity-toy") {
        return Err(alife_world::RenameAgentError::ReservedName);
    }
    world.rename_agent(id, name)
}

fn place_food_in_world(
    world: &mut HeadlessWorld,
    position: Vec3f,
) -> Result<PlayerResourcePlacementReceipt, GameAppShellError> {
    let variety = alife_world::FoodVariety::from_seed(world.seed().wrapping_add(world.object_count() as u64));
    place_food_variety_in_world(world, position, variety)
}

fn place_food_variety_in_world(
    world: &mut HeadlessWorld,
    position: Vec3f,
    variety: alife_world::FoodVariety,
) -> Result<PlayerResourcePlacementReceipt, GameAppShellError> {
    validate_player_resource_position(world, position)?;
    // Removing a partially created object cannot rewind identity counters.
    // Publish only after both the recipe and receipt are complete.
    let mut staged = world.clone();
    let world_entity_id = staged.spawn_player_food(position, variety)?;
    staged.validate_organism_bindings()?;
    let placed = staged.entity(world_entity_id).ok_or(ScaffoldContractError::InvalidId)?;
    let label = placed.label.clone();
    let (nutrition, radius, placed_position) = (placed.nutrition, placed.radius, placed.position);
    let world_signature = staged.canonical_signature_digest()?;
    *world = staged;

    Ok(PlayerResourcePlacementReceipt {
        schema_version: PLAYER_RESOURCE_PLACEMENT_SCHEMA_VERSION,
        world_entity_id,
        label,
        position: placed_position,
        nutrition,
        radius,
        world_signature,
    })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "production-voxel-frontend")]
    mod production_new_game;

    use std::{
        collections::BTreeMap,
        fs,
        path::{Path, PathBuf},
    };

    use super::*;
    use crate::{
        curated_founder_materializer::materialize_curated_founder_bundle, plan_curated_founder_reset,
        CuratedFounderAgentInput, CuratedFounderResetRequest, CURATED_FOUNDER_RESET_POLICY,
    };
    use alife_archive::{LineageLibrary, LineageLibraryConfig};
    #[cfg(feature = "gpu-tests")]
    use alife_core::{ActionTarget, CandidateActionFamily, OutcomeCreditPacket, PreActionBrainEvidence};
    use alife_core::{
        BrainCapacityClass, FoundationGeneticIdentity, FoundationWeightAsset, NormalizedScalar, OrganismId,
        SensorProfile, Tick, Vec3f, WorldEntityId,
    };
    use alife_runtime::GpuDurableSaveManifest;
    #[cfg(feature = "gpu-tests")]
    use alife_world::HeadlessWorldCommand;
    use alife_world::{
        persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
        HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord,
    };

    #[test]
    fn deferred_checkpoint_publication_does_not_block_ordinary_ticks() {
        assert_eq!(
            no_progress_reason_for_checkpoint_stage(ExactPopulationCheckpointStageV1::DeferredJournalPublishing),
            None
        );
        assert_eq!(
            no_progress_reason_for_checkpoint_stage(ExactPopulationCheckpointStageV1::Failed),
            Some(GpuLiveNoProgressReason::CheckpointFailed)
        );
        assert_eq!(no_progress_reason_for_checkpoint_stage(ExactPopulationCheckpointStageV1::Idle), None);
    }

    #[test]
    fn restore_resident_authority_verified_n2048_fast_path_matches_slow_path_and_rejects_mismatches() {
        let assert_plans_eq = |lhs: &ResidentAuthorityPlan, rhs: &ResidentAuthorityPlan| {
            assert_eq!(lhs.organism_id, rhs.organism_id);
            assert_eq!(lhs.world_tick, rhs.world_tick);
            assert_eq!(lhs.phenotype, rhs.phenotype);
            assert_eq!(lhs.compiler_inputs, rhs.compiler_inputs);
            assert_eq!(lhs.legacy_nano512_compatibility_receipt, rhs.legacy_nano512_compatibility_receipt);
            assert_eq!(lhs.genome, rhs.genome);
            assert_eq!(lhs.development, rhs.development);
            assert_eq!(lhs.biochemistry, rhs.biochemistry);
        };

        // 1. Built-in migrated N2048 (`GroundedTerrainVisionV1`, no external candidate blob).
        let builtin_sensor = SensorProfile::GroundedTerrainVisionV1;
        let builtin_foundation = FoundationWeightAsset::builtin_n2048_v1(builtin_sensor).unwrap();
        let builtin_config = alife_world::CanonicalNewGameConfig {
            brain_class: BrainScaleTier::Standard2048,
            sensor_profile: builtin_sensor,
            ..alife_world::CanonicalNewGameConfig::phase3(77_204, 1).unwrap()
        };
        let builtin_game =
            alife_world::create_canonical_new_game_builtin_n2048(&builtin_config, &builtin_foundation).unwrap();

        // 2. Certified R86 Standard2048 germline candidate (`GroundedTerrainVisionV1`).
        let germline = crate::certified_n2048_germline().unwrap();
        let r86_sensor = germline.compiler_inputs.n2048_candidate_asset().unwrap().manifest().sensor_profile();
        assert_eq!(r86_sensor, builtin_sensor);
        let r86_config = alife_world::CanonicalNewGameConfig {
            brain_class: BrainScaleTier::Standard2048,
            sensor_profile: r86_sensor,
            ..alife_world::CanonicalNewGameConfig::phase3(77_204, 1).unwrap()
        };
        let r86_game = alife_world::create_canonical_new_game_with_n2048_germline(
            &r86_config,
            &germline.compiler_inputs,
            Some(&germline.donor_genome),
            Some(&germline.inherited_wiring),
        )
        .unwrap();

        // 3. Native-v2 external N2048 candidate (`GroundedObjectSlotsV1`) compiled against
        //    the resident's expressed coordinates. The pre-v2 built-in asset must NOT be
        //    accepted as an external native-v2 candidate.
        let candidate_sensor = SensorProfile::GroundedObjectSlotsV1;
        let candidate_config = alife_world::CanonicalNewGameConfig {
            brain_class: BrainScaleTier::Standard2048,
            sensor_profile: candidate_sensor,
            ..alife_world::CanonicalNewGameConfig::phase3(77_204, 1).unwrap()
        };
        let pre_v2_builtin = FoundationWeightAsset::builtin_n2048_v1(candidate_sensor).unwrap();
        let invalid_candidate_draft =
            alife_world::create_canonical_new_game_with_n2048_candidate(&candidate_config, &pre_v2_builtin).unwrap();
        let draft_record = invalid_candidate_draft.world.organism_registry().iter().next().unwrap();
        let draft_genome = draft_record.phenotype().brain_genome.clone();
        let cap = BrainCapacityClass::n2048();
        let draft_dev = foundation_construction_development(
            &draft_genome,
            &cap,
            &draft_record
                .phenotype()
                .development_state_at(draft_record.age_at(invalid_candidate_draft.world.tick()).unwrap())
                .unwrap(),
        )
        .unwrap();
        let expressed =
            PhenotypeCompiler::compile_testing_procedural_baseline(&draft_genome, &cap, &draft_dev, candidate_sensor)
                .unwrap();
        let native_candidate = FoundationWeightAsset::from_phenotype_for_genetic_birth(&expressed).unwrap();
        let candidate_game =
            alife_world::create_canonical_new_game_with_n2048_candidate(&candidate_config, &native_candidate).unwrap();

        let cases = [
            ("builtin-n2048", builtin_sensor, false, &builtin_game),
            ("certified-r86", r86_sensor, true, &r86_game),
            ("native-v2-candidate", candidate_sensor, true, &candidate_game),
        ];

        let mut baselines = Vec::with_capacity(cases.len());
        for (label, sensor_profile, expect_candidate, game) in cases {
            let record = game.world.organism_registry().iter().next().unwrap();
            assert_eq!(record.genome().n2048_foundation_candidate.is_some(), expect_candidate, "{label}");
            let organism_id = record.organism_id();
            let entity_id = record.world_entity_id();
            let tick = game.world.tick();

            let baseline = restore_resident_authority_from_record(
                record,
                organism_id,
                entity_id,
                tick,
                BrainScaleTier::Standard2048,
                sensor_profile,
                None,
            )
            .unwrap();

            let valid_meta = ResidentCheckpointMetadata {
                organism_id,
                phenotype_hash: baseline.phenotype.phenotype_hash(),
                capacity_class_id: baseline.phenotype.brain_class_id(),
                checkpoint_tick: tick,
                phenotype: &baseline.phenotype,
                compiler_inputs: &baseline.compiler_inputs,
                legacy_nano512_compatibility_receipt: None,
            };

            let direct_fast = try_fast_verified_n2048_resident_authority(
                record,
                organism_id,
                entity_id,
                tick,
                BrainScaleTier::Standard2048,
                sensor_profile,
                valid_meta,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: expected verified N2048 restore fast path hit"));
            let fast = restore_verified_resident_authority_from_record(
                record,
                organism_id,
                entity_id,
                tick,
                BrainScaleTier::Standard2048,
                sensor_profile,
                valid_meta,
            )
            .unwrap();
            let slow = restore_resident_authority_from_record(
                record,
                organism_id,
                entity_id,
                tick,
                BrainScaleTier::Standard2048,
                sensor_profile,
                Some(valid_meta),
            )
            .unwrap();
            assert_plans_eq(&direct_fast, &slow);
            assert_plans_eq(&fast, &slow);

            let mut wrong_tick = valid_meta;
            wrong_tick.checkpoint_tick = Tick(tick.raw() + 1);
            assert!(
                try_fast_verified_n2048_resident_authority(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_tick,
                )
                .unwrap()
                .is_none(),
                "{label}: wrong tick must not take fast path"
            );
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_tick,
                )
                .unwrap_err(),
                ScaffoldContractError::ConsolidationGenerationMismatch
            );

            let mut wrong_hash = valid_meta;
            wrong_hash.phenotype_hash = alife_core::PhenotypeHash([0; 4]);
            assert!(
                try_fast_verified_n2048_resident_authority(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_hash,
                )
                .unwrap()
                .is_none(),
                "{label}: wrong hash must not take fast path"
            );
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_hash,
                )
                .unwrap_err(),
                ScaffoldContractError::PhenotypeCompile
            );

            let mut wrong_org = valid_meta;
            wrong_org.organism_id = OrganismId(organism_id.raw() + 99);
            assert!(
                try_fast_verified_n2048_resident_authority(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_org,
                )
                .unwrap()
                .is_none(),
                "{label}: wrong organism id must not take fast path"
            );
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_org,
                )
                .unwrap_err(),
                ScaffoldContractError::BrainOwnershipMismatch
            );

            let mut wrong_class = valid_meta;
            wrong_class.capacity_class_id = BrainCapacityClass::N512_ID;
            assert!(
                try_fast_verified_n2048_resident_authority(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_class,
                )
                .unwrap()
                .is_none(),
                "{label}: wrong class id must not take fast path"
            );
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    wrong_class,
                )
                .unwrap_err(),
                ScaffoldContractError::PhenotypeCompile
            );

            let wrong_entity = WorldEntityId(entity_id.raw() + 99);
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    wrong_entity,
                    tick,
                    BrainScaleTier::Standard2048,
                    sensor_profile,
                    valid_meta,
                )
                .unwrap_err(),
                ScaffoldContractError::BrainOwnershipMismatch
            );

            let wrong_sensor = if sensor_profile == SensorProfile::GroundedTerrainVisionV1 {
                SensorProfile::GroundedObjectSlotsV1
            } else {
                SensorProfile::GroundedTerrainVisionV1
            };
            assert!(
                try_fast_verified_n2048_resident_authority(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    wrong_sensor,
                    valid_meta,
                )
                .unwrap()
                .is_none(),
                "{label}: wrong sensor profile must not take fast path"
            );
            assert_eq!(
                restore_verified_resident_authority_from_record(
                    record,
                    organism_id,
                    entity_id,
                    tick,
                    BrainScaleTier::Standard2048,
                    wrong_sensor,
                    valid_meta,
                )
                .unwrap_err(),
                ScaffoldContractError::PhenotypeCompile
            );

            baselines.push(baseline);
        }

        // Pre-v2 built-in asset attached as an external n2048_foundation_candidate must
        // be rejected by both slow and fast-path entrypoints.
        let candidate_baseline = &baselines[2];
        let candidate_meta = ResidentCheckpointMetadata {
            organism_id: candidate_baseline.organism_id,
            phenotype_hash: candidate_baseline.phenotype.phenotype_hash(),
            capacity_class_id: candidate_baseline.phenotype.brain_class_id(),
            checkpoint_tick: candidate_baseline.world_tick,
            phenotype: &candidate_baseline.phenotype,
            compiler_inputs: &candidate_baseline.compiler_inputs,
            legacy_nano512_compatibility_receipt: None,
        };
        assert_eq!(
            restore_resident_authority_from_record(
                draft_record,
                draft_record.organism_id(),
                draft_record.world_entity_id(),
                invalid_candidate_draft.world.tick(),
                BrainScaleTier::Standard2048,
                candidate_sensor,
                None,
            )
            .unwrap_err(),
            ScaffoldContractError::PhenotypeCompile
        );
        assert_eq!(
            restore_verified_resident_authority_from_record(
                draft_record,
                draft_record.organism_id(),
                draft_record.world_entity_id(),
                invalid_candidate_draft.world.tick(),
                BrainScaleTier::Standard2048,
                candidate_sensor,
                candidate_meta,
            )
            .unwrap_err(),
            ScaffoldContractError::PhenotypeCompile
        );

        // Cross-swapping phenotype vs compiler_inputs (both N2048 GroundedTerrainVisionV1)
        // must bypass the fast path and fail with PhenotypeCompile.
        let builtin_record = builtin_game.world.organism_registry().iter().next().unwrap();
        let builtin_baseline = &baselines[0];
        let r86_baseline = &baselines[1];
        let swapped_phenotype = ResidentCheckpointMetadata {
            organism_id: builtin_record.organism_id(),
            phenotype_hash: r86_baseline.phenotype.phenotype_hash(),
            capacity_class_id: r86_baseline.phenotype.brain_class_id(),
            checkpoint_tick: builtin_game.world.tick(),
            phenotype: &r86_baseline.phenotype,
            compiler_inputs: &builtin_baseline.compiler_inputs,
            legacy_nano512_compatibility_receipt: None,
        };
        assert!(try_fast_verified_n2048_resident_authority(
            builtin_record,
            builtin_record.organism_id(),
            builtin_record.world_entity_id(),
            builtin_game.world.tick(),
            BrainScaleTier::Standard2048,
            builtin_sensor,
            swapped_phenotype,
        )
        .unwrap()
        .is_none());
        assert_eq!(
            restore_verified_resident_authority_from_record(
                builtin_record,
                builtin_record.organism_id(),
                builtin_record.world_entity_id(),
                builtin_game.world.tick(),
                BrainScaleTier::Standard2048,
                builtin_sensor,
                swapped_phenotype,
            )
            .unwrap_err(),
            ScaffoldContractError::PhenotypeCompile
        );
        let swapped_inputs = ResidentCheckpointMetadata {
            organism_id: builtin_record.organism_id(),
            phenotype_hash: builtin_baseline.phenotype.phenotype_hash(),
            capacity_class_id: builtin_baseline.phenotype.brain_class_id(),
            checkpoint_tick: builtin_game.world.tick(),
            phenotype: &builtin_baseline.phenotype,
            compiler_inputs: &r86_baseline.compiler_inputs,
            legacy_nano512_compatibility_receipt: None,
        };
        assert!(try_fast_verified_n2048_resident_authority(
            builtin_record,
            builtin_record.organism_id(),
            builtin_record.world_entity_id(),
            builtin_game.world.tick(),
            BrainScaleTier::Standard2048,
            builtin_sensor,
            swapped_inputs,
        )
        .unwrap()
        .is_none());
        assert_eq!(
            restore_verified_resident_authority_from_record(
                builtin_record,
                builtin_record.organism_id(),
                builtin_record.world_entity_id(),
                builtin_game.world.tick(),
                BrainScaleTier::Standard2048,
                builtin_sensor,
                swapped_inputs,
            )
            .unwrap_err(),
            ScaffoldContractError::PhenotypeCompile
        );

        // Same-individual live-policy successor must fall through to slow-path adoption
        // and preserve biological authority.
        let candidate_record = candidate_game.world.organism_registry().iter().next().unwrap();
        let mut successor_weights: Vec<_> =
            candidate_baseline.phenotype.synapses().iter().map(|s| s.genetic_weight()).collect();
        successor_weights[0] += if successor_weights[0] < 0.0 { -0.001 } else { 0.001 };
        let trained = FoundationWeightAsset::from_trained_weights(
            &candidate_baseline.phenotype,
            successor_weights,
            alife_core::TrainingStageManifest::new(1, 1, 1),
        )
        .unwrap();
        let transition =
            alife_core::N2048LivePolicyTransition::prepare(&candidate_baseline.compiler_inputs, 7, trained).unwrap();
        let live_policy_meta = ResidentCheckpointMetadata {
            organism_id: candidate_record.organism_id(),
            phenotype_hash: transition.next_phenotype().phenotype_hash(),
            capacity_class_id: transition.next_phenotype().brain_class_id(),
            checkpoint_tick: candidate_game.world.tick(),
            phenotype: transition.next_phenotype(),
            compiler_inputs: transition.next_inputs(),
            legacy_nano512_compatibility_receipt: None,
        };
        assert!(try_fast_verified_n2048_resident_authority(
            candidate_record,
            candidate_record.organism_id(),
            candidate_record.world_entity_id(),
            candidate_game.world.tick(),
            BrainScaleTier::Standard2048,
            candidate_sensor,
            live_policy_meta,
        )
        .unwrap()
        .is_none());
        let live_fast_fallback = restore_verified_resident_authority_from_record(
            candidate_record,
            candidate_record.organism_id(),
            candidate_record.world_entity_id(),
            candidate_game.world.tick(),
            BrainScaleTier::Standard2048,
            candidate_sensor,
            live_policy_meta,
        )
        .unwrap();
        let live_slow = restore_resident_authority_from_record(
            candidate_record,
            candidate_record.organism_id(),
            candidate_record.world_entity_id(),
            candidate_game.world.tick(),
            BrainScaleTier::Standard2048,
            candidate_sensor,
            Some(live_policy_meta),
        )
        .unwrap();
        assert_plans_eq(&live_fast_fallback, &live_slow);
        assert_eq!(&live_fast_fallback.phenotype, transition.next_phenotype());
        assert_eq!(&live_fast_fallback.compiler_inputs, transition.next_inputs());
        assert_eq!(live_fast_fallback.genome, candidate_baseline.genome);
        assert_eq!(live_fast_fallback.development, candidate_baseline.development);
        assert_eq!(live_fast_fallback.biochemistry, candidate_baseline.biochemistry);

        // Non-N2048 (Nano512) must bypass the N2048 fast path and match the slow path.
        let nano_foundation = FoundationWeightAsset::builtin_nano512_v1(builtin_sensor).unwrap();
        let nano_config = alife_world::CanonicalNewGameConfig {
            sensor_profile: builtin_sensor,
            ..alife_world::CanonicalNewGameConfig::phase3(77_204, 1).unwrap()
        };
        let nano_game = alife_world::create_canonical_new_game(&nano_config, &nano_foundation).unwrap();
        let nano_record = nano_game.world.organism_registry().iter().next().unwrap();
        let nano_baseline = restore_resident_authority_from_record(
            nano_record,
            nano_record.organism_id(),
            nano_record.world_entity_id(),
            nano_game.world.tick(),
            BrainScaleTier::Nano512,
            builtin_sensor,
            None,
        )
        .unwrap();
        let nano_meta = ResidentCheckpointMetadata {
            organism_id: nano_record.organism_id(),
            phenotype_hash: nano_baseline.phenotype.phenotype_hash(),
            capacity_class_id: nano_baseline.phenotype.brain_class_id(),
            checkpoint_tick: nano_game.world.tick(),
            phenotype: &nano_baseline.phenotype,
            compiler_inputs: &nano_baseline.compiler_inputs,
            legacy_nano512_compatibility_receipt: nano_baseline.legacy_nano512_compatibility_receipt.as_ref(),
        };
        assert!(try_fast_verified_n2048_resident_authority(
            nano_record,
            nano_record.organism_id(),
            nano_record.world_entity_id(),
            nano_game.world.tick(),
            BrainScaleTier::Nano512,
            builtin_sensor,
            nano_meta,
        )
        .unwrap()
        .is_none());
        let nano_restored = restore_verified_resident_authority_from_record(
            nano_record,
            nano_record.organism_id(),
            nano_record.world_entity_id(),
            nano_game.world.tick(),
            BrainScaleTier::Nano512,
            builtin_sensor,
            nano_meta,
        )
        .unwrap();
        assert_plans_eq(&nano_restored, &nano_baseline);
    }

    fn finish_failed_checkpoint_worker_join(
        failed: &mut FailedExactPopulationCheckpointWorkerJoinV1,
    ) -> (GameAppShellError, bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match failed.poll() {
                FailedExactPopulationCheckpointWorkerJoinPollV1::Pending => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "checkpoint worker did not terminate within the join poll timeout"
                    );
                    std::thread::yield_now();
                }
                FailedExactPopulationCheckpointWorkerJoinPollV1::Ready { error, worker_panicked } => {
                    return (error, worker_panicked)
                }
            }
        }
    }

    #[test]
    fn checkpoint_shutdown_disconnects_waiters_and_joins_already_authorized_writes() {
        use std::sync::mpsc::RecvTimeoutError;
        use std::time::Duration;

        for commit in [false, true] {
            let (command_sender, commands) = mpsc::sync_channel(1);
            let (events, event_receiver) = mpsc::sync_channel(1);
            let (finished, result) = mpsc::channel();
            if commit {
                command_sender.send(ExactPopulationCheckpointWorkerCommandV1::CommitExact).unwrap();
            }
            let join_handle = thread::spawn(move || {
                let receive = || commands.recv_timeout(Duration::from_secs(10));
                if commit {
                    assert!(matches!(receive(), Ok(ExactPopulationCheckpointWorkerCommandV1::CommitExact)));
                }
                assert!(matches!(receive(), Err(RecvTimeoutError::Disconnected)));
                drop(events);
                finished.send(()).unwrap();
            });
            let mut work = ExactPopulationCheckpointRuntimeWorkV1::Worker {
                transaction_id: 1,
                checkpoint_tick: Tick::ZERO,
                expected_base_digest: String::new(),
                capture_transaction_generation: 1,
                population_set_digest: [0; 4],
                worker: ExactPopulationCheckpointWorkerOwnerV1 { command_sender, event_receiver, join_handle },
            };
            work.join_worker_on_shutdown();
            assert_eq!(result.try_recv(), Ok(()), "shutdown detached a checkpoint worker (commit={commit})");
        }
    }

    #[test]
    fn prevalidate_failure_aborts_and_joins_the_worker_before_releasing_its_lease() {
        let mut authority = GpuSessionAuthority::new(GpuSessionConsumerKind::Gameplay);
        authority
            .note_durable_checkpoint(
                DurableGpuCheckpointRef::try_new(Tick::new(9), "fnv1a64:0000000000000009".to_string(), [9; 4]).unwrap(),
            )
            .unwrap();
        let prevalidate_error = authority
            .prevalidate_durable_checkpoint(
                DurableGpuCheckpointRef::try_new(Tick::new(8), "fnv1a64:0000000000000008".to_string(), [8; 4]).unwrap(),
            )
            .unwrap_err();

        use std::sync::Arc;
        let lease = Arc::new(());
        let worker_lease = Arc::clone(&lease);
        let (command_sender, command_receiver) = mpsc::sync_channel(1);
        let (event_sender, event_receiver) = mpsc::sync_channel(1);
        let (abort_received_sender, abort_received_receiver) = mpsc::sync_channel(0);
        let (release_sender, release_receiver) = mpsc::sync_channel::<()>(0);
        let join_handle = std::thread::spawn(move || {
            let _lease = worker_lease;
            assert!(matches!(command_receiver.recv(), Ok(ExactPopulationCheckpointWorkerCommandV1::Abort)));
            abort_received_sender.send(()).unwrap();
            // Hold the lease until the test has checked the pending join. A
            // disconnected release channel also lets the worker exit on unwind.
            let _ = release_receiver.recv();
            drop(event_sender);
        });
        let worker = ExactPopulationCheckpointWorkerOwnerV1 { command_sender, event_receiver, join_handle };
        let mut failed = worker.abort_and_retain(prevalidate_error.into());
        assert_eq!(failed.abort_delivery(), ExactPopulationCheckpointAbortDeliveryV1::Enqueued);
        abort_received_receiver.recv().unwrap();
        assert!(matches!(failed.poll(), FailedExactPopulationCheckpointWorkerJoinPollV1::Pending));
        assert_eq!(Arc::strong_count(&lease), 2);
        release_sender.send(()).unwrap();

        let (_, worker_panicked) = finish_failed_checkpoint_worker_join(&mut failed);
        assert!(!worker_panicked);
        assert_eq!(Arc::strong_count(&lease), 1);
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn v11_authoritative_admission_real_runtime() {
        let organism_id = OrganismId(1);
        let seed = 7_701;
        let mut world = HeadlessScenarioBuilder::new(seed)
            .agent("learner", organism_id, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.9)
            .hazard("hazard", Vec3f::new(-2.0, 0.0, 0.0), 0.7)
            .build()
            .unwrap();
        register_sealing_test_organism(&mut world, organism_id);
        let mut runtime = GpuLiveBrainRuntime::new(
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
                .expect("required Vulkan adapter"),
            world,
            seed,
            BrainScaleTier::Nano512,
        )
        .unwrap();

        let birth_record = runtime.world.organism_registry().get(organism_id).unwrap().clone();
        let birth_resident = runtime.residents.get(&organism_id.raw()).unwrap();
        assert_eq!(*birth_resident.genome, birth_record.phenotype().brain_genome.clone());
        assert_ne!(birth_resident.compiler_inputs.genome(), &birth_record.phenotype().brain_genome);
        assert_eq!(
            PhenotypeCompiler::compile_validated(&birth_resident.compiler_inputs, &BrainCapacityClass::n512(),)
                .unwrap(),
            *birth_resident.phenotype
        );
        assert_eq!(birth_resident.homeostasis, birth_record.biochemistry().homeostasis);
        assert_eq!(
            birth_resident.development,
            birth_record.phenotype().development_state_at(birth_record.age_at(runtime.world.tick()).unwrap()).unwrap()
        );
        runtime.reconcile_population().unwrap();

        let hardware = runtime.hardware_receipt().clone();
        eprintln!(
            "v11 real runtime adapter={} backend_api={} backend_version={}",
            hardware.adapter_name, hardware.backend_api, hardware.backend_version
        );
        let summaries = runtime.tick().unwrap();
        assert_eq!(summaries.len(), 1);
        assert!(summaries[0].patch_sealed);
        assert_eq!(summaries[0].patch_success, Some(true));
        assert_eq!(summaries[0].learning_updates, 1);
        assert!(runtime.sealed_patches()[0].outcome().success);
        assert_eq!(runtime.last_learning_receipts().len(), 1);

        let asset_root = std::env::temp_dir().join(format!(
            "alife-v11-authoritative-admission-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let _ = fs::remove_dir_all(&asset_root);
        fs::create_dir_all(&asset_root).unwrap();
        let store = GpuCheckpointAssetStore::new(asset_root.clone()).unwrap();
        let write = runtime.checkpoint_brain(organism_id, &store).unwrap();
        let mut manifest = AssetManifest::empty();
        merge_gpu_checkpoint_manifest_entries(&mut manifest, write.manifest_entries).unwrap();
        let world_at_checkpoint = runtime.world_snapshot();
        let mut restored = GpuLiveBrainRuntime::restore_with_checkpoints(
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
                .expect("required Vulkan adapter"),
            world_at_checkpoint,
            seed,
            BrainScaleTier::Nano512,
            &store,
            &manifest,
            std::slice::from_ref(&write.save_state),
        )
        .unwrap();
        let restored_record = restored.world.organism_registry().get(organism_id).unwrap();
        let restored_resident = restored.residents.get(&organism_id.raw()).unwrap();
        let source_phenotype = runtime.residents.get(&organism_id.raw()).unwrap().phenotype.clone();
        assert_eq!(restored.handle_for(organism_id).unwrap().organism_id(), organism_id);
        assert_eq!(*restored_resident.genome, restored_record.phenotype().brain_genome.clone());
        assert_eq!(restored_resident.phenotype, source_phenotype);
        assert_eq!(restored_resident.homeostasis, restored_record.biochemistry().homeostasis);
        assert_eq!(
            restored_resident.development,
            restored_record
                .phenotype()
                .development_state_at(restored_record.age_at(restored.world.tick()).unwrap())
                .unwrap()
        );

        let source_record = restored_record.clone();
        let mut sleepy_biochemistry = *source_record.biochemistry();
        let mut drives = sleepy_biochemistry.homeostasis.drives;
        drives.fatigue = 0.99;
        let mut hormones = sleepy_biochemistry.homeostasis.hormones;
        hormones.sleep_pressure = 0.99;
        sleepy_biochemistry.homeostasis =
            HomeostaticSnapshot::new(sleepy_biochemistry.homeostasis.tick, drives, hormones).unwrap();
        let sleepy_record = WorldOrganismRecord::new(
            source_record.organism_id(),
            source_record.world_entity_id(),
            source_record.genome().clone(),
            source_record.phenotype().clone(),
            sleepy_biochemistry,
            source_record.birth_tick(),
        )
        .unwrap();
        restored.world_mut().replace_organism_registry_exact([sleepy_record]).unwrap();
        let sleep_tick_before = restored.world.tick();
        let mut sleep_driver = NoProgressSleepDriver;
        let sleep_summaries = restored.tick_with_sleep_driver(&mut sleep_driver).unwrap();
        assert_eq!(sleep_summaries.len(), 1);
        assert_eq!(sleep_summaries[0].status, BrainTickStatus::SafeIdle);
        assert_eq!(sleep_summaries[0].selected_action_id, None);
        assert!(!sleep_summaries[0].patch_sealed);
        assert_eq!(restored.world.tick(), Tick::new(sleep_tick_before.raw().saturating_add(1)));
        let refreshed_record = restored.world.organism_registry().get(organism_id).unwrap();
        let refreshed_resident = restored.residents.get(&organism_id.raw()).unwrap();
        assert_eq!(refreshed_record.biochemistry().tick, restored.world.tick());
        assert_eq!(refreshed_resident.homeostasis, refreshed_record.biochemistry().homeostasis);
        assert_eq!(
            refreshed_resident.development,
            refreshed_record
                .phenotype()
                .development_state_at(refreshed_record.age_at(restored.world.tick()).unwrap(),)
                .unwrap()
        );

        let before_tick = runtime.world.tick();
        let before_objects = runtime.world.object_snapshots();
        let before_records = runtime.world.organism_registry().iter().cloned().collect::<Vec<_>>();
        let before_resident = runtime.residents.get(&organism_id.raw()).unwrap().clone();
        let before_sealed_patches = runtime.sealed_patches().to_vec();
        let before_latest_patches = runtime.last_sealed_patches.clone();
        let before_memories = runtime.memories.clone();
        let before_topologies = runtime.topologies.clone();
        let sealed_before_failure = runtime.sealed_patch_count();
        runtime.force_late_advance_failure_for_test();
        let result = runtime.tick();
        assert!(matches!(result, Err(GameAppShellError::Core(ScaffoldContractError::NonMonotonicTick))));
        assert_eq!(runtime.last_learning_receipts().len(), 1);
        // Host authority rolls back after the irreversible device commit.
        // Further neural actions must stop instead of reusing the old sequence.
        assert_eq!(runtime.sealed_patch_count(), sealed_before_failure);
        assert_eq!(runtime.sealed_patches(), before_sealed_patches.as_slice());
        assert_eq!(runtime.last_sealed_patches, before_latest_patches);
        assert_eq!(runtime.memories, before_memories);
        assert_eq!(runtime.topologies, before_topologies);
        assert!(runtime.backend.ensure_neural_actions_available().is_err());
        assert_eq!(runtime.world.tick(), before_tick);
        assert_eq!(runtime.world.object_snapshots(), before_objects);
        assert_eq!(runtime.world.organism_registry().iter().cloned().collect::<Vec<_>>(), before_records);
        let resident = runtime.residents.get(&organism_id.raw()).unwrap();
        assert_eq!(resident.genome, before_resident.genome);
        assert_eq!(resident.phenotype, before_resident.phenotype);
        assert_eq!(resident.homeostasis, before_resident.homeostasis);
        assert_eq!(resident.development, before_resident.development);
        assert_eq!(resident.next_sequence, before_resident.next_sequence);

        let projected =
            project_curated_founder_reset_runtime_error(CuratedFounderResetRuntimeError::GpuResidencyUnknown {
                evidence: Some(CuratedFounderResetRuntimeEvidence {
                    status: CuratedFounderPublicationStatus::Published,
                    save_state: CuratedFounderSaveState::Verified,
                    gpu_residency: CuratedFounderGpuResidencyState::Pending,
                    expected_save_digest: Some("old-save".to_string()),
                    actual_save_digest: Some("old-save".to_string()),
                    proposed_save_digest: "published-save".to_string(),
                    cause: None,
                    archive_count: 2,
                }),
                error: ScaffoldContractError::NeuralBackendUnavailable,
            });

        assert!(matches!(
            projected,
            CuratedFounderResetDispatchResult::Unknown {
                proposed_save_digest,
                archive_count: 2,
                save_state: CuratedFounderSaveState::Verified,
                gpu_residency: CuratedFounderGpuResidencyState::Unknown,
                retryable: false,
                ..
            } if proposed_save_digest == "published-save"
        ));

        fs::remove_dir_all(asset_root).unwrap();
    }

    #[cfg(feature = "gpu-tests")]
    struct NoProgressSleepDriver;

    const CURATED_RUNTIME_WORLD_SEED: u64 = 0xA11F_E3E2_3C3A_0001;
    const CURATED_RUNTIME_WORLD_ENTITY_IDS: [u64; 3] = [1, 2, 3];
    const CURATED_RUNTIME_ORGANISM_IDS: [u64; 3] = [101, 202, 303];

    struct CuratedRuntimeAuthorityFixture {
        request: CuratedFounderResetRequest,
        source_save: PortableSaveFile,
        world: HeadlessWorld,
        durable_root: PathBuf,
        durable_save_path: PathBuf,
        asset_root: PathBuf,
        archive_root: PathBuf,
        durability: Option<GpuLiveCheckpointDurability>,
        lineage_library: Option<LineageLibrary>,
        archive_run_id: String,
    }

    impl Drop for CuratedRuntimeAuthorityFixture {
        fn drop(&mut self) {
            let _ = self.lineage_library.take();
            let _ = self.durability.take();
            let _ = fs::remove_dir_all(&self.durable_root);
            let _ = fs::remove_dir_all(&self.archive_root);
        }
    }

    fn curated_runtime_request() -> CuratedFounderResetRequest {
        let sensor_profile = SensorProfile::PrivilegedAffordanceV1;
        let foundation_asset = FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
        let foundation_manifest = foundation_asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            foundation_manifest.foundation_id().raw(),
            foundation_manifest.foundation_version().raw() as u16,
            foundation_manifest.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let final_agents = (0..3)
            .rev()
            .map(|slot| CuratedFounderAgentInput {
                world_entity_id: WorldEntityId(CURATED_RUNTIME_WORLD_ENTITY_IDS[slot as usize]),
                organism_id: Some(OrganismId(CURATED_RUNTIME_ORGANISM_IDS[slot as usize])),
                final_population_slot: slot,
                legacy_genome_id: None,
            })
            .collect();
        CuratedFounderResetRequest {
            policy_label: Some(CURATED_FOUNDER_RESET_POLICY.to_string()),
            source_save_identity: "save-curated-runtime".to_string(),
            source_save_label: "runtime authority fixture".to_string(),
            source_save_seed: CURATED_RUNTIME_WORLD_SEED,
            world_seed: CURATED_RUNTIME_WORLD_SEED,
            restored_tick: Tick::ZERO,
            target_population: 3,
            sensor_profile,
            foundation,
            foundation_content_digest: foundation_asset.digest(),
            source_run_identity: "curated-runtime-source".to_string(),
            final_agents,
        }
    }

    fn archive_snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        fn visit(root: &Path, current: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
            for entry in fs::read_dir(current).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    visit(root, &path, files);
                } else {
                    files.insert(path.strip_prefix(root).unwrap().to_path_buf(), fs::read(path).unwrap());
                }
            }
        }
        let mut files = BTreeMap::new();
        visit(root, root, &mut files);
        files
    }

    fn registry_snapshot(world: &HeadlessWorld) -> Vec<Vec<u8>> {
        let mut records =
            world.organism_registry().iter().map(|record| serde_json::to_vec(record).unwrap()).collect::<Vec<_>>();
        records.sort();
        records
    }

    struct CuratedRuntimeAuthoritySnapshot {
        world_signature: alife_world::HeadlessWorldSignatureDigest,
        registry: Vec<Vec<u8>>,
        save: Vec<u8>,
        archive: BTreeMap<PathBuf, Vec<u8>>,
        archive_count: Option<u64>,
    }

    fn authority_snapshot(fixture: &CuratedRuntimeAuthorityFixture) -> CuratedRuntimeAuthoritySnapshot {
        let archive_count = fixture.lineage_library.as_ref().map(|library| library.manifest_count().unwrap());
        CuratedRuntimeAuthoritySnapshot {
            world_signature: fixture.world.canonical_signature_digest().unwrap(),
            registry: registry_snapshot(&fixture.world),
            save: fs::read(&fixture.durable_save_path).unwrap(),
            archive: archive_snapshot(&fixture.archive_root),
            archive_count,
        }
    }

    fn assert_authority_unchanged(before: CuratedRuntimeAuthoritySnapshot, fixture: &CuratedRuntimeAuthorityFixture) {
        let after = authority_snapshot(fixture);
        assert_eq!(after.world_signature, before.world_signature);
        assert_eq!(after.registry, before.registry);
        assert_eq!(after.save, before.save);
        assert_eq!(after.archive, before.archive);
        if let (Some(before_count), Some(after_count)) = (before.archive_count, after.archive_count) {
            assert_eq!(after_count, before_count);
        }
    }

    fn curated_runtime_authority_fixture(label: &str) -> CuratedRuntimeAuthorityFixture {
        let mut request = curated_runtime_request();
        let mut source_world = HeadlessScenarioBuilder::new(CURATED_RUNTIME_WORLD_SEED)
            .agent("runtime-founder-0", OrganismId(CURATED_RUNTIME_ORGANISM_IDS[0]), Vec3f::ZERO)
            .agent("runtime-founder-1", OrganismId(CURATED_RUNTIME_ORGANISM_IDS[1]), Vec3f::new(1.0, 0.0, 0.0))
            .agent("runtime-founder-2", OrganismId(CURATED_RUNTIME_ORGANISM_IDS[2]), Vec3f::new(2.0, 0.0, 0.0))
            .build()
            .unwrap();
        request.restored_tick = source_world.try_advance_tick().unwrap();
        let source_save = PortableSaveFile::from_headless_world(
            "save-curated-runtime",
            &source_world,
            RuntimeConfig::deterministic_default(CURATED_RUNTIME_WORLD_SEED, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let world = source_save.restore_headless_world().unwrap();
        let suffix = format!("{}-{label}", std::process::id());
        let archive_root = std::env::temp_dir().join(format!("alife-curated-runtime-archive-{suffix}"));
        let durable_root = std::env::temp_dir().join(format!("alife-curated-runtime-durable-{suffix}"));
        let _ = fs::remove_dir_all(&archive_root);
        let _ = fs::remove_dir_all(&durable_root);
        fs::create_dir_all(&durable_root).unwrap();
        let lineage_library = LineageLibrary::open(LineageLibraryConfig::profile_default(&archive_root)).unwrap();
        let asset_root = std::env::current_dir().unwrap();
        let durable_save_path = durable_root.join("live-save.json");
        GpuDurableSaveManifest::publish_snapshot(&durable_save_path, &asset_root, &source_save).unwrap();
        let (durable_manifest, published) =
            GpuDurableSaveManifest::open_loaded(&durable_save_path, &asset_root).unwrap();
        let store = GpuCheckpointAssetStore::new(asset_root.clone()).unwrap();
        CuratedRuntimeAuthorityFixture {
            request,
            source_save,
            world,
            durable_root,
            durable_save_path,
            asset_root,
            archive_root,
            durability: Some(GpuLiveCheckpointDurability {
                store,
                durable_manifest,
                published,
                sleep_journal_entry_count: 0,
                pending_restore: Default::default(),
                legacy_journal_source: None,
            }),
            lineage_library: Some(lineage_library),
            archive_run_id: "curated-runtime-archive".to_string(),
        }
    }

    fn seed_retained_operation(
        fixture: &CuratedRuntimeAuthorityFixture,
        retained_operation: &mut Option<CuratedFounderDurableOperation>,
    ) -> String {
        let plan = plan_curated_founder_reset(&fixture.request).unwrap();
        let bundle = materialize_curated_founder_bundle(&plan).unwrap();
        let durability = fixture.durability.as_ref().unwrap();
        let lineage_library = fixture.lineage_library.as_ref().unwrap();
        let stage = |bundle| {
            CuratedFounderDurableOperation::bind_and_stage(
                &plan,
                bundle,
                &durability.durable_manifest,
                &fixture.world,
                lineage_library,
                &fixture.archive_run_id,
            )
        };
        let before = authority_snapshot(fixture);
        let mut changed = bundle.clone();
        let entry = &mut changed.entries[0];
        assert_eq!(entry.biochemistry.development.age_ticks, Tick::ZERO);
        entry.biochemistry.body.debit_energy_pro_rata(0.05).unwrap();
        entry.biochemistry.validate_against(&entry.phenotype).unwrap();
        assert!(matches!(stage(changed), Err(CuratedFounderStagingError::BundleMismatch { slot: Some(0), .. })));
        let mut changed = bundle.clone();
        changed.entries[0].genome.foundation.version = if plan.foundation.version == 1 { 2 } else { 1 };
        assert!(matches!(stage(changed), Err(CuratedFounderStagingError::BundleMismatch { slot: Some(0), .. })));
        assert_authority_unchanged(before, fixture);
        let operation = stage(bundle).unwrap();
        let proposed = operation.proposed_save_digest().to_string();
        *retained_operation = Some(operation);
        proposed
    }

    #[allow(clippy::result_large_err)]
    fn run_curated_runtime_authority(
        fixture: &mut CuratedRuntimeAuthorityFixture,
        retained_operation: &mut Option<CuratedFounderDurableOperation>,
        request: Option<CuratedFounderResetRequest>,
    ) -> Result<CuratedFounderResetAttempt, CuratedFounderResetRuntimeError> {
        let archive_run_id = fixture.archive_run_id.clone();
        let mut retained_plan = None;
        attempt_curated_founder_reset_with_owned_authorities(
            &mut fixture.durability,
            &mut fixture.lineage_library,
            Some(&archive_run_id),
            &mut fixture.world,
            retained_operation,
            &mut retained_plan,
            request,
        )
    }

    #[test]
    fn independent_copy_can_retry_only_after_verified_rollback_and_live_revalidation() {
        let f = curated_runtime_authority_fixture("copy-rollback");
        let durable = f.durability.as_ref().unwrap();
        let copy = f.durable_root.join("separate.json");
        let error = |rollback_verified| alife_runtime::GpuRuntimeError::GpuCheckpointAuthorityPostCommitValidation {
            committed_generation: 2,
            last_known_good_generation: 1,
            rollback_verified,
            message: "copy did not validate".to_owned(),
        };
        assert!(durable.manual_copy_failure_is_recoverable(&copy, &error(true)));
        assert!(!durable.manual_copy_failure_is_recoverable(&copy, &error(false)));
        assert!(!durable.manual_copy_failure_is_recoverable(&f.durable_save_path, &error(true)));
        GpuDurableSaveManifest::publish_snapshot(&f.durable_save_path, &f.asset_root, &f.source_save).unwrap();
        assert!(!durable.manual_copy_failure_is_recoverable(&copy, &error(true)));
    }

    #[test]
    fn curated_reset_missing_owned_authority_fails_before_archive_save_or_world_mutation() {
        let mut fixture = curated_runtime_authority_fixture("missing-durability");
        let before = authority_snapshot(&fixture);
        let mut missing_durability = None;
        let mut retained_operation = None;
        let mut retained_plan = None;
        let archive_run_id = fixture.archive_run_id.clone();
        let request = fixture.request.clone();
        let error = attempt_curated_founder_reset_with_owned_authorities(
            &mut missing_durability,
            &mut fixture.lineage_library,
            Some(&archive_run_id),
            &mut fixture.world,
            &mut retained_operation,
            &mut retained_plan,
            Some(request),
        )
        .unwrap_err();
        assert!(matches!(error, CuratedFounderResetRuntimeError::MissingDurability));
        assert!(retained_operation.is_none());
        assert_authority_unchanged(before, &fixture);

        let mut fixture = curated_runtime_authority_fixture("missing-archive");
        let before = authority_snapshot(&fixture);
        let mut durability = fixture.durability.take();
        let mut missing_library = None;
        let mut retained_operation = None;
        let mut retained_plan = None;
        let archive_run_id = fixture.archive_run_id.clone();
        let request = fixture.request.clone();
        let error = attempt_curated_founder_reset_with_owned_authorities(
            &mut durability,
            &mut missing_library,
            Some(&archive_run_id),
            &mut fixture.world,
            &mut retained_operation,
            &mut retained_plan,
            Some(request),
        )
        .unwrap_err();
        assert!(matches!(error, CuratedFounderResetRuntimeError::MissingLineageArchive));
        assert!(retained_operation.is_none());
        assert_authority_unchanged(before, &fixture);
    }

    #[test]
    fn curated_reset_post_archive_failure_retains_unknown_receipt_and_retries_exact_operation() {
        let mut fixture = curated_runtime_authority_fixture("failure-retry");
        let mut retained_operation = None;
        let proposed = seed_retained_operation(&fixture, &mut retained_operation);
        let old_world_signature = fixture.world.canonical_signature_digest().unwrap();
        let old_registry = registry_snapshot(&fixture.world);
        let durable_root = fixture.durable_root.clone();
        fs::remove_dir_all(&durable_root).unwrap();

        let failure = run_curated_runtime_authority(&mut fixture, &mut retained_operation, None).unwrap();
        assert_eq!(failure.publication_status(), CuratedFounderPublicationStatus::ArchiveCommittedSaveFailure);
        assert_eq!(failure.save_state(), CuratedFounderSaveState::Unknown);
        assert_eq!(failure.gpu_residency_state(), CuratedFounderGpuResidencyState::NotStarted);
        assert_eq!(failure.proposed_save_digest(), proposed);
        assert!(failure.cause().is_some());
        assert_eq!(failure.receipt().archive_receipt_count(), 3);
        assert!(retained_operation.is_some());
        assert_eq!(fixture.world.canonical_signature_digest().unwrap(), old_world_signature);
        assert_eq!(registry_snapshot(&fixture.world), old_registry);
        let archive_after_failure = archive_snapshot(fixture.lineage_library.as_ref().unwrap().root());
        let archive_count_after_failure = fixture.lineage_library.as_ref().unwrap().manifest_count().unwrap();
        assert_eq!(archive_count_after_failure, 3);

        fs::create_dir_all(&durable_root).unwrap();
        GpuDurableSaveManifest::publish_snapshot(&fixture.durable_save_path, &fixture.asset_root, &fixture.source_save)
            .unwrap();
        let retry = run_curated_runtime_authority(&mut fixture, &mut retained_operation, None).unwrap();
        assert!(matches!(
            retry.publication_status(),
            CuratedFounderPublicationStatus::Published | CuratedFounderPublicationStatus::AlreadyApplied
        ));
        assert_eq!(retry.save_state(), CuratedFounderSaveState::Verified);
        assert_eq!(retry.proposed_save_digest(), proposed);
        assert!(retained_operation.is_none());
        assert_eq!(fixture.lineage_library.as_ref().unwrap().manifest_count().unwrap(), 3);
        assert_eq!(archive_snapshot(fixture.lineage_library.as_ref().unwrap().root()), archive_after_failure);
    }

    #[test]
    fn n2048_gpu_birth_uses_foundation_bound_compiler_inputs() {
        let (phenotype, genome, development) = compile_gpu_birth_components(
            0xB17A_DA7A,
            BrainScaleTier::Standard2048,
            OrganismId::new(77).unwrap(),
            Tick::ZERO,
            SensorProfile::PrivilegedAffordanceV1,
        )
        .unwrap();
        assert_eq!(phenotype.brain_class_id(), BrainCapacityClass::N2048_ID);
        assert!(phenotype.foundation_abi().foundation_payload_digest().is_some());
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id()).unwrap();
        // Birth returns live development; immutable topology uses its normalized
        // construction projection, just as the production compiler path does.
        assert_eq!(development.maturation, NormalizedScalar::new(0.35).unwrap());
        let construction_development = foundation_construction_development(&genome, &capacity, &development).unwrap();
        let inputs = PhenotypeCompilerInputs::try_new_with_foundation_selection(
            genome,
            &capacity,
            construction_development,
            SensorProfile::PrivilegedAffordanceV1,
            phenotype.foundation_abi_selection().clone(),
        )
        .unwrap();
        assert_eq!(inputs.foundation_abi(), phenotype.foundation_abi());
        assert_eq!(PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap(), phenotype);
    }

    #[cfg(feature = "gpu-tests")]
    impl GpuSleepConsolidationDriver for NoProgressSleepDriver {
        fn progress(
            &mut self,
            _organism_id: OrganismId,
            _state: alife_core::SleepState,
            _intent: Option<alife_core::ConsolidationIntent>,
        ) -> Result<Option<alife_core::ConsolidationDriverEvent>, alife_core::ScaffoldContractError> {
            Ok(None)
        }
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn mixed_sleeping_and_awake_residents_dispatch_only_the_awake_brain() {
        let backend = GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .expect("required GPU");
        let world = HeadlessScenarioBuilder::new(901)
            .agent("sleeper", OrganismId(1), Vec3f::ZERO)
            .agent("awake", OrganismId(2), Vec3f::new(2.0, 0.0, 0.0))
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let mut runtime = registered_test_runtime(backend, world, 901);
        make_test_organism_sleepy(&mut runtime, OrganismId(1));
        let mut driver = NoProgressSleepDriver;

        let summaries = runtime.tick_with_sleep_driver(&mut driver).unwrap();

        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].organism_id, OrganismId(1));
        assert_eq!(summaries[0].status, BrainTickStatus::SafeIdle);
        assert_eq!(summaries[1].organism_id, OrganismId(2));
        assert_eq!(summaries[1].status, BrainTickStatus::Normal);
        assert_eq!(runtime.backend.completed_dispatch_count(), 1);
        assert_eq!(runtime.sealed_patches().len(), 1);
        assert_eq!(runtime.world.tick(), Tick::new(1));
        assert_eq!(runtime.evidence_metrics().selection_readback_bytes, GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn gpu_tick_executes_and_seals_neural_evidence_before_world_advance() {
        let backend = GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .expect("required GPU");
        let world = HeadlessScenarioBuilder::new(92)
            .agent("agent", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let mut runtime = registered_test_runtime(backend, world, 92);
        let handle = runtime.handle_for(OrganismId(1)).unwrap();

        let summaries = runtime.tick().unwrap();

        assert_eq!(summaries.len(), 1);
        assert!(summaries[0].patch_sealed);
        assert_eq!(runtime.backend.completed_dispatch_count(), 1);
        assert_eq!(runtime.world.tick(), Tick::new(1));
        assert_eq!(runtime.sealed_patches().len(), 1);
        assert_eq!(runtime.backend.pending_eligibility(handle).unwrap(), None);
        let metrics = runtime.evidence_metrics();
        assert_eq!(metrics.selection_readback_bytes, GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        assert_eq!(metrics.pending_eligibility_readback_bytes, 0);
        assert_eq!(metrics.learning_readback_bytes, GPU_FAST_PLASTICITY_COMMIT_BYTES);
        assert_eq!(
            metrics.compact_readback_bytes,
            metrics.selection_readback_bytes.max(metrics.learning_readback_bytes)
        );
        assert!(matches!(
            runtime.sealed_patches()[0].pre_action().brain_evidence,
            PreActionBrainEvidence::NeuralClosedLoopGpu { .. }
        ));
    }

    pub(super) fn register_sealing_test_organism(world: &mut HeadlessWorld, organism_id: OrganismId) {
        let entity_id = world.organism_entity_ids().into_iter().find(|(id, _)| *id == organism_id).unwrap().1;
        let asset = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        let manifest = asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            manifest.foundation_id().raw(),
            manifest.foundation_version().raw() as u16,
            manifest.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(9_308, foundation).unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(organism_id, entity_id, genome, phenotype, biology, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }

    #[cfg(feature = "gpu-tests")]
    fn registered_test_runtime(
        backend: GpuClosedLoopBackend,
        mut world: HeadlessWorld,
        seed: u64,
    ) -> GpuLiveBrainRuntime {
        for (organism_id, _) in world.organism_entity_ids() {
            register_sealing_test_organism(&mut world, organism_id);
        }
        GpuLiveBrainRuntime::new(backend, world, seed, BrainScaleTier::Nano512).unwrap()
    }

    #[cfg(any(feature = "gpu-tests", feature = "production-voxel-frontend"))]
    fn make_test_organism_sleepy(runtime: &mut GpuLiveBrainRuntime, organism_id: OrganismId) {
        let mut snapshot = runtime.world.organism_registry().get(organism_id).unwrap().biochemistry().homeostasis;
        snapshot.drives.fatigue = 0.99;
        snapshot.hormones.sleep_pressure = 0.99;
        runtime.evidence_set_homeostasis(organism_id, snapshot).unwrap();
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn failed_sealing_discards_the_exact_pending_eligibility_and_next_tick_recovers() {
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU");
        let world = HeadlessScenarioBuilder::new(93)
            .agent("agent", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let mut runtime = registered_test_runtime(backend, world, 93);
        let handle = runtime.handle_for(OrganismId(1)).unwrap();
        // Zero fails memory preparation before dispatch. A valid final sequence
        // forces the checked advance to fail after the GPU issued its eligibility.
        runtime.residents.get_mut(&1).unwrap().next_sequence = u64::MAX;

        assert!(runtime.tick().is_err());
        assert_eq!(runtime.backend.pending_eligibility(handle).unwrap(), None);
        assert!(runtime.sealed_patches().is_empty());
        assert!(runtime.last_learning_receipts().is_empty());
        assert_eq!(runtime.last_eligibility_discard_receipts().len(), 1);

        runtime.residents.get_mut(&1).unwrap().next_sequence = 1;
        let summaries = runtime.tick().unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].learning_updates, 1);
        assert_eq!(runtime.backend.pending_eligibility(handle).unwrap(), None);
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn illegal_target_seals_frustration_and_measured_biological_credit() {
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU");
        let world = HeadlessScenarioBuilder::new(95)
            .agent("agent", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let mut runtime = registered_test_runtime(backend, world, 95);
        let handle = runtime.handle_for(OrganismId(1)).unwrap();
        let world_entity_id = runtime
            .world
            .organism_entity_ids()
            .into_iter()
            .find(|(bound_organism_id, _)| *bound_organism_id == OrganismId(1))
            .map(|(_, world_entity_id)| world_entity_id)
            .unwrap();
        let resident = runtime.residents.get(&1).unwrap();
        let normal = runtime
            .world
            .perception_frame(OrganismId(1), Tick::ZERO, SensorProfile::PrivilegedAffordanceV1, resident.homeostasis)
            .unwrap();
        let mut illegal = *normal
            .candidates()
            .iter()
            .find(|candidate| candidate.family == CandidateActionFamily::Ingest)
            .expect("food frame exposes Eat");
        illegal.candidate_index = 0;
        illegal.target = ActionTarget::new(Some(WorldEntityId(999)), illegal.target.position);
        let draft = alife_core::PerceptionFrameDraft::new(
            OrganismId(1),
            Tick::ZERO,
            SensorProfile::PrivilegedAffordanceV1,
            normal.sensory().clone(),
            normal.body(),
            *normal.homeostasis(),
            vec![illegal],
            normal.profile_provenance(),
            normal.grounded_object_slots().to_vec(),
        )
        .unwrap();
        let prepared_recall = runtime.memories[&1].recall_frame(&draft).unwrap();
        let mut context =
            cognitive_memory_context_for_recall(OrganismId(1), ExperienceSequenceId(1), &prepared_recall).unwrap();
        (context.concept, context.gap) =
            active_topology(&runtime.topologies[&1], ActiveContextLimits::for_brain(&runtime.residents[&1].phenotype))
                .unwrap();
        let (frame, memory_recall) = prepared_recall.with_cognitive_context(context).unwrap().finalize(draft).unwrap();
        let canonical = runtime.world.organism_registry().get(OrganismId(1)).unwrap();
        let neural_receptors = canonical.biochemistry().neural_receptor_frame(canonical.phenotype()).unwrap();
        let receptor_effects = NeuralReceptorEffects::from_frame(
            &neural_receptors,
            &NeuralReceptorPhenotype::compile(&runtime.residents[&1].phenotype).unwrap(),
        )
        .unwrap();
        let memory_upload = runtime
            .backend
            .prepare_memory_context_upload(handle, &frame, &memory_recall)
            .unwrap()
            .bind_neural_receptor_effects(receptor_effects)
            .unwrap();
        let input = GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &memory_upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        let gpu_tick = runtime.backend.tick_memory_batch(&batch).unwrap().remove(0);
        let summary = runtime
            .process_selection_batch_with_rollback(
                std::iter::once((
                    PreparedGpuBrainFrame {
                        handle,
                        world_entity_id,
                        frame,
                        memory_recall,
                        neural_receptors,
                        receptor_effects,
                    },
                    gpu_tick,
                )),
                WorldMutationRollback::Local,
            )
            .unwrap()
            .remove(0);
        let patch = runtime.sealed_patches().last().unwrap();
        let credit = OutcomeCreditPacket::from_sealed_patch(patch).unwrap();

        assert_eq!(summary.patch_success, Some(false));
        assert_eq!(summary.learning_updates, 1);
        assert!(!patch.outcome().success);
        // Target rejection is frustrating. Chemistry also changes independently
        // during a tick and must be measured rather than assigned a failure sign.
        let transition = patch.outcome().measured_physiology.as_ref().unwrap();
        let frustration = patch.outcome().frustration_delta.raw() * transition.before.value_profile().disappointment;
        assert!(frustration > 0.0);
        assert_eq!(credit.modulator().frustration(), frustration.clamp(0.0, 1.0));
        assert_eq!(credit.modulator().homeostatic_improvement(), transition.homeostatic_improvement());
        assert_eq!(runtime.backend.pending_eligibility(handle).unwrap(), None);
        assert_eq!(runtime.last_learning_receipts().len(), 1);
        assert!(runtime.last_eligibility_discard_receipts().is_empty());
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn archived_death_commits_before_gpu_scrub_and_world_despawn() {
        let organism_id = OrganismId(1);
        let sensor_profile = SensorProfile::GroundedObjectSlotsV1;
        let root = std::env::temp_dir().join(format!(
            "alife-gpu-retirement-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::SystemTime::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let config = LineageLibraryConfig::profile_default(&root);
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU");
        let world = HeadlessScenarioBuilder::new(96)
            .agent("archived", organism_id, Vec3f::ZERO)
            .hazard("terminal", Vec3f::new(0.1, 0.0, 0.0), 1_000.0)
            .build()
            .unwrap();
        let world_entity_id = world.entity_id("archived").unwrap();
        let foundation_asset = FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
        let foundation_manifest = foundation_asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            foundation_manifest.foundation_id().raw(),
            foundation_manifest.foundation_version().raw() as u16,
            foundation_manifest.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(0xE10_42C1, foundation).unwrap();
        let phenotype = genome.express().unwrap();
        let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        let mut world = world;
        world
            .register_organism_record(
                WorldOrganismRecord::new(organism_id, world_entity_id, genome, phenotype, biochemistry, Tick::ZERO)
                    .unwrap(),
            )
            .unwrap();
        let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
            backend,
            world,
            96,
            BrainScaleTier::Nano512,
            sensor_profile,
            config.clone(),
            "gpu-retirement-test",
            ArchiveLearnedCapturePolicy::Pinned,
        )
        .unwrap();
        let birth = runtime.archive_birth_manifest(organism_id).unwrap();
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(1));
        assert!(runtime.handle_for(organism_id).is_some());

        for tick in 1..=2_048 {
            runtime
                .world_mut()
                .apply_registered_command(
                    &HeadlessWorldCommand::idle(organism_id).unwrap(),
                    world_entity_id,
                    Tick(tick),
                )
                .unwrap();
            assert_eq!(runtime.world_mut().try_advance_tick().unwrap(), Tick(tick));
            if !runtime.world.organism_registry().get(organism_id).unwrap().lifecycle().is_alive() {
                break;
            }
        }
        let final_record = runtime.world.organism_registry().get(organism_id).unwrap().clone();
        let final_object = runtime.world.entity(world_entity_id).unwrap().clone();
        let death_tick = runtime.world.tick();
        assert_eq!(final_record.world_entity_id(), final_object.id);
        assert_eq!(final_object.organism_id, Some(organism_id));
        assert_eq!(final_record.lifecycle().death_tick(), Some(death_tick));

        let receipt = runtime.retire_organism(organism_id, "test-death").unwrap();
        #[cfg(feature = "foundation-training")]
        {
            assert_eq!(runtime.take_foundation_terminal_biology(organism_id), Some(*final_record.biochemistry()));
            assert!(runtime.take_foundation_terminal_biology(organism_id).is_none());
        }
        assert_eq!(runtime.archive_retirement_receipt(organism_id), Some(&receipt));
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(2));
        assert!(runtime.handle_for(organism_id).is_none());
        assert!(!runtime.residents.contains_key(&organism_id.raw()));
        assert!(!runtime.memories.contains_key(&organism_id.raw()));
        assert!(!runtime.topologies.contains_key(&organism_id.raw()));
        assert!(runtime.world.organism_registry().get(organism_id).is_none());
        assert!(runtime.world.entity(world_entity_id).is_none());
        assert_eq!(runtime.take_presentation_retirements(), vec![world_entity_id]);
        assert!(runtime.take_presentation_retirements().is_empty());

        let repeated = runtime.retire_organism(organism_id, "test-death").unwrap();
        assert_eq!(repeated, receipt);
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(2));
        assert_eq!(runtime.retirement_backend_removal_count, 1);
        assert!(runtime.take_presentation_retirements().is_empty());
        assert!(runtime.world.organism_entity_ids().is_empty());
        drop(runtime);

        let library = LineageLibrary::open(config).unwrap();
        let final_manifest = library.load_manifest(receipt.committed_manifest_digest).unwrap();
        assert_eq!(final_manifest.previous_manifest_digest, Some(birth));
        let final_statistics = library.load_life_statistics(&final_manifest).unwrap();
        assert_eq!(final_statistics.death_tick(), Some(death_tick));
        assert!(matches!(
            final_manifest.life.as_ref().unwrap().checkpoint,
            alife_core::ArchiveCheckpointDisposition::Stored(_)
        ));
        drop(library);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod replay_rollback_tests;

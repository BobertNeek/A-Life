//! GPU-authoritative live cognition for the explicit neural policy.
use alife_runtime::canonical_preparation::*;

// Crate-private reset, presentation, and performance entrypoints below have
// production callers in the `bevy-app` host. Their item-scoped dead-code
// allowances keep the `gpu-runtime` CPU build available without that host.

mod appearance;
mod approximate_cognition;
mod checkpoint_poll;
mod checkpoint_runtime;
mod cpu_preparation;
mod durability_hold;
mod exact_population_checkpoint;
#[cfg(feature = "hot-weight-workbench")]
mod germline_v11;
#[cfg(feature = "bevy-app")]
pub mod headless_trace;
mod live_policy;
mod neural_receptor_cache;
#[cfg(test)]
mod newborn_admission_tests;
mod performance_accounting;
mod restore_reconciliation;
#[cfg(all(test, feature = "gpu-tests"))]
mod sleep_atomicity_tests;
mod staged_tick;

#[cfg(feature = "hot-weight-workbench")]
pub mod workbench;
use cpu_preparation::{
    preparation_worker_count, prepare_cpu_rows, CapturedCpuPreparation, CapturedLivePreparation, CpuPreparationJob,
    CpuPreparationOutcome,
};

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
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use alife_archive::{GeneticArchiveInput, LifeArchiveInput, LineageLibrary, LineageLibraryConfig};
use alife_core::cognitive_work::CognitiveWorkCostPolicy;
use alife_core::predictive::{GroundedSuccessorPredictor, SuccessorPrediction};
use alife_core::sleep::{SleepReplayEvidence, SleepWorkReceipt};
use alife_core::{
    factorized_motor_bundle_for_candidates_with_speech_flags, select_focal_targets, speech_prompt_flags_for_frame,
    ArchiveCheckpointRetention, ArchiveLearnedCapturePolicy, ArchiveRetirementReceipt, BiochemistryState, Blake3Digest,
    BodyEventDelta, BoundedReplayBatch, BrainCapacityClass, BrainGenome, BrainScaleTier, BrainTickStatus,
    BrainWorkCounters, BrainWorkReceipt, CanonicalDigestBuilder, CognitiveContextFrame, CognitiveWorkReceipt,
    ConsolidationDriverEvent, ConsolidationIntent, ConsolidationState, ContractError, ContractResult, DecisionSnapshot,
    DevelopmentState, EnvironmentalRegime, ExperiencePatch, ExperienceSequenceId, FinalizedMemoryRecall,
    FoundationCompatibilityFamilyId, FoundationGeneticIdentity, FoundationId, FoundationVersion,
    FoundationWeightApplication, FoundationWeightAsset, HomeostaticParameters, HomeostaticSnapshot,
    JointMotorCondition, LanguageGroundingLedger, LegacyNano512CompatibilityReceipt, MemoryBankConfig,
    MemoryCompactionCheckpoint, MemoryCompactionReceipt, MemoryRecallReceipt, MemorySidecarState, MemoryUpdateReceipt,
    MotorCommandBundle, N512FounderFoundationProjection, NeuralActionSelection, NeuralEmission, NeuralEmissionClass,
    NeuralEmissionFrame, NeuralReceptorEffects, NeuralReceptorFrame, NormalizedScalar, OrganismId, PassiveLifeEvent,
    PassiveLifeStatistics, PerceptionFrame, PhenotypeCompiler, PhenotypeCompilerInputs, PostActionOutcome,
    PreActionSnapshot, PredictionTargetReceipt, SensorProfile, SensorProfileIdentity, SensoryAbiVersion, SignedValence,
    SleepConsolidationConfig, SleepConsolidator, SleepPhase, SleepState, SleepTransition, Tick, TopologicalMapConfig,
    TopologyObservationReceipt, TopologySidecar, Validate, Vec3f, WorldEntityId,
};
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::GpuExactPopulationCaptureMetricsV1;
use alife_gpu_backend::{
    decode_exact_population_sleep_replay, GpuActivityRuntimeSnapshot, GpuAuthorityReceiptV1, GpuBrainHandle,
    GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuClosedLoopTick,
    GpuCompactCheckpointAuthorityV1, GpuExactPopulationCapturePollV1, GpuExactPopulationCaptureTicketV1,
    GpuExactPopulationCaptureV1, GpuLearningReceipt, GpuMemoryContextUpload, GpuV11WorkReceipt,
    PendingEligibilityIdentity, PendingEligibilityReceipt, GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    GPU_FAST_PLASTICITY_COMMIT_BYTES,
};
use alife_runtime::{
    DurableGpuCheckpointMonotonicityPermit, DurableGpuCheckpointRef, GpuAuthoritativeSession,
    GpuExactCheckpointTransactionContextV1, GpuSessionAuthority, GpuSessionConsumerKind, GpuSessionFailStopCause,
    GpuSleepTransactionJournalEntryV2, GpuSleepTransactionJournalV2, SleepPhaseReceipt, SleepWorkDue,
};
use alife_world::{
    grounded_peripheral_summaries,
    persistence::{
        AssetManifest, CreatureSaveState, ExactCognitiveCheckpointState, GpuBrainSaveState, PortableSaveFile,
        RuntimeConfig, V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
    },
    CreatureAppearanceGenome, HabitatActor, HabitatAuthorityError, HabitatBreedingReceipt, HabitatId, HabitatOperation,
    HabitatOperationRequest, HabitatPermissionReceipt, HeadlessWorld, HeadlessWorldSignatureDigest, WorldObjectKind,
    WorldOrganismAdmissionSnapshot, WorldOrganismRecord,
};

use crate::{
    merge_gpu_checkpoint_manifest_entries, AppResult, AppShellLaunchConfig, GameAppShellError,
    GpuBrainAuthorityTelemetry, GpuBrainCheckpointWrite, GpuBrainSidecarCapture, GpuCheckpointAssetStore,
    GpuDurableSaveManifest, GpuLoadedSaveManifest, GpuSleepConsolidationDriver, GpuSleepScheduleEvent,
    GpuSleepScheduler, LiveBrainCausalStage, LiveBrainTickSummary, LiveCognitivePresentationSnapshot,
    RetainedLearningCapture, G03_LIVE_BRAIN_LOOP_SCHEMA, G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
};

#[inline]
fn bump(dst: &mut u64, delta: u64) {
    *dst = dst.saturating_add(delta);
}

#[inline]
fn bump_usize(dst: &mut u64, delta: usize) {
    *dst = dst.saturating_add(u64::try_from(delta).unwrap_or(u64::MAX));
}

mod resident_arc_serde {
    use super::Arc;
    use serde::{Serialize, Serializer};
    pub fn serialize<S: Serializer, T: Serialize>(v: &Arc<T>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().serialize(s)
    }
    pub fn serialize_option<S: Serializer, T: Serialize>(v: &Option<Arc<T>>, s: S) -> Result<S::Ok, S::Error> {
        v.as_deref().serialize(s)
    }
}

#[derive(Debug, Clone)]
enum StoredCognitiveContext {
    Materialized(Arc<CognitiveContextFrame>),
    FromSealedPatch(Arc<(ExperiencePatch, alife_core::cognitive_context::CognitivePredictionView)>),
}

impl StoredCognitiveContext {
    fn from_sealed_patch(
        patch: ExperiencePatch,
        prediction: alife_core::cognitive_context::CognitivePredictionView,
    ) -> Self {
        Self::FromSealedPatch(Arc::new((patch, prediction)))
    }

    fn materialize(&self) -> Option<CognitiveContextFrame> {
        match self {
            Self::Materialized(context) => Some((**context).clone()),
            Self::FromSealedPatch(inner) => {
                let mut context = inner.0.pre_action().cognitive_context.clone()?;
                context.prediction = inner.1.clone();
                Some(context)
            }
        }
    }
}

impl serde::Serialize for StoredCognitiveContext {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Materialized(context) => context.serialize(serializer),
            Self::FromSealedPatch(_) => self.materialize().serialize(serializer),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
struct ResidentCognition {
    #[serde(skip)]
    approximate_cache: Arc<approximate_cognition::ApproximateCognitionCache>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    phenotype: Arc<alife_core::BrainPhenotype>,
    #[serde(skip)]
    neural_receptors: ResidentNeuralReceptors,
    #[serde(skip)]
    factorized_motor_channels: Arc<[alife_core::MotorChannel]>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    compiler_inputs: Arc<PhenotypeCompilerInputs>,
    legacy_nano512_compatibility_receipt: Option<LegacyNano512CompatibilityReceipt>,
    #[serde(serialize_with = "resident_arc_serde::serialize")]
    genome: Arc<BrainGenome>,
    #[serde(skip)]
    verified_source_phenotype: Option<Arc<alife_core::CreaturePhenotype>>,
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
    last_selected_motor_bundle: Option<Arc<MotorCommandBundle>>,
    last_cognitive_work: CognitiveWorkReceipt,
    last_sleep_work: Option<SleepWorkReceipt>,
    last_structural_edit_receipts: Vec<alife_core::StructuralEditBatch>,
    last_sleep_report: Option<alife_core::SleepConsolidationReport>,
}

type CompiledBirthResult = Result<(alife_core::BrainPhenotype, ResidentCognition), GameAppShellError>;

/// Retains the host replay patch window matching each resident's bounded replay ring.
fn retain_bounded_replay_patches(
    residents: &BTreeMap<u64, ResidentCognition>,
    patches: &mut Vec<ExperiencePatch>,
    cached_counts: &mut Option<BTreeMap<u64, usize>>,
    additions: &[ExperiencePatch],
) {
    if patches.is_empty() && additions.is_empty() {
        *cached_counts = Some(BTreeMap::new());
        return;
    }
    if additions.is_empty() {
        if let Some(counts) = cached_counts.as_ref() {
            if counts.iter().all(|(&raw, &count)| {
                residents
                    .get(&raw)
                    .is_some_and(|r| count <= r.phenotype.replay_capture_plan().event_capacity() as usize)
            }) {
                return;
            }
        }
    }
    patches.extend(additions.iter().cloned());
    let mut kept_counts = BTreeMap::<u64, usize>::new();
    let mut keep = vec![false; patches.len()];
    for (idx, patch) in patches.iter().enumerate().rev() {
        let raw = patch.header().organism_id.raw();
        let Some(resident) = residents.get(&raw) else { continue };
        let cap = resident.phenotype.replay_capture_plan().event_capacity() as usize;
        let count = kept_counts.entry(raw).or_default();
        if *count < cap {
            *count += 1;
            keep[idx] = true;
        }
    }
    if keep.iter().any(|&k| !k) {
        let mut idx = 0;
        patches.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }
    *cached_counts = Some(kept_counts);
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
) -> ContractResult<SleepJournalNeuralAuthority> {
    let compact = backend.compact_checkpoint_authority(handle)?;
    backend.validate_compact_checkpoint_authority(handle, &compact)?;
    Ok(SleepJournalNeuralAuthority { compact, activity: backend.snapshot_activity_state(handle)? })
}

fn validate_sleep_journal_neural_authority(
    backend: &mut GpuAuthoritativeSession,
    handle: GpuBrainHandle,
    expected: &SleepJournalNeuralAuthority,
) -> ContractResult<()> {
    backend.validate_compact_checkpoint_authority(handle, &expected.compact)?;
    let current = backend.snapshot_activity_state(handle)?;
    alife_core::reject_if(
        current.next_sequence_cursor != expected.activity.next_sequence_cursor
            || current.next_completed_gpu_time_ns != expected.activity.next_completed_gpu_time_ns
            || current.pressure != expected.activity.pressure
            || current.throttle != expected.activity.throttle
            || current.work != expected.activity.work,
        ContractError::BrainActivitySequenceMismatch,
    )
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

fn n2048_compiler_inputs(
    genome: &BrainGenome,
    capacity: &BrainCapacityClass,
    construction: &DevelopmentState,
    sensor_profile: SensorProfile,
    candidate: Option<&FoundationWeightAsset>,
) -> ContractResult<PhenotypeCompilerInputs> {
    if let Some(asset) = candidate {
        bail_if!(asset.manifest().sensor_profile() != sensor_profile, ContractError::PhenotypeCompile);
        PhenotypeCompilerInputs::try_new_with_n2048_candidate(
            genome.clone(),
            capacity,
            construction.clone(),
            sensor_profile,
            asset.clone(),
        )
    } else {
        let foundation = FoundationWeightAsset::builtin_n2048_v1(sensor_profile)?;
        PhenotypeCompiler::compiler_inputs_for_foundation_asset(
            genome,
            capacity,
            construction,
            sensor_profile,
            &foundation,
        )
    }
}

fn resident_authority_plan_from_record(
    record: &WorldOrganismRecord,
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    world_tick: Tick,
    brain_class: BrainScaleTier,
    sensor_profile: SensorProfile,
) -> ContractResult<ResidentAuthorityPlan> {
    let admission = record.authoritative_admission_at(world_tick)?;
    if admission.organism_id != organism_id || admission.world_entity_id != world_entity_id {
        return Err(ContractError::BrainOwnershipMismatch);
    }
    let development = admission.phenotype.development_state_at(admission.age)?;
    let genome = admission.phenotype.brain_genome.clone();
    let (phenotype, compiler_inputs) = if let Some(asset) = &admission.genome.n2048_foundation_candidate {
        bail_if!(asset.manifest().sensor_profile() != sensor_profile, ContractError::PhenotypeCompile);
        let construction = foundation_construction_development(&genome, &BrainCapacityClass::n2048(), &development)?;
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), construction, asset.clone())?
    } else if selects_legacy_nano512_compatibility_from_record(&admission)? {
        let foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
        let projection = N512FounderFoundationProjection::compile(&admission.phenotype, sensor_profile, &foundation)?;
        (projection.compiled_phenotype().clone(), projection.compiler_inputs()?)
    } else {
        compile_gpu_components_from_genome(genome.clone(), development.clone(), sensor_profile)?
    };
    bail_if!(phenotype.brain_class_id() != brain_class.default_class_id(), ContractError::PhenotypeCompile);
    Ok(ResidentAuthorityPlan {
        organism_id,
        world_tick,
        phenotype,
        compiler_inputs,
        legacy_nano512_compatibility_receipt: None,
        genome,
        development,
        biochemistry: admission.biochemistry,
    })
}

fn selects_legacy_nano512_compatibility_from_record(
    admission: &WorldOrganismAdmissionSnapshot,
) -> ContractResult<bool> {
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
    bail_if!(
        genome.foundation != expected_foundation
            || phenotype.foundation != expected_foundation
            || phenotype.source_genome_id != genome.id
            || phenotype.lineage_id != genome.lineage_id
            || phenotype.genetic_provenance != genome.provenance
            || phenotype.brain_genome.id != genome.id
            || phenotype.brain_genome.lineage_id != Some(genome.lineage_id),
        ContractError::PhenotypeCompile
    );
    Ok(true)
}

#[cfg(feature = "gpu-tests")]
pub fn legacy_nano512_compatibility_receipt_for_record_for_test(
    record: &WorldOrganismRecord,
    world_tick: Tick,
    sensor_profile: SensorProfile,
) -> ContractResult<LegacyNano512CompatibilityReceipt> {
    let plan = resident_authority_plan_from_record(
        record,
        record.organism_id(),
        record.world_entity_id(),
        world_tick,
        BrainScaleTier::Nano512,
        sensor_profile,
    )?;
    plan.legacy_nano512_compatibility_receipt.ok_or(ContractError::PhenotypeCompile)
}

// Learning uses biological age at the actual update, not the age encoded in an
// old experience. Derive it from the authoritative record so a just-sealed
// outcome can cross a period boundary before the global tick is advanced.
fn learning_development_at(record: &WorldOrganismRecord, update_tick: Tick) -> ContractResult<DevelopmentState> {
    record.phenotype().development_state_at(record.age_at(update_tick)?)
}

fn synchronize_resident_from_record(
    resident: &mut ResidentCognition,
    record: &WorldOrganismRecord,
    world_tick: Tick,
) -> ContractResult<()> {
    // Keep the admission snapshot's validation/error order, but borrow its
    // immutable source data: this path only synchronizes two current views.
    record.validate_contract()?;
    if !record.lifecycle().is_alive() || record.biochemistry().tick != world_tick {
        return Err(ContractError::NonMonotonicTick);
    }
    let age = record.age_at(world_tick)?;
    let same_source = resident
        .verified_source_phenotype
        .as_ref()
        .is_some_and(|p| std::ptr::eq(std::sync::Arc::as_ptr(p), record.phenotype() as *const _));
    if !same_source {
        bail_if!(*resident.genome != record.phenotype().brain_genome, ContractError::BrainOwnershipMismatch);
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
) -> ContractResult<()> {
    for (&raw, resident) in residents.iter_mut() {
        let record = world.organism_registry().get(OrganismId(raw)).ok_or(ContractError::BrainOwnershipMismatch)?;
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
) -> ContractResult<AuthorityAdvanceTiming> {
    let world_advance_started = measure.then(Instant::now);
    let mut ecology_ns = 0;
    let advanced_tick = world
        .advance_selected_body_contacts(body_events, sleeping_body_contacts, measure.then_some(&mut ecology_ns))?
        .outcome_tick;
    let world_advance_ns = world_advance_started.map_or(0, elapsed_ns);
    bail_if!(advanced_tick != tick_after, ContractError::NonMonotonicTick);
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
) -> ContractResult<()> {
    bail_if!(checkpoint.organism_id != plan.organism_id, ContractError::BrainOwnershipMismatch);
    bail_if!(checkpoint.checkpoint_tick != plan.world_tick, ContractError::ConsolidationGenerationMismatch);
    alife_core::reject_if(
        checkpoint.capacity_class_id != plan.phenotype.brain_class_id()
            || checkpoint.phenotype_hash != plan.phenotype.phenotype_hash()
            || checkpoint.phenotype != &plan.phenotype
            || checkpoint.compiler_inputs != &plan.compiler_inputs
            || checkpoint.legacy_nano512_compatibility_receipt != plan.legacy_nano512_compatibility_receipt.as_ref(),
        ContractError::PhenotypeCompile,
    )
}

fn adopt_exact_legacy_nano512_checkpoint(
    plan: &mut ResidentAuthorityPlan,
    checkpoint: ResidentCheckpointMetadata<'_>,
) -> ContractResult<()> {
    let exact_receipt = checkpoint.legacy_nano512_compatibility_receipt.ok_or(ContractError::PhenotypeCompile)?;
    bail_if!(
        checkpoint.organism_id != plan.organism_id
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
            || plan.legacy_nano512_compatibility_receipt.is_some(),
        ContractError::PhenotypeCompile
    );

    let capacity = BrainCapacityClass::n512();
    let recompiled = PhenotypeCompiler::compile_validated(checkpoint.compiler_inputs, &capacity)?;
    bail_if!(recompiled != *checkpoint.phenotype, ContractError::PhenotypeCompile);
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
) -> ContractResult<ResidentAuthorityPlan> {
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
            bail_if!(
                adopt_exact_legacy_nano512_checkpoint(&mut authority, checkpoint).is_err()
                    && live_policy::adopt_exact_live_policy_checkpoint(&mut authority, checkpoint).is_err(),
                compare_error
            );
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
) -> ContractResult<ResidentAuthorityPlan> {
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
) -> ContractResult<Option<ResidentAuthorityPlan>> {
    let admission = record.authoritative_admission_at(world_tick)?;
    if admission.organism_id != organism_id || admission.world_entity_id != world_entity_id {
        return Err(ContractError::BrainOwnershipMismatch);
    }
    if brain_class.default_class_id() != BrainCapacityClass::N2048_ID
        || checkpoint.organism_id != organism_id
        || checkpoint.checkpoint_tick != world_tick
        || checkpoint.capacity_class_id != BrainCapacityClass::N2048_ID
        || checkpoint.phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
        || checkpoint.phenotype.sensor_profile() != sensor_profile
        || checkpoint.phenotype_hash != checkpoint.phenotype.phenotype_hash()
        || checkpoint.legacy_nano512_compatibility_receipt.is_some()
    {
        return Ok(None);
    }
    let development = admission.phenotype.development_state_at(admission.age)?;
    let genome = admission.phenotype.brain_genome.clone();
    let capacity = BrainCapacityClass::n2048();
    let Ok(construction) = foundation_construction_development(&genome, &capacity, &development) else {
        return Ok(None);
    };
    let candidate = admission.genome.n2048_foundation_candidate.as_ref();
    if candidate.is_none()
        && (genome.brain_class_id != BrainCapacityClass::N2048_ID
            || selects_legacy_nano512_compatibility_from_record(&admission)?)
    {
        return Ok(None);
    }
    let Ok(expected_inputs) = n2048_compiler_inputs(&genome, &capacity, &construction, sensor_profile, candidate)
    else {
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
) -> AppResult<()> {
    let discard =
        pending_eligibility.map_or(Ok(()), |r| backend.discard_pending_eligibility(handle, r.identity()).map(|_| ()));
    let remove = backend.remove_brain(handle);
    discard?;
    remove?;
    Ok(())
}

impl ResidentAuthorityPlan {
    fn into_fresh_resident(self) -> ContractResult<ResidentCognition> {
        let sleep_config = sleep_consolidation_config_for(&self.phenotype)?;
        let predictor = predictor_for_phenotype(&self.phenotype)?;
        let (life_statistics, neural_receptors, factorized_motor_channels) =
            compile_restored_resident_assets(&self.phenotype, self.organism_id, self.world_tick)?;
        Ok(ResidentCognition {
            neural_receptors,
            factorized_motor_channels,
            phenotype: Arc::new(self.phenotype),
            compiler_inputs: Arc::new(self.compiler_inputs),
            legacy_nano512_compatibility_receipt: self.legacy_nano512_compatibility_receipt,
            genome: Arc::new(self.genome),
            verified_source_phenotype: None,
            development: self.development,
            homeostasis: self.biochemistry.homeostasis,
            sleep_scheduler: GpuSleepScheduler::new(sleep_config)?,
            next_sequence: 1,
            language_grounding: LanguageGroundingLedger::default(),
            life_statistics,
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

const MIN_SLEEP_JOURNAL_PENDING_CAPACITY: usize = 64;

fn sleep_journal_pending_capacity_for_population(population: usize) -> ContractResult<usize> {
    let reserve = sleep_journal_tick_reserve(population)?;
    // Admission guarantees that both an overlapping tick and a finalization
    // tick fit. This is a resource limit, not an allocation.
    Ok((reserve * 2).max(MIN_SLEEP_JOURNAL_PENDING_CAPACITY))
}

fn sleep_journal_tick_reserve(population: usize) -> ContractResult<usize> {
    population
        .checked_mul(2)
        .filter(|reserve| *reserve <= alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES / 2)
        .ok_or(ContractError::ScalarOutOfRange)
}

fn validate_sleep_journal_population(population: usize, max_hot_brains: u32) -> ContractResult<usize> {
    bail_if!(population > max_hot_brains as usize, ContractError::NeuralBackendUnavailable);
    sleep_journal_tick_reserve(population)
}

fn exact_sleep_journal_tick_fits(
    pending: usize,
    reserve: usize,
    capacity: usize,
    has_durable_permit: bool,
) -> ContractResult<bool> {
    // Overlapping ticks leave at least half the nondecreasing capacity free.
    // This covers finalization even after population shrinkage and regrowth.
    let finalization_reserve = if has_durable_permit { 0 } else { reserve.max(capacity / 2) };
    let required = pending
        .checked_add(reserve)
        .and_then(|count| count.checked_add(finalization_reserve))
        .ok_or(ContractError::ScalarOutOfRange)?;
    Ok(required <= capacity)
}

fn ordinary_sleep_journal_requires_rollover(
    durable: usize,
    in_flight: usize,
    pending: usize,
    reserve: usize,
    capacity: usize,
) -> ContractResult<bool> {
    let required = durable
        .checked_add(in_flight)
        .and_then(|count| count.checked_add(pending))
        .and_then(|count| count.checked_add(reserve))
        .ok_or(ContractError::ScalarOutOfRange)?;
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
    fn prospective(&self, population: usize) -> ContractResult<usize> {
        Ok(self.high_water.max(sleep_journal_pending_capacity_for_population(population)?))
    }

    fn admit_population(&mut self, population: usize) -> ContractResult<()> {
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
) -> ContractResult<()> {
    let next_len = pending.len().checked_add(entries.len()).ok_or(ContractError::InvalidId)?;
    bail_if!(next_len > capacity, ContractError::ConsolidationGenerationMismatch);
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
        bail_if!(
            (pair[0].transition_tick, pair[0].transition_ordinal)
                >= (pair[1].transition_tick, pair[1].transition_ordinal)
                || pair[0].target != pair[1].source,
            ContractError::ConsolidationGenerationMismatch
        );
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct CaptureEnvelope {
    transaction_id: u64,
    checkpoint_tick: Tick,
    expected_base_digest: String,
    capture_transaction_generation: u64,
    population_set_digest: [u64; 4],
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
        envelope: CaptureEnvelope,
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
    const fn status_label(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Capture { .. } => "capture",
            Self::CaptureFailed { .. } => "capture_failed",
            Self::Worker { .. } => "worker",
            Self::CommitWorker { .. } => "commit_worker",
            Self::AwaitingJournal { .. } => "awaiting_journal",
            Self::JournalWorker { .. } => "journal_worker",
            Self::Finalizing { .. } => "finalizing",
            Self::FailedJoining { .. } => "failed_joining",
            Self::Failed => "failed",
        }
    }

    #[cfg(feature = "gpu-tests")]
    const fn variant_name(&self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Capture { .. } => "Capture",
            Self::CaptureFailed { .. } => "CaptureFailed",
            Self::Worker { .. } => "Worker",
            Self::CommitWorker { .. } => "CommitWorker",
            Self::AwaitingJournal { .. } => "AwaitingJournal",
            Self::JournalWorker { .. } => "JournalWorker",
            Self::Finalizing { .. } => "Finalizing",
            Self::FailedJoining { .. } => "FailedJoining",
            Self::Failed => "Failed",
        }
    }

    fn join_worker_on_shutdown(&mut self) {
        let handle = match std::mem::take(self) {
            Self::Worker { worker, .. }
            | Self::CommitWorker { worker, .. }
            | Self::AwaitingJournal { worker, .. }
            | Self::JournalWorker { worker, .. } => Some(worker.join_handle),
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
    envelope: CaptureEnvelope,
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
            Self::Captured(success) => success.envelope.transaction_id,
            Self::Restored(permit) => permit.transaction_id,
        }
    }

    fn checkpoint_tick(&self) -> Tick {
        match self {
            Self::Captured(success) => success.envelope.checkpoint_tick,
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

    fn validate_restored_provenance(&self) -> ContractResult<()> {
        let Self::Restored(permit) = self else {
            return Ok(());
        };
        permit.rollback_journal.validate()?;
        alife_core::reject_if(
            permit.rollback_journal.exact_base_checkpoint_tick != permit.checkpoint_tick
                || permit.rollback_journal.exact_base_manifest_digest != permit.published.exact_save_anchor_digest()?.0,
            ContractError::ConsolidationGenerationMismatch,
        )
    }
}

#[derive(Debug, Clone)]
struct ExactPopulationCheckpointWorkerPreparedV1 {
    envelope: CaptureEnvelope,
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
    result: Result<GpuLoadedSaveManifest, GameAppShellError>,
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
        if self.join_handle.as_ref().is_some_and(|w| !w.is_finished()) {
            return SleepJournalPublicationWorkerPollV1::Pending;
        }
        let recv = self.receiver.try_recv();
        if matches!(recv, Err(TryRecvError::Empty)) {
            return SleepJournalPublicationWorkerPollV1::Pending;
        }
        let panicked = self.join_handle.take().is_some_and(|h| h.join().is_err());
        match (panicked, recv) {
            (false, Ok(final_result)) => SleepJournalPublicationWorkerPollV1::Ready(final_result),
            _ => SleepJournalPublicationWorkerPollV1::Panicked,
        }
    }

    fn finish(mut self) -> Result<SleepJournalPublicationWorkerFinalV1, ()> {
        self.join_handle.take().ok_or(())?.join().map_err(|_| ())?;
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
}

impl ExactPopulationCheckpointWorkerOwnerV1 {
    fn try_recv_event(&self) -> Result<Option<ExactPopulationCheckpointWorkerEventV1>, TryRecvError> {
        match self.event_receiver.try_recv() {
            Ok(event) => Ok(Some(event)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(error @ TryRecvError::Disconnected) => Err(error),
        }
    }

    fn abort_and_retain(self, error: GameAppShellError) -> FailedExactPopulationCheckpointWorkerJoinV1 {
        let _ = self.command_sender.try_send(ExactPopulationCheckpointWorkerCommandV1::Abort);
        FailedExactPopulationCheckpointWorkerJoinV1 { error: Some(error), join_handle: Some(self.join_handle) }
    }
}

impl FailedExactPopulationCheckpointWorkerJoinV1 {
    fn poll(&mut self) -> FailedExactPopulationCheckpointWorkerJoinPollV1 {
        if !self.join_handle.as_ref().expect("failed join handle present").is_finished() {
            return FailedExactPopulationCheckpointWorkerJoinPollV1::Pending;
        }
        let worker_panicked = self.join_handle.take().expect("finished join handle").join().is_err();
        FailedExactPopulationCheckpointWorkerJoinPollV1::Ready {
            error: self.error.take().expect("failed error consumed once"),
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
    fn with_captured_v11(self, v11: &alife_gpu_backend::GpuV11Checkpoint) -> AppResult<ExactCognitiveCheckpointState> {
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
) -> AppResult<alife_runtime::ExactPopulationEncoding> {
    if capture.checkpoint_tick() != host.checkpoint_tick || capture.rows().len() != host.brains.len() {
        return Err(ContractError::ConsolidationGenerationMismatch.into());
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

fn send_worker_final_err(
    event_sender: &SyncSender<ExactPopulationCheckpointWorkerEventV1>,
    durability: GpuLiveCheckpointDurability,
    error: GameAppShellError,
) {
    let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(ExactPopulationCheckpointWorkerFinalV1 {
        durability,
        result: Err(error),
        manual_completion: None,
    }));
}

fn spawn_exact_population_checkpoint_worker(
    identity: ExactPopulationCheckpointIdentityV1,
    manual_encoding: bool,
    host: ExactPopulationHostSnapshotV1,
    capture: GpuExactPopulationCaptureV1,
    context: GpuExactCheckpointTransactionContextV1,
    mut durability: GpuLiveCheckpointDurability,
    #[cfg(all(test, feature = "gpu-tests"))] start_gate: Option<Receiver<()>>,
) -> ExactPopulationCheckpointWorkerOwnerV1 {
    use ExactPopulationCheckpointWorkerCommandV1 as Cmd;
    use ExactPopulationCheckpointWorkerEventV1 as Ev;
    let (event_sender, event_receiver) = mpsc::sync_channel(1);
    let (command_sender, command_receiver) = mpsc::sync_channel(1);
    let join_handle = thread::spawn(move || {
        configure_persistence_worker_priority();
        #[cfg(all(test, feature = "gpu-tests"))]
        if let Some(gate) = start_gate {
            let _ = gate.recv();
        }
        let (tx, expected_base, tick) = (identity.transaction_id, &identity.expected_base_digest, host.checkpoint_tick);
        let (cap_gen, pop_digest) = (capture.capture_transaction_generation(), capture.population_set_digest());
        let prepared = (|| {
            bail_if!(
                durability.published.digest.as_str() != expected_base.as_str()
                    || tick != identity.checkpoint_tick
                    || tx != cap_gen,
                GameAppShellError::frontend("exact checkpoint worker base digest changed before assembly")
            );
            let auths = capture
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
                .collect::<Result<BTreeMap<_, _>, ContractError>>()?;
            bail_if!(auths.len() != capture.rows().len(), ContractError::BrainOwnershipMismatch.into());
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
                envelope: CaptureEnvelope {
                    transaction_id: tx,
                    checkpoint_tick: tick,
                    expected_base_digest: expected_base.clone(),
                    capture_transaction_generation: cap_gen,
                    population_set_digest: pop_digest,
                },
                prospective_durable_reference,
                exact_neural_captures: capture.rows().len() as u64,
                captured_journal_authorities: auths,
            };
            Ok(Ok((replacement, prepared)))
        })();
        let (replacement, prepared) = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(source)) => {
                let _ = event_sender.send(Ev::AssetStageFull(Box::new(ManualAssetStageFailure {
                    identity,
                    capture_generation: cap_gen,
                    population_set_digest: pop_digest,
                    source,
                    durability,
                })));
                return;
            }
            Err(error) => return send_worker_final_err(&event_sender, durability, error),
        };
        if event_sender.send(Ev::ManifestPrepared(prepared.clone())).is_err() {
            return;
        }
        match command_receiver.recv() {
            Ok(Cmd::CommitExact) => {}
            Ok(Cmd::Abort) | Err(_) => {
                return send_worker_final_err(
                    &event_sender,
                    durability,
                    ContractError::NeuralBackendUnavailable.into(),
                );
            }
            Ok(Cmd::Finalize { .. }) => {
                return send_worker_final_err(
                    &event_sender,
                    durability,
                    ContractError::ConsolidationGenerationMismatch.into(),
                );
            }
        }
        let published = (|| {
            let Some(durable_reference) = durability.publish(replacement)? else { return Ok(None) };
            if durable_reference != prepared.prospective_durable_reference {
                return Err(ContractError::ConsolidationGenerationMismatch.into());
            }
            Ok(Some(ExactPopulationCheckpointWorkerSuccessV1 {
                envelope: prepared.envelope.clone(),
                durable_reference,
                published: durability.published.clone(),
                exact_neural_captures: prepared.exact_neural_captures,
                captured_journal_authorities: prepared.captured_journal_authorities.clone(),
            }))
        })();
        let success = match published {
            Ok(Some(s)) => s,
            Ok(None) => {
                let _ = event_sender.send(Ev::LockBlockedBeforeCommit { transaction_id: tx, durability });
                return;
            }
            Err(error) => return send_worker_final_err(&event_sender, durability, error),
        };
        if event_sender.send(Ev::ExactPublished(success)).is_err() {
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
        let result = durability.publish_sleep_journal_entries(entries).map(|()| durability.published);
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
    use ExactPopulationCheckpointWorkerCommandV1 as Cmd;
    let (result, manual_completion) = match command_receiver.recv() {
        Ok(Cmd::Finalize { promotions, manual }) => {
            let validated = (|| {
                let (mut entries, mut current_sleep) = (Vec::with_capacity(promotions.len()), BTreeMap::new());
                for p in promotions {
                    let exact_base = durability
                        .published
                        .save
                        .creatures
                        .iter()
                        .find(|c| c.organism_id == p.entry.organism_id)
                        .ok_or(ContractError::BrainOwnershipMismatch)?
                        .gpu_brain
                        .as_ref()
                        .ok_or(ContractError::ConsolidationGenerationMismatch)?;
                    p.entry.validate()?;
                    let sleep = current_sleep.entry(p.entry.organism_id.raw()).or_insert(exact_base.sleep);
                    if p.entry.target == *sleep {
                        continue;
                    }
                    if p.entry.source != *sleep || p.entry.transition_tick < exact_base.checkpoint_tick {
                        return Err(ContractError::ConsolidationGenerationMismatch.into());
                    }
                    durability.store.validate_compact_neural_reuse_evidence(
                        &durability.published.save.assets,
                        exact_base,
                        p.entry.organism_id,
                        &p.phenotype,
                        &p.authority.compact,
                        &p.authority.activity,
                    )?;
                    *sleep = p.entry.target;
                    entries.push(p.entry);
                }
                Ok::<_, GameAppShellError>(entries)
            })();
            match validated.and_then(|entries| durability.publish_sleep_journal_entries(entries)) {
                Err(error) => (Err(error), None),
                Ok(()) => match manual {
                    None => (Ok(()), None),
                    Some(req) => {
                        let mut completion = ManualCheckpointCompletionV1 {
                            destination: req.destination.clone(),
                            checkpoint_tick: durability.published.save.world.tick,
                            copy_error: None,
                        };
                        match durability
                            .durable_manifest
                            .complete_manual_save_for_checkpoint(&req.destination, &durability.published)
                        {
                            Ok(warn) => {
                                if let Some(error) = warn {
                                    use std::io::Write;
                                    let _ = writeln!(
                                        std::io::stderr().lock(),
                                        "Saved checkpoint at tick {}. Could not refresh Continue ordering ({error}).",
                                        completion.checkpoint_tick.raw()
                                    );
                                }
                                (Ok(()), Some(completion))
                            }
                            Err(e) if durability.manual_copy_failure_is_recoverable(&req.destination, &e) => {
                                completion.copy_error = Some(e.to_string());
                                (Ok(()), Some(completion))
                            }
                            Err(e) => (Err(e.into()), None),
                        }
                    }
                },
            }
        }
        Ok(Cmd::Abort) | Err(_) => (Err(ContractError::NeuralBackendUnavailable.into()), None),
        Ok(Cmd::CommitExact) => (Err(ContractError::ConsolidationGenerationMismatch.into()), None),
    };
    let _ = event_sender.send(ExactPopulationCheckpointWorkerEventV1::Final(ExactPopulationCheckpointWorkerFinalV1 {
        durability,
        result,
        manual_completion,
    }));
}

#[derive(Debug, Clone, Copy)]
struct GpuLiveRuntimeConstructionOptions {
    audited_cognition: bool,
    #[cfg(feature = "hot-weight-workbench")]
    training_sampling: Option<alife_gpu_backend::GpuTrainingSamplingConfig>,
    homeostatic_parameters: HomeostaticParameters,
    schedule_sleep: bool,
    retain_sealed_patch_history: bool,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
}

impl GpuLiveRuntimeConstructionOptions {
    const fn production() -> Self {
        Self {
            audited_cognition: false,
            #[cfg(feature = "hot-weight-workbench")]
            training_sampling: None,
            homeostatic_parameters: HomeostaticParameters::reference(),
            schedule_sleep: true,
            retain_sealed_patch_history: false,
            cognitive_work_cost_policy: CognitiveWorkCostPolicy::disabled(),
        }
    }

    #[cfg(feature = "hot-weight-workbench")]
    const fn workbench(sampling: alife_gpu_backend::GpuTrainingSamplingConfig) -> Self {
        Self {
            audited_cognition: true,
            training_sampling: Some(sampling),
            schedule_sleep: false,
            retain_sealed_patch_history: true,
            ..Self::production()
        }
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

    fn verified_sleep_journal(&self) -> AppResult<GpuSleepTransactionJournalV2> {
        let journal = self.durable_manifest.load_sleep_transaction_journal(&self.published)?;
        bail_if!(
            journal.entries.len() != self.sleep_journal_entry_count
                || self.pending_restore.rolled_back_journal.is_some_and(|digest| digest != journal.journal_digest),
            ContractError::ConsolidationGenerationMismatch.into()
        );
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

    fn publish_sleep_journal_entries(&mut self, entries: Vec<GpuSleepTransactionJournalEntryV2>) -> AppResult<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let current = self.verified_sleep_journal()?;
        let next_count = self
            .active_sleep_journal_entry_count()
            .checked_add(entries.len())
            .filter(|count| *count <= alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES)
            .ok_or(ContractError::ConsolidationGenerationMismatch)?;
        let mut combined = current.entries;
        if self.pending_restore.rolled_back_journal.is_some() {
            combined.clear();
        }
        combined.extend(entries);
        combined.sort_unstable_by_key(|entry| {
            (entry.organism_id.raw(), entry.transition_tick.raw(), entry.transition_ordinal)
        });
        let journal = GpuSleepTransactionJournalV2::try_new(
            self.published.exact_save_anchor_digest()?.0,
            self.published.save.world.tick,
            combined,
        )?;
        let receipt =
            self.durable_manifest.publish_sleep_transaction_journal_profiled(&self.published, &journal, false)?;
        self.adopt_published_journal(receipt.published, next_count);
        Ok(())
    }

    fn durable_reference_for(save: &PortableSaveFile, manifest_digest: &str) -> AppResult<DurableGpuCheckpointRef> {
        let mut digest = CanonicalDigestBuilder::new(b"alife.runtime.durable-checkpoint-ref.v1");
        digest.write_u64(save.world.tick.raw());
        digest.write_utf8(manifest_digest);
        digest.write_sequence_len(save.creatures.len());
        for creature in &save.creatures {
            digest.write_u64(creature.organism_id.raw());
            match &creature.gpu_brain {
                Some(b) => {
                    digest.write_some();
                    for word in b.phenotype_hash.0 {
                        digest.write_u64(word);
                    }
                    for g in
                        [b.active_weight_generation, b.learning_transaction_generation, b.replay_journal_generation]
                    {
                        digest.write_u64(g);
                    }
                    for d in [
                        &b.lifetime_weights.digest.0,
                        &b.fast_weights.digest.0,
                        &b.eligibility.digest.0,
                        &b.activation_state.digest.0,
                        &b.neuron_homeostasis.digest.0,
                    ] {
                        digest.write_utf8(d);
                    }
                }
                None => digest.write_none(),
            }
        }
        Ok(DurableGpuCheckpointRef::try_new(save.world.tick, manifest_digest.to_string(), digest.finish256())?)
    }

    fn durable_reference(&self) -> AppResult<DurableGpuCheckpointRef> {
        Self::durable_reference_for(&self.published.save, self.published.digest.as_str())
    }

    fn prospective_durable_reference(&self, replacement: &PortableSaveFile) -> AppResult<DurableGpuCheckpointRef> {
        let digest = self.durable_manifest.replacement_digest(replacement)?;
        Self::durable_reference_for(replacement, digest.as_str())
    }

    fn publish(&mut self, replacement: PortableSaveFile) -> AppResult<Option<DurableGpuCheckpointRef>> {
        let restored_journal =
            self.pending_restore.rolled_back_journal.map(|digest| (self.sleep_journal_entry_count, digest));
        bail_if!(
            self.published.authority_generation().is_none()
                && self.sleep_journal_entry_count != 0
                && restored_journal.is_none(),
            ContractError::ConsolidationGenerationMismatch.into()
        );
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
                return Err(ContractError::ConsolidationGenerationMismatch.into());
            }
            self.verified_sleep_journal()?;
            return Ok(None);
        };
        if published.save != replacement {
            return Err(GameAppShellError::frontend(
                "published GPU checkpoint save differs from its validated replacement",
            ));
        }
        let count = self.durable_manifest.published_journal_len(&published)?;
        // A legacy no-op stays unbound. Reject any nonempty sidecar that
        // appeared after CAS released the lock.
        if published.authority_generation().is_none() && count != 0 {
            return Err(ContractError::ConsolidationGenerationMismatch.into());
        }
        let prior = std::mem::replace(&mut self.published, published);
        self.sleep_journal_entry_count = count;
        self.pending_restore = Default::default();
        if !prior.same_exact_save(&self.published) {
            self.durable_manifest.reclaim_owned_after_publish(&self.store, &prior, &self.published);
        }
        self.durable_reference().map(Some)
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
    memory: &'a mut MemorySidecarState,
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
) -> ContractResult<SleepReplayEvidence> {
    let batch = backend.build_sleep_replay_batch(handle)?;
    bail_if!(batch.events.is_empty(), ContractError::MissingPhaseData);
    let targets = batch
        .events
        .iter()
        .map(|ev| {
            restored_replay_patches
                .iter()
                .chain(last_sealed_patches)
                .chain(sealed_patches)
                .find_map(|p| {
                    p.prediction_target()
                        .filter(|t| t.organism_id == organism_id && t.experience_sequence == ev.sequence_id)
                        .cloned()
                })
                .ok_or(ContractError::MissingPhaseData)
        })
        .collect::<Result<Vec<_>, _>>()?;
    SleepReplayEvidence::new(batch, targets)
}

fn replay_patches_for_batch(
    batch: &BoundedReplayBatch,
    organism_id: OrganismId,
    restored_replay_patches: &[ExperiencePatch],
    sealed_patches: &[ExperiencePatch],
    last_sealed_patches: &[ExperiencePatch],
) -> ContractResult<Vec<ExperiencePatch>> {
    if batch.events.is_empty() {
        return Ok(Vec::new());
    }
    let patches = batch
        .events
        .iter()
        .map(|ev| {
            restored_replay_patches
                .iter()
                .chain(last_sealed_patches)
                .chain(sealed_patches)
                .find(|p| p.header().organism_id == organism_id && p.header().sequence_id == ev.sequence_id)
                .cloned()
                .ok_or(ContractError::MissingPhaseData)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let targets = patches
        .iter()
        .map(|p| p.prediction_target().cloned().ok_or(ContractError::MissingPhaseData))
        .collect::<Result<Vec<_>, _>>()?;
    SleepReplayEvidence::new(batch.clone(), targets)?;
    Ok(patches)
}

fn run_authoritative_sleep_transaction_with_evidence(
    homeostasis: &HomeostaticSnapshot,
    tick: Tick,
    sleep_config: SleepConsolidationConfig,
    state: SleepState,
    context: &mut AuthoritativeSleepContext<'_>,
    evidence: &SleepReplayEvidence,
) -> ContractResult<SleepWorkReceipt> {
    let consolidator = SleepConsolidator::for_scheduled_work(sleep_config, state, tick)?;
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
    ) -> ContractResult<Option<ConsolidationDriverEvent>> {
        bail_if!(organism_id != self.handle.organism_id(), ContractError::BrainOwnershipMismatch);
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
                bail_if!(
                    replay.canonical_digest != replay_digest
                        || replay.events.len() as u32 != replay_event_count
                        || replay.eligibility_samples.len() as u32 != replay_eligibility_sample_count,
                    ContractError::ConsolidationGenerationMismatch
                );
                let request = self.backend.prepare_sleep_consolidation(self.handle, intent, &replay)?;
                ConsolidationDriverEvent::Prepared { request }
            }
            (ConsolidationState::Prepared { request }, None) => {
                let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                if replay.canonical_digest != request.replay_digest {
                    return Err(ContractError::ConsolidationGenerationMismatch);
                }
                let job_id = self.backend.submit_sleep_consolidation(self.handle, &request, &replay)?;
                ConsolidationDriverEvent::Submitted { request, job_id }
            }
            (ConsolidationState::Submitted { request, job_id }, None) => {
                if self.backend.is_restored_sleep_submission(self.handle, &request, job_id) {
                    let replay = self.backend.build_sleep_replay_batch(self.handle)?;
                    if replay.canonical_digest != request.replay_digest {
                        return Err(ContractError::ConsolidationGenerationMismatch);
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
            _ => return Err(ContractError::ConsolidationGenerationMismatch),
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
    ) -> ContractResult<Option<SleepWorkReceipt>> {
        bail_if!(organism_id != self.handle.organism_id(), ContractError::BrainOwnershipMismatch);
        let replay_evidence_before_commit = self.replay_evidence_before_commit.take();
        let context = self.context.as_mut().ok_or(ContractError::MissingPhaseData)?;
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
            self.sleep_config.ok_or(ContractError::MissingPhaseData)?,
            state,
            context,
            &evidence,
        )?;
        if due_work.contains(SleepWorkDue::STRUCTURAL_GROWTH_PRUNING) {
            if let Some(armed) = self.fail_stop_armed.as_deref_mut() {
                *armed = true;
            }
            self.backend.apply_v11_sleep_structural_phase_with_reserve_scope(self.handle, &evidence, false)?;
        }
        if let Some(last_sleep_work) = self.last_sleep_work.as_mut() {
            **last_sleep_work = Some(receipt.clone());
        }
        Ok(Some(receipt))
    }

    fn has_bounded_sleep_phase_data(&mut self, organism_id: OrganismId, _state: SleepState) -> ContractResult<bool> {
        bail_if!(organism_id != self.handle.organism_id(), ContractError::BrainOwnershipMismatch);
        self.backend.has_bounded_sleep_phase_data(self.handle)
    }
}

type SleepProgressResult = Result<Option<ConsolidationDriverEvent>, ContractError>;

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
            let context = self.authoritative.context.as_mut().ok_or(ContractError::MissingPhaseData)?;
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
            SleepProgress::Device => self.authoritative.progress(organism_id, state, intent),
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
    ) -> ContractResult<Option<SleepWorkReceipt>> {
        let started = self.measure.then(Instant::now);
        let result = self.authoritative.run_bounded_sleep_transaction(organism_id, _state, homeostasis, tick, due_work);
        self.timing.consolidation_wall_ns =
            self.timing.consolidation_wall_ns.saturating_add(started.map_or(0, elapsed_ns));
        result
    }

    fn has_bounded_sleep_phase_data(&mut self, organism_id: OrganismId, state: SleepState) -> ContractResult<bool> {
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

fn observe_sealed_memory_fields(
    residents: &mut BTreeMap<u64, ResidentCognition>,
    memories: &mut BTreeMap<u64, MemorySidecarState>,
    last_memory_update_receipts: &mut Vec<MemoryUpdateReceipt>,
    audited: bool,
    sealed: &[SealedLiveSelection],
    workers: usize,
) -> Vec<bool> {
    let mut updates = Vec::with_capacity(sealed.len());
    let mut prepare = |selection: &SealedLiveSelection| {
        let id = selection.handle.organism_id();
        if !audited && approximate_cognition::important_outcome(selection.patch.outcome()) {
            if let Some(resident) = residents.get_mut(&id.raw()) {
                Arc::make_mut(&mut resident.approximate_cache).force_refresh = true;
            }
        }
        id
    };
    let observe = |memory: Option<&mut MemorySidecarState>, patch: &ExperiencePatch| {
        let memory = memory.ok_or(ContractError::BrainOwnershipMismatch)?;
        if audited {
            memory.observe_sealed_patch(patch)
        } else {
            memory.observe_sealed_patch_runtime(patch)
        }
    };
    let mut record = |result: Result<MemoryUpdateReceipt, ContractError>| {
        updates.push(match result {
            Ok(receipt) => {
                last_memory_update_receipts.push(receipt);
                true
            }
            Err(_) => false,
        });
    };
    if workers == 1 {
        for selection in sealed {
            let id = prepare(selection);
            record(observe(memories.get_mut(&id.raw()), &selection.patch));
        }
    } else {
        let mut sidecar = ordered_sidecars(memories);
        let mut work = Vec::with_capacity(sealed.len());
        for selection in sealed {
            let id = prepare(selection);
            work.push((sidecar(id), &selection.patch, None));
        }
        cpu_preparation::run_parallel_mut(&mut work, workers, |(memory, patch, result)| {
            *result = Some(observe(memory.take(), patch));
        });
        for (_, _, result) in work {
            record(result.expect("memory observation completed"));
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
        let (mut work, mut active) = (Vec::with_capacity(sealed.len()), 0);
        for selection in sealed {
            let oid = selection.handle.organism_id();
            let patch = &selection.patch;
            if due(oid, patch) {
                let owner = sidecar(oid).filter(|s| s.organism_id() == oid);
                active += usize::from(owner.is_some());
                work.push((owner, patch, RejectedMissingOwner { organism_id: oid }));
            } else {
                work.push((
                    None,
                    patch,
                    DeferredRuntimeCadence { organism_id: oid, tick: patch.outcome().outcome_tick },
                ));
            }
        }
        let started = measure.then(Instant::now);
        cpu_preparation::run_parallel_mut(&mut work, if active >= 4 { workers } else { 1 }, |(owner, patch, disp)| {
            if let Some(sidecar) = owner.take() {
                *disp = Observed(Box::new(
                    Arc::make_mut(sidecar)
                        .observe_sealed_patch_and_advance_lifecycle_receipt(patch, patch.outcome().outcome_tick),
                ));
            }
        });
        record_optional_elapsed_ns(&mut metrics.sidecar_topology_observe_wall_ns, started);
        for (_, _, disposition) in work {
            record(disposition);
        }
    } else {
        for selection in sealed {
            let (oid, patch, tick) =
                (selection.handle.organism_id(), &selection.patch, selection.patch.outcome().outcome_tick);
            if !due(oid, patch) {
                record(DeferredRuntimeCadence { organism_id: oid, tick });
                continue;
            }
            let Some(sidecar) = topologies.get_mut(&oid.raw()).filter(|s| s.organism_id() == oid) else {
                record(RejectedMissingOwner { organism_id: oid });
                continue;
            };
            let sidecar = Arc::make_mut(sidecar);
            let started = measure.then(Instant::now);
            let receipt = if audited {
                sidecar.observe_sealed_patch(patch)
            } else {
                sidecar.observe_sealed_patch_and_advance_lifecycle_receipt(patch, tick)
            };
            record_optional_elapsed_ns(&mut metrics.sidecar_topology_observe_wall_ns, started);
            if audited {
                let started = measure.then(Instant::now);
                let _ = sidecar.advance_lifecycle(tick);
                record_optional_elapsed_ns(&mut metrics.sidecar_topology_lifecycle_wall_ns, started);
            }
            record(Observed(Box::new(receipt)));
        }
    }
    updates
}

#[allow(clippy::too_many_arguments)]
fn observe_sidecars_batch(
    residents: &mut BTreeMap<u64, ResidentCognition>,
    memories: &mut BTreeMap<u64, MemorySidecarState>,
    topologies: &mut BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    last_memory_update_receipts: &mut Vec<MemoryUpdateReceipt>,
    last_topology_observations: &mut Vec<TopologyObservationDisposition>,
    metrics: &mut GpuLivePerformanceMetrics,
    audited: bool,
    measure: bool,
    overlapped: bool,
    sealed: &[SealedLiveSelection],
    workers: usize,
) -> (Vec<bool>, Vec<bool>) {
    let mem_t0 = measure.then(Instant::now);
    let mem = observe_sealed_memory_fields(residents, memories, last_memory_update_receipts, audited, sealed, workers);
    let mem_ns = mem_t0.map_or(0, elapsed_ns);
    let top_t0 = measure.then(Instant::now);
    let top = observe_sealed_topology_fields(
        residents,
        topologies,
        last_topology_observations,
        metrics,
        audited,
        measure,
        sealed,
        workers,
    );
    let top_ns = top_t0.map_or(0, elapsed_ns);
    if measure {
        metrics.sidecar_memory_wall_ns = metrics.sidecar_memory_wall_ns.saturating_add(mem_ns);
        metrics.sidecar_topology_wall_ns = metrics.sidecar_topology_wall_ns.saturating_add(top_ns);
        if overlapped {
            metrics.sidecar_overlapped_with_learning_wall_ns =
                metrics.sidecar_overlapped_with_learning_wall_ns.saturating_add(mem_ns.saturating_add(top_ns));
        }
    }
    (mem, top)
}

fn parallel_try_ordered<T: Send, E: Send>(
    count: usize,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Vec<Option<Result<T, E>>> {
    let workers = thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(count);
    if count <= 1 || workers <= 1 {
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            let outcome = f(index);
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
    let slots: Vec<Mutex<Option<Result<T, E>>>> = (0..count).map(|_| Mutex::new(None)).collect();
    let run_worker = || loop {
        let index = next_index.fetch_add(1, Ordering::Relaxed);
        if index >= count || index >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let outcome = f(index);
        let is_err = outcome.is_err();
        *slots[index].lock().expect("ordered worker slot mutex poisoned") = Some(outcome);
        if is_err {
            earliest_err.fetch_min(index, Ordering::Release);
        }
    };
    thread::scope(|scope| {
        for _ in 0..workers - 1 {
            scope.spawn(run_worker);
        }
        run_worker();
    });
    slots.into_iter().map(|slot| slot.into_inner().expect("ordered worker slot mutex poisoned")).collect()
}

fn restored_next_sequence(
    retained: Option<ExperienceSequenceId>,
    pending: Option<ExperienceSequenceId>,
    last_replay: Option<ExperienceSequenceId>,
    durable_raw: u64,
) -> ContractResult<u64> {
    if let Some(seq) = retained {
        seq.raw().checked_add(1).ok_or(ContractError::ScalarOutOfRange)
    } else if let Some(seq) = pending {
        Ok(seq.raw())
    } else if let Some(seq) = last_replay {
        seq.raw().checked_add(1).ok_or(ContractError::ScalarOutOfRange)
    } else {
        Ok(durable_raw.checked_add(1).ok_or(ContractError::ScalarOutOfRange)?.max(1))
    }
}

fn validate_v11_checkpoint_match(
    v11: &alife_gpu_backend::GpuV11Checkpoint,
    exact: &ExactCognitiveCheckpointState,
) -> ContractResult<()> {
    if v11.dendritic_branches != exact.dendritic_branches || v11.structural != exact.structural_plasticity {
        return Err(ContractError::InvalidSparseProjectionSchema);
    }
    Ok(())
}

fn compile_restored_resident_assets(
    phenotype: &alife_core::BrainPhenotype,
    organism_id: OrganismId,
    world_tick: Tick,
) -> ContractResult<(PassiveLifeStatistics, ResidentNeuralReceptors, std::sync::Arc<[alife_core::MotorChannel]>)> {
    Ok((
        PassiveLifeStatistics::new(organism_id, world_tick)?,
        ResidentNeuralReceptors::compile(phenotype)?,
        phenotype.candidate_decoder().factorized_motor_channels(phenotype)?.into(),
    ))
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
    fn from_error(error: &ContractError) -> Self {
        match error {
            ContractError::LearningEvidenceMismatch => Self::LearningEvidenceMismatch,
            ContractError::NeuralBackendUnavailable => Self::NeuralBackendUnavailable,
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

    fn from_slug(slug: &str) -> ContractResult<Self> {
        match slug {
            "learning-evidence-mismatch" => Ok(Self::LearningEvidenceMismatch),
            "neural-backend-unavailable" => Ok(Self::NeuralBackendUnavailable),
            "other-contract-failure" => Ok(Self::OtherContractFailure),
            _ => Err(ContractError::LearningEvidenceMismatch),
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
pub struct GpuLiveBrainEvidenceMetrics {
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
        }
    };
    (@delta $self:ident, $before:ident, $field:ident [keep]) => { $self.$field };
    (@delta $self:ident, $before:ident, $field:ident) => { $self.$field.saturating_sub($before.$field) };
}

define_perf_metrics! {
    pub struct GpuLivePerformanceMetrics {
        tick_calls, tick_wall_ns, tick_preamble_wall_ns,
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
        cognitive_authority_seal_wall_ns, state_reference_hash_calls, state_reference_hash_wall_ns,
        world_authority_advance_wall_ns, world_ecology_wall_ns,
        resident_synchronize_wall_ns, passive_observation_wall_ns,
        population_reconcile_wall_ns, sleep_persistence_wall_ns, sleep_persistence_calls,
        sleep_journal_worker_starts, sleep_journal_worker_completions,
        sleep_journal_worker_failures, sleep_journal_worker_poll_calls,
        sleep_journal_worker_poll_wall_ns, sleep_journal_worker_wall_ns,
        sleep_journal_pending_entries_peak [keep],
        sleep_journal_update_thread_enqueue_wall_ns,
        sleep_checkpoint_capture_calls, sleep_exact_neural_capture_organisms,
        sleep_compact_journal_organisms,
        sleep_checkpoint_readback_calls, sleep_checkpoint_readback_bytes,
        sleep_promotion_calls, sleep_promotion_publish_calls,
        checkpoint_capture_calls, checkpoint_capture_wall_ns,
        checkpoint_snapshot_calls, checkpoint_snapshot_bytes,
        checkpoint_snapshot_poll_wait_ns, checkpoint_snapshot_map_receive_wait_ns,
    }
}

#[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ExactCheckpointPerformanceState {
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

/// Optional per-run training state. Saved sampler bytes stay on the runtime
/// so ordinary gameplay can round-trip a training checkpoint without sampling.
#[cfg(feature = "hot-weight-workbench")]
#[derive(Default)]
struct LiveTraining {
    sampling: Option<alife_gpu_backend::GpuTrainingSamplingConfig>,
    terminal_biology: BTreeMap<u64, BiochemistryState>,
}

pub struct GpuLiveBrainRuntime {
    audited_cognition: bool,
    #[cfg(feature = "hot-reload")]
    next_shader_poll: Option<Instant>,
    #[cfg(feature = "hot-weight-workbench")]
    training: LiveTraining,
    // Retained in ordinary gameplay saves without enabling the training sampler.
    training_sampling_resume: BTreeMap<u64, Vec<u8>>,
    backend: GpuAuthoritativeSession,
    handles: BTreeMap<u64, GpuBrainHandle>,
    residents: BTreeMap<u64, ResidentCognition>,
    appearances: CreatureAppearanceCache,
    memories: BTreeMap<u64, MemorySidecarState>,
    topologies: BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    sleep_journal_neural_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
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
    sealed_patch_count: usize,
    restored_replay_patches: std::sync::Arc<Vec<ExperiencePatch>>,
    last_sealed_patches: Vec<ExperiencePatch>,
    retain_sealed_patch_history: bool,
    last_learning_receipts: Vec<GpuLearningReceipt>,
    last_gpu_authority_receipts: Vec<GpuAuthorityReceiptV1>,
    last_activity_work_receipts: Vec<BrainWorkReceipt>,
    last_memory_recall_receipts: Vec<MemoryRecallReceipt>,
    last_memory_update_receipts: Vec<MemoryUpdateReceipt>,
    last_memory_compaction_receipts: Vec<MemoryCompactionReceipt>,
    last_topology_observations: Vec<TopologyObservationDisposition>,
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
    archive_learned_capture_policy: ArchiveLearnedCapturePolicy,
    archive_birth_manifests: BTreeMap<u64, Blake3Digest>,
    archive_retirement_receipts: BTreeMap<u64, ArchiveRetirementReceipt>,
    presentation_retirements: BTreeSet<u64>,
    #[cfg(test)]
    forced_retirement_post_receipt_failure: bool,
    #[cfg(test)]
    retirement_backend_removal_count: usize,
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

    fn validate(self) -> ContractResult<()> {
        bail_if!(self.schema_version != PLAYER_RESOURCE_PLACEMENT_SCHEMA_VERSION, ContractError::ScalarOutOfRange);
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
pub struct LiveRuntimeSaveAuthorityView {
    pub save_id: String,
    pub deterministic_seed: u64,
    pub sensor_profile: SensorProfile,
    pub organism_ids: Vec<OrganismId>,
}

fn derive_lineage_run_id(published: &GpuLoadedSaveManifest) -> String {
    const DOMAIN: &[u8] = b"alife.production.lineage-source-run.v1";
    let push_len = |b: &mut Vec<u8>, n: usize| b.extend_from_slice(&(n as u64).to_le_bytes());
    let push_utf8 = |b: &mut Vec<u8>, s: &str| {
        b.push(0x10);
        push_len(b, s.len());
        b.extend_from_slice(s.as_bytes());
    };
    let push_u64 = |b: &mut Vec<u8>, v: u64| {
        b.push(0x05);
        b.extend_from_slice(&v.to_le_bytes());
    };
    let mut bytes = Vec::with_capacity(128);
    bytes.push(0xd0);
    push_len(&mut bytes, DOMAIN.len());
    bytes.extend_from_slice(DOMAIN);
    push_utf8(&mut bytes, &published.save.save_id);
    push_u64(&mut bytes, published.save.deterministic_seed);
    push_u64(&mut bytes, published.save.world.seed);
    push_u64(&mut bytes, published.save.world.tick.raw());
    push_utf8(&mut bytes, published.digest.as_str());
    format!("runtime-save-v1-{}", Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()))
}

fn validate_replacement_policy(
    persisted_policy: alife_core::PolicyBackend,
    persisted_seed: u64,
    persisted_brain_class: BrainScaleTier,
    expected_seed: u64,
    expected_brain_class: BrainScaleTier,
) -> AppResult<()> {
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
) -> AppResult<()> {
    bail_if!(resident.phenotype.sensor_profile() != sensor_profile, ContractError::SensorProfileMismatch.into());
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
        return Err(GameAppShellError::frontend(format!(
            "existing lineage birth target conflicts for source run {source_run_id}, organism {}",
            organism_id.raw()
        )));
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
) -> AppResult<Blake3Digest> {
    bail_if!(resident.phenotype.sensor_profile() != sensor_profile, ContractError::SensorProfileMismatch.into());
    if let Some(existing_digest) = lineage_library.latest_manifest_for(source_run_id, organism_id)? {
        let manifest = lineage_library.load_manifest(existing_digest)?;
        bail_if!(manifest.genetic.source_run_id != source_run_id, ContractError::BrainOwnershipMismatch.into());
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

fn archive_foundation_asset_bytes(resident: &ResidentCognition) -> AppResult<Option<Vec<u8>>> {
    if let Some(asset) = resident.compiler_inputs.n2048_candidate_asset() {
        asset.validate_against(&resident.phenotype)?;
        return Ok(Some(asset.encode_canonical()?));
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
        _ => return Err(ContractError::UnsupportedProductionBrainClass.into()),
    };
    bail_if!(foundation.digest() != expected_digest, ContractError::PhenotypeCompile.into());
    Ok(Some(foundation.encode_canonical()?))
}

#[allow(clippy::too_many_arguments)]
fn build_restored_resident_cognition(
    authority: ResidentAuthorityPlan,
    exact: ExactCognitiveCheckpointState,
    sleep_scheduler: GpuSleepScheduler,
    next_sequence: u64,
    language_grounding: alife_core::LanguageGroundingLedger,
    life_statistics: PassiveLifeStatistics,
    neural_receptors: ResidentNeuralReceptors,
    factorized_motor_channels: std::sync::Arc<[alife_core::MotorChannel]>,
) -> ResidentCognition {
    let attention_hysteresis = exact.cognitive_context.attention.hysteresis;
    ResidentCognition {
        neural_receptors,
        factorized_motor_channels,
        approximate_cache: std::sync::Arc::new(exact.runtime_cognition.map(Into::into).unwrap_or_default()),
        phenotype: std::sync::Arc::new(authority.phenotype),
        genome: std::sync::Arc::new(authority.genome),
        verified_source_phenotype: None,
        development: authority.development,
        compiler_inputs: std::sync::Arc::new(authority.compiler_inputs),
        legacy_nano512_compatibility_receipt: authority.legacy_nano512_compatibility_receipt,
        homeostasis: authority.biochemistry.homeostasis,
        sleep_scheduler,
        next_sequence,
        language_grounding,
        life_statistics,
        attention_hysteresis,
        predictor: exact.predictor,
        last_cognitive_context: Some(StoredCognitiveContext::Materialized(std::sync::Arc::new(
            exact.cognitive_context,
        ))),
        last_selected_motor_bundle: exact.selected_motor_bundle.map(std::sync::Arc::new),
        last_cognitive_work: exact.cognitive_work,
        last_sleep_work: exact.last_sleep_work,
        last_structural_edit_receipts: exact.structural_edit_receipts,
        last_sleep_report: exact.last_sleep_report,
    }
}

fn cleanup_restored_gpu_handles(
    backend: &mut GpuAuthoritativeSession,
    handles: impl IntoIterator<Item = (GpuBrainHandle, Option<PendingEligibilityReceipt>)>,
) -> Option<GameAppShellError> {
    let mut first_error = None;
    for (handle, pending) in handles {
        if let Err(err) = cleanup_restored_gpu_handle(backend, handle, pending) {
            if first_error.is_none() {
                first_error = Some(err);
            }
        }
    }
    first_error
}

fn validate_restore_checkpoint_coverage(world: &HeadlessWorld, checkpoint_ids: &BTreeSet<u64>) -> ContractResult<()> {
    for (id, _) in world.organism_entity_ids() {
        if world.organism_registry().get(id).is_none() {
            continue; // External embodied actors have no neural checkpoint.
        }
        if checkpoint_ids.contains(&id.raw()) {
            continue;
        }
        let record = world.organism_registry().get(id).ok_or(ContractError::BrainOwnershipMismatch)?;
        // A new body may precede its first brain admission/checkpoint.
        bail_if!(
            record.birth_tick() != world.tick()
                || record.biochemistry().development.age_ticks != Tick::ZERO
                || *record.cognitive_work() != CognitiveWorkReceipt::zero()
                || record.sleep_cycle_id() != 0,
            ContractError::MissingPhaseData
        );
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
) -> ContractResult<CognitiveWorkReceipt> {
    let memory_ops = u64::from(memory.exact_bucket_reads)
        .saturating_add(u64::from(memory.neighbor_bucket_reads))
        .saturating_add(u64::from(memory.similarity_evaluations))
        .saturating_add(memory.execution_evidence_work);
    let focal_ops = context
        .attention
        .budget_receipt
        .work_units
        .checked_add(grip_sensing_work)
        .ok_or(ContractError::ScalarOutOfRange)?;
    CognitiveWorkReceipt {
        neural_updates: neural_work.neuron_updates,
        synapses_evaluated: neural_work.synapse_ops,
        dendritic_ops: v11_work.cognitive.dendritic_ops,
        focal_target_ops: focal_ops,
        memory_ops,
        concept_ops: context.concept.active_concepts.len() as u64,
        gap_ops: context.gap.active_gaps.len() as u64,
        prediction_ops,
        structural_ops: v11_work.cognitive.structural_ops,
        learning_ops: 1,
        ..CognitiveWorkReceipt::zero()
    }
    .with_computed_total()
}

fn sleep_cognitive_work_receipt(sleep_work: &SleepWorkReceipt) -> ContractResult<CognitiveWorkReceipt> {
    CognitiveWorkReceipt {
        prediction_ops: u64::from(sleep_work.predictor_update_count),
        replay_ops: u64::from(sleep_work.replay_event_count) + u64::from(sleep_work.replay_eligibility_sample_count),
        sleep_ops: sleep_work.work_units,
        ..CognitiveWorkReceipt::zero()
    }
    .with_computed_total()
}

fn apply_cognitive_work_cost(
    world: &mut HeadlessWorld,
    organism_id: OrganismId,
    receipt: CognitiveWorkReceipt,
    policy: CognitiveWorkCostPolicy,
) -> AppResult<()> {
    let record = record_with_cognitive_work_cost(world, organism_id, receipt, policy)?;
    world.replace_organism_record_exact(record)?;
    Ok(())
}

fn record_with_cognitive_work_cost(
    world: &HeadlessWorld,
    organism_id: OrganismId,
    receipt: CognitiveWorkReceipt,
    policy: CognitiveWorkCostPolicy,
) -> AppResult<WorldOrganismRecord> {
    let mut record =
        world.organism_registry().get(organism_id).cloned().ok_or(ContractError::BrainOwnershipMismatch)?;
    record.account_cognitive_work(receipt, policy).map_err(|error| GameAppShellError::frontend(error.to_string()))?;
    Ok(record)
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

fn build_motor_inputs(
    world: &HeadlessWorld,
    organism_id: OrganismId,
    frame: &PerceptionFrame,
    decision: &DecisionSnapshot,
    social_recognition: impl IntoIterator<Item = NeuralEmission>,
    motor_bundle: &MotorCommandBundle,
    cognitive_context: &CognitiveContextFrame,
) -> AppResult<(u64, NeuralEmissionFrame, Vec<(WorldEntityId, f32)>)> {
    let dispatch_generation = decision.neural_evidence()?.dispatch_generation;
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
    emissions.extend(social_recognition);
    let neural_emission = NeuralEmissionFrame::new(frame.tick(), dispatch_generation, emissions)?;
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
        .collect();
    Ok((dispatch_generation, neural_emission, object_novelty))
}

fn map_motor_error(error: alife_world::HeadlessMotorTransactionError) -> GameAppShellError {
    match error {
        alife_world::HeadlessMotorTransactionError::Contract(error) => GameAppShellError::Core(error),
        alife_world::HeadlessMotorTransactionError::UnsupportedChannel(_) => {
            GameAppShellError::Core(ContractError::InvalidActionDecision)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_post_motor_prediction_and_work(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    frame: &PerceptionFrame,
    decision: &DecisionSnapshot,
    motor_bundle: &MotorCommandBundle,
    memory: &MemoryRecallReceipt,
    work: &BrainWorkReceipt,
    v11_work: &GpuV11WorkReceipt,
    cognitive_context: &CognitiveContextFrame,
    target_state: alife_core::predictive::SemanticStateVector,
    frozen_prediction: Option<SuccessorPrediction>,
    predictor: &mut GroundedSuccessorPredictor,
) -> AppResult<(PredictionTargetReceipt, alife_core::CognitivePredictionView, f32, CognitiveWorkReceipt)> {
    let source_state = grounded_semantic_state_from_frame(frame, predictor)?;
    let motor_condition = JointMotorCondition::from_validated_bundle(motor_bundle)?;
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
        Some(forecast) => predictor.observe_frozen(&prediction_target, &forecast)?,
        None => predictor.observe(&prediction_target)?,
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
        cognitive_context,
        memory,
        &work.counters,
        v11_work,
        (prediction_update.error.len() as u64).saturating_add(continuation_work),
        frame.grip_proprioception().map_or(0, |r| r.work_units()),
    )?;
    Ok((prediction_target, prediction_view, grounded_prediction_error, cognitive_work))
}

#[allow(clippy::too_many_arguments)]
fn finish_sealed_world_selection(
    organism_id: OrganismId,
    resident: &mut ResidentCognition,
    frame_tick: Tick,
    sequence_id: ExperienceSequenceId,
    outcome_tick: Tick,
    sealed_patch_count: usize,
    schedule_sleep: bool,
    motor_receipt: alife_world::HeadlessMotorTransactionReceipt,
    biology_after: BiochemistryState,
    grounded_prediction_error: f32,
    cognitive_work: CognitiveWorkReceipt,
    pre_action: PreActionSnapshot,
    decision: DecisionSnapshot,
    motor_bundle: MotorCommandBundle,
    prediction_target: PredictionTargetReceipt,
    prediction_view: alife_core::CognitivePredictionView,
    cognitive_context: CognitiveContextFrame,
    cognitive_context_digest: Option<[u64; 4]>,
) -> AppResult<SealedWorldSelection> {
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
        NormalizedScalar::new(grounded_prediction_error)?,
    )?
    .with_measured_physiology(physiology)?;
    outcome.contradiction_observed = !succeeded;
    outcome = outcome.with_v12_joint(motor_receipt.joint, cognitive_work)?;
    let selected_action_kind = decision.selected_action.kind;
    let selected_action_id = decision.selected_action.action_id;
    let target_entity = decision.selected_action.target_entity;
    resident.last_selected_motor_bundle = Some(std::sync::Arc::new(motor_bundle.clone()));
    resident.last_cognitive_work = cognitive_work;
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
    resident.next_sequence = resident.next_sequence.checked_add(1).ok_or(ContractError::InvalidId)?;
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
        tick_before: frame_tick,
        tick_after: outcome_tick,
        world_tick_before: frame_tick,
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

fn seal_selection_in_world(
    world: &mut MotorSealWorld<'_>,
    residents: &mut BTreeMap<u64, ResidentCognition>,
    sealed_patch_count: usize,
    cognitive_work_cost_policy: CognitiveWorkCostPolicy,
    schedule_sleep: bool,
    prepared: PreparedSealInput,
) -> AppResult<SealedWorldSelection> {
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
    let resident = residents.get_mut(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
    bail_if!(resident.next_sequence != sequence_id.raw(), ContractError::LearningEvidenceMismatch.into());
    let (dispatch_generation, neural_emission, object_novelty) = build_motor_inputs(
        world,
        organism_id,
        &frame,
        &decision,
        social_recognition,
        &motor_bundle,
        &cognitive_context,
    )?;
    let motor_result = match &mut *world {
        MotorSealWorld::Single(world) => world.apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &motor_bundle,
            world_entity_id,
            &neural_emission,
            frame.sensory().channels.novelty_signal.raw(),
            &object_novelty,
        ),
        MotorSealWorld::Batch(world) => world.apply_with_perceived_novelty_deferred_digest(
            &motor_bundle,
            world_entity_id,
            &neural_emission,
            frame.sensory().channels.novelty_signal.raw(),
            &object_novelty,
        ),
    };
    let motor_receipt = motor_result.map_err(map_motor_error)?;
    let target_state = grounded_successor_state(
        world,
        world_entity_id,
        &motor_receipt.biology_after,
        frame.sensor_profile(),
        &resident.predictor,
    )?;
    let (prediction_target, prediction_view, grounded_prediction_error, cognitive_work) =
        compute_post_motor_prediction_and_work(
            organism_id,
            sequence_id,
            &frame,
            &decision,
            &motor_bundle,
            &memory,
            &work,
            &v11_work,
            &cognitive_context,
            target_state,
            frozen_prediction,
            &mut resident.predictor,
        )?;
    match &mut *world {
        MotorSealWorld::Batch(batch) => {
            batch
                .commit_cognitive_work_and_prediction_pulse(
                    organism_id,
                    cognitive_work,
                    cognitive_work_cost_policy,
                    sequence_id,
                    dispatch_generation,
                    grounded_prediction_error,
                    1.0,
                )
                .map_err(|error| GameAppShellError::frontend(error.to_string()))?;
        }
        MotorSealWorld::Single(single) => {
            let mut record =
                record_with_cognitive_work_cost(single, organism_id, cognitive_work, cognitive_work_cost_policy)?;
            record
                .stage_prediction_residual_pulse(sequence_id, dispatch_generation, grounded_prediction_error, 1.0)
                .map_err(|error| GameAppShellError::frontend(error.to_string()))?;
            single.replace_organism_record_exact(record)?;
        }
    }
    let biology_after =
        *world.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?.biochemistry();
    finish_sealed_world_selection(
        organism_id,
        resident,
        frame.tick(),
        sequence_id,
        outcome_tick,
        sealed_patch_count,
        schedule_sleep,
        motor_receipt,
        biology_after,
        grounded_prediction_error,
        cognitive_work,
        pre_action,
        decision,
        motor_bundle,
        prediction_target,
        prediction_view,
        cognitive_context,
        cognitive_context_digest,
    )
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
        #[cfg(feature = "hot-weight-workbench")]
        {
            self.audited_cognition || self.training.sampling.is_some()
        }
        #[cfg(not(feature = "hot-weight-workbench"))]
        {
            self.audited_cognition
        }
    }

    /// Creates an ephemeral restore target on the live session's exact GPU
    /// context without exposing adapter selection to the caller.
    pub fn new_staging_like_live(&self) -> ContractResult<GpuClosedLoopBackend> {
        self.backend.ensure_neural_actions_available()?;
        self.backend.backend().new_staging_like_live()
    }

    pub fn from_p34_launch(backend: GpuClosedLoopBackend, launch: &AppShellLaunchConfig) -> AppResult<Self> {
        let config = RuntimeConfig::from_json_file(&launch.config_path)?;
        Self::from_validated_launch_config(backend, launch, &config)
    }

    /// A resumed world supplies its own configuration, not the scenario template's
    /// seed. The same durable manifest, asset, policy and seed checks apply.
    pub fn from_validated_launch_config(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
    ) -> AppResult<Self> {
        Self::from_validated_launch_config_at(backend, launch, config, None)
    }

    fn validate_launch_assets(launch: &AppShellLaunchConfig, config: &RuntimeConfig) -> AppResult<()> {
        config.validate()?;
        AssetManifest::from_json_file(&launch.asset_manifest_path)?.validate_with_root(&launch.asset_root)?;
        Ok(())
    }

    pub fn from_validated_launch_config_at(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> AppResult<Self> {
        Self::validate_launch_assets(launch, config)?;
        let (durable_manifest, loaded_save) =
            GpuDurableSaveManifest::open_loaded(&launch.save_path, &launch.asset_root)?;
        Self::from_loaded_save_after_manifest_check(backend, launch, config, durable_manifest, loaded_save, expected)
    }

    #[cfg(feature = "bevy-app")]
    pub fn from_validated_loaded_save_at(
        backend: GpuClosedLoopBackend,
        launch: &AppShellLaunchConfig,
        config: &RuntimeConfig,
        durable_manifest: GpuDurableSaveManifest,
        loaded_save: GpuLoadedSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> AppResult<Self> {
        Self::validate_launch_assets(launch, config)?;
        if durable_manifest.save_path() != std::fs::canonicalize(&launch.save_path)?.as_path()
            || durable_manifest.asset_root() != std::fs::canonicalize(&launch.asset_root)?.as_path()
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
    ) -> AppResult<Self> {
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
    pub fn published_save_for_path(&self, save_path: &Path) -> Option<&PortableSaveFile> {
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
    ) -> AppResult<Self> {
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
    ) -> AppResult<Self> {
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
                return Err(ContractError::BrainOwnershipMismatch.into());
            }
            bail_if!(creature.brain_class != brain_class, ContractError::PhenotypeCompile.into());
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
    ) -> AppResult<()> {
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
        let durability = self.checkpoint_durability.as_ref().ok_or(ContractError::MissingPhaseData)?;
        bail_if!(
            rollback_journal.exact_base_manifest_digest != durability.published.exact_save_anchor_digest()?.0
                || rollback_journal.exact_base_checkpoint_tick != durability.published.save.world.tick,
            ContractError::ConsolidationGenerationMismatch.into()
        );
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
            return Err(ContractError::ConsolidationGenerationMismatch.into());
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
                    return Err(ContractError::ConsolidationGenerationMismatch.into());
                }
            }
            bail_if!(base_adjacent.next().is_some(), ContractError::ConsolidationGenerationMismatch.into());
            let resident = self.residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
            if resident.sleep_scheduler.state() != exact_sleep {
                return Err(ContractError::ConsolidationGenerationMismatch.into());
            }
            let handle = self.handles.get(&organism_id.raw()).copied().ok_or(ContractError::BrainOwnershipMismatch)?;
            let authority = capture_sleep_journal_neural_authority(&mut self.backend, handle)?;
            if captured_journal_authorities.insert(organism_id.raw(), authority).is_some() {
                return Err(ContractError::ConsolidationGenerationMismatch.into());
            }
        }
        let checkpoint_tick = durability.published.save.world.tick;
        let expected_base_digest = durability.published.digest.as_str().to_string();
        let transaction_id =
            self.exact_checkpoint_coordinator.admit_durable_recommit(checkpoint_tick, expected_base_digest)?;
        self.backend.reserve_restored_recommit_generation(transaction_id)?;
        self.note_exact_checkpoint_started();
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
    ) -> AppResult<()> {
        self.replace_from_durable_save_at(backend, durable_manifest, None)
    }

    pub fn verify_load_generation(
        loaded: &GpuLoadedSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> AppResult<()> {
        // The full digest also binds the journal authority. Tick, seed and
        // save-content digest alone cannot identify a paused edit or journal change.
        if expected.is_some_and(|digest| *digest != loaded.digest) {
            return Err(GameAppShellError::frontend("The saved world changed during load. Select it again."));
        }
        Ok(())
    }

    pub fn replace_from_durable_save_at(
        &mut self,
        backend: GpuClosedLoopBackend,
        durable_manifest: GpuDurableSaveManifest,
        expected: Option<&crate::GpuSaveManifestDigest>,
    ) -> AppResult<()> {
        self.flush_sleep_journal_publication_blocking()?;
        let loaded_save = durable_manifest.load()?;
        Self::verify_load_generation(&loaded_save, expected)?;
        let deterministic_seed = self.deterministic_seed;
        let brain_class = self.brain_class;
        let homeostatic_parameters = self.homeostatic_parameters;
        let cognitive_work_cost_policy = self.cognitive_work_cost_policy;
        let schedule_sleep = self.schedule_sleep;
        let retain_sealed_patch_history = self.retain_sealed_patch_history;
        let archive_learned_capture_policy = self.archive_learned_capture_policy;
        let staged = Self::restore_loaded_save(backend, durable_manifest, loaded_save, deterministic_seed, brain_class)
            .and_then(|mut candidate| {
                candidate.homeostatic_parameters = homeostatic_parameters;
                candidate.cognitive_work_cost_policy = cognitive_work_cost_policy;
                candidate.schedule_sleep = schedule_sleep;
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

    pub fn new(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
    ) -> AppResult<Self> {
        Self::new_profiled(backend, world, deterministic_seed, brain_class, SensorProfile::PrivilegedAffordanceV1)
    }

    pub fn new_profiled(
        backend: GpuClosedLoopBackend,
        world: HeadlessWorld,
        deterministic_seed: u64,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
    ) -> AppResult<Self> {
        Self::new_profiled_with_parameters_and_archive(
            backend,
            world,
            deterministic_seed,
            brain_class,
            sensor_profile,
            GpuLiveRuntimeConstructionOptions::production(),
            None,
        )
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
    ) -> AppResult<Self> {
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

    /// Read final world-owned biology without consuming the retirement evidence.
    #[cfg(feature = "hot-weight-workbench")]
    pub fn foundation_terminal_biology(&self, organism_id: OrganismId) -> Option<BiochemistryState> {
        self.training.terminal_biology.get(&organism_id.raw()).copied()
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
    ) -> AppResult<Self> {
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
    ) -> AppResult<Self> {
        if deterministic_seed == 0 || brain_class.neuron_count().is_none() {
            return Err(GameAppShellError::Core(ContractError::PhenotypeCompile));
        }
        options.homeostatic_parameters.validate_contract()?;
        options.cognitive_work_cost_policy.validate_contract()?;
        let (lineage_library, lineage_run_id, archive_learned_capture_policy) = match lineage_archive {
            Some((library, run_id, policy)) => (Some(library), Some(run_id), policy),
            None => (None, None, ArchiveLearnedCapturePolicy::GeneticOnly),
        };
        let consumer = GpuSessionConsumerKind::Gameplay;
        #[cfg(feature = "hot-weight-workbench")]
        let consumer = if options.training_sampling.is_some() { GpuSessionConsumerKind::Training } else { consumer };
        let runtime = Self {
            audited_cognition: options.audited_cognition,
            #[cfg(feature = "hot-reload")]
            next_shader_poll: (consumer == GpuSessionConsumerKind::Gameplay).then(Instant::now),
            #[cfg(feature = "hot-weight-workbench")]
            training: LiveTraining { sampling: options.training_sampling, ..Default::default() },
            training_sampling_resume: BTreeMap::new(),
            backend: GpuAuthoritativeSession::new(backend, consumer),
            handles: BTreeMap::new(),
            residents: BTreeMap::new(),
            appearances: CreatureAppearanceCache::default(),
            memories: BTreeMap::new(),
            topologies: BTreeMap::new(),
            sleep_journal_neural_authorities: BTreeMap::new(),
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
            sealed_patch_count: 0,
            restored_replay_patches: Default::default(),
            last_sealed_patches: Vec::new(),
            retain_sealed_patch_history: options.retain_sealed_patch_history,
            last_learning_receipts: Vec::new(),
            last_gpu_authority_receipts: Vec::new(),
            last_activity_work_receipts: Vec::new(),
            last_memory_recall_receipts: Vec::new(),
            last_memory_update_receipts: Vec::new(),
            last_memory_compaction_receipts: Vec::new(),
            last_topology_observations: Vec::new(),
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
            archive_learned_capture_policy,
            archive_birth_manifests: BTreeMap::new(),
            archive_retirement_receipts: BTreeMap::new(),
            presentation_retirements: BTreeSet::new(),
            #[cfg(test)]
            forced_retirement_post_receipt_failure: false,
            #[cfg(test)]
            retirement_backend_removal_count: 0,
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
    ) -> AppResult<Self> {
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
    ) -> AppResult<Self> {
        if deterministic_seed == 0 || brain_class.neuron_count().is_none() {
            return Err(ContractError::PhenotypeCompile.into());
        }
        let restore = store.begin_restore(manifest)?;
        let checkpoint_index: BTreeMap<_, _> = checkpoints.iter().map(|s| (s.organism_id.raw(), s)).collect();
        bail_if!(checkpoint_index.len() != checkpoints.len(), ContractError::BrainOwnershipMismatch.into());
        let saved_profile = checkpoints.first().map_or(
            SensorProfileIdentity {
                profile_id: SensorProfile::PrivilegedAffordanceV1.into(),
                profile_schema_version: 1,
                sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
            },
            |s| s.sensor_profile,
        );
        saved_profile.validate_contract()?;
        bail_if!(
            checkpoints.iter().any(|s| {
                s.sensor_profile != saved_profile
                    || s.memory.summary.profile != s.sensor_profile
                    || s.topology.profile != s.sensor_profile
            }),
            ContractError::SensorProfileMismatch.into()
        );
        let sensor_profile = saved_profile.profile()?;
        let live_bindings: BTreeMap<_, _> = world
            .organism_entity_ids()
            .into_iter()
            .filter(|(id, _)| world.organism_registry().get(*id).is_some())
            .map(|(oid, wid)| (oid.raw(), (oid, wid)))
            .collect();
        let live_ids: BTreeSet<_> = live_bindings.keys().copied().collect();
        validate_sleep_journal_population(live_ids.len(), backend.runtime_profile().max_hot_brains)?;
        if checkpoint_index.keys().any(|raw| !live_ids.contains(raw)) {
            return Err(ContractError::BrainOwnershipMismatch.into());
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
        type RestoredAssets = (PassiveLifeStatistics, ResidentNeuralReceptors, Arc<[alife_core::MotorChannel]>);
        struct PrecomputedResident {
            authority: ResidentAuthorityPlan,
            next_sequence: u64,
            sleep_scheduler: GpuSleepScheduler,
            assets: Option<Result<RestoredAssets, ContractError>>,
            finalized: Option<RestoredAssets>,
        }
        let prepare_resident = |record: &WorldOrganismRecord,
                                oid: OrganismId,
                                wid: WorldEntityId,
                                state: &GpuBrainSaveState,
                                phenotype: &alife_core::BrainPhenotype,
                                compiler_inputs: &PhenotypeCompilerInputs,
                                legacy: Option<&LegacyNano512CompatibilityReceipt>,
                                sleep: SleepState,
                                exact: &ExactCognitiveCheckpointState,
                                retained_seq: Option<ExperienceSequenceId>,
                                pending_seq: Option<ExperienceSequenceId>,
                                durable_raw: u64,
                                v11: &alife_gpu_backend::GpuV11Checkpoint|
         -> AppResult<PrecomputedResident> {
            let authority = restore_verified_resident_authority_from_record(
                record,
                oid,
                wid,
                world_tick,
                brain_class,
                sensor_profile,
                ResidentCheckpointMetadata {
                    organism_id: state.organism_id,
                    phenotype_hash: state.phenotype_hash,
                    capacity_class_id: state.capacity_class_id,
                    checkpoint_tick: state.checkpoint_tick,
                    phenotype,
                    compiler_inputs,
                    legacy_nano512_compatibility_receipt: legacy,
                },
            )?;
            let next_sequence = restored_next_sequence(
                retained_seq,
                pending_seq,
                state.last_learning_replay_key.map(|k| k.sequence_id),
                durable_raw,
            )?;
            bail_if!(exact.sleep_state != sleep, ContractError::ConsolidationGenerationMismatch.into());
            validate_v11_checkpoint_match(v11, exact)?;
            let sleep_scheduler =
                GpuSleepScheduler::restore(sleep_consolidation_config_for(phenotype)?, exact.sleep_state)?;
            let assets = compile_restored_resident_assets(&authority.phenotype, oid, world_tick);
            Ok(PrecomputedResident { authority, next_sequence, sleep_scheduler, assets: Some(assets), finalized: None })
        };
        let is_batchable = |s: &GpuBrainSaveState| {
            !matches!(
                s.sleep.consolidation,
                ConsolidationState::Submitted { .. } | ConsolidationState::Completed { .. }
            ) && s.pending_eligibility.is_none()
        };
        let mut tracked_object_states = Vec::new();
        let live_id_list: Vec<u64> = live_ids.into_iter().collect();
        let mut cursor = 0usize;
        while cursor < live_id_list.len() {
            let raw = live_id_list[cursor];
            if !checkpoint_index.contains_key(&raw) {
                let oid = OrganismId(raw);
                let (bound, _) = live_bindings.get(&raw).copied().ok_or(ContractError::BrainOwnershipMismatch)?;
                bail_if!(bound != oid, ContractError::BrainOwnershipMismatch.into());
                let record =
                    runtime.world.organism_registry().get(oid).cloned().ok_or(ContractError::BrainOwnershipMismatch)?;
                runtime.appearances.admit(&record)?;
                let (_, resident) = Self::compile_birth(&runtime.world, brain_class, sensor_profile, oid)?;
                let memory = Self::new_memory_sidecar(oid, &resident.phenotype)?;
                let topology = TopologySidecar::new_profiled(oid, saved_profile, TopologicalMapConfig::default())?;
                let handle = runtime.backend.insert_brain(oid, (*resident.phenotype).clone())?;
                runtime.insert_restored_resident(raw, handle, resident, memory, topology, Vec::new());
                cursor += 1;
                continue;
            }
            let first_batchable = is_batchable(checkpoint_index[&raw]);
            let mut batch_end = cursor + 1;
            if first_batchable {
                while batch_end < live_id_list.len()
                    && batch_end - cursor < 8
                    && checkpoint_index.get(&live_id_list[batch_end]).is_some_and(|s| is_batchable(s))
                {
                    batch_end += 1;
                }
            }
            let batch_raws = &live_id_list[cursor..batch_end];
            let batch_states: Vec<_> = batch_raws.iter().map(|id| checkpoint_index[id]).collect();
            let prepared_batch = restore.prepare_exact_brains_ordered(&runtime.backend, &batch_states);
            let mut batch_prefix = Vec::with_capacity(batch_raws.len());
            let mut trailing_sequential = None;
            let mut deferred_prefix_err = None;
            let mut effective_end = batch_end;
            for (offset, ((&raw, &state), prepared)) in
                batch_raws.iter().zip(&batch_states).zip(prepared_batch).enumerate()
            {
                let step = (|| -> AppResult<_> {
                    let oid = OrganismId(raw);
                    let (bound, wid) = live_bindings.get(&raw).copied().ok_or(ContractError::BrainOwnershipMismatch)?;
                    bail_if!(bound != oid, ContractError::BrainOwnershipMismatch.into());
                    let record = runtime
                        .world
                        .organism_registry()
                        .get(oid)
                        .cloned()
                        .ok_or(ContractError::BrainOwnershipMismatch)?;
                    runtime.appearances.admit(&record)?;
                    Ok((wid, record, prepared.expect("prepare_exact_brains_ordered slot completed")?))
                })();
                match step {
                    Ok((wid, record, prepared)) => {
                        let seq = !first_batchable
                            || prepared.has_retained_learning()
                            || prepared.exact_cognitive_state().is_some_and(|e| e.private_training_sampling.is_some());
                        if seq {
                            trailing_sequential = Some((raw, wid, record, state, prepared));
                            effective_end = cursor + offset + 1;
                            break;
                        }
                        batch_prefix.push((raw, wid, record, state, prepared));
                    }
                    Err(error) => {
                        deferred_prefix_err = Some(error);
                        break;
                    }
                }
            }
            if !batch_prefix.is_empty() {
                let (mut prefix_meta, mut prefix_states, mut prefix_prepared) = (
                    Vec::with_capacity(batch_prefix.len()),
                    Vec::with_capacity(batch_prefix.len()),
                    Vec::with_capacity(batch_prefix.len()),
                );
                for (raw, wid, record, state, prepared) in batch_prefix {
                    prefix_meta.push((raw, wid, record));
                    prefix_states.push(state);
                    prefix_prepared.push(prepared);
                }
                let installed = restore.install_prepared_exact_brains_batch_with_precommit(
                    &mut runtime.backend,
                    &prefix_states,
                    prefix_prepared,
                    |prepared_refs| {
                        parallel_try_ordered(prepared_refs.len(), |i| {
                            let (raw, wid, ref record) = prefix_meta[i];
                            let (state, prepared) = (prefix_states[i], prepared_refs[i]);
                            let exact = prepared.exact_cognitive_state().ok_or(ContractError::MissingPhaseData)?;
                            let v11 = match prepared.live_topology_v11() {
                                Some(v) => std::borrow::Cow::Borrowed(v),
                                None => std::borrow::Cow::Owned(
                                    alife_gpu_backend::GpuV11Checkpoint::canonical_for_phenotype(prepared.phenotype())?,
                                ),
                            };
                            prepare_resident(
                                record,
                                OrganismId(raw),
                                wid,
                                state,
                                prepared.phenotype(),
                                prepared.compiler_inputs(),
                                state.legacy_nano512_compatibility_receipt.as_ref(),
                                state.sleep,
                                exact,
                                None,
                                None,
                                prepared.memory_latest_durable_sequence_raw(),
                                &v11,
                            )
                        })
                    },
                    |_i, pre| {
                        pre.finalized = Some(pre.assets.take().expect("batch post-prior assets checked once")?);
                        Ok(())
                    },
                )?;
                let post_err = installed.iter().find_map(|(r, _)| {
                    match r.exact_cognitive_state.as_ref() {
                        Some(exact) => runtime
                            .backend
                            .checkpoint_v11(r.receipt.handle)
                            .and_then(|v11| validate_v11_checkpoint_match(&v11, exact)),
                        None => Err(ContractError::MissingPhaseData),
                    }
                    .err()
                });
                if let Some(error) = post_err {
                    if let Some(ce) = cleanup_restored_gpu_handles(
                        &mut runtime.backend,
                        installed.iter().rev().map(|(r, _)| (r.receipt.handle, r.receipt.pending_eligibility)),
                    ) {
                        return Err(GameAppShellError::frontend(format!(
                            "resident restore failed: {error}; cleanup failed: {ce}"
                        )));
                    }
                    return Err(error.into());
                }
                for ((raw, _, _), (restored, pre)) in prefix_meta.into_iter().zip(installed) {
                    let exact = restored.exact_cognitive_state.expect("validated exact cognitive state");
                    let (stats, receptors, channels) = pre.finalized.expect("precommit finalized batch assets");
                    let resident = build_restored_resident_cognition(
                        pre.authority,
                        exact,
                        pre.sleep_scheduler,
                        pre.next_sequence,
                        restored.language_grounding,
                        restored.life_statistics.unwrap_or(stats),
                        receptors,
                        channels,
                    );
                    runtime.insert_restored_resident(
                        raw,
                        restored.receipt.handle,
                        resident,
                        restored.memory,
                        restored.topology,
                        restored.replay_patches,
                    );
                    tracked_object_states.push(restored.tracked_objects);
                }
            }
            if let Some((raw, wid, record, state, prepared)) = trailing_sequential {
                let oid = OrganismId(raw);
                let restored = restore.install_prepared_exact_brain(&mut runtime.backend, state, prepared)?;
                let handle = restored.receipt.handle;
                let mut pending_cleanup = restored.receipt.pending_eligibility;
                let install = (|| -> AppResult<_> {
                    let retained_seq =
                        restored.retained_learning.as_ref().map(|r| r.sealed_patch.pre_action().sequence_id);
                    let pending_seq = restored
                        .pending_transaction
                        .as_ref()
                        .map(|b| b.pending_decision().map(|(pre, _)| pre.sequence_id))
                        .transpose()?;
                    if restored.retained_learning.is_none() {
                        if let Some(receipt) = pending_cleanup.as_ref().cloned() {
                            runtime.backend.discard_pending_eligibility(handle, receipt.identity())?;
                            pending_cleanup = None;
                        }
                    }
                    let exact = restored.exact_cognitive_state.ok_or(ContractError::MissingPhaseData)?;
                    let v11 = runtime.backend.checkpoint_v11(handle)?;
                    let mut pre = prepare_resident(
                        &record,
                        oid,
                        wid,
                        state,
                        &restored.phenotype,
                        &restored.compiler_inputs,
                        restored.legacy_nano512_compatibility_receipt.as_ref(),
                        restored.sleep,
                        &exact,
                        retained_seq,
                        pending_seq,
                        restored.memory.latest_durable_sequence_raw(),
                        &v11,
                    )?;
                    runtime.restore_private_training_sampling(oid, &exact.private_training_sampling)?;
                    let retained_learning = restored
                        .retained_learning
                        .map(|rec| -> ContractResult<_> {
                            Ok(RetainedLearningRecovery {
                                handle,
                                pending: pending_cleanup
                                    .as_ref()
                                    .cloned()
                                    .ok_or(ContractError::LearningEvidenceMismatch)?,
                                sealed_patch: rec.sealed_patch,
                                neural_receptors: rec.neural_receptors,
                                attempts: rec.attempts,
                                last_error: RetainedLearningErrorCode::from_slug(&rec.last_error_code)?,
                            })
                        })
                        .transpose()?;
                    let (stats, receptors, channels) = pre.assets.take().expect("sequential assets present")?;
                    let resident = build_restored_resident_cognition(
                        pre.authority,
                        exact,
                        pre.sleep_scheduler,
                        pre.next_sequence,
                        restored.language_grounding,
                        restored.life_statistics.unwrap_or(stats),
                        receptors,
                        channels,
                    );
                    Ok((
                        resident,
                        restored.memory,
                        restored.topology,
                        restored.tracked_objects,
                        restored.replay_patches,
                        retained_learning,
                    ))
                })();
                let (resident, memory, topology, tracked_objects, replay_patches, retained_learning) = match install {
                    Ok(v) => v,
                    Err(error) => {
                        if let Err(ce) = cleanup_restored_gpu_handle(&mut runtime.backend, handle, pending_cleanup) {
                            return Err(GameAppShellError::frontend(format!(
                                "resident restore failed: {error}; cleanup failed: {ce}"
                            )));
                        }
                        return Err(error);
                    }
                };
                runtime.insert_restored_resident(raw, handle, resident, memory, topology, replay_patches);
                tracked_object_states.push(tracked_objects);
                if let Some(recovery) = retained_learning {
                    runtime.retained_learning.insert(raw, recovery);
                }
            }
            if let Some(error) = deferred_prefix_err {
                return Err(error);
            }
            cursor = effective_end;
        }
        if let Err(error) = runtime.world.restore_tracked_object_states(tracked_object_states) {
            let targets: Vec<_> = runtime
                .handles
                .iter()
                .map(|(raw, handle)| (*handle, runtime.retained_learning.get(raw).map(|r| r.pending)))
                .collect();
            if let Some(ce) = cleanup_restored_gpu_handles(&mut runtime.backend, targets) {
                return Err(ce);
            }
            return Err(error.into());
        }
        runtime.sleep_journal_capacity.admit_population(runtime.handles.len())?;
        Ok(runtime)
    }

    fn insert_restored_resident(
        &mut self,
        raw: u64,
        handle: GpuBrainHandle,
        resident: ResidentCognition,
        memory: MemorySidecarState,
        topology: TopologySidecar,
        replay_patches: Vec<ExperiencePatch>,
    ) {
        self.handles.insert(raw, handle);
        self.residents.insert(raw, resident);
        self.memories.insert(raw, memory);
        self.topologies.insert(raw, std::sync::Arc::new(topology));
        if !replay_patches.is_empty() {
            std::sync::Arc::make_mut(&mut self.restored_replay_patches).extend(replay_patches);
        }
    }

    pub fn checkpoint_brain(
        &mut self,
        organism_id: OrganismId,
        store: &GpuCheckpointAssetStore,
    ) -> AppResult<GpuBrainCheckpointWrite> {
        let handle = *self.handles.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let resident = self.residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let memory = self.memories.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let topology = self.topologies.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let exact = self.exact_cognitive_state_for_checkpoint(organism_id, handle, resident, self.world.tick())?;
        let retained_learning =
            self.retained_learning.get(&organism_id.raw()).map(|recovery| RetainedLearningCapture {
                sealed_patch: &recovery.sealed_patch,
                neural_receptors: &recovery.neural_receptors,
                attempts: recovery.attempts,
                last_error_code: recovery.last_error.slug(),
            });
        let replay = self.backend.build_sleep_replay_batch(handle)?;
        let replay_patches = replay_patches_for_batch(
            &replay,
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
    ) -> AppResult<ExactCognitiveCheckpointState> {
        let v11_checkpoint = self.backend.backend().checkpoint_v11(handle)?;
        self.exact_cognitive_host_snapshot_with_prior(organism_id, resident, checkpoint_tick)?
            .with_captured_v11(&v11_checkpoint)
    }

    fn exact_cognitive_host_snapshot_with_prior(
        &self,
        organism_id: OrganismId,
        resident: &ResidentCognition,
        checkpoint_tick: Tick,
    ) -> AppResult<ExactCognitiveHostSnapshotV1> {
        let mut host = Self::exact_cognitive_host_snapshot(organism_id, resident, checkpoint_tick)?;
        host.private_training_sampling = self.private_training_sampling_for_checkpoint(organism_id)?;
        Ok(host)
    }

    fn exact_cognitive_host_snapshot(
        organism_id: OrganismId,
        resident: &ResidentCognition,
        checkpoint_tick: Tick,
    ) -> AppResult<ExactCognitiveHostSnapshotV1> {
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
            private_training_sampling: None,
        })
    }

    /// Archives each world-authoritative death before retiring its GPU resident.
    fn retire_dead_organisms(&mut self) -> AppResult<()> {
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

    pub fn begin_managed_pregnancy(&mut self, receipt: HabitatBreedingReceipt) -> AppResult<OrganismId> {
        if self.lineage_library.is_none() || self.lineage_run_id.is_none() {
            return Err(GameAppShellError::frontend("Managed breeding requires a lineage archive"));
        }
        if self.world.breeding_pair(receipt.first_parent, receipt.second_parent).is_none() {
            return Err(GameAppShellError::frontend("Choose an adult male and an adult female who is not pregnant"));
        }
        Ok(self.world.begin_managed_pregnancy(receipt)?)
    }

    /// Controlled laboratory cross for measuring inheritance and GPU admission.
    /// Player-directed breeding uses begin_managed_pregnancy.
    #[cfg(any(feature = "hot-weight-workbench", feature = "gpu-tests"))]
    pub fn execute_managed_breed(&mut self, receipt: HabitatBreedingReceipt) -> AppResult<OrganismId> {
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
        let child_raw = max_live_id.checked_add(1).ok_or(ContractError::InvalidId)?;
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

    #[cfg(any(feature = "hot-weight-workbench", feature = "gpu-tests"))]
    pub fn apply_managed_breed_receipt(
        &mut self,
        receipt: HabitatBreedingReceipt,
        child_organism_id: OrganismId,
        conception_seed: u64,
    ) -> AppResult<()> {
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
            .map_err(|e| {
                GameAppShellError::frontend(format!(
                    "managed breeding receipt rejected by the live habitat authority: {e}"
                ))
            })?;
        bail_if!(
            receipt != expected
                || receipt.mode != alife_world::HabitatMode::Managed
                || receipt.kind != alife_world::HabitatBreedingKind::Explicit
                || receipt.tick != self.world.tick()
                || receipt.cognition_policy != alife_core::PolicyBackend::NeuralClosedLoopGpu,
            GameAppShellError::frontend("managed breeding receipt is stale or does not match the live authority")
        );
        if self.lineage_library.is_none() || self.lineage_run_id.is_none() {
            return Err(GameAppShellError::frontend("managed breeding requires an attached lineage archive"));
        }

        child_organism_id.validate()?;
        let child_raw = child_organism_id.raw();
        bail_if!(
            self.world.organism_registry().get(child_organism_id).is_some()
                || self.world.organism_entity_ids().into_iter().any(|(id, _)| id == child_organism_id)
                || self.handles.contains_key(&child_raw)
                || self.residents.contains_key(&child_raw)
                || self.archive_birth_manifests.contains_key(&child_raw),
            GameAppShellError::frontend(format!("managed breeding child organism {child_raw} is already present"))
        );

        let current_tick = self.world.tick();
        let mut parents = Vec::with_capacity(2);
        for parent_id in [receipt.first_parent, receipt.second_parent] {
            let record =
                self.world.organism_registry().get(parent_id).cloned().ok_or(ContractError::BrainOwnershipMismatch)?;
            let admission = record.authoritative_admission_at(current_tick)?;
            let resident = self.residents.get(&parent_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
            let handle = self.handles.get(&parent_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
            bail_if!(
                *resident.genome != admission.phenotype.brain_genome
                    || handle.organism_id() != parent_id
                    || handle.phenotype_hash() != resident.phenotype.phenotype_hash(),
                ContractError::BrainOwnershipMismatch.into()
            );
            let object = self
                .world
                .entity(admission.world_entity_id)
                .filter(|o| o.kind == WorldObjectKind::Agent && o.organism_id == Some(parent_id))
                .ok_or(ContractError::BrainOwnershipMismatch)?;
            let appearance =
                self.appearances.get(parent_id, record.genome().id).ok_or(ContractError::BrainOwnershipMismatch)?;
            parents.push((record, object.position, object.social_affinity, appearance));
        }
        let [(first_record, p1, a1, app1), (second_record, p2, a2, app2)] = parents.try_into().expect("two parents");
        let child_genome =
            alife_core::CreatureGenome::reproduce(first_record.genome(), second_record.genome(), conception_seed)?;
        let child_phenotype = child_genome.express()?;
        let child_position = Vec3f::new((p1.x + p2.x) * 0.5, (p1.y + p2.y) * 0.5, (p1.z + p2.z) * 0.5);
        child_position.validate()?;
        let child_affinity = ((a1 + a2) * 0.5).clamp(-1.0, 1.0);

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
        .map_err(|e| GameAppShellError::frontend(format!("managed breeding child record rejected: {e}")))?
        .with_parent_appearances(app1, app2);
        candidate_world.register_organism_record(child_record)?;
        let mut authority = candidate_world.habitat_authority().clone();
        authority.register_creature(child_organism_id, receipt.habitat_id, current_tick).map_err(|e| {
            GameAppShellError::frontend(format!("managed breeding child habitat membership rejected: {e}"))
        })?;
        candidate_world.replace_habitat_authority(authority).map_err(|e| {
            GameAppShellError::frontend(format!("managed breeding child habitat authority rejected: {e}"))
        })?;
        candidate_world.validate_organism_bindings()?;
        validate_candidate_newborn(&candidate_world, child_organism_id)?;
        Self::compile_birth(&candidate_world, self.brain_class, self.sensor_profile, child_organism_id).map_err(
            |e| GameAppShellError::frontend(format!("managed newborn neural dependency cannot be admitted: {e}")),
        )?;

        self.world = candidate_world;
        self.reconcile_population()?;
        Ok(())
    }

    pub fn reconcile_population(&mut self) -> AppResult<()> {
        let live_ids = self.prospective_live_organism_ids();
        let population = live_ids.len();
        validate_sleep_journal_population(population, self.backend.runtime_profile().max_hot_brains)?;
        let resident_set_before = self.handles.keys().copied().collect::<BTreeSet<_>>();
        self.retire_dead_organisms()?;

        let retired = self.handles.keys().copied().filter(|raw| !live_ids.contains(raw)).collect::<Vec<_>>();
        for raw in retired {
            if self.lineage_library.is_some() && !self.archive_retirement_receipts.contains_key(&raw) {
                return Err(GameAppShellError::frontend(format!(
                    "organism {raw} must retire through the archive transaction before despawn"
                )));
            }
            let handle = *self.handles.get(&raw).ok_or(ContractError::BrainOwnershipMismatch)?;
            self.backend.remove_brain(handle)?;
            self.handles.remove(&raw);
            self.residents.remove(&raw);
            self.memories.remove(&raw);
            self.topologies.remove(&raw);
        }

        const RECONCILE_COMPILE_BATCH_SIZE: usize = 8;
        let live_id_list: Vec<u64> = live_ids.into_iter().collect();
        let mut live_cursor = 0usize;
        let mut bindings_validated = false;
        while live_cursor < live_id_list.len() {
            let raw = live_id_list[live_cursor];
            if self.handles.contains_key(&raw) {
                bail_if!(
                    !self.residents.contains_key(&raw)
                        || !self.memories.contains_key(&raw)
                        || self.topologies.get(&raw).is_none_or(|sidecar| sidecar.organism_id().raw() != raw),
                    ContractError::BrainOwnershipMismatch.into()
                );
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
                let record =
                    self.world.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?;
                self.appearances.admit(record)?;
                let (phenotype, resident) = compiled.expect("compile_birth_batch completed earlier resident slot")?;
                let birth_manifest_digest = self.archive_birth_before_gpu_insert(organism_id, &resident)?;
                let linked_record = if let Some(digest) = birth_manifest_digest {
                    if !bindings_validated {
                        self.world.validate_organism_bindings()?;
                        bindings_validated = true;
                    }
                    let mut candidate_record =
                        self.world.organism_registry().get(organism_id).cloned().ok_or(ContractError::InvalidId)?;
                    candidate_record.link_birth_manifest(digest).map_err(|error| match error {
                        alife_world::OrganismRegistryError::InvalidRecord(core) => core,
                        _ => ContractError::InvalidId,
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
                    return Err(ContractError::BrainOwnershipMismatch.into());
                }
                if let Some(candidate_record) = linked_record {
                    if let Err(error) = self.world.replace_organism_record_exact(candidate_record) {
                        if let Err(cleanup_error) = self.backend.remove_brain(handle) {
                            return Err(GameAppShellError::frontend(format!(
                                "birth manifest link failed: {error}; GPU handle cleanup failed: {cleanup_error}"
                            )));
                        }
                        return Err(error.into());
                    }
                }
                if let Some(digest) = birth_manifest_digest {
                    self.archive_birth_manifests.insert(raw, digest);
                }
                self.handles.insert(raw, handle);
                self.residents.insert(raw, resident);
                self.memories.insert(raw, memory);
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
    ) -> AppResult<()> {
        if self.lineage_library.is_some() || self.lineage_run_id.is_some() || !self.archive_birth_manifests.is_empty() {
            return Err(GameAppShellError::frontend("lineage archive is already attached"));
        }
        let mut library = LineageLibrary::open(config)?;
        self.restore_lineage_bindings(&mut library)?;
        self.lineage_library = Some(library);
        self.archive_learned_capture_policy = learned_capture_policy;
        Ok(())
    }

    /// Rebind saved births by digest. A later life can already exist for a
    /// resident when the player returns to an earlier save.
    fn restore_lineage_bindings(&mut self, library: &mut LineageLibrary) -> AppResult<()> {
        let published = self.published_lineage_boundary().ok_or_else(|| {
            GameAppShellError::frontend("lineage archive attachment requires the durable save boundary")
        })?;
        let mut run = None;
        let mut bindings = BTreeMap::new();
        for (&raw, resident) in &self.residents {
            let id = OrganismId(raw);
            let record = self.world.organism_registry().get(id).ok_or(ContractError::BrainOwnershipMismatch)?;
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
            let record = self.world.organism_registry().get(id).ok_or(ContractError::BrainOwnershipMismatch)?;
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
                branch = branch.checked_add(1).ok_or(ContractError::InvalidId)?;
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
    ) -> AppResult<ArchiveRetirementReceipt> {
        organism_id.validate()?;
        if death_reason.trim().is_empty() || death_reason.chars().count() > 160 {
            return Err(ContractError::InvalidId.into());
        }
        let raw = organism_id.raw();
        let existing_receipt = self.archive_retirement_receipts.get(&raw).cloned();
        let Some(record) = self.world.organism_registry().get(organism_id).cloned() else {
            return existing_receipt.ok_or_else(|| GameAppShellError::Core(ContractError::BrainOwnershipMismatch));
        };
        let death_tick = record.lifecycle().death_tick().ok_or(ContractError::InvalidId)?;
        let world_entity_id = record.world_entity_id();
        let object = self.world.entity(world_entity_id).ok_or(ContractError::BrainOwnershipMismatch)?;
        bail_if!(
            object.id != world_entity_id
                || object.kind != WorldObjectKind::Agent
                || object.organism_id != Some(organism_id),
            ContractError::BrainOwnershipMismatch.into()
        );
        let handle = self.handles.get(&raw).copied();
        bail_if!(existing_receipt.is_none() && handle.is_none(), ContractError::BrainOwnershipMismatch.into());

        let receipt = if let Some(receipt) = existing_receipt {
            receipt.validate_contract()?;
            receipt
        } else {
            let birth_manifest_digest = *self.archive_birth_manifests.get(&raw).ok_or_else(|| {
                GameAppShellError::frontend(format!("organism {raw} has no committed genetic archive"))
            })?;
            let archive_root = self
                .lineage_library
                .as_ref()
                .ok_or_else(|| GameAppShellError::frontend("lineage archive is not attached"))?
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
            let resident = self.residents.get(&raw).ok_or(ContractError::BrainOwnershipMismatch)?;
            let mut final_statistics = resident.life_statistics.clone();
            final_statistics.finalize(death_tick, death_reason)?;
            let statistics = serde_json::to_vec(&final_statistics)?;
            let receipt = self
                .lineage_library
                .as_mut()
                .ok_or_else(|| GameAppShellError::frontend("lineage archive is not attached"))?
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
            let birth = self.archive_birth_manifest(organism_id).ok_or(ContractError::InvalidId)?;
            self.world.link_birth_manifest(organism_id, birth)?;
        }
        self.world.link_life_manifest(organism_id, receipt.committed_manifest_digest)?;
        #[cfg(test)]
        if self.forced_retirement_post_receipt_failure {
            return Err(GameAppShellError::frontend("test-forced post-receipt retirement failure"));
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
        self.memories.remove(&raw);
        self.training_sampling_resume.remove(&raw);
        self.topologies.remove(&raw);
        self.retained_learning.remove(&raw);
        self.pending_recovery_sleep_edges.remove(&raw);
        let (final_record, _) = self.world.retire_dead_organism(organism_id)?;
        #[cfg(feature = "hot-weight-workbench")]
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
    pub fn player_lineage_archive(&self) -> Option<(&LineageLibrary, &str)> {
        Some((self.lineage_library.as_ref()?, self.lineage_run_id.as_deref()?))
    }

    pub fn take_presentation_retirements(&mut self) -> Vec<WorldEntityId> {
        std::mem::take(&mut self.presentation_retirements).into_iter().map(WorldEntityId).collect()
    }

    pub fn lineage_archive_manifest_count(&self) -> AppResult<Option<u64>> {
        self.lineage_library.as_ref().map(LineageLibrary::manifest_count).transpose().map_err(Into::into)
    }

    fn archive_birth_before_gpu_insert(
        &mut self,
        organism_id: OrganismId,
        resident: &ResidentCognition,
    ) -> AppResult<Option<Blake3Digest>> {
        if self.lineage_library.is_none() {
            return Ok(None);
        }
        if let Some(existing_digest) = self.archive_birth_manifests.get(&organism_id.raw()) {
            return Ok(Some(*existing_digest));
        }
        let source_run_id = self
            .lineage_run_id
            .as_deref()
            .ok_or_else(|| GameAppShellError::frontend("lineage archive source run id is missing"))?;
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
    ) -> ContractResult<MemorySidecarState> {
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
    ) -> AppResult<(MemorySidecarState, MemoryCompactionReceipt)> {
        let cycle_id = match completed_sleep.consolidation {
            ConsolidationState::Completed { request, .. } if request.cycle_id != 0 => request.cycle_id,
            _ => return Err(ContractError::ConsolidationGenerationMismatch.into()),
        };
        let mut memory = self.memories.get(&organism_id.raw()).cloned().ok_or(ContractError::BrainOwnershipMismatch)?;
        let max_records_after =
            u32::try_from(memory.bank().capacity()).map_err(|_| ContractError::InvalidMemoryQuery)?;
        let prepared = memory.prepare_compaction(cycle_id, max_records_after, 1)?;
        let receipt = memory.commit_compaction(prepared)?;
        Ok((memory, receipt))
    }

    fn retry_retained_learning(&mut self, organism_id: OrganismId, tick: Tick) -> AppResult<bool> {
        let raw = organism_id.raw();
        let Some(recovery) = self.retained_learning.get(&raw) else {
            return Ok(false);
        };
        let recovery_handle = recovery.handle;
        let recovery_pending = recovery.pending;
        let recovery_patch = recovery.sealed_patch.clone();
        let recovery_receptors = recovery.neural_receptors.clone();
        let current_handle = self.handles.get(&raw).copied().ok_or(ContractError::BrainOwnershipMismatch)?;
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
                .and_then(|mut receipts| receipts.pop().ok_or(ContractError::LearningEvidenceMismatch))
        } else {
            Err(ContractError::LearningEvidenceMismatch)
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
    ) -> AppResult<bool> {
        let raw = organism_id.raw();
        let attempts = {
            let recovery = self.retained_learning.get_mut(&raw).ok_or(ContractError::LearningEvidenceMismatch)?;
            recovery.attempts = recovery.attempts.saturating_add(1);
            recovery.last_error = error;
            recovery.attempts
        };
        if attempts >= MAX_RETAINED_LEARNING_RETRIES
            && self.residents.get(&raw).ok_or(ContractError::BrainOwnershipMismatch)?.sleep_scheduler.state().phase
                == SleepPhase::Awake
        {
            self.enter_recovery_sleep(organism_id, tick)?;
        }
        Ok(true)
    }

    pub fn tick(&mut self) -> AppResult<Vec<LiveBrainTickSummary>> {
        Ok(match self.tick_outcome()? {
            GpuLiveTickOutcome::Progressed(summaries) => summaries,
            GpuLiveTickOutcome::NoProgress(_) => Vec::new(),
        })
    }

    pub fn tick_outcome(&mut self) -> AppResult<GpuLiveTickOutcome> {
        self.timed_device_tick(SleepProgress::Device)
    }

    fn timed_device_tick(&mut self, progress: SleepProgress<'_>) -> AppResult<GpuLiveTickOutcome> {
        let started = self.performance_measurement_enabled.then(Instant::now);
        let result = self.tick_with_sleep_progress_outcome(progress);
        self.performance_metrics.tick_calls = self.performance_metrics.tick_calls.saturating_add(1);
        record_optional_elapsed_ns(&mut self.performance_metrics.tick_wall_ns, started);
        result
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub fn live_cognitive_presentation_snapshots(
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

    pub fn request_recovery_sleep(&mut self, organism_id: OrganismId) -> AppResult<SleepTransition> {
        let world_tick = self.world.tick();
        let record = self.world.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?;
        bail_if!(!record.lifecycle().is_alive(), ContractError::InvalidId.into());
        self.enter_recovery_sleep(organism_id, world_tick)
    }

    fn enter_recovery_sleep(&mut self, organism_id: OrganismId, tick: Tick) -> AppResult<SleepTransition> {
        let resident = self.residents.get_mut(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let source = resident.sleep_scheduler.state();
        if source.phase != SleepPhase::Awake {
            return Err(GameAppShellError::frontend(
                "recovery sleep requires an Awake organism; an existing sleep cycle cannot be restarted".to_string(),
            ));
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
    ) -> AppResult<Vec<LiveBrainTickSummary>> {
        Ok(match self.tick_with_sleep_progress_outcome(SleepProgress::External(driver))? {
            GpuLiveTickOutcome::Progressed(summaries) => summaries,
            GpuLiveTickOutcome::NoProgress(_) => Vec::new(),
        })
    }

    fn tick_with_sleep_progress_outcome(&mut self, progress: SleepProgress<'_>) -> AppResult<GpuLiveTickOutcome> {
        self.try_tick_with_sleep_progress(progress).inspect_err(|error| {
            // A terminal gameplay error can stop every subsequent poll even
            // when the persistence worker itself has not reported an error.
            if self.backend.authority().ensure_neural_actions_available().is_err() {
                self.fail_queued_manual_checkpoint(error);
            }
        })
    }

    fn try_tick_with_sleep_progress(&mut self, mut progress: SleepProgress<'_>) -> AppResult<GpuLiveTickOutcome> {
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
        let result = self.tick_with_sleep_progress_staged(&mut progress);
        if result.is_err() {
            #[cfg(feature = "hot-weight-workbench")]
            self.training.terminal_biology.clear();
        }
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
    ) -> AppResult<GpuManualCheckpointRequestDisposition> {
        self.backend.ensure_neural_actions_available()?;
        bail_if!(destination.as_os_str().is_empty(), ContractError::InvalidId.into());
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
                    Err(ContractError::ConsolidationGenerationMismatch.into())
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
        self.exact_checkpoint_coordinator.active_identity().ok_or(ContractError::MissingPhaseData)?;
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
            _ => Err(ContractError::ConsolidationGenerationMismatch.into()),
        }
    }

    pub const fn manual_checkpoint_status(&self) -> &GpuManualCheckpointStatus {
        &self.manual_checkpoint_status
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub fn live_save_authority_view(&self) -> AppResult<LiveRuntimeSaveAuthorityView> {
        let save_id = self.canonical_save_id.clone().ok_or(ContractError::MissingPhaseData)?;
        let mut organism_ids =
            self.world.organism_registry().iter().map(|record| record.organism_id()).collect::<Vec<_>>();
        organism_ids.sort_unstable_by_key(|organism_id| organism_id.raw());
        let resident_ids = self.handles.keys().copied().map(OrganismId).collect::<Vec<_>>();
        bail_if!(organism_ids != resident_ids, ContractError::BrainOwnershipMismatch.into());
        for memory in self.memories.values() {
            bail_if!(memory.profile().profile()? != self.sensor_profile, ContractError::SensorProfileMismatch.into());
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
            additions,
        );
    }

    pub(super) fn retain_live_last_sealed_patches(&mut self) {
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

    pub const fn sealed_patch_count(&self) -> usize {
        self.sealed_patch_count
    }

    pub fn last_sealed_patches(&self) -> &[ExperiencePatch] {
        &self.last_sealed_patches
    }

    /// Engine-neutral world snapshot paired with an explicit GPU checkpoint.
    /// It contains no GPU handles or neural payloads.
    pub fn world_snapshot(&self) -> HeadlessWorld {
        self.world.clone()
    }

    // Both the desktop host and offline training host borrow this view.
    #[cfg_attr(not(any(feature = "bevy-app", feature = "hot-weight-workbench")), allow(dead_code))]
    pub const fn world(&self) -> &HeadlessWorld {
        &self.world
    }

    pub fn world_seed(&self) -> u64 {
        self.world.seed()
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub fn creature_appearance(
        &self,
        organism_id: OrganismId,
        genome_id: alife_core::GenomeId,
        world_entity_id: WorldEntityId,
    ) -> Option<CreatureAppearanceGenome> {
        let record = self.world.organism_registry().get(organism_id)?;
        (record.genome().id == genome_id && record.world_entity_id() == world_entity_id)
            .then(|| self.appearances.get(organism_id, genome_id))
            .flatten()
    }

    pub fn rename_player_creature(
        &mut self,
        id: WorldEntityId,
        name: &str,
    ) -> Result<(), alife_world::RenameAgentError> {
        rename_player_creature_in_world(&mut self.world, id, name)
    }

    pub fn place_player_food(&mut self, position: Vec3f) -> AppResult<PlayerResourcePlacementReceipt> {
        place_food_in_world(&mut self.world, position)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub fn place_player_food_variety(
        &mut self,
        position: Vec3f,
        variety: alife_world::FoodVariety,
    ) -> AppResult<PlayerResourcePlacementReceipt> {
        place_food_variety_in_world(&mut self.world, position, variety)
    }

    pub fn move_player_food(&mut self, source: WorldEntityId, position: Vec3f) -> AppResult<Vec3f> {
        move_food_in_world(&mut self.world, source, position)
    }

    pub fn provide_player_interaction_v1(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: alife_world::PlayerInteractionV1,
    ) -> AppResult<alife_world::PlayerInteractionQueueOutcomeV1> {
        if !kind.is_damaging()
            && self
                .residents
                .get(&organism.raw())
                .is_some_and(|resident| resident.sleep_scheduler.state().phase != SleepPhase::Awake)
        {
            self.world.clone().queue_player_interaction_v1(organism, source, kind)?;
            return Ok(alife_world::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
        }
        Ok(self.world.queue_player_interaction_v1(organism, source, kind)?)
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
    ) -> AppResult<Vec<LiveBrainTickSummary>> {
        let expected = self
            .authorize_structured_education(receipt.organism_id, receipt.habitat_id, receipt.actor)
            .map_err(|e| {
                GameAppShellError::frontend(format!(
                    "structured education receipt rejected by the live habitat authority: {e}"
                ))
            })?;
        if receipt != expected || receipt.tick != self.world.tick() {
            return Err(GameAppShellError::frontend(
                "structured education receipt is stale or does not match the live authority",
            ));
        }
        if !self.residents.contains_key(&receipt.organism_id.raw()) {
            return Err(GameAppShellError::frontend(format!(
                "structured education learner {} is not admitted to live GPU cognition",
                receipt.organism_id.raw()
            )));
        }
        bail_if!(
            self.world
                .sensory_report(receipt.organism_id, receipt.tick)?
                .core_snapshot
                .language_context
                .teacher_channel_marker
                .is_none(),
            GameAppShellError::frontend("structured education requires a grounded teacher perception")
        );
        let summaries = self.tick()?;
        let learner_summary = summaries.iter().find(|s| s.organism_id == receipt.organism_id).ok_or_else(|| {
            GameAppShellError::frontend(format!(
                "structured education learner {} did not receive a live GPU summary",
                receipt.organism_id.raw()
            ))
        })?;
        if !learner_summary.patch_sealed {
            return Err(GameAppShellError::frontend(format!(
                "structured education learner {} did not seal a live experience patch",
                receipt.organism_id.raw()
            )));
        }
        Ok(summaries)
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

    alife_core::slice_getters! {
        last_learning_receipts: &[GpuLearningReceipt],
        last_gpu_authority_receipts: &[GpuAuthorityReceiptV1],
        last_activity_work_receipts: &[BrainWorkReceipt],
        last_memory_recall_receipts: &[MemoryRecallReceipt],
        last_memory_update_receipts: &[MemoryUpdateReceipt],
        last_memory_compaction_receipts: &[MemoryCompactionReceipt],
        last_topology_observations: &[TopologyObservationDisposition],
        last_post_seal_learning_failures: &[PostSealLearningFailure],
    }
    pub const fn evidence_metrics(&self) -> GpuLiveBrainEvidenceMetrics {
        self.last_gpu_metrics
    }
    pub const fn performance_metrics(&self) -> GpuLivePerformanceMetrics {
        self.performance_metrics
    }
    pub const fn hardware_receipt(&self) -> &alife_gpu_backend::GpuHardwareReceipt {
        self.backend.backend().hardware_receipt()
    }
    pub fn live_hardware_receipt(&self) -> alife_gpu_backend::GpuHardwareReceipt {
        self.hardware_receipt().clone()
    }
    #[cfg(feature = "bevy-app")]
    pub fn take_completed_neural_timing_sample(&mut self) -> Option<alife_gpu_backend::GpuNeuralTimingSample> {
        self.backend.take_completed_neural_timing_sample()
    }
    pub fn gpu_compute_priority_gate(&self) -> alife_gpu_backend::GpuComputePriorityGate {
        self.backend.priority_gate()
    }

    pub fn memory_compaction_checkpoint(&self, organism_id: OrganismId) -> Option<MemoryCompactionCheckpoint> {
        self.memories.get(&organism_id.raw()).map(|memory| *memory.compaction_checkpoint())
    }

    pub fn retained_learning_recovery(&self, organism_id: OrganismId) -> Option<RetainedLearningRecoveryStatus> {
        self.retained_learning.get(&organism_id.raw()).map(|r| RetainedLearningRecoveryStatus {
            organism_id,
            sequence_id: r.sealed_patch.header().sequence_id,
            attempts: r.attempts,
            last_error: r.last_error,
        })
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub fn exact_checkpoint_performance_state(&self) -> ExactCheckpointPerformanceState {
        let identity = self.exact_checkpoint_coordinator.active_identity();
        ExactCheckpointPerformanceState {
            transaction_id: identity.map(|id| id.transaction_id),
            checkpoint_tick: identity.map(|id| id.checkpoint_tick.raw()),
            stage: self.exact_checkpoint_coordinator.stage().label(),
            worker_status: self.exact_checkpoint_work.status_label(),
        }
    }

    pub fn set_performance_measurement_enabled(&mut self, enabled: bool) {
        self.performance_measurement_enabled = enabled;
        self.exact_checkpoint_transaction_started_at =
            (enabled && self.exact_checkpoint_coordinator.is_active()).then(Instant::now);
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

    fn compile_birth_batch(
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        organism_ids: &[u64],
    ) -> Vec<Option<CompiledBirthResult>> {
        parallel_try_ordered(organism_ids.len(), |i| {
            Self::compile_birth(world, brain_class, sensor_profile, OrganismId(organism_ids[i]))
        })
    }

    fn compile_birth(
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        sensor_profile: SensorProfile,
        organism_id: OrganismId,
    ) -> AppResult<(alife_core::BrainPhenotype, ResidentCognition)> {
        let record = world.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?;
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

    fn record_gpu_tick_metrics(&mut self, gpu_ticks: &[GpuClosedLoopTick]) -> ContractResult<()> {
        self.last_activity_work_receipts.extend(gpu_ticks.iter().map(|tick| tick.work.clone()));
        let compact_readback_bytes = gpu_ticks
            .iter()
            .try_fold(0_usize, |total, tick| total.checked_add(tick.compact_readback_bytes))
            .ok_or(ContractError::NeuralBackendUnavailable)?;
        let selection_readback_bytes = gpu_ticks
            .len()
            .checked_mul(GPU_CLOSED_LOOP_TICK_READBACK_BYTES)
            .ok_or(ContractError::NeuralBackendUnavailable)?;
        let pending_eligibility_readback_bytes = 0;
        bail_if!(selection_readback_bytes != compact_readback_bytes, ContractError::NeuralBackendUnavailable);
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
            bump(&mut self.performance_metrics.selection_readback_calls, 1);
            bump_usize(&mut self.performance_metrics.selection_readback_bytes, selection_readback_bytes);
        }
        Ok(())
    }

    fn observe_passive_tick(&mut self, tick_before: Tick, tick_after: Tick) -> ContractResult<()> {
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
                .ok_or(ContractError::BrainOwnershipMismatch)?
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

    fn process_selection_batch(
        &mut self,
        rows: impl ExactSizeIterator<Item = (PreparedGpuBrainFrame, GpuClosedLoopTick)>,
    ) -> AppResult<Vec<LiveBrainTickSummary>> {
        let measure = self.performance_measurement_enabled;
        let selection_prepare_started = measure.then(Instant::now);
        let row_vec: Vec<_> = rows.collect();
        let pending: Vec<_> = row_vec.iter().map(|(f, t)| (f.handle, *t.pending_eligibility.identity())).collect();
        let sel_workers =
            preparation_worker_count(row_vec.len(), thread::available_parallelism().map_or(1, usize::from));
        let mut work_slots: Vec<_> = row_vec
            .into_iter()
            .map(|pair| (Some(pair), None::<Result<PreparedLiveSelection, GameAppShellError>>))
            .collect();
        let (residents_ref, hardware_generation) = (&self.residents, self.backend.hardware_receipt().generation);
        cpu_preparation::run_parallel_mut(&mut work_slots, sel_workers, |(pair, out)| {
            let (frame, gpu_tick) = pair.take().expect("selection work item present");
            *out = Some(Self::prepare_selection_core(residents_ref, hardware_generation, frame, gpu_tick));
        });
        let mut prepared = Vec::with_capacity(work_slots.len());
        for (_, out) in work_slots {
            match out.expect("selection prepared") {
                Ok(selection) => prepared.push(selection),
                Err(error) => {
                    self.discard_pending_transactions(&pending);
                    return Err(error);
                }
            }
        }
        record_optional_elapsed_ns(&mut self.performance_metrics.selection_prepare_wall_ns, selection_prepare_started);
        self.last_memory_recall_receipts.extend(prepared.iter().map(|s| s.memory_recall.receipt().clone()));

        let seal_started = measure.then(Instant::now);
        let mut sealed = Vec::with_capacity(prepared.len());
        let seal_result = (|| -> AppResult<()> {
            if prepared.len() >= 4 {
                let mut batch = self.world.begin_registered_motor_batch()?;
                let (sealed_patch_count, cost_policy, schedule_sleep) =
                    (self.sealed_patch_count, self.cognitive_work_cost_policy, self.schedule_sleep);
                type PostMotorSealOutput =
                    (SealedLiveSelection, CognitiveWorkReceipt, f32, BiochemistryState, [u64; 4]);
                struct PostMotorSealInput {
                    selection: PreparedLiveSelection,
                    cognitive_context: CognitiveContextFrame,
                    motor_receipt: alife_world::HeadlessMotorTransactionReceipt,
                    target_state: alife_core::predictive::SemanticStateVector,
                    dispatch_generation: u64,
                    metabolic_turnover: f32,
                    brain_atp_efficiency: f32,
                }
                struct PostMotorSealWorkItem {
                    handle: GpuBrainHandle,
                    resident: ResidentCognition,
                    input: Option<PostMotorSealInput>,
                    output: Option<Result<PostMotorSealOutput, GameAppShellError>>,
                }
                let mut work_items = Vec::with_capacity(prepared.len());
                for mut selection in prepared {
                    let organism_id = selection.handle.organism_id();
                    let social_recognition = selection.memory_recall.recognized_social_emission();
                    let cognitive_context =
                        selection.memory_recall.take_cognitive_context().ok_or(ContractError::MissingPhaseData)?;
                    let resident =
                        self.residents.remove(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
                    if resident.next_sequence != selection.sequence_id.raw() {
                        self.residents.insert(organism_id.raw(), resident);
                        return Err(ContractError::LearningEvidenceMismatch.into());
                    }
                    let (dispatch_generation, neural_emission, object_novelty) = build_motor_inputs(
                        &batch,
                        organism_id,
                        &selection.frame,
                        &selection.decision,
                        social_recognition,
                        &selection.motor_bundle,
                        &cognitive_context,
                    )?;
                    let motor_receipt = batch
                        .apply_with_perceived_novelty_deferred_digest(
                            &selection.motor_bundle,
                            selection.world_entity_id,
                            &neural_emission,
                            selection.frame.sensory().channels.novelty_signal.raw(),
                            &object_novelty,
                        )
                        .map_err(map_motor_error)?;
                    let target_state = grounded_successor_state(
                        &batch,
                        selection.world_entity_id,
                        &motor_receipt.biology_after,
                        selection.frame.sensor_profile(),
                        &resident.predictor,
                    )?;
                    let record =
                        batch.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?;
                    let (metabolic_turnover, brain_atp_efficiency) =
                        (record.phenotype().body.metabolic_turnover, record.phenotype().chemistry.brain_atp_efficiency);
                    let handle = selection.handle;
                    work_items.push(PostMotorSealWorkItem {
                        handle,
                        resident,
                        input: Some(PostMotorSealInput {
                            selection,
                            cognitive_context,
                            motor_receipt,
                            target_state,
                            dispatch_generation,
                            metabolic_turnover,
                            brain_atp_efficiency,
                        }),
                        output: None,
                    });
                }
                let workers =
                    preparation_worker_count(work_items.len(), thread::available_parallelism().map_or(1, usize::from));
                cpu_preparation::run_parallel_mut(&mut work_items, workers, |item| {
                    let organism_id = item.handle.organism_id();
                    item.output = Some((|| -> AppResult<_> {
                        let inp = item.input.take().ok_or(ContractError::MissingPhaseData)?;
                        let sel = inp.selection;
                        let (prediction_target, prediction_view, grounded_prediction_error, cognitive_work) =
                            compute_post_motor_prediction_and_work(
                                organism_id,
                                sel.sequence_id,
                                &sel.frame,
                                &sel.decision,
                                &sel.motor_bundle,
                                sel.memory_recall.receipt(),
                                &sel.work,
                                &sel.v11_work,
                                &inp.cognitive_context,
                                inp.target_state,
                                sel.frozen_prediction,
                                &mut item.resident.predictor,
                            )?;
                        let requested_debit = cost_policy.energy_debit(&cognitive_work)?
                            * inp.metabolic_turnover
                            * (alife_core::ContinuousLocus::midpoint_value(0.52, 0.60) - inp.brain_atp_efficiency)
                                .exp2();
                        let mut biology_after = inp.motor_receipt.biology_after;
                        let applied_debit = biology_after.body.debit_energy_pro_rata(requested_debit)?;
                        biology_after = biology_after.with_prediction_residual_pulse(
                            sel.sequence_id,
                            inp.dispatch_generation,
                            grounded_prediction_error,
                            1.0,
                        )?;
                        let body_digest = alife_world::body_biochemistry_digest_for_runtime(&biology_after)?;
                        let sealed_world = finish_sealed_world_selection(
                            organism_id,
                            &mut item.resident,
                            sel.frame.tick(),
                            sel.sequence_id,
                            sel.outcome_tick,
                            sealed_patch_count,
                            schedule_sleep,
                            inp.motor_receipt,
                            biology_after,
                            grounded_prediction_error,
                            cognitive_work,
                            sel.pre_action,
                            sel.decision,
                            sel.motor_bundle,
                            prediction_target,
                            prediction_view,
                            inp.cognitive_context,
                            Some(sel.cognitive_context_digest),
                        )?;
                        Ok((
                            SealedLiveSelection {
                                handle: item.handle,
                                pending_eligibility: sel.pending_eligibility,
                                summary: sealed_world.summary,
                                patch: sealed_world.patch,
                                neural_receptors: sel.neural_receptors,
                            },
                            cognitive_work,
                            applied_debit,
                            biology_after,
                            body_digest,
                        ))
                    })());
                });
                let mut outputs = Vec::with_capacity(work_items.len());
                for item in work_items {
                    let oid = item.handle.organism_id();
                    self.residents.insert(oid.raw(), item.resident);
                    outputs.push((oid, item.output.expect("post-motor seal completed")));
                }
                for (oid, output) in outputs {
                    let (selection, cw, debit, bio, digest) = output?;
                    batch
                        .commit_precomputed_cognitive_work_and_prediction_pulse(oid, cw, debit, bio, digest)
                        .map_err(|e| GameAppShellError::frontend(e.to_string()))?;
                    sealed.push(selection);
                }
                return Ok(());
            }
            let mut world = if prepared.len() > 1 {
                MotorSealWorld::Batch(self.world.begin_registered_motor_batch()?)
            } else {
                MotorSealWorld::Single(&mut self.world)
            };
            for mut s in prepared {
                let social_recognition = s.memory_recall.recognized_social_emission();
                let cognitive_context =
                    s.memory_recall.take_cognitive_context().ok_or(ContractError::MissingPhaseData)?;
                let res = seal_selection_in_world(
                    &mut world,
                    &mut self.residents,
                    self.sealed_patch_count,
                    self.cognitive_work_cost_policy,
                    self.schedule_sleep,
                    PreparedSealInput {
                        organism_id: s.handle.organism_id(),
                        world_entity_id: s.world_entity_id,
                        frame: s.frame,
                        memory: s.memory_recall.receipt().clone(),
                        social_recognition,
                        sequence_id: s.sequence_id,
                        outcome_tick: s.outcome_tick,
                        cognitive_context,
                        cognitive_context_digest: Some(s.cognitive_context_digest),
                        work: s.work,
                        v11_work: s.v11_work,
                        pre_action: s.pre_action,
                        decision: s.decision,
                        motor_bundle: s.motor_bundle,
                        frozen_prediction: s.frozen_prediction,
                    },
                )?;
                sealed.push(SealedLiveSelection {
                    handle: s.handle,
                    pending_eligibility: s.pending_eligibility,
                    summary: res.summary,
                    patch: res.patch,
                    neural_receptors: s.neural_receptors,
                });
            }
            Ok(())
        })();
        if let Err(error) = seal_result {
            self.discard_pending_transactions(&pending);
            return Err(error);
        }
        record_optional_elapsed_ns(&mut self.performance_metrics.seal_world_body_biochemistry_wall_ns, seal_started);
        let commit_started = measure.then(Instant::now);
        let result = self.commit_sealed_batch(sealed);
        record_optional_elapsed_ns(&mut self.performance_metrics.sealed_commit_total_wall_ns, commit_started);
        result
    }

    fn prepare_selection_core(
        residents: &BTreeMap<u64, ResidentCognition>,
        hardware_generation: u64,
        prepared: PreparedGpuBrainFrame,
        gpu_tick: GpuClosedLoopTick,
    ) -> AppResult<PreparedLiveSelection> {
        let PreparedGpuBrainFrame { handle, world_entity_id, frame, memory_recall, neural_receptors, receptor_effects } =
            prepared;
        let memory_binding = gpu_tick.memory_context_binding.ok_or(ContractError::InvalidDecisionEvidence)?;
        bail_if!(
            gpu_tick.handle != handle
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
                || receptor_effects.source_tick != frame.tick(),
            ContractError::InvalidDecisionEvidence.into()
        );
        memory_recall.validate_for_frame(&frame)?;
        memory_recall.cognitive_context().ok_or(ContractError::MissingPhaseData)?;
        let cognitive_context_digest = memory_recall.cognitive_context_digest()?;
        let organism_id = handle.organism_id();
        let resident = residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let sequence_id = ExperienceSequenceId(resident.next_sequence);
        sequence_id.validate()?;
        let candidate = *frame
            .candidates()
            .get(usize::from(gpu_tick.selection.candidate_index))
            .ok_or(ContractError::InvalidDecisionEvidence)?;
        let pending_identity = gpu_tick.pending_eligibility.identity();
        bail_if!(
            pending_identity.handle_generation() != handle.generation()
                || pending_identity.phenotype_hash() != handle.phenotype_hash()
                || pending_identity.dispatch_generation() != gpu_tick.dispatch_generation
                || pending_identity.originating_tick() != frame.tick()
                || pending_identity.frame_digest() != frame.frame_digest()
                || pending_identity.active_activation_side() != gpu_tick.active_activation_side
                || pending_identity.candidate_index() != gpu_tick.selection.candidate_index
                || pending_identity.action_id() != candidate.action_id
                || pending_identity.action_family() != candidate.family
                || pending_identity.candidate_feature_digest() != candidate.feature_digest()?,
            ContractError::InvalidDecisionEvidence.into()
        );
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
        let resident = residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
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

    fn bind_learning_development(&mut self, handle: GpuBrainHandle, update_tick: Tick) -> ContractResult<()> {
        let raw = handle.organism_id().raw();
        let record =
            self.world.organism_registry().get(handle.organism_id()).ok_or(ContractError::BrainOwnershipMismatch)?;
        let development = learning_development_at(record, update_tick)?;
        let resident = self.residents.get(&raw).ok_or(ContractError::BrainOwnershipMismatch)?;
        self.backend.set_developmental_plasticity(
            handle,
            &development,
            resident.compiler_inputs.genome().plasticity_parameters(),
        )
    }

    fn commit_sealed_batch(&mut self, mut sealed: Vec<SealedLiveSelection>) -> AppResult<Vec<LiveBrainTickSummary>> {
        if sealed.is_empty() {
            return Ok(Vec::new());
        }
        let learning_batch: Vec<_> = sealed.iter().map(|s| (s.handle, &s.patch, &s.neural_receptors)).collect();
        let audited = self.uses_audited_cognition();
        let measure = self.performance_measurement_enabled;
        let sidecar_workers = if sealed.len() >= 4
            && sealed.windows(2).all(|p| p[0].handle.organism_id().raw() < p[1].handle.organism_id().raw())
        {
            preparation_worker_count(sealed.len(), thread::available_parallelism().map_or(1, usize::from))
        } else {
            1
        };
        let learning_started = measure.then(Instant::now);
        let submit_before = measure.then(|| self.backend.learning_submit_wall_ns());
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
                let last_memory_update_receipts = &mut self.last_memory_update_receipts;
                let last_topology_observations = &mut self.last_topology_observations;
                let performance_metrics = &mut self.performance_metrics;
                backend.apply_sealed_outcome_batch_runtime_with_overlap(&learning_batch, || {
                    sidecar_outcomes = Some(observe_sidecars_batch(
                        residents,
                        memories,
                        topologies,
                        last_memory_update_receipts,
                        last_topology_observations,
                        performance_metrics,
                        audited,
                        measure,
                        true,
                        &sealed,
                        sidecar_workers,
                    ));
                })
            }
            Err(error) => Err(error),
        };
        bump(&mut self.performance_metrics.learning_batches, 1);
        bump_usize(&mut self.performance_metrics.learning_rows, learning_batch.len());
        record_optional_elapsed_ns(&mut self.performance_metrics.learning_transaction_wall_ns, learning_started);
        if let Some(before) = submit_before {
            bump(
                &mut self.performance_metrics.learning_submit_wall_ns,
                self.backend.learning_submit_wall_ns().saturating_sub(before),
            );
        }
        let learning = match learning_result {
            Ok(receipts) if receipts.len() == sealed.len() => {
                self.post_irreversible_gpu_commit_fail_stop_armed = true;
                Some(receipts)
            }
            Ok(_) => {
                self.post_irreversible_gpu_commit_fail_stop_armed = true;
                self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                return Err(ContractError::LearningEvidenceMismatch.into());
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
            bump(&mut self.performance_metrics.learning_readback_calls, 1);
            bump_usize(&mut self.performance_metrics.learning_readback_bytes, learning_readback);
        }

        let (memory_updates, topology_updates) = sidecar_outcomes.unwrap_or_else(|| {
            observe_sidecars_batch(
                &mut self.residents,
                &mut self.memories,
                &mut self.topologies,
                &mut self.last_memory_update_receipts,
                &mut self.last_topology_observations,
                &mut self.performance_metrics,
                audited,
                measure,
                false,
                &sealed,
                sidecar_workers,
            )
        });

        let cognitive_authority_seal_started = measure.then(Instant::now);
        let mut authority_receipts = Vec::with_capacity(sealed.len());
        for (index, selection) in sealed.iter().enumerate() {
            let organism_id = selection.handle.organism_id();
            let hash_started = measure.then(Instant::now);
            let lr = learning.as_ref().and_then(|receipts| receipts.get(index));
            let authority_receipt = if audited {
                self.backend.authority_receipt_for_sealed_outcome(
                    selection.handle,
                    &selection.pending_eligibility,
                    lr,
                    &selection.patch,
                )?
            } else {
                self.backend.authority_receipt_for_sealed_outcome_runtime(
                    selection.handle,
                    &selection.pending_eligibility,
                    lr,
                    &selection.patch,
                )?
            };
            authority_receipt.validate()?;
            let topology_digest = self
                .topologies
                .get(&organism_id.raw())
                .ok_or(ContractError::BrainOwnershipMismatch)?
                .diagnostics()
                .canonical_digest;
            let mut brain_authority = CanonicalDigestBuilder::new(b"alife.live-brain-authority.v4");
            for word in authority_receipt.receipt_digest().into_iter().chain(topology_digest) {
                brain_authority.write_u64(word);
            }
            let brain_digest = brain_authority.finish256();
            authority_receipts.push(authority_receipt);
            self.performance_metrics.state_reference_hash_calls =
                self.performance_metrics.state_reference_hash_calls.saturating_add(1);
            record_optional_elapsed_ns(&mut self.performance_metrics.state_reference_hash_wall_ns, hash_started);
            let memory = self.memories.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
            let memory_digest = if audited {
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
            selection.summary.learning_updates = u32::from(learning_committed);
            selection.summary.memory_updates = u32::from(memory_updates[index]);
            selection.summary.topology_updates = u32::from(topology_updates[index]);
            if !learning_committed {
                selection.summary.status = BrainTickStatus::RecoverableActionFailure;
            }
            selection.summary.causal_stages.extend([
                LiveBrainCausalStage::ApplyLearning,
                LiveBrainCausalStage::ObserveMemory,
                LiveBrainCausalStage::ObserveTopology,
                LiveBrainCausalStage::UpdateLogs,
            ]);
            summaries.push(selection.summary.clone());
        }
        if let Some(learning) = learning {
            self.last_learning_receipts.extend(learning);
        }
        let committed_patches: Vec<_> = sealed.into_iter().map(|s| s.patch).collect();
        self.sealed_patch_count = self
            .sealed_patch_count
            .checked_add(committed_patches.len())
            .ok_or(ContractError::InvalidDecisionEvidence)?;
        if self.retain_sealed_patch_history {
            self.sealed_patches.extend(committed_patches.iter().cloned());
            self.sealed_patch_counts = None;
        } else if learning_committed {
            self.retain_bounded_replay_patches(&committed_patches);
        }
        let mut last_idx: BTreeMap<_, _> =
            self.last_sealed_patches.iter().enumerate().map(|(i, p)| (p.header().organism_id.raw(), i)).collect();
        for patch in committed_patches {
            let raw = patch.header().organism_id.raw();
            if let Some(&i) = last_idx.get(&raw) {
                self.last_sealed_patches[i] = patch;
            } else {
                last_idx.insert(raw, self.last_sealed_patches.len());
                self.last_sealed_patches.push(patch);
            }
        }
        Ok(summaries)
    }

    fn discard_pending_transactions(&mut self, pending: &[(GpuBrainHandle, PendingEligibilityIdentity)]) {
        for (handle, identity) in pending {
            let _ = self.backend.discard_pending_eligibility(*handle, identity);
        }
    }

    #[cfg(feature = "gpu-tests")]
    fn evidence_handle(&self, organism_id: OrganismId) -> ContractResult<GpuBrainHandle> {
        self.handles.get(&organism_id.raw()).copied().ok_or(ContractError::BrainOwnershipMismatch)
    }

    pub fn evidence_set_homeostasis(
        &mut self,
        organism_id: OrganismId,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<()> {
        homeostasis.validate_contract()?;
        bail_if!(homeostasis.tick != self.world.tick(), ContractError::NonMonotonicTick);
        let resident = self.residents.get_mut(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?;
        self.world.apply_homeostasis_for_evidence(organism_id, homeostasis)?;
        resident.homeostasis = homeostasis;
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn world_tick_for_test(&self) -> Tick {
        self.world.tick()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn completed_dispatch_count_for_test(&self) -> u64 {
        self.backend.completed_dispatch_count()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn sleep_state_for_test(&self, organism_id: OrganismId) -> ContractResult<SleepState> {
        Ok(self.residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?.sleep_scheduler.state())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn set_homeostasis_for_test(
        &mut self,
        organism_id: OrganismId,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<()> {
        self.evidence_set_homeostasis(organism_id, homeostasis)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn homeostasis_for_test(&self, organism_id: OrganismId) -> ContractResult<HomeostaticSnapshot> {
        Ok(self.residents.get(&organism_id.raw()).ok_or(ContractError::BrainOwnershipMismatch)?.homeostasis)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn learning_state_for_test(
        &mut self,
        organism_id: OrganismId,
    ) -> ContractResult<alife_gpu_backend::GpuLearningStateSnapshot> {
        let h = self.evidence_handle(organism_id)?;
        self.backend.learning_state_snapshot_for_test(h)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_device_lost_after_next_submit_for_test(&mut self) {
        self.backend.force_device_lost_after_next_submit_for_test();
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_failed_for_test(&self) -> bool {
        self.exact_checkpoint_coordinator.stage() == ExactPopulationCheckpointStageV1::Failed
            && !matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn request_exact_checkpoint_for_test(&mut self) -> AppResult<()> {
        self.request_exact_population_checkpoint()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn poll_exact_checkpoint_for_test(&mut self) -> AppResult<()> {
        self.poll_exact_population_checkpoint()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn poll_persistence_for_shutdown_for_test(&mut self) -> AppResult<()> {
        self.poll_persistence_for_shutdown()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn persistence_idle_for_shutdown_for_test(&self) -> bool {
        self.persistence_idle_for_shutdown()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_active_tick_for_test(&self) -> Option<Tick> {
        self.exact_checkpoint_coordinator.active_identity().map(|id| id.checkpoint_tick)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_checkpoint_state_for_test(&self) -> (String, &'static str) {
        (format!("{:?}", self.exact_checkpoint_coordinator.stage()), self.exact_checkpoint_work.variant_name())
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
            .filter_map(|c| {
                let b = c.gpu_brain.as_ref()?;
                (matches!(b.sleep.consolidation, ConsolidationState::Completed { .. })
                    && self.residents.get(&c.organism_id.raw()).is_some_and(|r| r.sleep_scheduler.state() == b.sleep))
                .then_some(c.organism_id)
            })
            .collect()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn exact_population_capture_metrics_for_test(&self) -> GpuExactPopulationCaptureMetricsV1 {
        self.backend.backend().exact_population_capture_metrics()
    }

    #[cfg(feature = "gpu-tests")]
    pub fn restored_clone_from_durability_for_test(&self) -> AppResult<Self> {
        let d = self.checkpoint_durability.as_ref().ok_or(ContractError::MissingPhaseData)?;
        Self::restore_loaded_save(
            self.new_staging_like_live()?,
            d.durable_manifest.clone(),
            d.published.clone(),
            self.deterministic_seed,
            self.brain_class,
        )
    }

    #[cfg(feature = "gpu-tests")]
    pub fn active_fast_weights_for_test(&mut self, organism_id: OrganismId) -> ContractResult<Vec<f32>> {
        let h = self.evidence_handle(organism_id)?;
        self.backend.read_active_fast_weights_for_test(h)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn active_lifetime_weights_for_test(&mut self, organism_id: OrganismId) -> ContractResult<Vec<f32>> {
        let h = self.evidence_handle(organism_id)?;
        self.backend.read_active_lifetime_weights_for_test(h)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn sleep_replay_for_test(&mut self, organism_id: OrganismId) -> ContractResult<alife_core::BoundedReplayBatch> {
        let h = self.evidence_handle(organism_id)?;
        self.backend.build_sleep_replay_batch(h)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_learning_rejections_for_test(&mut self, rejection_count: u8) {
        self.backend.force_learning_rejections_for_test(rejection_count);
    }

    #[cfg(all(test, feature = "gpu-tests"))]
    pub fn handle_for(&self, organism_id: OrganismId) -> Option<GpuBrainHandle> {
        self.handles.get(&organism_id.raw()).copied()
    }

    #[cfg(any(
        all(test, any(feature = "gpu-tests", feature = "production-voxel-frontend")),
        feature = "hot-weight-workbench"
    ))]
    pub fn world_mut(&mut self) -> &mut HeadlessWorld {
        &mut self.world
    }
}

macro_rules! delegate_world {
    (
        $(
            $(#[$meta:meta])*
            pub fn $name:ident(&mut self $(, $arg:ident : $ty:ty )*) $(-> $ret:ty)? => $mode:ident $call:ident;
        )*
    ) => {
        impl GpuLiveBrainRuntime {
            $(
                $(#[$meta])*
                pub fn $name(&mut self $(, $arg : $ty )*) $(-> $ret)? {
                    delegate_world!(@$mode self.world.$call($($arg),*))
                }
            )*
        }
    };
    (@raw $expr:expr) => { $expr };
    (@ok $expr:expr) => { Ok($expr?) };
}

delegate_world! {
    #[cfg(feature = "bevy-app")]
    pub fn set_island_hatch_limit(&mut self, limit: u8) => raw set_island_hatch_limit;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn seed_clay_forms(&mut self, forms: &[Arc<ferracotta_core::CreatureBlueprint>]) => raw seed_clay_forms;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn shape_island(&mut self, action: alife_world::Shape) -> Result<Arc<alife_world::Village>, &'static str> => raw shape_island;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn restore_village(&mut self, design: Arc<alife_world::Village>) -> Result<(), &'static str> => raw restore_village;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn advance_shaping(&mut self, seconds: f32, held: Option<u64>, growth: Option<([f32; 2], f32)>) -> Result<(), ContractError> => raw advance_shaping;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn set_studio_drafts(&mut self, forms: Vec<Arc<ferracotta_core::CreatureBlueprint>>) => raw set_studio_drafts;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn reserve_clay_ball(&mut self, id: Option<WorldEntityId>) -> bool => raw reserve_clay_ball;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn dock_held_clay(&mut self, id: WorldEntityId, piece: u64) -> bool => raw dock_held_clay;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn load_station_ball(&mut self, id: WorldEntityId, piece_id: u64) -> bool => raw load_station_ball;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn create_studio_ball(&mut self, piece_id: u64, form: Arc<ferracotta_core::CreatureBlueprint>) -> Result<WorldEntityId, ContractError> => raw create_studio_ball;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn fire_clay_ball(&mut self, ball: WorldEntityId) -> Result<bool, ContractError> => raw fire_clay_ball;
    #[cfg(feature = "production-voxel-frontend")]
    pub fn accept_clay_form(&mut self, ball: WorldEntityId, form: ferracotta_core::CreatureBlueprint) -> Result<(), ContractError> => raw accept_clay_form;
    pub fn tend_player_orchard(&mut self, tile: alife_world::VoxelTileCoord) -> Result<alife_world::orchard::OrchardReceipt, GameAppShellError> => ok tend_orchard;
    pub fn reseat_player_orchard_planter(&mut self, source: alife_world::orchard::OrchardBed, to: alife_world::VoxelTileCoord) -> Result<alife_world::orchard::OrchardBed, GameAppShellError> => ok reseat_orchard_planter;
    pub fn offer_orchard_fruit(&mut self, recipient: WorldEntityId, tile: alife_world::VoxelTileCoord) -> Result<WorldEntityId, GameAppShellError> => ok offer_orchard_fruit;
    pub fn roll_player_toy(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> => ok roll_player_toy;
    pub fn nudge_player_ball(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> => ok nudge_player_ball;
    pub fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool => raw lead_by_hand;
    pub fn stop_leading(&mut self) => raw stop_leading;
    pub fn begin_player_hold(&mut self, source: WorldEntityId) -> Result<Vec3f, GameAppShellError> => ok begin_player_hold;
    pub fn move_player_hold(&mut self, ground: Vec3f) -> Result<Vec3f, GameAppShellError> => ok move_player_hold;
    pub fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, GameAppShellError> => ok release_player_hold;
    pub fn store_held_item(&mut self, id: WorldEntityId) -> Result<(), GameAppShellError> => ok store_held_item;
    pub fn take_stored_item(&mut self, id: WorldEntityId, ground: Option<Vec3f>) -> Result<(), GameAppShellError> => ok take_stored_item;
    pub fn offer_player_play(&mut self, organism: OrganismId) -> Result<WorldEntityId, GameAppShellError> => ok offer_player_play;
    #[cfg(feature = "bevy-app")]
    pub fn replace_habitat_authority(&mut self, authority: alife_world::HabitatAuthority) -> Result<(), alife_world::HabitatAuthorityError> => raw replace_habitat_authority;
    pub fn emit_player_tokens(&mut self, addressee: Option<OrganismId>, source_position: Vec3f, tokens: Vec<alife_core::LanguageTokenId>) -> Result<alife_world::AudibleUtterance, GameAppShellError> => ok emit_player_tokens;
}

fn validate_candidate_newborn(world: &HeadlessWorld, organism_id: OrganismId) -> AppResult<WorldEntityId> {
    let record = world.organism_registry().get(organism_id).ok_or(ContractError::BrainOwnershipMismatch)?;
    bail_if!(record.organism_id() != organism_id, ContractError::BrainOwnershipMismatch.into());
    let world_entity_id = record.world_entity_id();
    let object = world.entity(world_entity_id).ok_or(ContractError::BrainOwnershipMismatch)?;
    if object.id != world_entity_id || object.kind != WorldObjectKind::Agent || object.organism_id != Some(organism_id)
    {
        return Err(ContractError::BrainOwnershipMismatch.into());
    }
    Ok(world_entity_id)
}

fn checkpoint_creature_save_state(
    appearance: CreatureAppearanceGenome,
    record: &WorldOrganismRecord,
    brain_class: BrainScaleTier,
) -> AppResult<CreatureSaveState> {
    if record.genome().foundation.brain_class_id != brain_class.default_class_id() {
        return Err(GameAppShellError::frontend("live organism genome class differs from GPU runtime class"));
    }
    Ok(CreatureSaveState::from_record(record, brain_class, appearance))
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

pub use alife_runtime::canonical_preparation::foundation_construction_development;

pub fn compile_gpu_components_from_genome(
    genome: BrainGenome,
    development: DevelopmentState,
    sensor_profile: SensorProfile,
) -> ContractResult<(alife_core::BrainPhenotype, PhenotypeCompilerInputs)> {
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
        _ => return Err(ContractError::UnsupportedProductionBrainClass),
    };
    if capacity.id() == BrainCapacityClass::N512_ID {
        let verified_phenotype = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)?;
        bail_if!(verified_phenotype != phenotype, ContractError::PhenotypeCompile);
    }
    Ok((phenotype, compiler_inputs))
}

// Only low-level compiler and legacy migration probes use a standalone scaffold.
#[cfg(any(test, feature = "gpu-tests"))]
pub fn compile_gpu_birth_components(
    deterministic_seed: u64,
    brain_class: BrainScaleTier,
    organism_id: OrganismId,
    tick: Tick,
    sensor_profile: SensorProfile,
) -> ContractResult<(alife_core::BrainPhenotype, BrainGenome, DevelopmentState)> {
    bail_if!(deterministic_seed == 0, ContractError::PhenotypeCompile);
    organism_id.validate()?;
    let capacity = BrainCapacityClass::production_for_id(brain_class.default_class_id())?;
    let (birth_seed, maturation) = match capacity.id() {
        BrainCapacityClass::N512_ID => (alife_core::LEGACY_NANO512_V1_COORDINATE_SEED, 1.0),
        BrainCapacityClass::N1024_ID | BrainCapacityClass::N2048_ID => {
            (deterministic_seed ^ organism_id.raw().rotate_left(17), 0.35)
        }
        _ => return Err(ContractError::UnsupportedProductionBrainClass),
    };
    let genome = BrainGenome::scaffold(birth_seed, capacity.id());
    let development = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(maturation)?);
    let (phenotype, _) = compile_gpu_components_from_genome(genome.clone(), development.clone(), sensor_profile)?;
    Ok((phenotype, genome, development))
}

fn validate_player_resource_position(world: &HeadlessWorld, position: Vec3f) -> ContractResult<()> {
    let request = PlayerResourcePlacementRequest::new(position);
    request.validate()?;
    // Terrain worlds are Y-up; only legacy flat worlds require Z = 0.
    // Ground height and terrain bounds remain owned by world insertion below.
    if position.x.abs() > 512.0 || position.y.abs() > 512.0 || position.z.abs() > 512.0 {
        return Err(ContractError::ScalarOutOfRange);
    }
    alife_core::reject_if(world.terrain().is_none() && position.z != 0.0, ContractError::ScalarOutOfRange)
}

fn move_food_in_world(world: &mut HeadlessWorld, source: WorldEntityId, position: Vec3f) -> AppResult<Vec3f> {
    validate_player_resource_position(world, position)?;
    world
        .entity(source)
        .filter(|object| object.kind == WorldObjectKind::Food && !object.consumed && object.carried_by.is_none())
        .ok_or(ContractError::InvalidId)?;
    // Moving food cannot change an organism binding. Validate first, since moving
    // the object back would change its velocity and pressure gate state.
    world.validate_organism_bindings()?;
    world.editor_move_object(source, position)?;
    Ok(world.entity(source).ok_or(ContractError::InvalidId)?.position)
}

pub fn rename_player_creature_in_world(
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

fn place_food_in_world(world: &mut HeadlessWorld, position: Vec3f) -> AppResult<PlayerResourcePlacementReceipt> {
    let variety = alife_world::FoodVariety::from_seed(world.seed().wrapping_add(world.object_count() as u64));
    place_food_variety_in_world(world, position, variety)
}

fn place_food_variety_in_world(
    world: &mut HeadlessWorld,
    position: Vec3f,
    variety: alife_world::FoodVariety,
) -> AppResult<PlayerResourcePlacementReceipt> {
    validate_player_resource_position(world, position)?;
    // Removing a partially created object cannot rewind identity counters.
    // Publish only after both the recipe and receipt are complete.
    let mut staged = world.clone();
    let world_entity_id = staged.spawn_player_food(position, variety)?;
    staged.validate_organism_bindings()?;
    let placed = staged.entity(world_entity_id).ok_or(ContractError::InvalidId)?;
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

    #[cfg(feature = "gpu-tests")]
    use std::fs;

    use super::*;
    #[cfg(feature = "gpu-tests")]
    use alife_archive::{LineageLibrary, LineageLibraryConfig};
    #[cfg(feature = "gpu-tests")]
    use alife_core::{
        BrainCapacityClass, FoundationGeneticIdentity, FoundationWeightAsset, NormalizedScalar, OrganismId,
        PreActionBrainEvidence, SensorProfile, Tick, Vec3f,
    };
    #[cfg(feature = "gpu-tests")]
    use alife_world::{
        persistence::AssetManifest, HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand, WorldOrganismRecord,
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
        register_test_organism(&mut world, organism_id, SensorProfile::GroundedObjectSlotsV1, 9_308);
        let mut runtime = GpuLiveBrainRuntime::new(
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap(),
            world,
            seed,
            BrainScaleTier::Nano512,
        )
        .unwrap();
        let birth_record = runtime.world.organism_registry().get(organism_id).unwrap().clone();
        let birth_resident = &runtime.residents[&organism_id.raw()];
        assert_eq!(*birth_resident.genome, birth_record.phenotype().brain_genome);
        assert_eq!(
            PhenotypeCompiler::compile_validated(&birth_resident.compiler_inputs, &BrainCapacityClass::n512()).unwrap(),
            *birth_resident.phenotype
        );
        runtime.reconcile_population().unwrap();
        let summaries = runtime.tick().unwrap();
        assert_eq!(summaries.len(), 1);
        assert!(summaries[0].patch_sealed && summaries[0].learning_updates == 1);

        let asset_root = unique_temp_dir("v11-admission");
        fs::create_dir_all(&asset_root).unwrap();
        let store = GpuCheckpointAssetStore::new(asset_root.clone()).unwrap();
        let write = runtime.checkpoint_brain(organism_id, &store).unwrap();
        let mut manifest = AssetManifest::empty();
        merge_gpu_checkpoint_manifest_entries(&mut manifest, write.manifest_entries).unwrap();
        let mut restored = GpuLiveBrainRuntime::restore_with_checkpoints(
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap(),
            runtime.world_snapshot(),
            seed,
            BrainScaleTier::Nano512,
            &store,
            &manifest,
            std::slice::from_ref(&write.save_state),
        )
        .unwrap();
        assert_eq!(restored.residents[&1].phenotype, runtime.residents[&1].phenotype);

        let rec = restored.world.organism_registry().get(organism_id).unwrap().clone();
        let mut bio = *rec.biochemistry();
        bio.homeostasis.drives.fatigue = 0.99;
        bio.homeostasis.hormones.sleep_pressure = 0.99;
        bio.homeostasis =
            HomeostaticSnapshot::new(bio.homeostasis.tick, bio.homeostasis.drives, bio.homeostasis.hormones).unwrap();
        let sleepy = WorldOrganismRecord::new(
            organism_id,
            rec.world_entity_id(),
            rec.genome().clone(),
            rec.phenotype().clone(),
            bio,
            rec.birth_tick(),
        )
        .unwrap();
        restored.world_mut().replace_organism_registry_exact([sleepy]).unwrap();
        let tick_before = restored.world.tick();
        let sleep_summaries = restored.tick_with_sleep_driver(&mut NoProgressSleepDriver).unwrap();
        assert_eq!(sleep_summaries[0].status, BrainTickStatus::SafeIdle);
        assert!(!sleep_summaries[0].patch_sealed);
        assert_eq!(restored.world.tick(), Tick::new(tick_before.raw() + 1));
        assert_eq!(
            restored.residents[&1].homeostasis,
            restored.world.organism_registry().get(organism_id).unwrap().biochemistry().homeostasis
        );
        let _ = fs::remove_dir_all(asset_root);
    }

    #[cfg(feature = "gpu-tests")]
    struct NoProgressSleepDriver;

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
        ) -> Result<Option<alife_core::ConsolidationDriverEvent>, alife_core::ContractError> {
            Ok(None)
        }
    }

    #[cfg(feature = "gpu-tests")]
    fn register_test_organism(world: &mut HeadlessWorld, organism_id: OrganismId, profile: SensorProfile, seed: u64) {
        let entity_id = world.organism_entity_ids().into_iter().find(|(id, _)| *id == organism_id).unwrap().1;
        let asset = FoundationWeightAsset::builtin_nano512_v1(profile).unwrap();
        let m = asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            m.foundation_id().raw(),
            m.foundation_version().raw() as u16,
            m.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(seed, foundation).unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(organism_id, entity_id, genome, phenotype, biology, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }

    #[cfg(feature = "gpu-tests")]
    fn unique_temp_dir(label: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("alife-{label}-{}-{nonce}", std::process::id()))
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn gpu_tick_executes_and_seals_neural_evidence_before_world_advance() {
        let mut world = HeadlessScenarioBuilder::new(92)
            .agent("agent", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        register_test_organism(&mut world, OrganismId(1), SensorProfile::GroundedObjectSlotsV1, 9_308);
        let mut runtime = GpuLiveBrainRuntime::new(
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap(),
            world,
            92,
            BrainScaleTier::Nano512,
        )
        .unwrap();
        let handle = runtime.handle_for(OrganismId(1)).unwrap();
        let summaries = runtime.tick().unwrap();
        assert!(summaries[0].patch_sealed && runtime.backend.completed_dispatch_count() == 1);
        assert_eq!(runtime.world.tick(), Tick::new(1));
        assert_eq!(runtime.backend.pending_eligibility(handle).unwrap(), None);
        let metrics = runtime.evidence_metrics();
        assert_eq!(metrics.selection_readback_bytes, GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        assert_eq!(metrics.learning_readback_bytes, GPU_FAST_PLASTICITY_COMMIT_BYTES);
        assert!(matches!(
            runtime.sealed_patches()[0].pre_action().brain_evidence,
            PreActionBrainEvidence::NeuralClosedLoopGpu { .. }
        ));
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn archived_death_commits_before_gpu_scrub_and_world_despawn() {
        let organism_id = OrganismId(1);
        let sensor_profile = SensorProfile::GroundedObjectSlotsV1;
        let root = unique_temp_dir("alife-gpu-retirement");
        let config = LineageLibraryConfig::profile_default(&root);
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU");
        let mut world = HeadlessScenarioBuilder::new(96)
            .agent("archived", organism_id, Vec3f::ZERO)
            .hazard("terminal", Vec3f::new(0.1, 0.0, 0.0), 1_000.0)
            .build()
            .unwrap();
        let world_entity_id = world.entity_id("archived").unwrap();
        register_test_organism(&mut world, organism_id, sensor_profile, 0xE10_42C1);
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
        #[cfg(feature = "hot-weight-workbench")]
        assert_eq!(runtime.foundation_terminal_biology(organism_id), Some(*final_record.biochemistry()));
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

        assert_eq!(runtime.retire_organism(organism_id, "test-death").unwrap(), receipt);
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(2));
        assert_eq!(runtime.retirement_backend_removal_count, 1);
        assert!(runtime.take_presentation_retirements().is_empty());
        assert!(runtime.world.organism_entity_ids().is_empty());
        drop(runtime);

        let library = LineageLibrary::open(config).unwrap();
        let final_manifest = library.load_manifest(receipt.committed_manifest_digest).unwrap();
        assert_eq!(final_manifest.previous_manifest_digest, Some(birth));
        assert_eq!(library.load_life_statistics(&final_manifest).unwrap().death_tick(), Some(death_tick));
        assert!(matches!(
            final_manifest.life.as_ref().unwrap().checkpoint,
            alife_core::ArchiveCheckpointDisposition::Stored(_)
        ));
        drop(library);
        std::fs::remove_dir_all(root).unwrap();
    }
}

//! Exact, explicitly selected research continuation. Normal save admission
//! keeps its promoted-class checks.
use alife_core::{
    ExperiencePatch, LanguageGroundingLedger, MemoryCompactionCheckpoint, MemorySidecarState,
    PassiveLifeStatistics, PortableMemoryBankAssetV2, PortableTopologySidecarAssetV1, SleepPhase,
    TopologySidecar,
};
use alife_world::{
    ExactCognitiveCheckpointState, PortableSaveFile, TrackedObjectRegistrySaveState, WorldSaveState,
};

use super::*;
use crate::gpu_live_runtime::{
    gpu_sleep_state_label, replay_patches_for_checkpoint, synchronize_resident_from_record,
    GpuSleepScheduler, StoredCognitiveContext,
};
use alife_runtime::canonical_preparation::sleep_consolidation_config_for;
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrowthActivity {
    next_sequence_cursor: u64,
    brain_atp_q16: u32,
    last_world_atp_tick: Option<u64>,
    next_completed_gpu_time_ns: u64,
    pressure: Option<GpuPressureSample>,
    throttle: Option<NeuralThrottleDecision>,
    work: Option<BrainWorkReceipt>,
}

impl From<GpuActivityRuntimeSnapshot> for GrowthActivity {
    fn from(value: GpuActivityRuntimeSnapshot) -> Self {
        Self {
            next_sequence_cursor: value.next_sequence_cursor,
            brain_atp_q16: value.brain_atp_q16,
            last_world_atp_tick: value.last_world_atp_tick,
            next_completed_gpu_time_ns: value.next_completed_gpu_time_ns,
            pressure: value.pressure,
            throttle: value.throttle,
            work: value.work,
        }
    }
}

impl From<GrowthActivity> for GpuActivityRuntimeSnapshot {
    fn from(value: GrowthActivity) -> Self {
        Self {
            next_sequence_cursor: value.next_sequence_cursor,
            brain_atp_q16: value.brain_atp_q16,
            last_world_atp_tick: value.last_world_atp_tick,
            next_completed_gpu_time_ns: value.next_completed_gpu_time_ns,
            pressure: value.pressure,
            throttle: value.throttle,
            work: value.work,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrowthContinuation {
    schema_version: u16,
    origin_sha256: String,
    world: WorldSaveState,
    world_digest: [u64; 4],
    tracked_objects: TrackedObjectRegistrySaveState,
    snapshot: GpuBrainCheckpointParts,
    snapshot_digest: [u64; 4],
    topology: GpuV11Checkpoint,
    activity: GrowthActivity,
    memory: PortableMemoryBankAssetV2,
    staged_memory: Option<PortableMemoryBankAssetV2>,
    memory_compaction: MemoryCompactionCheckpoint,
    concepts: PortableTopologySidecarAssetV1,
    language: LanguageGroundingLedger,
    life_statistics: PassiveLifeStatistics,
    cognitive: ExactCognitiveCheckpointState,
    replay: Vec<ExperiencePatch>,
    next_sequence: u64,
}

impl GpuLiveBrainRuntime {
    pub(crate) fn publish_grown_life(
        &mut self,
        organism: OrganismId,
        base: &PortableSaveFile,
        origin_sha256: &str,
        output: &Path,
    ) -> Result<Value, GameAppShellError> {
        let handle = self.evidence_handle(organism)?;
        let raw = organism.raw();
        let tick = self.world.tick();
        let invalid = || ScaffoldContractError::ConsolidationGenerationMismatch;
        if handle.class_id() != BrainCapacityClass::N4096_RESEARCH_ID
            || self.handles.len() != 1
            || !self.retained_learning.is_empty()
        {
            return Err(invalid().into());
        }
        let resident = self.residents.get(&raw).ok_or_else(invalid)?;
        let memory = self.memories.get(&raw).ok_or_else(invalid)?;
        let concepts = self.topologies.get(&raw).ok_or_else(invalid)?;
        let cognitive =
            self.exact_cognitive_state_for_checkpoint(organism, handle, resident, tick)?;
        let topology = self.backend.checkpoint_v11(handle)?;
        if cognitive.sleep_state.phase != SleepPhase::Awake
            || topology.pending_lifetime_synapse.is_some()
        {
            return Err(invalid().into());
        }
        let active = self.backend.snapshot_brain(handle, tick)?;
        let snapshot_digest = active.canonical_digest();
        let snapshot = active.into_parts();
        if snapshot.pending_eligibility.is_some() {
            return Err(invalid().into());
        }
        let replay = replay_patches_for_checkpoint(
            &mut self.backend,
            handle,
            organism,
            &self.restored_replay_patches,
            &self.sealed_patches,
            &self.last_sealed_patches,
        )?;
        let mut base = base.clone();
        base.replace_headless_world_snapshot(&self.world)?;
        let world_digest = self.world.canonical_signature_digest()?.words;
        let continuation = GrowthContinuation {
            schema_version: 1,
            origin_sha256: origin_sha256.to_owned(),
            world: base.world,
            world_digest,
            tracked_objects: self.world.tracked_objects().save_state(organism)?,
            snapshot,
            snapshot_digest,
            topology,
            activity: self.backend.snapshot_activity_state(handle)?.into(),
            memory: memory.export_active_bank()?,
            staged_memory: memory.export_staged_bank()?,
            memory_compaction: *memory.compaction_checkpoint(),
            concepts: concepts.export_portable()?,
            language: resident.language_grounding.clone(),
            life_statistics: resident.life_statistics.clone(),
            cognitive,
            replay,
            next_sequence: resident.next_sequence,
        };
        let filename = "grown-life.json";
        alife_storage::write(output.join(filename), serde_json::to_vec(&continuation)?)?;
        Ok(json!({
            "schema":1, "organism":organism, "tick":tick, "class":handle.class_id(),
            "readback_digest":snapshot_digest, "world_digest":world_digest,
            "continuation":"growth/grown-life.json", "continuation_kind":"research_exact_awake",
        }))
    }

    pub(crate) fn reopen_qualia_grown_life(
        &mut self,
        organism: OrganismId,
        base: &PortableSaveFile,
        origin_sha256: &str,
        path: &Path,
    ) -> Result<Value, GameAppShellError> {
        let invalid = || ScaffoldContractError::ConsolidationGenerationMismatch;
        if fs::metadata(path)?.len() > 128 * 1024 * 1024 {
            return Err(invalid().into());
        }
        let input: GrowthContinuation = serde_json::from_slice(&fs::read(path)?)?;
        let handle = self.evidence_handle(organism)?;
        let raw = organism.raw();
        let resident = self.residents.get(&raw).ok_or_else(invalid)?;
        let old = self
            .world
            .organism_registry()
            .get(organism)
            .ok_or_else(invalid)?;
        let phenotype = resident.phenotype.clone();
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(input.snapshot)?;
        let tick = input.world.tick;
        if input.schema_version != 1
            || input.origin_sha256 != origin_sha256
            || input.snapshot_digest != snapshot.canonical_digest()
            || handle.class_id() != BrainCapacityClass::N4096_RESEARCH_ID
            || self.handles.len() != 1
            || base.creatures.len() != 1
            || tick <= self.world.tick()
            || input.cognitive.organism_id != organism
            || input.cognitive.checkpoint_tick != tick
            || input.cognitive.sleep_state.phase != SleepPhase::Awake
            || input.topology.dendritic_branches != input.cognitive.dendritic_branches
            || input.topology.structural != input.cognitive.structural_plasticity
            || input.next_sequence == 0
            || input.concepts.organism_id_raw != raw
            || input.memory.organism_id_raw != raw
            || input.memory.profile.profile()? != phenotype.sensor_profile()
            || input.concepts.profile != input.memory.profile
        {
            return Err(invalid().into());
        }
        input.cognitive.validate()?;
        input.language.validate_contract()?;
        let mut world_manifest = base.clone();
        let body = input
            .world
            .organism_records
            .as_ref()
            .and_then(|records| {
                records
                    .iter()
                    .find(|record| record.organism_id() == organism)
            })
            .ok_or_else(invalid)?;
        if body.world_entity_id() != old.world_entity_id()
            || body.genome() != old.genome()
            || body.birth_tick() != old.birth_tick()
            || !body.lifecycle().is_alive()
        {
            return Err(invalid().into());
        }
        let summary = &mut world_manifest.creatures[0];
        summary.mind.tick = tick;
        summary.mind.homeostasis = body.biochemistry().homeostasis;
        summary.development_tick = body.biochemistry().development.last_update_tick;
        summary.mind.sleep_state_label = gpu_sleep_state_label(input.cognitive.sleep_state);
        world_manifest.world = input.world;
        let mut world = world_manifest.restore_headless_world()?;
        world.restore_tracked_object_states([input.tracked_objects])?;
        if world.canonical_signature_digest()?.words != input.world_digest {
            return Err(invalid().into());
        }
        let memory = MemorySidecarState::restore_portable(
            input.memory.profile,
            input.memory_compaction,
            input.memory,
            input.staged_memory,
        )?;
        let concepts = TopologySidecar::restore_portable(input.concepts)?;
        let sleep = GpuSleepScheduler::restore(
            sleep_consolidation_config_for(&phenotype)?,
            input.cognitive.sleep_state,
        )?;

        let mut target = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
        let restored = target.restore_research_brain_with_topology(
            organism,
            (*phenotype).clone(),
            Some(input.topology),
            GpuBrainRestoreRequest::try_new(snapshot.clone())?,
        )?;
        restore_growth_activity(
            &mut target,
            restored.handle,
            &phenotype,
            input.activity.into(),
            tick.raw(),
        )?;
        if target.snapshot_brain(restored.handle, tick)? != snapshot
            || replay_patches_for_checkpoint(
                &mut target,
                restored.handle,
                organism,
                &input.replay,
                &[],
                &[],
            )? != input.replay
        {
            return Err(invalid().into());
        }
        self.restore_private_training_sampling(
            organism,
            &input.cognitive.private_training_sampling,
        )?;
        if let (Some(provider), Some(encoded)) = (
            &mut self.semantic_prior,
            &input.cognitive.private_semantic_prior,
        ) {
            provider.restore_life_preserving_disabled(raw, tick.raw(), encoded)?;
        }
        let resident = self.residents.get_mut(&raw).ok_or_else(invalid)?;
        let reopened_body = world
            .organism_registry()
            .get(organism)
            .ok_or_else(invalid)?;
        synchronize_resident_from_record(resident, reopened_body, tick)?;
        resident.approximate_cache = Default::default();
        resident.sleep_scheduler = sleep;
        resident.next_sequence = input.next_sequence;
        resident.language_grounding = input.language;
        resident.life_statistics = input.life_statistics;
        resident.attention_hysteresis = input.cognitive.cognitive_context.attention.hysteresis;
        resident.last_cognitive_context = Some(StoredCognitiveContext::Materialized(Arc::new(
            input.cognitive.cognitive_context,
        )));
        resident.predictor = input.cognitive.predictor;
        resident.last_selected_motor_bundle = input.cognitive.selected_motor_bundle.map(Arc::new);
        resident.last_cognitive_work = input.cognitive.cognitive_work;
        resident.last_sleep_work = input.cognitive.last_sleep_work;
        resident.last_structural_edit_receipts = input.cognitive.structural_edit_receipts;
        resident.last_sleep_report = input.cognitive.last_sleep_report;
        self.restored_replay_patches = input.replay;
        self.sealed_patches.clear();
        self.last_sealed_patches.clear();
        self.memories.insert(raw, memory);
        self.topologies.insert(raw, Arc::new(concepts));
        self.world = world;
        self.backend = alife_runtime::GpuAuthoritativeSession::new(
            target,
            self.backend.authority().consumer(),
        );
        self.handles.insert(raw, restored.handle);
        Ok(json!({"schema":1, "tick":tick, "organism":organism,
                 "readback_digest":input.snapshot_digest, "world_digest":input.world_digest}))
    }
}

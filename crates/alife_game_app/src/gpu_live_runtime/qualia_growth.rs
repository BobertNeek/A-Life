//! Research admission witness for a real, quiesced N2048 device snapshot.
mod resume;
use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::{
    BrainCapacityClass, BrainDispatchIdentity, BrainPhenotype, BrainWorkReceipt, GpuPressureSample,
    GpuPressureSampleInput, NeuralThrottleDecision, OrganismId, PhenotypeGrowthMigration, ScaffoldContractError,
    BRAIN_ATP_Q16_MAX,
};
use alife_gpu_backend::{
    GpuActivityRestoreInput, GpuActivityRuntimeSnapshot, GpuBrainCheckpointParts, GpuBrainCheckpointSnapshot,
    GpuBrainHandle, GpuBrainRestoreRequest, GpuClosedLoopBackend, GpuPortableActivityRestoreRecord, GpuRuntimeProfile,
    GpuV11Checkpoint,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{GameAppShellError, GpuLiveBrainRuntime, ResidentNeuralReceptors};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrowthNeuralAsset {
    schema_version: u16,
    source_digest: [u64; 4],
    migrated_digest: [u64; 4],
    snapshot: GpuBrainCheckpointParts,
    topology: GpuV11Checkpoint,
}

fn growth_failure(step: &'static str, error: impl std::fmt::Display) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: format!("N4096 growth {step}: {error}") }
}

fn restore_growth_activity(
    target: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    phenotype: &BrainPhenotype,
    opening: GpuActivityRuntimeSnapshot,
    tick: u64,
) -> Result<(), ScaffoldContractError> {
    let policy = *target.activity_policy();
    let fail = || ScaffoldContractError::BrainActivitySequenceMismatch;
    let record = match (opening.pressure, opening.throttle, opening.work) {
        (Some(old_pressure), Some(old_throttle), Some(old_work)) => {
            let record_policy = alife_core::BrainActivityPolicyV1::for_version_and_digest(
                old_throttle.policy_version,
                old_throttle.policy_digest,
            )?;
            if record_policy.policy_version > policy.policy_version {
                return Err(fail());
            }
            let identity = BrainDispatchIdentity {
                organism_id_raw: handle.organism_id().raw(),
                class_id_raw: handle.class_id().raw(),
                handle_slot: handle.slot(),
                handle_generation: handle.generation(),
                tick: old_work.tick,
                sequence_cursor: old_work.sequence_cursor,
                dispatch_generation: old_work.dispatch_generation,
                frame_digest: old_work.frame_digest,
            };
            let pressure = GpuPressureSample::try_new(
                &record_policy,
                GpuPressureSampleInput {
                    identity,
                    source_dispatch_generation: old_pressure.source_dispatch_generation,
                    source_frame_digest: old_pressure.source_frame_digest,
                    completed_gpu_time_ns: old_pressure.completed_gpu_time_ns,
                    queue_depth: old_pressure.queue_depth,
                    logical_heap_used: u64::from(old_pressure.logical_heap_pressure_q16),
                    logical_heap_capacity: u64::from(BRAIN_ATP_Q16_MAX),
                    brain_atp_remaining_q16: old_pressure.brain_atp_fraction_q16,
                    brain_atp_capacity_q16: BRAIN_ATP_Q16_MAX,
                },
            )?;
            let capacity = BrainCapacityClass::n4096_research();
            let requested_ponder = (old_throttle.level == alife_core::NeuralThrottleLevel::Full
                && old_throttle.microsteps > phenotype.microstep_count()
                && old_throttle.microsteps <= alife_core::VNEXT_MAX_MICROSTEPS)
                .then_some(old_throttle.microsteps);
            let throttle = NeuralThrottleDecision::derive_with_ponder(
                &record_policy,
                phenotype,
                capacity.execution(),
                identity,
                pressure,
                requested_ponder,
            )?;
            if (throttle.level, throttle.microsteps, &throttle.enabled_route_ids)
                != (old_throttle.level, old_throttle.microsteps, &old_throttle.enabled_route_ids)
            {
                return Err(fail());
            }
            let work =
                BrainWorkReceipt::try_new(&record_policy, &throttle, old_work.counters, old_work.atp_before_q16)?;
            if (work.neural_cost_q24, work.atp_debit_q16, work.atp_after_q16)
                != (old_work.neural_cost_q24, old_work.atp_debit_q16, old_work.atp_after_q16)
            {
                return Err(fail());
            }
            Some(GpuPortableActivityRestoreRecord {
                policy_version: record_policy.policy_version,
                organism_id_raw: identity.organism_id_raw,
                tick: identity.tick,
                class_id_raw: identity.class_id_raw,
                sequence_cursor: identity.sequence_cursor,
                dispatch_generation: identity.dispatch_generation,
                frame_digest: identity.frame_digest,
                source_dispatch_generation: pressure.source_dispatch_generation,
                source_frame_digest: pressure.source_frame_digest,
                completed_gpu_time_ns: pressure.completed_gpu_time_ns,
                queue_depth: pressure.queue_depth,
                logical_heap_pressure_q16: pressure.logical_heap_pressure_q16,
                brain_atp_fraction_q16: pressure.brain_atp_fraction_q16,
                level: throttle.level,
                microsteps: throttle.microsteps,
                enabled_route_ids: throttle.enabled_route_ids,
                route_schedule_digest: throttle.route_schedule_digest,
                work: work.counters,
                neural_cost_q24: work.neural_cost_q24,
                atp_before_q16: work.atp_before_q16,
                atp_debit_q16: work.atp_debit_q16,
                atp_after_q16: work.atp_after_q16,
                policy_digest: record_policy.policy_digest,
            })
        }
        (None, None, None) => None,
        _ => return Err(fail()),
    };
    target.restore_activity_state(
        handle,
        GpuActivityRestoreInput {
            next_sequence_cursor: opening.next_sequence_cursor,
            checkpoint_tick: tick,
            next_completed_gpu_time_ns: opening.next_completed_gpu_time_ns,
            brain_atp_q16: opening.brain_atp_q16,
            last_world_atp_tick: opening.last_world_atp_tick,
            record,
        },
    )
}

impl GpuLiveBrainRuntime {
    pub(crate) fn qualia_activation_anchor_readback(
        &mut self,
        organism: OrganismId,
    ) -> Result<Vec<u32>, GameAppShellError> {
        let handle = self.evidence_handle(organism)?;
        let state = self.backend.snapshot_brain(handle, self.world.tick())?.into_parts();
        Ok(if state.active_activation_side == 0 { state.activation_a_bits } else { state.activation_b_bits })
    }

    pub(crate) fn verify_qualia_growth_anchors(
        &mut self,
        organism: OrganismId,
        evidence_dir: &Path,
        reopen: Option<&Path>,
        activate: bool,
    ) -> Result<Value, GameAppShellError> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(std::io::Error::other)?.as_secs();
        self.quiesce_live_foundation_checkpoint(now.saturating_add(120))?;
        let tick = self.world.tick();
        let resident = self.residents.get(&organism.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let prior = self.evidence_handle(organism)?;
        let migration =
            PhenotypeGrowthMigration::compile_n2048_to_n4096(&resident.phenotype, &resident.compiler_inputs)?;
        let source_topology = self.backend.checkpoint_live_topology(prior)?;
        let topology = source_topology.v11_checkpoint.transport_growth_topology(
            &migration.receipt.source_to_target_neurons,
            migration.phenotype.neuron_count(),
        )?;
        let source = self.backend.snapshot_brain(prior, tick)?;
        let mut target = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())
            .map_err(|error| growth_failure("device creation", error))?;
        let scratch = target
            .insert_research_brain(organism, migration.phenotype.clone())
            .map_err(|error| growth_failure("slot admission", error))?;
        target.restore_v11(scratch, topology.clone()).map_err(|error| growth_failure("topology install", error))?;
        let target_topology =
            target.checkpoint_live_topology(scratch).map_err(|error| growth_failure("topology readback", error))?;
        let template =
            target.snapshot_brain(scratch, tick).map_err(|error| growth_failure("template readback", error))?;
        let migrated = source
            .transport_growth_anchors(
                &template,
                &migration.receipt,
                &resident.phenotype,
                &migration.phenotype,
                &source_topology,
                &target_topology,
            )
            .map_err(|error| growth_failure("bank and replay remap", error))?;
        target.remove_brain(scratch)?;
        fs::create_dir(evidence_dir)?;
        let asset_file = evidence_dir.join("growth-neural.json");
        let asset = if let Some(path) = reopen {
            if fs::metadata(path)?.len() > 48 * 1024 * 1024 {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            let bytes = fs::read(path)?;
            let sealed: GrowthNeuralAsset = serde_json::from_slice(&bytes)?;
            let opened = GpuBrainCheckpointSnapshot::try_from_parts(sealed.snapshot)?;
            if sealed.schema_version != 1
                || sealed.source_digest != source.canonical_digest()
                || sealed.migrated_digest != opened.canonical_digest()
                || opened != migrated
                || sealed.topology != topology
            {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            opened
        } else {
            let asset = GrowthNeuralAsset {
                schema_version: 1,
                source_digest: source.canonical_digest(),
                migrated_digest: migrated.canonical_digest(),
                snapshot: migrated.clone().into_parts(),
                topology: topology.clone(),
            };
            alife_storage::write(&asset_file, serde_json::to_vec(&asset)?)?;
            migrated.clone()
        };
        let restored = target
            .restore_research_brain_with_topology(
                organism,
                migration.phenotype.clone(),
                Some(topology),
                GpuBrainRestoreRequest::try_new(asset)?,
            )
            .map_err(|error| growth_failure("neural restore", error))?;
        let opening_activity = self.backend.snapshot_activity_state(prior)?;
        restore_growth_activity(
            &mut target,
            restored.handle,
            &migration.phenotype,
            opening_activity.clone(),
            tick.raw(),
        )
        .map_err(|error| growth_failure("activity restore", error))?;
        let resumed_activity = target.snapshot_activity_state(restored.handle)?;
        let independent = target.snapshot_brain(restored.handle, tick)?;
        if independent != migrated
            || self.backend.snapshot_brain(prior, tick)? != source
            || target.checkpoint_live_topology(restored.handle)? != target_topology
            || self.backend.checkpoint_live_topology(prior)? != source_topology
            || opening_activity.next_sequence_cursor != resumed_activity.next_sequence_cursor
            || opening_activity.brain_atp_q16 != resumed_activity.brain_atp_q16
            || opening_activity.last_world_atp_tick != resumed_activity.last_world_atp_tick
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let evidence = json!({
            "schema":1, "kind":"qualia-v3-n4096-anchor-transport", "organism":organism,"tick":tick,
            "hardware":target.hardware_receipt(), "old_class":prior.class_id(), "new_class":restored.handle.class_id(),
            "old_snapshot":source.canonical_digest(), "migrated_snapshot":migrated.canonical_digest(),
            "new_snapshot":independent.canonical_digest(), "neural_mapping":migration.receipt,
            "old_gpu_topology":source_topology.canonical_digest, "new_gpu_topology":target_topology.canonical_digest,
            "transported_dendritic_branches":target_topology.v11_checkpoint.dendritic_branches.branches().len(),
            "transported_structural_edges":target_topology.v11_checkpoint.structural.connection_count(),
            "new_neural_asset":reopen.is_none().then_some("growth-neural.json"),
            "reopened_neural_asset":reopen.is_some(), "activates_larger_class":activate,
            "activity_cursor":resumed_activity.next_sequence_cursor,
            "locked_atp_q16":resumed_activity.brain_atp_q16,
        });
        alife_storage::write(evidence_dir.join("growth-anchors.json"), serde_json::to_vec_pretty(&evidence)?)?;
        if activate {
            if self.handles.len() != 1 || !self.retained_learning.is_empty() {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            let neural_receptors = ResidentNeuralReceptors::compile(&migration.phenotype)?;
            let resident =
                self.residents.get_mut(&organism.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let consumer = self.backend.authority().consumer();
            // Only neural residence changes. The fetched world, owner, host
            // state, memory, predictor, sleep cursor and archived input remain.
            resident.neural_receptors = neural_receptors;
            resident.phenotype = std::sync::Arc::new(migration.phenotype);
            resident.compiler_inputs = std::sync::Arc::new(migration.compiler_inputs);
            resident.approximate_cache = Default::default();
            self.backend = alife_runtime::GpuAuthoritativeSession::new(target, consumer);
            self.handles.insert(organism.raw(), restored.handle);
        }
        Ok(evidence)
    }
}

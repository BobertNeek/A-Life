//! Account for exactly one committed GPU transaction per sealed action. The
//! latest-patch view can include stale rows from earlier ticks during sleep.
use super::*;
use crate::{LiveBrainCausalStage as Stage, LiveBrainTickSummary, TopologyObservationDisposition};
use alife_core::{BrainTickStatus, EvidenceKind, ExperiencePatch, ExperiencePatchPhase};
use alife_gpu_backend::GpuAuthorityCommitEvidenceV1;

pub(super) fn check(ok: bool, message: &'static str) -> Result<()> {
    if !ok {
        return Err(message.into());
    }
    Ok(())
}

pub(super) fn current<'a>(
    rt: &'a GpuLiveBrainRuntime,
    rows: &[LiveBrainTickSummary],
    tick: u64,
    profile: SensorProfile,
    history: &mut blake3::Hasher,
    behavior: &mut blake3::Hasher,
) -> Result<BTreeMap<u64, &'a ExperiencePatch>> {
    check(rt.live_world().tick().raw() == tick, "Clock did not advance exactly once")?;
    check(
        rt.last_eligibility_discard_receipts().is_empty()
            && rt.last_pre_seal_discard_failures().is_empty()
            && rt.last_post_seal_learning_failures().is_empty()
            && rt.last_memory_preparation_errors().is_empty()
            && rt.last_memory_observation_errors().is_empty(),
        "Incomplete or discarded gameplay transaction",
    )?;

    let mut patches = BTreeMap::new();
    for p in rt
        .last_sealed_patches()
        .iter()
        .chain(rt.epoch_final_ticks.iter().filter_map(|t| t.patch.as_ref()))
        .filter(|p| p.outcome().outcome_tick.raw() == tick)
    {
        let h = p.header();
        check(
            h.phase == ExperiencePatchPhase::Sealed
                && h.world_tick.raw() + 1 == tick
                && h.sensor_profile.profile == profile
                && h.organism_id == p.outcome().organism_id
                && h.sequence_id == p.outcome().sequence_id
                && p.pre_action().evidence_kind() == EvidenceKind::NeuralClosedLoopGpu
                && p.decision().evidence_kind() == EvidenceKind::NeuralClosedLoopGpu
                && p.outcome().teacher_feedback.is_none()
                && p.pre_action().sensory().semantic_context.is_none(),
            "Wrong subject, profile, decision source, teacher or stale seal",
        )?;
        check(patches.insert(h.organism_id.raw(), p).is_none(), "Duplicate sealed patch")?;
    }
    let mut sealed = BTreeSet::new();
    behavior.update(&tick.to_le_bytes()).update(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        behavior.update(&row.organism_id.raw().to_le_bytes()).update(&row.patch_sequence_id.unwrap_or(0).to_le_bytes());
        check(
            row.world_tick_before.raw() + 1 == tick && row.world_tick_after.raw() == tick,
            "Summary from another interval",
        )?;
        let Some(p) = patches.get(&row.organism_id.raw()) else {
            check(
                row.status == BrainTickStatus::SafeIdle
                    && row.causal_stages.contains(&Stage::AdvanceSleep)
                    && !row.patch_sealed
                    && row.patch_sequence_id.is_none()
                    && row.memory_updates == 0
                    && row.learning_updates == 0
                    && row.selected_action_id.is_none()
                    && row.motor_execution.is_none(),
                "Missing seal for an executed action",
            )?;
            continue;
        };
        let key = (row.organism_id.raw(), p.header().sequence_id.raw());
        check(
            row.status == BrainTickStatus::Normal
                && row.patch_sealed
                && row.patch_sequence_id == Some(key.1)
                && row.patch_success == Some(p.outcome().success)
                && row.selected_action_id == Some(p.decision().selected_action.action_id)
                && row.learning_updates == 1
                && row.memory_updates == 1
                && row.causal_stages.contains(&Stage::GpuBrainTick)
                && row.causal_stages.contains(&Stage::SealPatch)
                && !row.causal_stages.contains(&Stage::CpuBrainTick)
                && sealed.insert(key),
            "Mismatched seal, execution, or sidecar update",
        )?;
        channels(row, p, behavior)?;
    }
    let authority = rt.last_gpu_authority_receipts();
    let learning = rt.last_learning_receipts();
    let memory = rt.last_memory_update_receipts();
    let topology = rt.last_topology_observations();
    check(
        [
            patches.len(),
            authority.len(),
            learning.len(),
            memory.len(),
            topology.len(),
            rt.last_cognitive_context_digests().len(),
            rt.last_throttle_decisions().len(),
            rt.last_activity_work_receipts().len(),
        ] == [sealed.len(); 8],
        "Incomplete seal coverage",
    )?;
    check(
        topology
            .iter()
            .all(|r| r.was_observed() || matches!(r, TopologyObservationDisposition::DeferredRuntimeCadence { .. })),
        "Topology observation rejected",
    )?;
    let mut learned = BTreeSet::new();
    history.update(&tick.to_le_bytes()).update(&(sealed.len() as u64).to_le_bytes());
    for (a, l) in authority.iter().zip(learning) {
        a.validate()?;
        let commit = GpuAuthorityCommitEvidenceV1::LearningCommitted {
            input_fast_generation: l.input_fast_generation,
            output_fast_generation: l.output_fast_generation,
            output_eligibility_generation: l.output_eligibility_generation,
            replay_journal_generation: l.replay_journal_generation,
            transaction_generation: l.transaction_generation,
            hardware_receipt_generation: l.hardware_receipt_generation,
        };
        let key = (l.handle.organism_id().raw(), l.sequence_id.raw());
        let patch = patches.get(&key.0).ok_or("Missing learned patch")?;
        let decision = patch.decision().neural_evidence()?;
        let dispatch =
            rt.last_throttle_decisions().iter().find(|d| d.organism_id_raw == key.0).ok_or("Missing GPU dispatch")?;
        check(
            learned.insert(key)
                && decision.phenotype_hash == l.handle.phenotype_hash()
                && decision.dispatch_generation == l.dispatch_generation
                && decision.active_activation_side == l.active_activation_side
                && decision.frame_digest == patch.pre_action().perception().frame_digest()
                && decision.base_digest == patch.pre_action().perception().base_digest()
                && dispatch.tick + 1 == tick
                && dispatch.handle_slot == l.handle.slot()
                && dispatch.handle_generation == l.handle.generation()
                && dispatch.policy_digest == rt.activity_policy_digest()
                && dispatch.frame_digest == patch.pre_action().perception().frame_digest().0
                && dispatch.dispatch_generation == l.dispatch_generation
                && a.evidence() == commit
                && l.max_abs_delta.is_finite()
                && l.input_fast_generation.checked_add(1) == Some(l.output_fast_generation)
                && l.hardware_receipt_generation == rt.hardware_receipt().generation,
            "Duplicate, stale or inconsistent GPU learning receipt",
        )?;
        history.update(&key.0.to_le_bytes()).update(&key.1.to_le_bytes());
        for word in a.receipt_digest().into_iter().chain(patch.causal_digest_runtime()?) {
            history.update(&word.to_le_bytes());
        }
    }
    let observed: BTreeSet<_> = memory.iter().map(|m| (m.organism_id_raw, m.sealed_sequence_id.raw())).collect();
    check(learned == sealed && observed == sealed, "Wrong observation or learning recipient")?;
    Ok(patches)
}

fn channels(row: &LiveBrainTickSummary, patch: &ExperiencePatch, behavior: &mut blake3::Hasher) -> Result<()> {
    let motor = row.motor_execution.as_ref().ok_or("Missing joint motor receipts")?;
    let bundle = patch.selected_bundle().ok_or("Missing selected motor bundle")?;
    let joint = patch.outcome().joint.as_ref().ok_or("Missing sealed joint outcome")?;
    check(
        bundle.channels == motor.requested_channels
            && motor.requested_channels.len() == motor.channel_receipts.len()
            && joint.channel_outcomes.len() == motor.channel_receipts.len(),
        "Incomplete joint-channel history",
    )?;
    behavior.update(&(motor.channel_receipts.len() as u64).to_le_bytes());
    for (index, (r, outcome)) in motor.channel_receipts.iter().zip(&joint.channel_outcomes).enumerate() {
        let c = &r.command;
        let evidence = outcome.execution_evidence.ok_or("Missing physical evidence")?;
        check(
            !motor.channel_receipts[..index].iter().any(|prior| prior.command.channel == c.channel)
                && motor.requested_channels.iter().any(|request| r.matches_request(request))
                && outcome.channel == c.channel
                && outcome.physical == r.physical
                && evidence.primitive == c.primitive
                && evidence.command_target == c.target.and_then(|t| t.entity),
            "Executed channel differs from the sealed request",
        )?;
        // Compare motor trajectories across seeds without including private
        // state, policy identities, climate, driver generations or elapsed time.
        serde_json::to_writer(
            &mut *behavior,
            &(
                c.channel,
                c.primitive,
                evidence.command_target,
                c.direction,
                evidence.succeeded,
                r.physical.displacement,
                r.physical.contact,
            ),
        )?;
    }
    Ok(())
}

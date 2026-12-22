//! Ordinary play uses intermittent recall and concept summaries. Immediate
//! perception, neural action selection and outcome learning stay at tick rate.
use super::cpu_preparation::{CpuPreparationJob, CpuPreparationOutcome, CpuPreparationTiming, PreparedCpuFrame};
use super::*;
use std::sync::Arc;

pub(super) const RECALL_INTERVAL: u64 = 4;
pub(super) const CONCEPT_INTERVAL: u64 = 10;

#[derive(Debug, Clone, Default)]
pub(super) struct ApproximateCognitionCache {
    pub recall: Arc<alife_core::RuntimeMemoryRecallCache>,
    pub summary: Option<Arc<CognitiveContextFrame>>,
    pub object_evidence: Arc<ObjectTopologyEvidence>,
    pub last_full_recall_tick: Option<Tick>,
    pub last_summary_tick: Option<Tick>,
    pub last_topology_tick: Option<Tick>,
    pub targets: Arc<[alife_core::TrackedObjectId]>,
    pub drives: [f32; alife_core::DriveSnapshot::CHANNEL_COUNT],
    pub force_refresh: bool,
}

fn due(last: Option<Tick>, now: Tick, interval: u64) -> bool {
    last.is_none_or(|l| now.raw() < l.raw() || now.raw() - l.raw() >= interval)
}

pub(super) fn important_outcome(o: &PostActionOutcome) -> bool {
    o.pain_delta.raw() > 0.01
        || o.reward_valence.raw().abs() > 0.15
        || o.homeostatic_delta.drives.to_array().iter().any(|c| c.abs() > 0.03)
        || o.contradiction_observed
        || o.teacher_feedback.is_some()
}

pub(super) fn prepare_row(job: &CpuPreparationJob<'_>, measure: bool) -> CpuPreparationOutcome {
    let input = &job.input.canonical;
    let old = job.input.approximate_cache.as_ref().expect("approximate row");
    let mut next = (**old).clone();
    let mut timing = CpuPreparationTiming::default();
    let mut hysteresis = None;
    let mut stage = "cached attention";
    let result = (|| {
        let memory = job.memory.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let topology = job.topology.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let predictor = job.predictor.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let draft = &input.draft;
        let (tick, owner, slots) = (draft.tick(), draft.organism_id(), draft.grounded_object_slots());
        let drives = input.homeostasis.drives.to_array();
        let urgent = old.force_refresh
            || slots.iter().any(|s| !old.targets.contains(&s.tracked_object_id))
            || drives.iter().zip(&old.drives).any(|(n, o)| (n - o).abs() > 0.15);
        let refresh_recall = urgent || due(old.last_full_recall_tick, tick, RECALL_INTERVAL);
        let refresh_summary = urgent || due(old.last_summary_tick, tick, CONCEPT_INTERVAL);
        let t0 = measure.then(Instant::now);
        let active = if refresh_summary {
            let (concept, gap) = active_topology(topology, input.context_limits)?;
            next.object_evidence = Arc::new(topology_evidence_for_draft(draft, topology, &concept, &gap)?);
            Some((concept, gap))
        } else {
            None
        };
        let mut summaries = grounded_peripheral_summaries(slots)?;
        let body_need = drives.iter().copied().fold(0.0, f32::max);
        apply_predecision_attention_evidence(
            &mut summaries,
            body_need,
            old.recall.attention_evidence(),
            &next.object_evidence,
            input.receptor_effects,
        )?;
        for s in &mut summaries {
            if let alife_core::StableFocusIdentity::TrackedObject(id) = s.identity {
                s.salience.novelty =
                    NormalizedScalar::new(1.0 - memory.bank().object_familiarity(owner, id, memory.profile()))?;
            }
        }
        let attention =
            select_focal_targets(owner, input.sequence_id, tick, &summaries, input.hysteresis, input.policy)?;
        hysteresis = Some(attention.hysteresis);
        let novelty = alife_runtime::canonical_preparation::focal_novelty(&attention, |id, _| {
            1.0 - memory.bank().object_familiarity(owner, id, memory.profile())
        });
        let routed = alife_runtime::canonical_preparation::route_observed_focal_candidates_with_novelty(
            draft,
            &attention,
            input.candidate_binding.as_ref(),
            novelty,
        )?;
        timing.attention_context_wall_ns = t0.map_or(0, elapsed_ns);

        stage = "focused runtime recall";
        let t0 = measure.then(Instant::now);
        let (recall, refreshed) = memory.recall_frame_runtime(&routed, &old.recall, refresh_recall)?;
        let recall_changed = refreshed.is_some();
        if let Some(refreshed) = refreshed {
            next.recall = Arc::new(refreshed);
            if refresh_recall {
                next.last_full_recall_tick = Some(tick);
            }
        }
        timing.episodic_retrieval_wall_ns = t0.map_or(0, elapsed_ns);
        timing.routed_recall_wall_ns = timing.episodic_retrieval_wall_ns;

        let t0 = measure.then(Instant::now);
        let mut ctx = cognitive_memory_context_for_recall(owner, input.sequence_id, &recall)?;
        if let Some((concept, gap)) = active {
            next.last_summary_tick = Some(tick);
            ctx.concept = concept;
            ctx.gap = gap;
        } else if let Some(s) = &old.summary {
            ctx.concept = s.concept.clone();
            ctx.gap = s.gap.clone();
        }
        if refresh_summary || recall_changed {
            next.summary = Some(Arc::new(ctx.clone()));
        }
        timing.routed_context_wall_ns = t0.map_or(0, elapsed_ns);
        let tp = measure.then(Instant::now);
        let projection =
            cognitive_projection_for_draft(&routed, &recall, input.sequence_id, predictor, &next.object_evidence)?;
        ctx = alife_runtime::canonical_preparation::cognitive_context_with_attention_and_projection(
            ctx, attention, projection,
        )?;
        timing.cognitive_projection_wall_ns = tp.map_or(0, elapsed_ns);
        let tf = measure.then(Instant::now);
        let mut recall = recall.with_validated_cognitive_context_runtime(ctx)?;
        memory.bank().populate_blockage_support(&mut recall)?;
        let (frame, memory_recall) = recall.finalize_validated(routed)?;
        timing.routed_finalize_wall_ns = tf.map_or(0, elapsed_ns);
        timing.topology_concept_wall_ns = t0.map_or(0, elapsed_ns);

        stage = "GPU memory upload";
        let tu = measure.then(Instant::now);
        let memory_upload = job.upload(&frame, &memory_recall)?;
        timing.gpu_upload_wall_ns = tu.map_or(0, elapsed_ns);
        if !slots.iter().map(|s| s.tracked_object_id).eq(old.targets.iter().copied()) {
            next.targets = slots.iter().map(|s| s.tracked_object_id).collect();
        }
        next.drives = drives;
        next.force_refresh = false;
        Ok(PreparedCpuFrame { frame, memory_recall, memory_upload })
    })();
    CpuPreparationOutcome { result, stage, hysteresis, timing, approximate_cache: Some(Arc::new(next)) }
}

pub(super) fn should_observe_topology(cache: &ApproximateCognitionCache, outcome: &PostActionOutcome) -> bool {
    important_outcome(outcome) || due(cache.last_topology_tick, outcome.outcome_tick, CONCEPT_INTERVAL)
}

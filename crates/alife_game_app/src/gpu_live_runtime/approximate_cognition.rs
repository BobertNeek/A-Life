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
    pub summary: Option<Arc<(alife_core::CognitiveConceptView, alife_core::CognitiveGapView)>>,
    pub object_evidence: Arc<ObjectTopologyEvidence>,
    pub last_full_recall_tick: Option<Tick>,
    pub last_summary_tick: Option<Tick>,
    pub last_topology_tick: Option<Tick>,
    pub targets: Arc<[alife_core::TrackedObjectId]>,
    pub drives: [f32; alife_core::DriveSnapshot::CHANNEL_COUNT],
    pub force_refresh: bool,
}

impl ApproximateCognitionCache {
    /// Capture only the values used on subsequent ticks. The checkpoint worker
    /// materializes them from the same immutable snapshot as the neural assets.
    pub(super) fn checkpoint(&self) -> Option<alife_core::RuntimeCognitionCheckpoint> {
        if self.last_full_recall_tick.is_none()
            && self.last_summary_tick.is_none()
            && self.last_topology_tick.is_none()
            && !self.force_refresh
        {
            return None;
        }
        Some(alife_core::RuntimeCognitionCheckpoint {
            recall: (*self.recall).clone(),
            summary: self.summary.as_deref().cloned(),
            object_evidence: (*self.object_evidence).clone(),
            last_full_recall_tick: self.last_full_recall_tick,
            last_summary_tick: self.last_summary_tick,
            last_topology_tick: self.last_topology_tick,
            targets: self.targets.to_vec(),
            drives: self.drives,
            force_refresh: self.force_refresh,
        })
    }
}

impl From<alife_core::RuntimeCognitionCheckpoint> for ApproximateCognitionCache {
    fn from(state: alife_core::RuntimeCognitionCheckpoint) -> Self {
        Self {
            recall: Arc::new(state.recall),
            summary: state.summary.map(Arc::new),
            object_evidence: Arc::new(state.object_evidence),
            last_full_recall_tick: state.last_full_recall_tick,
            last_summary_tick: state.last_summary_tick,
            last_topology_tick: state.last_topology_tick,
            targets: state.targets.into(),
            drives: state.drives,
            force_refresh: state.force_refresh,
        }
    }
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
        for s in &mut summaries {
            if let alife_core::StableFocusIdentity::TrackedObject(id) = s.identity {
                s.salience.novelty =
                    NormalizedScalar::new(1.0 - memory.bank().object_familiarity(owner, id, memory.profile()))?;
            }
        }
        apply_predecision_attention_evidence(
            &mut summaries,
            body_need,
            old.recall.attention_evidence(),
            &next.object_evidence,
            input.receptor_effects,
        )?;
        let attention =
            select_focal_targets(owner, input.sequence_id, tick, &summaries, input.hysteresis, input.policy)?;
        hysteresis = Some(attention.hysteresis);
        let novelty = alife_runtime::canonical_preparation::selected_focal_novelty(&attention);
        let routed = alife_runtime::canonical_preparation::route_observed_focal_candidates_with_novelty(
            draft,
            &attention,
            input.candidate_binding.as_ref(),
            novelty,
        )?;
        timing.attention_context_task_ns = t0.map_or(0, elapsed_ns);

        stage = "focused runtime recall";
        let t0 = measure.then(Instant::now);
        let (recall, refreshed) = memory.recall_frame_runtime(&routed, &old.recall, refresh_recall)?;
        if let Some(refreshed) = refreshed {
            next.recall = Arc::new(refreshed);
            if refresh_recall {
                next.last_full_recall_tick = Some(tick);
            }
        }
        let recall_ns = t0.map_or(0, elapsed_ns);
        // Approximate cognition executes a single recall pass before topology/context assembly.
        // Account it exclusively under episodic_retrieval (and its recall leaf), never also under
        // topology_concept's routed_recall leaf.
        timing.episodic_retrieval_task_ns = recall_ns;
        timing.baseline_recall_task_ns = recall_ns;

        let t0 = measure.then(Instant::now);
        let mut ctx = cognitive_memory_context_for_recall(owner, input.sequence_id, &recall)?;
        if let Some(summary) = active {
            next.last_summary_tick = Some(tick);
            next.summary = Some(Arc::new(summary));
        }
        if let Some(summary) = &next.summary {
            ctx.concept = summary.0.clone();
            ctx.gap = summary.1.clone();
        }
        let t1 = measure.then(Instant::now);
        let projection =
            cognitive_projection_for_draft(&routed, &recall, input.sequence_id, predictor, &next.object_evidence)?;
        ctx = alife_runtime::canonical_preparation::cognitive_context_with_attention_and_projection(
            ctx, attention, projection,
        )?;
        let t2 = measure.then(Instant::now);
        let mut recall = recall.with_validated_cognitive_context_runtime(ctx)?;
        memory.bank().populate_blockage_support(&mut recall)?;
        let (frame, memory_recall) = recall.finalize_validated(routed)?;
        let t3 = measure.then(Instant::now);
        if measure {
            timing.routed_context_task_ns = span_ns(t0, t1);
            timing.cognitive_projection_task_ns = span_ns(t1, t2);
            timing.routed_finalize_task_ns = span_ns(t2, t3);
            timing.topology_concept_task_ns = span_ns(t0, t3);
        }

        stage = "GPU memory upload";
        let tu = measure.then(Instant::now);
        let memory_upload = job.upload(&frame, &memory_recall)?;
        timing.gpu_upload_task_ns = tu.map_or(0, elapsed_ns);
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

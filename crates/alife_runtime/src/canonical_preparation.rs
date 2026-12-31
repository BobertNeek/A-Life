//! Shared canonical cognition preparation used by explicit neural execution backends.
//! Processor placement never changes organism, memory or biochemical ownership.

use alife_core::cognitive_context::{
    CognitiveCandidateInput, CognitiveContinuationV1, CognitiveObjectEvidence, CognitivePredictionView,
    CognitiveProjectionFrame,
};
use alife_core::predictive::{GroundedSuccessorPredictor, PredictionCategoryCoverage};
use alife_core::ContractResult;
use alife_core::{ContractError as Sce, *};
use alife_world::{grounded_peripheral_summaries, GroundedCandidateBinding, HeadlessWorld};
use std::collections::BTreeMap;

use crate::bail_if;

pub use alife_core::topology::{active_topology, ActiveContextLimits};

pub type ObjectTopologyEvidence = BTreeMap<TrackedObjectId, (NormalizedScalar, NormalizedScalar)>;

fn clamped_unit(v: f32) -> Result<NormalizedScalar, Sce> {
    NormalizedScalar::new(v.clamp(0.0, 1.0))
}

pub fn cognitive_memory_context_for_recall(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    recall: &PreparedMemoryRecall,
) -> ContractResult<CognitiveContextFrame> {
    let mut ctx = CognitiveContextFrame::empty(organism_id, sequence_id, recall.context().tick)?;
    for c in recall.context().candidates.iter().take(MAX_CONTEXT_MEMORY_EXPECTANCIES) {
        if let Some((memory_id, value)) = c.best_family_source.zip(c.family_value.first().copied()) {
            ctx.memory.expectancies.push(CognitiveMemoryExpectancy {
                memory_id,
                expected_valence: SignedValence::new(value.clamp(-1.0, 1.0))?,
                confidence: clamped_unit(c.family_confidence.raw())?,
            });
        }
    }
    Ok(ctx)
}

pub fn apply_predecision_attention_evidence(
    summaries: &mut [PeripheralSummary],
    body_need: f32,
    memory_evidence: &[FinalizedMemoryAttentionEvidence],
    topology_evidence: &ObjectTopologyEvidence,
    r: NeuralReceptorEffects,
) -> ContractResult<()> {
    r.validate_contract()?;
    for s in summaries {
        if let StableFocusIdentity::TrackedObject(id) = s.identity {
            let &(concept, gap) = topology_evidence.get(&id).ok_or(Sce::InvalidPerceptionFrame)?;
            (s.salience.concept, s.salience.gap_voltage) = (concept, gap);
            if let Some(m) = memory_evidence.iter().find(|m| m.tracked_object_id == Some(id)) {
                s.salience.memory_expectancy =
                    clamped_unit(m.salience.raw() * (0.5 * r.projection_gain + 0.5 * r.consolidation_gate))?;
            }
        }
        let sl = &mut s.salience;
        sl.drive = clamped_unit(body_need * r.interoceptive_gain)?;
        sl.peripheral_intensity =
            clamped_unit(sl.peripheral_intensity.raw() * r.regional_excitability * r.attention_gain)?;
        sl.concept = clamped_unit(sl.concept.raw() * r.projection_gain)?;
        sl.gap_voltage = clamped_unit(sl.gap_voltage.raw() - r.local_threshold_shift)?;
        sl.novelty = NormalizedScalar::new(sl.novelty.raw().max(r.structural_growth_gate * 0.25))?;
        sl.uncertainty = NormalizedScalar::new(sl.uncertainty.raw().max(r.sleep_gate * 0.25))?;
        s.validate_contract()?;
    }
    Ok(())
}

fn route_focal_owned(
    draft: PerceptionFrameDraft,
    attention: &AttentionFrame,
    novelty: Option<f32>,
) -> Result<PerceptionFrameDraft, Sce> {
    let rank = |c: &ActionCandidate| {
        let id = match c.observation {
            CandidateObservationRef::ObjectSlot(slot) => draft
                .grounded_object_slots()
                .get(usize::from(slot))
                .map(|s| StableFocusIdentity::TrackedObject(s.tracked_object_id)),
            _ => None,
        };
        (
            id.and_then(|id| attention.focal_targets.iter().position(|f| *f == id)).unwrap_or(usize::MAX),
            c.candidate_index,
        )
    };
    if draft.candidates().windows(2).all(|p| rank(&p[0]) <= rank(&p[1])) {
        return match novelty {
            Some(n) => draft.with_remembered_novelty(n),
            None => Ok(draft),
        };
    }
    let mut candidates = draft.candidates().to_vec();
    candidates.sort_by_key(rank);
    for (i, c) in candidates.iter_mut().enumerate() {
        c.candidate_index = u16::try_from(i).map_err(|_| Sce::InvalidActionCandidate)?;
    }
    match novelty {
        Some(n) => draft.with_candidates_and_remembered_novelty(candidates, n),
        None => draft.with_candidates(candidates),
    }
}

fn route_observed_focal_inner(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
    novelty: Option<f32>,
) -> Result<PerceptionFrameDraft, Sce> {
    attention.validate_contract()?;
    bail_if!(
        attention.organism_id != draft.organism_id() || attention.world_tick != draft.tick(),
        Sce::InvalidDecisionEvidence
    );
    let foci: Vec<_> = attention
        .focal_targets
        .iter()
        .filter_map(|id| match id {
            StableFocusIdentity::TrackedObject(id) => Some(*id),
            _ => None,
        })
        .collect();
    let needs_focus = foci.iter().any(|&obj| {
        draft.grounded_object_slots().iter().find(|s| s.tracked_object_id == obj).is_some_and(|s| {
            !draft.candidates().iter().any(|c| c.observation == CandidateObservationRef::ObjectSlot(s.slot_index))
        })
    });
    let observed = match binding.filter(|_| needs_focus) {
        Some(b) => draft.clone().with_candidates(b.candidates_for_foci(draft, &foci)?)?,
        None => draft.clone(),
    };
    route_focal_owned(observed, attention, novelty)
}

pub fn route_observed_focal_candidates_with_novelty(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
    novelty: f32,
) -> ContractResult<PerceptionFrameDraft> {
    route_observed_focal_inner(draft, attention, binding, Some(novelty))
}

pub fn route_observed_focal_candidates(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
) -> ContractResult<PerceptionFrameDraft> {
    route_observed_focal_inner(draft, attention, binding, None)
}

pub fn route_focal_candidates(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
) -> ContractResult<PerceptionFrameDraft> {
    attention.validate_contract()?;
    route_focal_owned(draft.clone(), attention, None)
}

fn attach_attention(ctx: &mut CognitiveContextFrame, attention: AttentionFrame) {
    ctx.peripheral.summaries = attention.peripheral_summaries.clone();
    ctx.focal.identities = attention.focal_targets.clone();
    ctx.focal.salience = attention.salience_components.clone();
    ctx.focal.hysteresis = attention.hysteresis;
    let (b, r) = (&mut ctx.budget, attention.budget_receipt);
    (b.peripheral_capacity, b.focal_capacity, b.work_used, b.work_limit) =
        (r.peripheral_capacity, r.focal_capacity, r.work_units, r.work_units);
    ctx.attention = attention;
}

pub fn cognitive_context_with_attention_and_projection(
    mut context: CognitiveContextFrame,
    attention: AttentionFrame,
    projection: CognitiveProjectionFrame,
) -> ContractResult<CognitiveContextFrame> {
    attach_attention(&mut context, attention);
    context.cognitive_projection = Some(projection);
    context.validate_contract_with_validated_projection()?;
    Ok(context)
}

pub fn bound_alias_evidence(
    draft: &PerceptionFrameDraft,
    ledger: &LanguageGroundingLedger,
) -> BTreeMap<TrackedObjectId, NormalizedScalar> {
    let words = &draft.sensory().language_context;
    draft
        .grounded_object_slots()
        .iter()
        .filter_map(|slot| {
            let confidence = ledger.alias_material_match(words, slot, draft.tick());
            (confidence > 0.0).then_some((slot.tracked_object_id, NormalizedScalar(confidence)))
        })
        .collect()
}

pub fn topology_evidence_for_draft(
    draft: &PerceptionFrameDraft,
    topology: &TopologySidecar,
    active: &CognitiveConceptView,
    gaps: &CognitiveGapView,
) -> ContractResult<ObjectTopologyEvidence> {
    draft.validate_contract()?;
    let mut evidence = BTreeMap::new();
    for slot in draft.grounded_object_slots() {
        let id = slot.tracked_object_id;
        if let std::collections::btree_map::Entry::Vacant(e) = evidence.entry(id) {
            id.validate()?;
            let (mut matched, mut concept_match) = (Vec::new(), 0.0_f32);
            for c in active.active_concepts.iter().filter_map(|c| topology.map().concept(c.concept_id)) {
                if c.bindings.objects.contains(&id) {
                    matched.push(c.id);
                    concept_match = concept_match.max(c.confidence.raw() * c.salience.raw());
                }
            }
            let gap_match = gaps
                .active_gaps
                .iter()
                .filter_map(|g| topology.map().gap(g.gap_id))
                .filter(|g| g.source_concepts.iter().any(|cid| matched.contains(cid)))
                .map(|g| g.curiosity_voltage.raw() * g.salience.raw())
                .fold(0.0, f32::max);
            e.insert((clamped_unit(concept_match)?, clamped_unit(gap_match)?));
        }
    }
    Ok(evidence)
}

pub fn cognitive_projection_for_draft(
    draft: &PerceptionFrameDraft,
    recall: &PreparedMemoryRecall,
    sequence_id: ExperienceSequenceId,
    predictor: &GroundedSuccessorPredictor,
    topology_evidence: &ObjectTopologyEvidence,
) -> ContractResult<CognitiveProjectionFrame> {
    draft.validate_contract()?;
    recall.validate_for_draft(draft)?;
    sequence_id.validate()?;
    let body = draft.body().neural_projection(draft.sensor_profile());
    let src = grounded_semantic_state(
        body.pose.translation,
        body.velocity.linear,
        draft.homeostasis(),
        predictor.extra_components(),
    )?;
    let (src_digest, mem_cands) = (draft.base_digest().0, &recall.context().candidates);
    bail_if!(mem_cands.len() != draft.candidates().len(), Sce::InvalidMemoryQuery);
    let (forecast_available, prepared) = (predictor.has_acquired_state(), predictor.prepare_source_state(&src)?);
    let mut object_priors = BTreeMap::<TrackedObjectId, NormalizedScalar>::new();
    let mut candidates = Vec::with_capacity(draft.candidates().len());
    for (i, candidate) in draft.candidates().iter().enumerate() {
        let idx = u16::try_from(i).map_err(|_| Sce::InvalidActionCandidate)?;
        bail_if!(candidate.candidate_index != idx || mem_cands[i].candidate_index != idx, Sce::InvalidMemoryQuery);
        let tracked_object_id = match candidate.observation {
            CandidateObservationRef::None => None,
            CandidateObservationRef::ObjectSlot(slot_index) => {
                let slot =
                    draft.grounded_object_slots().get(usize::from(slot_index)).ok_or(Sce::InvalidPerceptionFrame)?;
                bail_if!(slot.slot_index != slot_index, Sce::InvalidPerceptionFrame);
                slot.tracked_object_id.validate()?;
                Some(slot.tracked_object_id)
            }
        };
        let (concept_match, gap_match) = match tracked_object_id {
            Some(id) => *topology_evidence.get(&id).ok_or(Sce::InvalidPerceptionFrame)?,
            None => (NormalizedScalar(0.0), NormalizedScalar(0.0)),
        };
        let mc = &mem_cands[i];
        let mean_abs = mc.target_latent.iter().map(|v| v.abs()).sum::<f32>() / mc.target_latent.len() as f32;
        let prior_residual = NormalizedScalar::new(unit_scalar(mc.target_confidence.raw() * mean_abs)?)?;
        if let Some(id) = tracked_object_id {
            object_priors
                .entry(id)
                .and_modify(|p| *p = NormalizedScalar(p.raw().max(prior_residual.raw())))
                .or_insert(prior_residual);
        }
        let mut prediction = predictor.predict_prepared(
            &prepared,
            &src,
            &JointMotorCondition::from_single_candidate_direct(candidate)?,
        )?;
        prediction.source_digest = src_digest;
        let candidate_feature_digest =
            recall.candidate_feature_digest(i).map_or_else(|| candidate.feature_digest(), Ok)?;
        candidates.push(CognitiveCandidateInput {
            candidate_index: idx,
            candidate_feature_digest,
            tracked_object_id,
            prediction,
            forecast_available,
            continuation: None,
            concept_match,
            gap_match,
            prior_residual,
        });
    }
    let objects = object_priors
        .into_iter()
        .map(|(tracked_object_id, prior_residual)| {
            let &(concept_match, gap_match) =
                topology_evidence.get(&tracked_object_id).ok_or(Sce::InvalidPerceptionFrame)?;
            Ok(CognitiveObjectEvidence { tracked_object_id, concept_match, gap_match, prior_residual })
        })
        .collect::<Result<Vec<_>, Sce>>()?;
    let projection =
        CognitiveProjectionFrame { schema_version: 1, base_frame_digest: draft.base_digest(), candidates, objects };
    projection.validate_contract()?;
    Ok(projection)
}

fn extend_candidate_continuations(
    projection: &mut CognitiveProjectionFrame,
    draft: &PerceptionFrameDraft,
    predictor: &GroundedSuccessorPredictor,
) -> Result<(), Sce> {
    if !predictor.has_acquired_state() {
        return Ok(());
    }
    let cat_unc = |c: PredictionCategoryCoverage| match c.modelled_categories + c.unmodelled_categories {
        0 => 1.0,
        t => f32::from(c.unmodelled_categories) / f32::from(t),
    };
    let pairs = draft
        .candidates()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kind == ActionKind::Move && c.action_id == alife_world::HeadlessActionIds::APPROACH)
        .filter_map(|(first, c)| {
            let target = c.target.entity?;
            let second = draft
                .candidates()
                .iter()
                .position(|o| o.kind == ActionKind::Inspect && o.target.entity == Some(target))?;
            Some((first, second))
        })
        .take(4);
    for (first, second) in pairs {
        let (cur, fol) = (&projection.candidates[first], &projection.candidates[second]);
        let predicted = SemanticStateVector::new(cur.prediction.predicted_successor.clone())?;
        let mut prediction = predictor.predict(&predicted, &fol.prediction.motor_condition)?;
        prediction.source_digest = predicted.canonical_digest()?;
        let uncertainty = NormalizedScalar::new(
            cat_unc(cur.prediction.category_coverage).max(cat_unc(prediction.category_coverage)),
        )?;
        projection.candidates[first].continuation = Some(CognitiveContinuationV1 {
            candidate_index: fol.candidate_index,
            candidate_feature_digest: fol.candidate_feature_digest,
            prediction,
            uncertainty,
        });
    }
    projection.validate_contract()
}

fn bounded_scalar(v: f32) -> Result<f32, Sce> {
    bail_if!(!v.is_finite(), Sce::NonFiniteFloat);
    Ok((0.5 + 0.5 * (v / (1.0 + v.abs()))).clamp(0.0, 1.0))
}
fn unit_scalar(v: f32) -> Result<f32, Sce> {
    bail_if!(!v.is_finite(), Sce::NonFiniteFloat);
    Ok(v.clamp(0.0, 1.0))
}

pub fn grounded_semantic_state_from_frame(
    frame: &PerceptionFrame,
    predictor: &GroundedSuccessorPredictor,
) -> ContractResult<SemanticStateVector> {
    let body = frame.body().neural_projection(frame.sensor_profile());
    grounded_semantic_state(
        body.pose.translation,
        body.velocity.linear,
        frame.homeostasis(),
        predictor.extra_components(),
    )
}

fn grounded_semantic_state(
    pos: Vec3f,
    vel: Vec3f,
    homeostasis: &HomeostaticSnapshot,
    extra: u8,
) -> Result<SemanticStateVector, Sce> {
    let d = homeostasis.drives.to_array();
    let mut values = Vec::with_capacity(13 + usize::from(extra));
    for v in [pos.x, pos.y, pos.z, vel.x, vel.y, vel.z] {
        values.push(bounded_scalar(v)?);
    }
    for &v in &d[..7] {
        values.push(unit_scalar(v)?);
    }
    if extra > 0 {
        let h = homeostasis.hormones.to_array();
        for v in d[7..10].iter().chain(&h[..5]).copied().chain(d[..8].iter().map(|v| v * v)).take(usize::from(extra)) {
            values.push(unit_scalar(v)?);
        }
    }
    SemanticStateVector::new(values)
}

pub fn grounded_successor_state(
    world: &HeadlessWorld,
    world_entity_id: WorldEntityId,
    biology_after: &BiochemistryState,
    profile: SensorProfile,
    predictor: &GroundedSuccessorPredictor,
) -> ContractResult<SemanticStateVector> {
    let object = world.entity(world_entity_id).ok_or(Sce::InvalidId)?;
    let body = object.grounded_observer_body(profile.has_terrain_vision()).neural_projection(profile);
    let vel = if profile == SensorProfile::PrivilegedAffordanceV1 { Vec3f::ZERO } else { body.velocity.linear };
    grounded_semantic_state(body.pose.translation, vel, &biology_after.homeostasis, predictor.extra_components())
}

pub fn build_prediction_evidence(
    base: &CognitivePredictionView,
    target: &PredictionTargetReceipt,
    errors: &[f32],
    category_coverage: PredictionCategoryCoverage,
) -> ContractResult<(CognitivePredictionView, f32)> {
    let prediction_error: Vec<_> =
        errors.iter().map(|&e| NormalizedScalar::new(e.abs().clamp(0.0, 1.0))).collect::<Result<_, _>>()?;
    let mae = if errors.is_empty() {
        0.0
    } else {
        prediction_error.iter().map(|s| s.raw()).sum::<f32>() / errors.len() as f32
    };
    let mut prediction = base.clone();
    prediction.source_digest = target.source_digest;
    prediction.semantic_state_abi = target.source_state.abi_version;
    prediction.source_state = Some(target.source_state.clone());
    prediction.prediction_error = prediction_error;
    prediction.motor_condition_magnitude = clamped_unit(target.motor_condition_magnitude)?;
    prediction.category_coverage = Some(category_coverage);
    prediction.validate_contract()?;
    Ok((prediction, mae))
}

pub fn attention_selection_policy_for(phenotype: &BrainPhenotype) -> AttentionSelectionPolicy {
    let cap = phenotype.cognitive_architecture().attention_capacity();
    AttentionSelectionPolicy { focal_capacity: cap, requested_focal_count: cap, ..AttentionSelectionPolicy::default() }
}

pub fn predictor_for_phenotype(phenotype: &BrainPhenotype) -> ContractResult<GroundedSuccessorPredictor> {
    GroundedSuccessorPredictor::for_newborn(phenotype)
}

pub fn sleep_consolidation_config_for(phenotype: &BrainPhenotype) -> ContractResult<SleepConsolidationConfig> {
    let mut config = SleepConsolidationConfig::reference();
    config.memory_max_records_after =
        config.memory_max_records_after.min(phenotype.cognitive_architecture().allocation().episodic_capacity as usize);
    config.sleep_pressure_threshold =
        NormalizedScalar::new(phenotype.cognitive_architecture().sleep_trigger_threshold())?;
    config.validate_contract()?;
    Ok(config)
}

#[derive(Debug, Clone)]
pub struct CanonicalPreparationInput {
    pub lookahead_enabled: bool,
    pub alias_evidence: BTreeMap<TrackedObjectId, NormalizedScalar>,
    pub draft: PerceptionFrameDraft,
    pub candidate_binding: Option<GroundedCandidateBinding>,
    pub sequence_id: ExperienceSequenceId,
    pub homeostasis: HomeostaticSnapshot,
    pub hysteresis: HysteresisState,
    pub policy: AttentionSelectionPolicy,
    pub context_limits: ActiveContextLimits,
    pub neural_receptors: NeuralReceptorFrame,
    pub receptor_effects: NeuralReceptorEffects,
}

#[derive(Debug, PartialEq)]
pub struct CanonicalPreparedFrame {
    pub frame: PerceptionFrame,
    pub memory_recall: FinalizedMemoryRecall,
}

pub struct CanonicalPreparationOutcome {
    pub result: Result<CanonicalPreparedFrame, ContractError>,
    pub stage: &'static str,
    pub hysteresis: Option<HysteresisState>,
    pub timing: CanonicalPreparationTiming,
}

struct Clock(Option<std::time::Instant>);
impl Clock {
    fn new(measure: bool) -> Self {
        Self(measure.then(std::time::Instant::now))
    }
    fn span(start: Option<std::time::Instant>, end: Option<std::time::Instant>) -> u64 {
        start.zip(end).map_or(0, |(s, e)| e.saturating_duration_since(s).as_nanos().min(u64::MAX as u128) as u64)
    }
    fn lap(&mut self) -> u64 {
        let Some(prev) = self.0 else { return 0 };
        let now = std::time::Instant::now();
        self.0 = Some(now);
        Self::span(Some(prev), Some(now))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CanonicalPreparationTiming {
    pub episodic_retrieval_task_ns: u64,
    pub attention_context_task_ns: u64,
    pub topology_concept_task_ns: u64,
    pub gpu_upload_task_ns: u64,
    pub baseline_recall_task_ns: u64,
    pub baseline_context_task_ns: u64,
    pub baseline_attention_evidence_task_ns: u64,
    pub routed_recall_task_ns: u64,
    pub routed_context_task_ns: u64,
    pub cognitive_projection_task_ns: u64,
    pub routed_finalize_task_ns: u64,
    pub routed_validate_task_ns: u64,
}

impl CanonicalPreparationTiming {
    pub fn accumulate(&mut self, other: &Self) {
        macro_rules! add { ($($f:ident),+) => { $(self.$f = self.$f.saturating_add(other.$f);)+ }; }
        add!(
            episodic_retrieval_task_ns,
            attention_context_task_ns,
            topology_concept_task_ns,
            gpu_upload_task_ns,
            baseline_recall_task_ns,
            baseline_context_task_ns,
            baseline_attention_evidence_task_ns,
            routed_recall_task_ns,
            routed_context_task_ns,
            cognitive_projection_task_ns,
            routed_finalize_task_ns,
            routed_validate_task_ns
        );
    }
}

pub fn selected_focal_novelty(attention: &AttentionFrame) -> f32 {
    let (sum, count) = attention
        .focal_targets
        .iter()
        .zip(&attention.salience_components)
        .filter(|(id, _)| matches!(id, StableFocusIdentity::TrackedObject(_)))
        .fold((0.0_f32, 0usize), |(s, c), (_, sal)| (s + sal.novelty.raw(), c + 1));
    sum / count.max(1) as f32
}

pub fn prepare_canonical_game_frame(
    input: &CanonicalPreparationInput,
    memory: &MemorySidecarState,
    topology: &TopologySidecar,
    predictor: &GroundedSuccessorPredictor,
    measure: bool,
) -> CanonicalPreparationOutcome {
    let (draft, tick, seq) = (&input.draft, input.draft.tick(), input.sequence_id);
    let (mut stage, mut hysteresis, mut timing) = ("baseline recall", None, CanonicalPreparationTiming::default());
    let result = (|| {
        input.neural_receptors.validate_contract()?;
        input.receptor_effects.validate_contract()?;
        bail_if!(
            input.neural_receptors.source_tick != tick
                || input.receptor_effects.source_tick != tick
                || input.homeostasis.tick != tick
                || input.neural_receptors.source_chemistry_version != input.receptor_effects.source_chemistry_version,
            Sce::InvalidDecisionEvidence
        );
        let mut clk = Clock::new(measure);
        let ep_start = clk.0;
        seq.validate()?;
        clk.lap();
        let prepared_recall = memory.recall_frame(draft)?;
        timing.baseline_recall_task_ns = clk.lap();
        let (concept, gap) = active_topology(topology, input.context_limits)?;
        timing.baseline_context_task_ns = clk.lap();
        stage = "baseline attention evidence";
        let memory_evidence = prepared_recall.attention_evidence_for_validated_draft(draft)?;
        timing.baseline_attention_evidence_task_ns = clk.lap();
        timing.episodic_retrieval_task_ns = Clock::span(ep_start, clk.0);

        let (org, bank) = (draft.organism_id(), memory.bank());
        let mut summaries = grounded_peripheral_summaries(draft.grounded_object_slots())?;
        let mut topo_ev = topology_evidence_for_draft(draft, topology, &concept, &gap)?;
        for (obj, &conf) in &input.alias_evidence {
            NormalizedScalar::new(conf.raw())?;
            let (c, _) = topo_ev.get_mut(obj).ok_or(Sce::InvalidPerceptionFrame)?;
            if conf.raw() > c.raw() {
                *c = conf;
            }
        }
        let body_need = input.homeostasis.drives.to_array().into_iter().fold(0.0, f32::max);
        for s in &mut summaries {
            if let StableFocusIdentity::TrackedObject(id) = s.identity {
                s.salience.novelty = NormalizedScalar::new(1.0 - bank.object_familiarity(org, id, memory.profile()))?;
            }
        }
        apply_predecision_attention_evidence(
            &mut summaries,
            body_need,
            &memory_evidence,
            &topo_ev,
            input.receptor_effects,
        )?;
        stage = "attention selection";
        let attention = select_focal_targets(org, seq, tick, &summaries, input.hysteresis, input.policy)?;
        hysteresis = Some(attention.hysteresis);
        stage = "focal routing";
        let routed_draft = route_observed_focal_candidates_with_novelty(
            draft,
            &attention,
            input.candidate_binding.as_ref(),
            selected_focal_novelty(&attention),
        )?;
        timing.attention_context_task_ns = clk.lap();

        let topo_start = clk.0;
        stage = "routed recall";
        let routed_recall = if routed_draft.base_digest() == draft.base_digest() {
            prepared_recall
        } else {
            memory.recall_frame(&routed_draft)?
        };
        timing.routed_recall_task_ns = clk.lap();
        let mut ctx = cognitive_memory_context_for_recall(org, seq, &routed_recall)?;
        (ctx.concept, ctx.gap) = (concept, gap);
        attach_attention(&mut ctx, attention);
        ctx.validate_contract()?;
        timing.routed_context_task_ns = clk.lap();
        stage = "cognitive projection";
        let mut proj = cognitive_projection_for_draft(&routed_draft, &routed_recall, seq, predictor, &topo_ev)?;
        if input.lookahead_enabled {
            extend_candidate_continuations(&mut proj, &routed_draft, predictor)?;
        }
        ctx.cognitive_projection = Some(proj);
        ctx.validate_contract()?;
        timing.cognitive_projection_task_ns = clk.lap();
        stage = "routed finalization";
        let mut prepared_recall = routed_recall.with_cognitive_context(ctx)?;
        bank.populate_blockage_support(&mut prepared_recall)?;
        let (frame, memory_recall) = prepared_recall.finalize_validated(routed_draft)?;
        timing.routed_finalize_task_ns = clk.lap();
        #[cfg(debug_assertions)]
        memory_recall.validate_for_frame(&frame)?;
        timing.routed_validate_task_ns = clk.lap();
        timing.topology_concept_task_ns = Clock::span(topo_start, clk.0);
        Ok(CanonicalPreparedFrame { frame, memory_recall })
    })();
    CanonicalPreparationOutcome { result, stage, hysteresis, timing }
}

pub fn foundation_construction_development(
    genome: &BrainGenome,
    capacity: &BrainCapacityClass,
    development: &DevelopmentState,
) -> ContractResult<DevelopmentState> {
    development.validate_contract()?;
    bail_if!(development.genome_id != genome.id, Sce::PhenotypeCompile);
    if !matches!(
        capacity.id(),
        BrainCapacityClass::N512_ID | BrainCapacityClass::N1024_ID | BrainCapacityClass::N2048_ID
    ) {
        return Ok(development.clone());
    }
    let mut c = development.clone();
    (c.age_ticks, c.maturation, c.sleep_cycle_count, c.consolidation_cycle_count, c.last_sleep_tick) =
        (Tick::ZERO, NormalizedScalar::new(1.0)?, 0, 0, None);
    c.enabled_lobes.clear();
    c.active_sensor_channels.clear();
    c.active_motor_affordances.clear();
    c.open_critical_periods.clear();
    c.validate_contract()?;
    Ok(c)
}

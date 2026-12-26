//! Shared canonical cognition preparation used by explicit neural execution backends.
//! Processor placement never changes organism, memory or biochemical ownership.
use alife_core::cognitive_context::{
    CognitiveCandidateInput, CognitiveContinuationV1, CognitiveObjectEvidence, CognitivePredictionView,
    CognitiveProjectionFrame,
};
use alife_core::predictive::{GroundedSuccessorPredictor, PredictionCategoryCoverage};
use alife_core::*;
use alife_world::{grounded_peripheral_summaries, GroundedCandidateBinding, HeadlessWorld};
use std::collections::BTreeMap;

pub type ObjectTopologyEvidence = BTreeMap<TrackedObjectId, (NormalizedScalar, NormalizedScalar)>;

pub fn cognitive_memory_context_for_recall(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    recall: &PreparedMemoryRecall,
) -> Result<CognitiveContextFrame, ScaffoldContractError> {
    let mut ctx = CognitiveContextFrame::empty(organism_id, sequence_id, recall.context().tick)?;
    for c in recall.context().candidates.iter().take(MAX_CONTEXT_MEMORY_EXPECTANCIES) {
        if let Some((memory_id, value)) = c.best_family_source.zip(c.family_value.first().copied()) {
            ctx.memory.expectancies.push(CognitiveMemoryExpectancy {
                memory_id,
                expected_valence: SignedValence::new(value.clamp(-1.0, 1.0))?,
                confidence: NormalizedScalar::new(c.family_confidence.raw().clamp(0.0, 1.0))?,
            });
        }
    }
    Ok(ctx)
}

pub use alife_core::topology::{active_topology, ActiveContextLimits};

pub fn apply_predecision_attention_evidence(
    summaries: &mut [PeripheralSummary],
    body_need: f32,
    memory_evidence: &[FinalizedMemoryAttentionEvidence],
    topology_evidence: &ObjectTopologyEvidence,
    r: NeuralReceptorEffects,
) -> Result<(), ScaffoldContractError> {
    r.validate_contract()?;
    for s in summaries {
        if let StableFocusIdentity::TrackedObject(id) = s.identity {
            let &(concept, gap) = topology_evidence.get(&id).ok_or(ScaffoldContractError::InvalidPerceptionFrame)?;
            s.salience.concept = concept;
            s.salience.gap_voltage = gap;
            if let Some(m) = memory_evidence.iter().find(|m| m.tracked_object_id == Some(id)) {
                s.salience.memory_expectancy = NormalizedScalar::new(
                    (m.salience.raw() * (0.5 * r.projection_gain + 0.5 * r.consolidation_gate)).clamp(0.0, 1.0),
                )?;
            }
        }
        s.salience.drive = NormalizedScalar::new((body_need * r.interoceptive_gain).clamp(0.0, 1.0))?;
        s.salience.peripheral_intensity = NormalizedScalar::new(
            (s.salience.peripheral_intensity.raw() * r.regional_excitability * r.attention_gain).clamp(0.0, 1.0),
        )?;
        s.salience.concept = NormalizedScalar::new((s.salience.concept.raw() * r.projection_gain).clamp(0.0, 1.0))?;
        s.salience.gap_voltage =
            NormalizedScalar::new((s.salience.gap_voltage.raw() - r.local_threshold_shift).clamp(0.0, 1.0))?;
        s.salience.novelty = NormalizedScalar::new(s.salience.novelty.raw().max(r.structural_growth_gate * 0.25))?;
        s.salience.uncertainty = NormalizedScalar::new(s.salience.uncertainty.raw().max(r.sleep_gate * 0.25))?;
        s.validate_contract()?;
    }
    Ok(())
}

fn focal_tracked_id(attention: &AttentionFrame) -> Option<TrackedObjectId> {
    match attention.focal_targets.first().copied() {
        Some(StableFocusIdentity::TrackedObject(id)) => Some(id),
        _ => None,
    }
}

fn route_focal_owned(
    draft: PerceptionFrameDraft,
    attention: &AttentionFrame,
    novelty: Option<f32>,
) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
    let apply_novelty = |d: PerceptionFrameDraft| match novelty {
        Some(n) => d.with_remembered_novelty(n),
        None => Ok(d),
    };
    let rank = |c: &ActionCandidate| {
        let identity = match c.observation {
            CandidateObservationRef::ObjectSlot(slot) => draft
                .grounded_object_slots()
                .get(usize::from(slot))
                .map(|s| StableFocusIdentity::TrackedObject(s.tracked_object_id)),
            _ => None,
        };
        let position = identity.and_then(|id| attention.focal_targets.iter().position(|f| *f == id));
        (position.unwrap_or(usize::MAX), c.candidate_index)
    };
    if draft.candidates().windows(2).all(|p| rank(&p[0]) <= rank(&p[1])) {
        return apply_novelty(draft);
    }
    let mut candidates = draft.candidates().to_vec();
    candidates.sort_by_key(rank);
    for (i, c) in candidates.iter_mut().enumerate() {
        c.candidate_index = u16::try_from(i).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?;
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
) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
    attention.validate_contract()?;
    if attention.organism_id != draft.organism_id() || attention.world_tick != draft.tick() {
        return Err(ScaffoldContractError::InvalidDecisionEvidence);
    }
    let focal = focal_tracked_id(attention);
    if let Some(binding) = binding.filter(|b| b.coverage_plan().is_some()) {
        let initial_work = draft.candidate_opportunity_coverage().map_or(0, |r| r.work_units());
        let (candidates, receipt) = binding.candidates_for_focus_with_coverage(draft, focal, initial_work)?;
        let observed = match receipt {
            Some(r) => draft.clone().with_candidates_and_opportunity_coverage(candidates, r)?,
            None => draft.clone().with_candidates(candidates)?,
        };
        return route_focal_owned(observed, attention, novelty);
    }
    let foci = attention
        .focal_targets
        .iter()
        .filter_map(|id| match id {
            StableFocusIdentity::TrackedObject(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    let needs_focus = foci.iter().copied().any(|obj| {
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

fn route_observed_focal_candidates_with_active(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
) -> Result<(PerceptionFrameDraft, Option<alife_world::ActiveApproachOpportunityReceipt>), ScaffoldContractError> {
    if let Some(binding) = binding.filter(|b| b.active_approach_enabled()) {
        attention.validate_contract()?;
        if attention.organism_id != draft.organism_id() || attention.world_tick != draft.tick() {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let charged = draft.candidate_opportunity_coverage().map_or(0, |r| r.work_units());
        let (candidates, coverage, proof) =
            binding.candidates_for_focus_with_active_opportunity(draft, focal_tracked_id(attention), charged)?;
        let observed = match coverage {
            Some(r) => draft.clone().with_candidates_and_opportunity_coverage(candidates, r)?,
            None => draft.clone().with_candidates(candidates)?,
        };
        return Ok((route_focal_owned(observed, attention, None)?, Some(proof)));
    }
    Ok((route_observed_focal_inner(draft, attention, binding, None)?, None))
}

pub fn route_observed_focal_candidates_with_novelty(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
    novelty: f32,
) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
    route_observed_focal_inner(draft, attention, binding, Some(novelty))
}

pub fn route_observed_focal_candidates(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
    binding: Option<&GroundedCandidateBinding>,
) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
    route_observed_focal_inner(draft, attention, binding, None)
}

pub fn route_focal_candidates(
    draft: &PerceptionFrameDraft,
    attention: &AttentionFrame,
) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
    attention.validate_contract()?;
    route_focal_owned(draft.clone(), attention, None)
}

fn attach_attention(ctx: &mut CognitiveContextFrame, attention: AttentionFrame) {
    ctx.peripheral.summaries = attention.peripheral_summaries.clone();
    ctx.focal.identities = attention.focal_targets.clone();
    ctx.focal.salience = attention.salience_components.clone();
    ctx.focal.hysteresis = attention.hysteresis;
    ctx.budget.peripheral_capacity = attention.budget_receipt.peripheral_capacity;
    ctx.budget.focal_capacity = attention.budget_receipt.focal_capacity;
    ctx.budget.work_used = attention.budget_receipt.work_units;
    ctx.budget.work_limit = attention.budget_receipt.work_units;
    ctx.attention = attention;
}

pub fn cognitive_context_with_attention(
    mut context: CognitiveContextFrame,
    attention: AttentionFrame,
) -> Result<CognitiveContextFrame, ScaffoldContractError> {
    attach_attention(&mut context, attention);
    context.validate_contract()?;
    Ok(context)
}

pub fn cognitive_context_with_projection(
    mut context: CognitiveContextFrame,
    projection: CognitiveProjectionFrame,
) -> Result<CognitiveContextFrame, ScaffoldContractError> {
    context.cognitive_projection = Some(projection);
    context.validate_contract()?;
    Ok(context)
}

pub fn cognitive_context_with_attention_and_projection(
    mut context: CognitiveContextFrame,
    attention: AttentionFrame,
    projection: CognitiveProjectionFrame,
) -> Result<CognitiveContextFrame, ScaffoldContractError> {
    attach_attention(&mut context, attention);
    context.cognitive_projection = Some(projection);
    context.validate_contract_with_validated_projection()?;
    Ok(context)
}

pub fn tracked_object_id_for_candidate(
    draft: &PerceptionFrameDraft,
    candidate: &ActionCandidate,
) -> Result<Option<TrackedObjectId>, ScaffoldContractError> {
    match candidate.observation {
        CandidateObservationRef::None => Ok(None),
        CandidateObservationRef::ObjectSlot(slot_index) => {
            let slot = draft
                .grounded_object_slots()
                .get(usize::from(slot_index))
                .ok_or(ScaffoldContractError::InvalidPerceptionFrame)?;
            if slot.slot_index != slot_index {
                return Err(ScaffoldContractError::InvalidPerceptionFrame);
            }
            slot.tracked_object_id.validate()?;
            Ok(Some(slot.tracked_object_id))
        }
    }
}

fn target_prior_residual(candidate: &CandidateMemoryContextV1) -> Result<NormalizedScalar, ScaffoldContractError> {
    let mean_abs = candidate.target_latent.iter().map(|v| v.abs()).sum::<f32>() / candidate.target_latent.len() as f32;
    let residual = candidate.target_confidence.raw() * mean_abs;
    if residual.is_finite() {
        NormalizedScalar::new(residual.clamp(0.0, 1.0))
    } else {
        Err(ScaffoldContractError::NonFiniteFloat)
    }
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
) -> Result<ObjectTopologyEvidence, ScaffoldContractError> {
    draft.validate_contract()?;
    let mut evidence = BTreeMap::new();
    for slot in draft.grounded_object_slots() {
        if let std::collections::btree_map::Entry::Vacant(e) = evidence.entry(slot.tracked_object_id) {
            e.insert(target_bound_topology_scores(slot.tracked_object_id, topology, active, gaps)?);
        }
    }
    Ok(evidence)
}

fn target_bound_topology_scores(
    id: TrackedObjectId,
    topology: &TopologySidecar,
    active: &CognitiveConceptView,
    gaps: &CognitiveGapView,
) -> Result<(NormalizedScalar, NormalizedScalar), ScaffoldContractError> {
    id.validate()?;
    let mut matched = Vec::new();
    let mut concept_match = 0.0_f32;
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
    Ok((NormalizedScalar::new(concept_match.clamp(0.0, 1.0))?, NormalizedScalar::new(gap_match.clamp(0.0, 1.0))?))
}

pub fn cognitive_projection_for_draft(
    draft: &PerceptionFrameDraft,
    recall: &PreparedMemoryRecall,
    sequence_id: ExperienceSequenceId,
    predictor: &GroundedSuccessorPredictor,
    topology_evidence: &ObjectTopologyEvidence,
) -> Result<CognitiveProjectionFrame, ScaffoldContractError> {
    draft.validate_contract()?;
    recall.validate_for_draft(draft)?;
    sequence_id.validate()?;
    let source_state = grounded_semantic_state_from_draft(draft, predictor)?;
    let source_digest = draft.base_digest().0;
    let memory_candidates = &recall.context().candidates;
    if memory_candidates.len() != draft.candidates().len() {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }

    let forecast_available = predictor.has_acquired_state();
    let prepared_source = predictor.prepare_source_state(&source_state)?;
    let mut object_priors: Vec<(TrackedObjectId, NormalizedScalar)> =
        Vec::with_capacity(draft.grounded_object_slots().len());
    let mut candidates = Vec::with_capacity(draft.candidates().len());
    for (index, candidate) in draft.candidates().iter().enumerate() {
        let expected_index = u16::try_from(index).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?;
        if candidate.candidate_index != expected_index || memory_candidates[index].candidate_index != expected_index {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let tracked_object_id = tracked_object_id_for_candidate(draft, candidate)?;
        let (concept_match, gap_match) = match tracked_object_id {
            Some(id) => *topology_evidence.get(&id).ok_or(ScaffoldContractError::InvalidPerceptionFrame)?,
            None => (NormalizedScalar(0.0), NormalizedScalar(0.0)),
        };
        let prior_residual = target_prior_residual(&memory_candidates[index])?;
        if let Some(id) = tracked_object_id {
            if let Some((_, p)) = object_priors.iter_mut().find(|(oid, _)| *oid == id) {
                *p = NormalizedScalar(p.raw().max(prior_residual.raw()));
            } else {
                object_priors.push((id, prior_residual));
            }
        }
        let motor_condition = JointMotorCondition::from_single_candidate_direct(candidate)?;
        let mut prediction = predictor.predict_prepared(&prepared_source, &source_state, &motor_condition)?;
        prediction.source_digest = source_digest;
        let candidate_feature_digest = match recall.candidate_feature_digest(index) {
            Some(d) => d,
            None => candidate.feature_digest()?,
        };
        candidates.push(CognitiveCandidateInput {
            candidate_index: expected_index,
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

    object_priors.sort_unstable_by_key(|(id, _)| *id);
    let objects = object_priors
        .into_iter()
        .map(|(tracked_object_id, prior_residual)| {
            let &(concept_match, gap_match) =
                topology_evidence.get(&tracked_object_id).ok_or(ScaffoldContractError::InvalidPerceptionFrame)?;
            Ok(CognitiveObjectEvidence { tracked_object_id, concept_match, gap_match, prior_residual })
        })
        .collect::<Result<Vec<_>, ScaffoldContractError>>()?;

    let projection =
        CognitiveProjectionFrame { schema_version: 1, base_frame_digest: draft.base_digest(), candidates, objects };
    projection.validate_contract()?;
    Ok(projection)
}

fn extend_candidate_continuations(
    projection: &mut CognitiveProjectionFrame,
    draft: &PerceptionFrameDraft,
    predictor: &GroundedSuccessorPredictor,
) -> Result<(), ScaffoldContractError> {
    if !predictor.has_acquired_state() {
        return Ok(());
    }
    let mut proposals = [(0usize, 0usize); 4];
    let mut proposal_count = 0usize;
    for (first, c) in draft.candidates().iter().enumerate() {
        if c.kind == ActionKind::Move && c.action_id == alife_world::HeadlessActionIds::APPROACH {
            if let Some(target) = c.target.entity {
                if let Some(second) = draft
                    .candidates()
                    .iter()
                    .position(|o| o.kind == ActionKind::Inspect && o.target.entity == Some(target))
                {
                    proposals[proposal_count] = (first, second);
                    proposal_count += 1;
                    if proposal_count == proposals.len() {
                        break;
                    }
                }
            }
        }
    }
    let cat_unc = |cov: PredictionCategoryCoverage| {
        let count = cov.modelled_categories + cov.unmodelled_categories;
        if count == 0 {
            1.0
        } else {
            f32::from(cov.unmodelled_categories) / f32::from(count)
        }
    };
    for &(first, second) in &proposals[..proposal_count] {
        let (current, following) = (&projection.candidates[first], &projection.candidates[second]);
        let predicted = SemanticStateVector::new(current.prediction.predicted_successor.clone())?;
        let mut prediction = predictor.predict(&predicted, &following.prediction.motor_condition)?;
        prediction.source_digest = predicted.canonical_digest()?;
        let uncertainty = NormalizedScalar::new(
            cat_unc(current.prediction.category_coverage).max(cat_unc(prediction.category_coverage)),
        )?;
        projection.candidates[first].continuation = Some(CognitiveContinuationV1 {
            candidate_index: following.candidate_index,
            candidate_feature_digest: following.candidate_feature_digest,
            prediction,
            uncertainty,
        });
    }
    projection.validate_contract()
}

fn bounded_scalar(v: f32) -> Result<f32, ScaffoldContractError> {
    if v.is_finite() {
        Ok((0.5 + 0.5 * (v / (1.0 + v.abs()))).clamp(0.0, 1.0))
    } else {
        Err(ScaffoldContractError::NonFiniteFloat)
    }
}
fn unit_scalar(v: f32) -> Result<f32, ScaffoldContractError> {
    if v.is_finite() {
        Ok(v.clamp(0.0, 1.0))
    } else {
        Err(ScaffoldContractError::NonFiniteFloat)
    }
}

pub fn grounded_semantic_state_from_frame(
    frame: &PerceptionFrame,
    predictor: &GroundedSuccessorPredictor,
) -> Result<SemanticStateVector, ScaffoldContractError> {
    let body = frame.body().neural_projection(frame.sensor_profile());
    grounded_semantic_state(
        body.pose.translation,
        body.velocity.linear,
        frame.homeostasis(),
        predictor.extra_components(),
    )
}

pub fn grounded_semantic_state_from_draft(
    draft: &PerceptionFrameDraft,
    predictor: &GroundedSuccessorPredictor,
) -> Result<SemanticStateVector, ScaffoldContractError> {
    let body = draft.body().neural_projection(draft.sensor_profile());
    grounded_semantic_state(
        body.pose.translation,
        body.velocity.linear,
        draft.homeostasis(),
        predictor.extra_components(),
    )
}

fn grounded_semantic_state(
    pos: Vec3f,
    vel: Vec3f,
    homeostasis: &HomeostaticSnapshot,
    extra: u8,
) -> Result<SemanticStateVector, ScaffoldContractError> {
    let d = homeostasis.drives.to_array();
    let mut values = vec![
        bounded_scalar(pos.x)?,
        bounded_scalar(pos.y)?,
        bounded_scalar(pos.z)?,
        bounded_scalar(vel.x)?,
        bounded_scalar(vel.y)?,
        bounded_scalar(vel.z)?,
        unit_scalar(d[0])?,
        unit_scalar(d[1])?,
        unit_scalar(d[2])?,
        unit_scalar(d[3])?,
        unit_scalar(d[4])?,
        unit_scalar(d[5])?,
        unit_scalar(d[6])?,
    ];
    if extra > 0 {
        // Larger brains can predict the other active interoceptive channels
        // and the second moments of drive intensities. Exclude retired lane
        // ten, internal-only hormones, and every privileged world signal.
        let hormones = homeostasis.hormones.to_array();
        let additional = d[7..10].iter().chain(&hormones[..5]).copied().chain(d[..8].iter().map(|v| v * v));
        for value in additional.take(usize::from(extra)) {
            values.push(unit_scalar(value)?);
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
) -> Result<SemanticStateVector, ScaffoldContractError> {
    let object = world.entity(world_entity_id).ok_or(ScaffoldContractError::InvalidId)?;
    let velocity = match profile {
        SensorProfile::GroundedObjectSlotsV1
        | SensorProfile::GroundedTerrainVisionV1
        | SensorProfile::GroundedTerrainObjectPortsV2 => object.grounded_physical.velocity,
        SensorProfile::PrivilegedAffordanceV1 => Vec3f::ZERO,
    };
    let position = if profile.has_terrain_vision() { Vec3f::ZERO } else { object.position };
    grounded_semantic_state(position, velocity, &biology_after.homeostasis, predictor.extra_components())
}

pub fn apply_prediction_evidence(
    context: &mut CognitiveContextFrame,
    target: &PredictionTargetReceipt,
    errors: &[f32],
    category_coverage: PredictionCategoryCoverage,
) -> Result<f32, ScaffoldContractError> {
    let (prediction, mae) = build_prediction_evidence(&context.prediction, target, errors, category_coverage)?;
    context.prediction = prediction;
    context.validate_contract()?;
    Ok(mae)
}

pub fn build_prediction_evidence(
    base: &CognitivePredictionView,
    target: &PredictionTargetReceipt,
    errors: &[f32],
    category_coverage: PredictionCategoryCoverage,
) -> Result<(CognitivePredictionView, f32), ScaffoldContractError> {
    let mut sum = 0.0_f32;
    let mut prediction_error = Vec::with_capacity(errors.len());
    for &e in errors {
        let bounded = e.abs().clamp(0.0, 1.0);
        sum += bounded;
        prediction_error.push(NormalizedScalar::new(bounded)?);
    }
    let mae = if errors.is_empty() { 0.0 } else { sum / errors.len() as f32 };
    let mut prediction = base.clone();
    prediction.source_digest = target.source_digest;
    prediction.semantic_state_abi = target.source_state.abi_version;
    prediction.source_state = Some(target.source_state.clone());
    prediction.prediction_error = prediction_error;
    prediction.motor_condition_magnitude = NormalizedScalar::new(target.motor_condition_magnitude.clamp(0.0, 1.0))?;
    prediction.category_coverage = Some(category_coverage);
    prediction.validate_contract()?;
    Ok((prediction, mae))
}

pub fn attention_selection_policy_for(phenotype: &BrainPhenotype) -> AttentionSelectionPolicy {
    let cap = phenotype.cognitive_architecture().attention_capacity();
    AttentionSelectionPolicy { focal_capacity: cap, requested_focal_count: cap, ..AttentionSelectionPolicy::default() }
}

pub fn predictor_for_phenotype(
    phenotype: &BrainPhenotype,
) -> Result<GroundedSuccessorPredictor, ScaffoldContractError> {
    GroundedSuccessorPredictor::for_newborn(phenotype)
}

pub fn sleep_consolidation_config_for(
    phenotype: &BrainPhenotype,
) -> Result<SleepConsolidationConfig, ScaffoldContractError> {
    let mut config = SleepConsolidationConfig::reference();
    // The legacy promotion limit cannot exceed the inherited bank. Candidate
    // replay already joins only retained records, even when its journal is longer.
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
    pub active_approach_opportunity: Option<alife_world::ActiveApproachOpportunityReceipt>,
    pub frame: PerceptionFrame,
    pub memory_recall: FinalizedMemoryRecall,
    pub joint_comparison_sources: Option<Vec<alife_core::memory::JointMembershipSourceV1>>,
    pub joint_ordinary_success2275: Option<(PerceptionFrame, FinalizedMemoryRecall)>,
    pub joint_ingest_outcome_basis2286: Option<OrdinaryIngestOutcomeBasis2286>,
}

pub struct CanonicalPreparationOutcome {
    pub result: Result<CanonicalPreparedFrame, ScaffoldContractError>,
    pub stage: &'static str,
    pub hysteresis: Option<HysteresisState>,
    pub timing: CanonicalPreparationTiming,
}

fn elapsed_ns(start: std::time::Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn span_ns(start: Option<std::time::Instant>, end: Option<std::time::Instant>) -> u64 {
    match (start, end) {
        (Some(start), Some(end)) => end.saturating_duration_since(start).as_nanos().min(u64::MAX as u128) as u64,
        _ => 0,
    }
}

/// Summed per-organism elapsed task nanoseconds for CPU cognition preparation stages.
/// Parent stages (`episodic_retrieval_task_ns`, `attention_context_task_ns`,
/// `topology_concept_task_ns`, `gpu_upload_task_ns`) are mutually disjoint within one task;
/// `baseline_*` are included in `episodic_retrieval_task_ns` and
/// `routed_*`/`cognitive_projection_task_ns` are included in `topology_concept_task_ns`.
/// When rows run across parallel workers, summed task time can exceed enclosing wall time.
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
    focal_novelty(attention, |_, s| s.novelty.raw())
}

pub fn focal_novelty(
    attention: &AttentionFrame,
    value: impl Fn(TrackedObjectId, &alife_core::SalienceComponents) -> f32,
) -> f32 {
    let mut sum = 0.0;
    let mut count = 0;
    for (identity, salience) in attention.focal_targets.iter().zip(&attention.salience_components) {
        if let StableFocusIdentity::TrackedObject(id) = identity {
            sum += value(*id, salience);
            count += 1;
        }
    }
    sum / count.max(1) as f32
}

macro_rules! def_prepare_frame {
    ($($name:ident => ($family:expr, $joint:expr, $game:expr)),+ $(,)?) => {
        $(
            pub fn $name(
                input: &CanonicalPreparationInput, memory: &MemorySidecarState,
                topology: &TopologySidecar, predictor: &GroundedSuccessorPredictor, measure: bool,
            ) -> CanonicalPreparationOutcome {
                prepare_canonical_frame_impl(input, memory, topology, predictor, measure, $family, $joint, $game, None)
            }
        )+
    };
}

def_prepare_frame! {
    prepare_canonical_frame => (false, 0, false),
    prepare_canonical_game_frame => (false, 0, true),
    prepare_canonical_frame_with_family_sources => (true, 0, false),
    prepare_canonical_frame_with_joint_membership => (false, 1, false),
    prepare_canonical_frame_joint_applied => (false, 2, false),
    prepare_canonical_frame_joint_withheld => (false, 3, false),
    prepare_canonical_frame_joint_contact_applied2266 => (false, 4, false),
    prepare_canonical_frame_joint_contact_withheld2266 => (false, 5, false),
    prepare_canonical_frame_joint_contact_query_applied2273 => (false, 6, false),
    prepare_canonical_frame_joint_contact_query_withheld2273 => (false, 7, false),
    prepare_canonical_frame_joint_contact_success2275 => (false, 8, false),
    prepare_canonical_frame_joint_non_ingest_applied2278 => (false, 10, false),
    prepare_canonical_frame_joint_non_ingest_withheld2278 => (false, 11, false),
    prepare_canonical_frame_joint_ingest_outcome2286 => (false, 12, false),
    prepare_canonical_frame_joint_ingest_direct2295 => (false, 14, false),
}

/// Prepare an explicitly grown drive-memory brain for the research GPU route.
/// Attention, candidate routing, cognitive projection and finalization stay
/// canonical. Attention still reads only the ordinary evidence.
pub fn prepare_canonical_frame_with_drive_memory(
    input: &CanonicalPreparationInput,
    memory: &MemorySidecarState,
    topology: &TopologySidecar,
    predictor: &GroundedSuccessorPredictor,
    measure: bool,
    brain: &BrainPhenotype,
    chemistry: &BiochemistryState,
) -> CanonicalPreparationOutcome {
    prepare_canonical_frame_impl(input, memory, topology, predictor, measure, false, 0, false, Some((brain, chemistry)))
}

#[allow(clippy::too_many_arguments)]
fn prepare_canonical_frame_impl(
    input: &CanonicalPreparationInput,
    memory: &MemorySidecarState,
    topology: &TopologySidecar,
    predictor: &GroundedSuccessorPredictor,
    measure: bool,
    family_sources: bool,
    joint: u8,
    game_choice: bool,
    drive_memory: Option<(&BrainPhenotype, &BiochemistryState)>,
) -> CanonicalPreparationOutcome {
    let draft = &input.draft;
    let tick_before = draft.tick();
    let (mut stage, mut hysteresis, mut timing) = ("baseline recall", None, CanonicalPreparationTiming::default());
    let now = || measure.then(std::time::Instant::now);
    let result = (|| {
        input.neural_receptors.validate_contract()?;
        input.receptor_effects.validate_contract()?;
        if input.neural_receptors.source_tick != tick_before
            || input.receptor_effects.source_tick != tick_before
            || input.homeostasis.tick != tick_before
            || input.neural_receptors.source_chemistry_version != input.receptor_effects.source_chemistry_version
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let t_ep = now();
        let seq = input.sequence_id;
        seq.validate()?;
        // Share the ordinary draft reuse rule. An unchanged routed draft
        // needs only one retrieval, even when drive evidence is requested.
        let recall = |draft: &PerceptionFrameDraft| match drive_memory {
            Some((brain, chemistry)) => {
                if chemistry.homeostasis != input.homeostasis {
                    return Err(ScaffoldContractError::LearningEvidenceMismatch);
                }
                memory.recall_frame_with_drive_memory(draft, brain, chemistry)
            }
            None => memory.recall_frame(draft),
        };
        let t_b0 = now();
        let prepared_recall = recall(draft)?;
        let t_b1 = now();
        let (concept, gap) = active_topology(topology, input.context_limits)?;
        let t_b2 = now();
        stage = "baseline attention evidence";
        let memory_evidence = prepared_recall.attention_evidence_for_validated_draft(draft)?;
        let t_b3 = now();
        if measure {
            timing.baseline_recall_task_ns = span_ns(t_b0, t_b1);
            timing.baseline_context_task_ns = span_ns(t_b1, t_b2);
            timing.baseline_attention_evidence_task_ns = span_ns(t_b2, t_b3);
            timing.episodic_retrieval_task_ns = timing.episodic_retrieval_task_ns.saturating_add(span_ns(t_ep, t_b3));
        }

        let t_attn = now();
        let mut summaries = grounded_peripheral_summaries(draft.grounded_object_slots())?;
        let mut topo_ev = topology_evidence_for_draft(draft, topology, &concept, &gap)?;
        for (obj, &conf) in &input.alias_evidence {
            NormalizedScalar::new(conf.raw())?;
            let (concept, _) = topo_ev.get_mut(obj).ok_or(ScaffoldContractError::InvalidPerceptionFrame)?;
            if conf.raw() > concept.raw() {
                *concept = conf;
            }
        }
        let body_need = input.homeostasis.drives.to_array().into_iter().fold(0.0, f32::max);
        for s in &mut summaries {
            if let StableFocusIdentity::TrackedObject(id) = s.identity {
                s.salience.novelty = NormalizedScalar::new(
                    1.0 - memory.bank().object_familiarity(draft.organism_id(), id, memory.profile()),
                )?;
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
        let attention =
            select_focal_targets(draft.organism_id(), seq, tick_before, &summaries, input.hysteresis, input.policy)?;
        hysteresis = Some(attention.hysteresis);
        stage = "focal routing";
        let (routed_draft, active_approach_opportunity) =
            route_observed_focal_candidates_with_active(draft, &attention, input.candidate_binding.as_ref())?;
        let routed_draft = routed_draft.with_remembered_novelty(selected_focal_novelty(&attention))?;
        timing.attention_context_task_ns =
            timing.attention_context_task_ns.saturating_add(t_attn.map_or(0, elapsed_ns));

        let t_topo = now();
        stage = "routed recall";
        let (mut joint_comparison_sources, mut joint_ordinary_success2275, mut joint_ingest_outcome_basis2286) =
            (None, None, None);
        let routed_recall = match joint {
            14 => {
                let (j, src, basis) = memory.recall_frame_joint_ingest_direct2295(&routed_draft)?;
                joint_ingest_outcome_basis2286 = Some(basis);
                joint_comparison_sources = Some(src);
                j
            }
            12 => {
                let (j, src, basis) = memory.recall_frame_joint_ingest_outcome_basis2286(&routed_draft)?;
                joint_ingest_outcome_basis2286 = Some(basis);
                joint_comparison_sources = Some(src);
                j
            }
            10 | 11 => {
                let (p, src) = memory.recall_frame_joint_non_ingest_comparison2278(&routed_draft, joint == 10)?;
                joint_comparison_sources = Some(src);
                p
            }
            8 => {
                let (j, src, ord) = memory.recall_frame_joint_contact_success_basis2275(&routed_draft)?;
                let (ord_frame, ord) = ord.finalize(routed_draft.clone())?;
                ord.validate_for_frame(&ord_frame)?;
                joint_ordinary_success2275 = Some((ord_frame, ord));
                joint_comparison_sources = Some(src);
                j
            }
            6 | 7 => {
                let (p, src) = memory.recall_frame_joint_contact_query_comparison2273(&routed_draft, joint == 6)?;
                joint_comparison_sources = Some(src);
                p
            }
            4 | 5 => {
                let (p, src) = memory.recall_frame_joint_contact_comparison2266(&routed_draft, joint == 4)?;
                joint_comparison_sources = Some(src);
                p
            }
            2.. => {
                let (r, src) = memory.recall_frame_joint_comparison(&routed_draft, joint == 2)?;
                joint_comparison_sources = Some(src);
                r
            }
            1 => memory.recall_frame_with_joint_membership(&routed_draft)?,
            0 if family_sources => memory.recall_frame_with_family_sources(&routed_draft)?,
            0 if routed_draft.base_digest() == draft.base_digest() => prepared_recall,
            0 => recall(&routed_draft)?,
        };
        let t_r1 = now();
        let mut ctx = cognitive_memory_context_for_recall(draft.organism_id(), seq, &routed_recall)?;
        ctx.concept = concept;
        ctx.gap = gap;
        let ctx = cognitive_context_with_attention(ctx, attention)?;
        let t_r2 = now();
        stage = "cognitive projection";
        let mut proj = cognitive_projection_for_draft(&routed_draft, &routed_recall, seq, predictor, &topo_ev)?;
        if input.lookahead_enabled {
            extend_candidate_continuations(&mut proj, &routed_draft, predictor)?;
        }
        let ctx = cognitive_context_with_projection(ctx, proj)?;
        let t_r3 = now();
        stage = "routed finalization";
        let mut prepared_recall = routed_recall.with_cognitive_context(ctx)?;
        if game_choice {
            memory.bank().populate_blockage_support(&mut prepared_recall)?;
        }
        let (frame, memory_recall) = prepared_recall.finalize_validated(routed_draft)?;
        let t_r4 = now();
        #[cfg(debug_assertions)]
        memory_recall.validate_for_frame(&frame)?;
        let t_r5 = now();
        if measure {
            timing.routed_recall_task_ns = span_ns(t_topo, t_r1);
            timing.routed_context_task_ns = span_ns(t_r1, t_r2);
            timing.cognitive_projection_task_ns = span_ns(t_r2, t_r3);
            timing.routed_finalize_task_ns = span_ns(t_r3, t_r4);
            timing.routed_validate_task_ns = span_ns(t_r4, t_r5);
            timing.topology_concept_task_ns = timing.topology_concept_task_ns.saturating_add(span_ns(t_topo, t_r5));
        }

        Ok(CanonicalPreparedFrame {
            active_approach_opportunity,
            frame,
            memory_recall,
            joint_comparison_sources,
            joint_ordinary_success2275,
            joint_ingest_outcome_basis2286,
        })
    })();
    CanonicalPreparationOutcome { result, stage, hysteresis, timing }
}

pub fn foundation_construction_development(
    genome: &BrainGenome,
    capacity: &BrainCapacityClass,
    development: &DevelopmentState,
) -> Result<DevelopmentState, ScaffoldContractError> {
    development.validate_contract()?;
    if development.genome_id != genome.id {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    if !matches!(
        capacity.id(),
        BrainCapacityClass::N512_ID | BrainCapacityClass::N1024_ID | BrainCapacityClass::N2048_ID
    ) {
        return Ok(development.clone());
    }
    let mut c = development.clone();
    c.age_ticks = Tick::ZERO;
    c.maturation = NormalizedScalar::new(1.0)?;
    c.enabled_lobes.clear();
    c.active_sensor_channels.clear();
    c.active_motor_affordances.clear();
    c.open_critical_periods.clear();
    c.sleep_cycle_count = 0;
    c.consolidation_cycle_count = 0;
    c.last_sleep_tick = None;
    c.validate_contract()?;
    Ok(c)
}

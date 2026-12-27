//! Lab-only recall of a failed forward step at the very next decision.
//! Portable execution queries retain visual mean/max. The ordered fan and
//! gaze are available only at the live seal and the current decision.
//! Keep one transient cue beside the bank, cold until a fresh block on restore.
//! Only the retained, single-command episode can supply a family prediction.
//! Neither action selection nor the ordinary blockage readout is involved.

use super::*;
use crate::{ActionTarget, BodySnapshot, MotorChannel, SensorProfile, SensorySnapshot, Vec3f, Velocity};
use std::sync::{Arc, Weak};

// HeadlessActionIds::STEP_FORWARD. The engine-neutral core cannot depend on
// World. Also check the grounded body-forward descriptor, never just this ID.
const STEP_FORWARD: ActionId = ActionId(105);

#[derive(Debug, Clone, Copy, PartialEq)]
struct Cue {
    gaze: crate::Quatf,
    fan: [f32; crate::SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
    touch_and_ground: [f32; 2],
}

impl Cue {
    fn sensed(profile: SensorProfile, body: BodySnapshot, sensory: &SensorySnapshot) -> Option<Self> {
        if profile != SensorProfile::GroundedTerrainVisionV1 {
            return None;
        }
        let body = body.neural_projection(profile);
        let channels = &sensory.channels;
        // Require stationary proprioception, ground contact, empty grip and
        // actual visual input. Never compare world positions or entity IDs.
        if body.velocity != Velocity::ZERO
            || channels.tactile_contact[1] <= 0.0
            || channels.tactile_contact[2] != 0.0
            || !channels.visual_affordance.iter().any(|&ray| ray > 0.0)
        {
            return None;
        }
        Some(Self {
            gaze: body.pose.rotation,
            fan: channels.visual_affordance,
            touch_and_ground: [channels.tactile_contact[0], channels.tactile_contact[1]],
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct GroundedBlock {
    id: MemoryId,
    owner: OrganismId,
    sequence: ExperienceSequenceId,
    event_tick: Tick,
    index: u16,
    cue: Cue,
    family_value: [f32; MEMORY_VALUE_V1_COUNT],
    confidence: f32,
}

fn forward(candidate: &crate::ActionCandidate) -> bool {
    candidate.action_id == STEP_FORWARD
        && candidate.kind == ActionKind::Move
        && candidate.family == CandidateActionFamily::Approach
        && candidate.observation == crate::CandidateObservationRef::None
        && candidate.target == ActionTarget::NONE
        && candidate.features.0[1] == 1.0
        && candidate.features.0[19] == 1.0
}

// A prepared frame cannot keep the episode alive across another admission.
// Branches and undo snapshots own independent lifetimes.
#[derive(Debug, PartialEq)]
pub(super) struct RecentBlock(Arc<GroundedBlock>);

impl Clone for RecentBlock {
    fn clone(&self) -> Self {
        Self(Arc::new(*self.0))
    }
}

impl GroundedBlock {
    pub(super) fn retained(mut self, kind: MemoryUpdateKind) -> Option<RecentBlock> {
        self.id = match kind {
            MemoryUpdateKind::Merged { into } => into,
            MemoryUpdateKind::Inserted { inserted } | MemoryUpdateKind::Evicted { inserted, .. } => inserted,
            _ => return None,
        };
        Some(RecentBlock(Arc::new(self)))
    }
}

/// Borrow the exact ordinary outcome row before a merge can average it
/// across different places. Publish it only after a successful admission.
pub(super) fn observe(patch: &ExperiencePatch, record: &CandidateMemoryRecordV2) -> Option<GroundedBlock> {
    if record.family_value[0] >= 0.0 || record.confidence <= 0.0 {
        return None;
    }
    let frame = patch.pre_action().perception();
    let outcome = patch.outcome();
    // A sibling can rotate the body even with zero net translation. Restrict
    // this experiment to a sole locomotion command and its own World receipt.
    let [command] = patch.selected_bundle()?.channels.as_slice() else { return None };
    let [receipt] = outcome.joint.as_ref()?.channel_outcomes.as_slice() else { return None };
    let evidence = receipt.execution_evidence?;
    let index = patch.decision().episodic_key()?.query().candidate_index();
    if command.channel != MotorChannel::Locomotion
        || command.primitive != STEP_FORWARD
        || command.target.is_some()
        || command.intensity.raw() <= 0.0
        || command.direction != Vec3f::ZERO
        || receipt.channel != command.channel
        || evidence.primitive != command.primitive
        || evidence.command_target.is_some()
        || evidence.succeeded
        || outcome.success
        || outcome.physical != receipt.physical
        || receipt.physical.contact != PhysicalContactKind::Blocked
        || receipt.physical.displacement != Vec3f::ZERO
        || receipt.physical.target_entity.is_some()
        // World reports zero effort for player-held or led creatures.
        || receipt.physical.energy_cost.raw() <= 0.0
        || evidence.body_inputs.energy >= 0.0
        || frame.tick().raw().checked_add(1) != Some(outcome.outcome_tick.raw())
        || !forward(frame.candidates().get(usize::from(index))?)
    {
        return None;
    }
    let cue = Cue::sensed(frame.sensor_profile(), frame.body(), frame.sensory())?;

    Some(GroundedBlock {
        id: record.memory_id,
        owner: frame.organism_id(),
        sequence: patch.header().sequence_id,
        event_tick: outcome.outcome_tick,
        index,
        cue,
        // Exactly the native one-source family estimate. Signed biological
        // valence, measured success, danger and signed ATP change, all in
        // [-1, 1]. Confidence is unitless, with ordinary time retention.
        family_value: record.family_value,
        confidence: record.confidence * candidate_recall::retention_factor(record, outcome.outcome_tick),
    })
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Probe {
    reason: Option<&'static str>,
    sequence: Option<ExperienceSequenceId>,
    index: Option<u16>,
    cue_match: bool,
    before: Option<CandidateMemoryContextV1>,
    work: u64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Pending {
    probe: Probe,
    live: Weak<GroundedBlock>,
    similarity: f32,
}

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.probe == other.probe && self.similarity == other.similarity && self.live.upgrade() == other.live.upgrade()
    }
}

/// Validate the fresh cue against the current draft and the retained
/// execution, including on a scalar-cache hit. Never edit the cache.
pub(super) fn stage(bank: &MemoryBank, draft: &PerceptionFrameDraft, queries: &[CandidateMemoryQueryV2]) -> Pending {
    let mut pending = Pending::default();
    pending.probe.reason = check(bank, draft, queries, &mut pending).err();
    pending
}

fn check(
    bank: &MemoryBank,
    draft: &PerceptionFrameDraft,
    queries: &[CandidateMemoryQueryV2],
    pending: &mut Pending,
) -> Result<(), &'static str> {
    let recent = &bank.recent_block.as_ref().ok_or("no_fresh_negative_block")?.0;
    let probe = &mut pending.probe;
    probe.sequence = Some(recent.sequence);
    probe.index = Some(recent.index);
    probe.work += 1; // Observation seal and current owner/clock binding.
    let store = &bank.candidate_store;
    if recent.event_tick != draft.tick()
        || recent.owner != draft.organism_id()
        || store.last_sequence_by_organism.get(&recent.owner.raw()) != Some(&recent.sequence.raw())
    {
        return Err("owner_or_tick");
    }
    let index = usize::from(recent.index);
    probe.work += 1; // Grounded descriptor and ordered sensory fan.
    if !draft.candidates().get(index).is_some_and(forward) {
        return Err("candidate");
    }
    probe.cue_match = Cue::sensed(draft.sensor_profile(), draft.body(), draft.sensory()) == Some(recent.cue);
    if !probe.cue_match {
        return Err("cue");
    }
    probe.work += 1; // Single retained ID lookup, no record scan.
    let record = store.records.get(&recent.id.raw()).ok_or("evicted")?;
    let [fact] = executed_action::cached(&record.executed_actions_json) else { return Err("execution") };
    let query = queries.get(index).ok_or("query")?;
    probe.work += 1; // Exact retained channel and candidate identity.
    if record.source_sequence_id != recent.sequence
        || fact.source_sequence_id != recent.sequence
        || fact.query.tick().raw().checked_add(1) != Some(fact.event_tick.raw())
        || fact.event_tick != query.tick()
        || query.tick() != recent.event_tick
        || fact.query.organism_id() != recent.owner
        || query.organism_id() != recent.owner
        || fact.query.profile() != query.profile()
        || fact.query.candidate_index() != recent.index
        || query.candidate_index() != recent.index
        || fact.query.action_id() != STEP_FORWARD
        || query.action_id() != STEP_FORWARD
        || fact.query.candidate_feature_digest() != query.candidate_feature_digest()
    {
        return Err("execution_binding");
    }
    probe.work += 1; // One executed-query similarity, separate from scalar search.
    let similarity = candidate_recall::family_similarity(query.features(), fact.query.features());
    if !similarity.is_finite() || similarity < MEMORY_MIN_SIMILARITY {
        return Err("similarity");
    }
    if recent.confidence * similarity <= 0.0 {
        return Err("confidence");
    }
    pending.similarity = similarity;
    pending.live = Arc::downgrade(recent);
    Ok(())
}

// The selected key and its ordinary expectation move together through
// decision copies and seal/undo. Re-querying the bank could replace a
// legitimate empty cache hit with evidence from the most recent execution.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RetentionBasis {
    AsSealed,
    Ordinary(Option<[f32; MEMORY_VALUE_V1_COUNT]>),
    Unbound,
}

impl FinalizedMemoryRecall {
    pub(crate) fn ordinary_terrain_row(&self, index: u16) -> Option<&CandidateMemoryContextV1> {
        self.terrain.before.as_ref().filter(|row| row.candidate_index == index)
    }

    pub(crate) fn terrain_retention(&self, selected: u16) -> RetentionBasis {
        match self.ordinary_terrain_row(selected) {
            Some(row) => RetentionBasis::Ordinary(
                (row.family_source_count > 0 && row.family_confidence.raw() > 0.0).then_some(row.family_value),
            ),
            None => RetentionBasis::AsSealed,
        }
    }
}

pub(super) fn retention_family<'a>(
    key: &'a EpisodicDecisionKeyV2,
    frame: &PerceptionFrame,
    sealed: &[f32],
    family: Option<&'a [f32]>,
) -> Result<Option<&'a [f32]>, ScaffoldContractError> {
    match &key.terrain_retention {
        RetentionBasis::Ordinary(values) => Ok(values.as_ref().map(|v| v.as_slice())),
        // Restored checkpoints already include admission in their bank and
        // reject duplicate sequences before merging. An isolated wire patch
        // has the neural row only. If it could be projected, never use it as
        // proof of ordinary retrieval for a new merge.
        RetentionBasis::Unbound
            if frame.context().context_kind() == crate::PerceptionContextKind::EpisodicCandidateV1
                && sealed[15] == 1.0
                && sealed[13] > 0.0
                && sealed[8] < 0.0
                && sealed[9] == 0.0
                && frame.candidates().get(usize::from(key.query().candidate_index())).is_some_and(forward)
                && Cue::sensed(frame.sensor_profile(), frame.body(), frame.sensory()).is_some() =>
        {
            Err(ScaffoldContractError::MissingPhaseData)
        }
        _ => Ok(family),
    }
}

// The memory_sample() inputs consumed by the existing trained decoder.
// Equal weighted values (including either sign of zero) are a true no-op.
fn weighted(row: &CandidateMemoryContextV1) -> [f32; MEMORY_VALUE_V1_COUNT] {
    row.family_value.map(|value| value * row.family_confidence.raw())
}

/// The two game paths bind the current cognitive clock and request their
/// ordinary choice readout. Finish only that route, after attention and
/// prediction have consumed the ordinary rows and before hashing the frame.
/// The scalar search receipt, cognitive context, other memories, support
/// vectors and all cached rows stay as they were.
pub(super) fn project(prepared: &mut PreparedMemoryRecall) -> Result<Probe, ScaffoldContractError> {
    let Pending { mut probe, live, similarity } = std::mem::take(&mut prepared.terrain);
    if prepared.blockage_support.is_none()
        || prepared.family_sources.is_some()
        || prepared.receipt.schema_version != MEMORY_RECALL_SCHEMA_VERSION
        || prepared.encoded_context.context_kind() != crate::PerceptionContextKind::EpisodicCandidateV1
    {
        probe.reason = Some("inactive_route");
        probe.work = 0;
        return Ok(probe);
    }
    if probe.reason.is_none() {
        match (live.upgrade(), &prepared.cognitive_context) {
            (None, _) => probe.reason = Some("superseded"),
            (_, None) => probe.reason = Some("unbound"),
            (Some(recent), Some(ctx))
                if ctx.organism_id == recent.owner
                    && ctx.world_tick == recent.event_tick
                    && recent.sequence.raw().checked_add(1) == Some(ctx.sequence_id.raw()) =>
            {
                let row = &mut prepared.context.candidates[usize::from(recent.index)];
                let before = weighted(row);
                probe.before = Some(*row);
                let fresh = CandidateMemoryContextV1 {
                    family_value: recent.family_value,
                    family_confidence: Confidence::new((recent.confidence * similarity).clamp(0.0, 1.0))?,
                    family_source_count: 1,
                    best_family_source: Some(recent.id),
                    ..*row
                };
                probe.work += 1; // One ordinary family projection.
                if weighted(&fresh) != before {
                    *row = fresh;
                    prepared.encoded_context = prepared.context.to_perception_context_block()?;
                    prepared.receipt.context_digest = prepared.encoded_context.canonical_digest();
                    // Existing accounting convention for re-encoding and hashing.
                    probe.work += 2 * prepared.encoded_context.values().len() as u64;
                }
            }
            _ => probe.reason = Some("sequence"),
        }
    }
    prepared.receipt.execution_evidence_work = prepared.receipt.execution_evidence_work.saturating_add(probe.work);
    Ok(probe)
}

impl FinalizedMemoryRecall {
    /// Diagnostic only. The finalized 16 values are in perception-block
    /// order. Changed lanes are confidence-weighted decoder inputs, before
    /// synaptic weights and gain limits. This is not a GPU readback.
    /// Terrain work is included in the overall execution evidence total.
    pub fn terrain_recall_probe(&self) -> serde_json::Value {
        let probe = &self.terrain;
        let index = probe
            .index
            .filter(|&i| self.candidate_keys.get(usize::from(i)).is_some_and(|k| k.query().action_id() == STEP_FORWARD))
            .or_else(|| {
                self.candidate_keys
                    .iter()
                    .map(EpisodicDecisionKeyV2::query)
                    .find(|q| q.action_id() == STEP_FORWARD)
                    .map(CandidateMemoryQueryV2::candidate_index)
            });
        let row = index.and_then(|i| self.context.candidates.get(usize::from(i)));
        let after = row.map(weighted);
        let before = probe.before.as_ref().map(weighted).or(after);
        let changed: Vec<_> = before
            .into_iter()
            .flatten()
            .zip(after.into_iter().flatten())
            .enumerate()
            .filter_map(|(i, (a, b))| (a != b).then_some(CANDIDATE_FEATURE_COUNT + MEMORY_LATENT_V1_COUNT + i))
            .collect();
        let vector = row.map(|r| {
            r.target_latent
                .into_iter()
                .chain(r.family_value)
                .chain([
                    r.target_confidence.raw(),
                    r.family_confidence.raw(),
                    f32::from(r.target_source_count),
                    f32::from(r.family_source_count),
                ])
                .collect::<Vec<_>>()
        });
        serde_json::json!({
            "eligible": probe.reason.is_none(),
            "reason": probe.reason,
            "retained_sequence": probe.sequence.map(|s| s.raw()),
            "cue_match": probe.cue_match,
            "candidate_index": index,
            "input_changed": !changed.is_empty(),
            "changed_weighted_input_lanes": changed,
            "weighted_family_before": before,
            "weighted_family_after": after,
            "context_candidate": vector,
            "terrain_work": probe.work,
            "execution_evidence_work": self.receipt.execution_evidence_work,
        })
    }
}

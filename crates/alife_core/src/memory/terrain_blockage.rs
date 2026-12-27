//! Lab-only recall of a failed forward step at the very next decision.
//! Portable execution queries retain visual mean/max. The ordered fan and
//! gaze are available only at the live seal and the current decision.
//! Keep one transient cue beside the bank, cold until a fresh block on restore.
//! A cue alone cannot supply support without the matching retained channel.

use super::*;
use crate::{ActionTarget, BodySnapshot, MotorChannel, SensorProfile, SensorySnapshot, Vec3f, Velocity};

// Unit tests can exercise the experiment directly. Downstream builds require
// both headless lab markers. Frontend builds exclude this module entirely.
const LAB: bool = cfg!(any(test, all(feature = "lab-gpu-tests", feature = "lab-world-epoch")));

// HeadlessActionIds::STEP_FORWARD. The engine-neutral core cannot depend on
// World. Also check the grounded body-forward descriptor, never just this ID.
const STEP_FORWARD: ActionId = ActionId(105);
const MAX_CONSECUTIVE: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Cue {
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
pub(super) struct RecentBlock {
    id: MemoryId,
    owner: OrganismId,
    sequence: ExperienceSequenceId,
    event_tick: Tick,
    index: u16,
    cue: Cue,
    confidence: Confidence,
    consecutive: u8,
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

/// Called only after a successful bank transaction. Every other observation
/// (including an ignored event) breaks the chain. Undo restores the old cue.
pub(super) fn observe(
    previous: Option<RecentBlock>,
    patch: &ExperiencePatch,
    kind: MemoryUpdateKind,
) -> Option<RecentBlock> {
    if !LAB {
        return None;
    }
    let id = match kind {
        MemoryUpdateKind::Merged { into } => into,
        MemoryUpdateKind::Inserted { inserted } | MemoryUpdateKind::Evicted { inserted, .. } => inserted,
        _ => return None,
    };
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
    let owner = frame.organism_id();
    let sequence = patch.header().sequence_id;
    let consecutive = previous
        .filter(|p| {
            p.owner == owner
                && p.event_tick == frame.tick()
                && p.sequence.raw().checked_add(1) == Some(sequence.raw())
                && p.cue == cue
        })
        .map_or(1, |p| (p.consecutive + 1).min(MAX_CONSECUTIVE));
    Some(RecentBlock {
        id,
        owner,
        sequence,
        event_tick: outcome.outcome_tick,
        index,
        cue,
        confidence: command.confidence,
        consecutive,
    })
}

/// Both the audited and intermittent routes use the current validated draft,
/// even when the scalar recall cache hits. No cue enters that cache.
pub(super) fn current_cue(bank: &MemoryBank, draft: &PerceptionFrameDraft) -> Option<Cue> {
    let recent = bank.recent_block?;
    if recent.event_tick != draft.tick()
        || recent.owner != draft.organism_id()
        || !forward(draft.candidates().get(usize::from(recent.index))?)
    {
        return None;
    }
    Cue::sensed(draft.sensor_profile(), draft.body(), draft.sensory())
}

pub(super) fn extend(
    bank: &MemoryBank,
    prepared: &PreparedMemoryRecall,
    mut support: Vec<f32>,
    mut work: u64,
) -> (Vec<f32>, u64) {
    let (Some(recent), Some(cue), Some(ctx)) = (bank.recent_block, prepared.terrain_cue, &prepared.cognitive_context)
    else {
        return (support, work);
    };
    work += 1; // One bounded contextual lookup, including the ordered fan.
    let store = &bank.candidate_store;
    let index = usize::from(recent.index);
    if cue != recent.cue
        || prepared.receipt.input_generation != store.generation
        || ctx.organism_id != recent.owner
        || ctx.world_tick != recent.event_tick
        || recent.sequence.raw().checked_add(1) != Some(ctx.sequence_id.raw())
        || store.last_sequence_by_organism.get(&recent.owner.raw()) != Some(&recent.sequence.raw())
    {
        return (support, work);
    }
    work += 1; // One retained ID lookup, no record scan.
    let Some(record) = store.records.get(&recent.id.raw()) else { return (support, work) };
    let [fact] = executed_action::cached(&record.executed_actions_json) else { return (support, work) };
    let Some(query) = prepared.candidate_queries.get(index) else { return (support, work) };
    work += 1; // Match the exact execution and fresh candidate.
    if record.source_sequence_id != recent.sequence
        || fact.source_sequence_id != recent.sequence
        || fact.event_tick != query.tick()
        || query.tick() != recent.event_tick
        || fact.query.organism_id() != recent.owner
        || query.organism_id() != recent.owner
        || fact.query.profile() != query.profile()
        || fact.query.action_id() != STEP_FORWARD
        || query.action_id() != STEP_FORWARD
        || fact.query.candidate_feature_digest() != query.candidate_feature_digest()
    {
        return (support, work);
    }
    let similarity = candidate_recall::family_similarity(query.features(), fact.query.features());
    if similarity >= MEMORY_MIN_SIMILARITY {
        // Existing unitless support at age zero. Only consecutive, matching
        // observations count. A merged episode can span many places.
        work += 1;
        let count = f32::from(recent.consecutive);
        support[index] = (similarity * recent.confidence.raw() * (count / (count + 1.0))).clamp(0.0, 1.0);
    }
    (support, work)
}

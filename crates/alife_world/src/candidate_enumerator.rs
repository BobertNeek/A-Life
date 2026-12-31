//! Deterministic, score-free action candidates derived from one sensory report.

use std::collections::BTreeSet;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, AffordanceBits, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, Confidence, DurationTicks, NormalizedScalar, PerceptionFrameDraft, ScaffoldContractError,
    SensorProfile, TrackedObjectId, Validate, Vec3f, WorldEntityId, CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES,
};

use crate::{
    headless::HEADLESS_CONTACT_RADIUS, GroundedSensingFrame, HeadlessActionIds, HeadlessSensoryReport,
    VisibleWorldEntity,
};

pub const HEADLESS_VISION_RADIUS: f32 = 8.0;
pub const CANDIDATE_FEATURE_BEARING_SIN_LANE: usize = 0;
pub const CANDIDATE_FEATURE_BEARING_COS_LANE: usize = 1;
pub const CANDIDATE_FEATURE_DISTANCE_LANE: usize = 2;
pub const CANDIDATE_FEATURE_RELATIVE_VELOCITY_X_LANE: usize = 3;
pub const CANDIDATE_FEATURE_RELATIVE_VELOCITY_Y_LANE: usize = 4;
pub const CANDIDATE_FEATURE_RELATIVE_VELOCITY_Z_LANE: usize = 5;
pub const CANDIDATE_FEATURE_AFFORDANCE_START_LANE: usize = 6;
pub const CANDIDATE_FEATURE_AFFORDANCE_COUNT: usize = 10;
pub const CANDIDATE_FEATURE_CONTACT_LANE: usize = 16;
pub const CANDIDATE_FEATURE_EVIDENCE_LANE: usize = 17;
pub const CANDIDATE_FEATURE_RESERVED_START_LANE: usize = 18;
// Activation and gripping use separate existing readout families. All 24 object
// features keep their physical meanings, including angular speed in lane 20.
const INTRINSIC_CANDIDATE_COUNT: usize = 3;
const OBJECT_ACTIONS: [(ActionId, ActionKind, CandidateActionFamily, f32); 6] = [
    (ActionKind::Inspect.canonical_id(), ActionKind::Inspect, CandidateActionFamily::Inspect, 0.1),
    (HeadlessActionIds::APPROACH, ActionKind::Move, CandidateActionFamily::Approach, 0.3),
    (HeadlessActionIds::FLEE, ActionKind::Move, CandidateActionFamily::Avoid, 0.3),
    (HeadlessActionIds::EAT, ActionKind::Interact, CandidateActionFamily::Ingest, 0.2),
    (HeadlessActionIds::GRAB, ActionKind::Interact, CandidateActionFamily::Contact, 0.2),
    (HeadlessActionIds::PLAY, ActionKind::Interact, CandidateActionFamily::Other, 0.2),
];
const MAX_CANDIDATE_OBJECTS: usize = (MAX_ACTION_CANDIDATES - INTRINSIC_CANDIDATE_COUNT) / 6;
const KNOWN_AFFORDANCE_MASK: u32 = (1 << CANDIDATE_FEATURE_AFFORDANCE_COUNT) - 1;

/// Transient world-owned target transport from the exact observed snapshot.
/// Kept outside the sensory/checkpoint ABI and never resolved through tracking
/// history or a later world lookup during cognition preparation.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundedCandidateBinding {
    grounded: GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    grounded_orientation_v3: bool,
}

impl GroundedCandidateBinding {
    pub(crate) fn new(
        grounded: GroundedSensingFrame,
        profile: SensorProfile,
        active_contact: Option<WorldEntityId>,
        grounded_orientation_v3: bool,
    ) -> Self {
        Self { grounded, profile, active_contact, grounded_orientation_v3 }
    }
    pub fn slot_entities(&self) -> Vec<WorldEntityId> {
        self.grounded.transports().iter().map(|t| t.transport_entity).collect()
    }
    pub fn candidates_for_focus(
        &self,
        draft: &PerceptionFrameDraft,
        focal_object: Option<TrackedObjectId>,
    ) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
        self.candidates_for_foci(draft, focal_object.as_slice())
    }

    /// Reserve contact first, then admit as many ranked identities as the
    /// existing action ABI can represent. Never fabricate an observed slot.
    pub fn candidates_for_foci(
        &self,
        draft: &PerceptionFrameDraft,
        focal_objects: &[TrackedObjectId],
    ) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
        if focal_objects.len() > alife_core::attention::MAX_FOCAL_TARGETS {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        // Semantic context/remembered novelty may be attached after capture;
        // observed bodies, slots and original opportunities must still match.
        if draft.organism_id() != self.grounded.sensory().organism_id
            || draft.tick() != self.grounded.sensory().tick
            || draft.sensor_profile() != self.profile
            || draft.grounded_orientation_repertoire() != self.grounded_orientation_v3
            || draft.body() != self.grounded.body()
            || draft.grounded_object_slots() != self.grounded.slots()
            || draft.candidates()
                != enumerate_grounded_candidates_impl(
                    &self.grounded,
                    self.profile,
                    self.active_contact,
                    None,
                    self.grounded_orientation_v3,
                )?
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        enumerate_grounded_candidates_selected(
            &self.grounded,
            self.profile,
            self.active_contact,
            focal_objects,
            self.grounded_orientation_v3,
        )
    }
}

pub fn enumerate_privileged_candidates(
    report: &HeadlessSensoryReport,
    profile: SensorProfile,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    if profile != SensorProfile::PrivilegedAffordanceV1 {
        return Err(ScaffoldContractError::SensorProfileMismatch);
    }
    validate_report(report)?;
    let mut visible = report.visible_entities.iter().collect::<Vec<_>>();
    visible.sort_by(|left, right| {
        left.distance.total_cmp(&right.distance).then_with(|| left.id.raw().cmp(&right.id.raw()))
    });
    visible.truncate(MAX_CANDIDATE_OBJECTS);
    let mut candidates = Vec::with_capacity(INTRINSIC_CANDIDATE_COUNT + visible.len() * 6);
    push_intrinsic_candidates(&mut candidates)?;
    for entity in visible {
        let features = features_for(report, entity)?;
        let target_position = add(report.core_snapshot.observer_position, entity.relative_position);
        let target = ActionTarget::new(Some(entity.id), Some(target_position));
        let observation = CandidateObservationRef::None;
        for (action_id, kind, family, effort) in OBJECT_ACTIONS {
            candidates.push(ActionCandidate::new(
                u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
                action_id,
                kind,
                family,
                observation,
                target,
                features,
                Confidence::new(1.0)?,
                NormalizedScalar::new(effort)?,
                DurationTicks::new(1),
                DurationTicks::new(1),
            )?);
        }
    }
    Ok(candidates)
}

/// Reserves at most one already observed, calibrated contact opportunity.
/// The caller may nominate a physically held target from the same snapshot;
/// hidden, occluded, or non-contact targets cannot enter the candidate set.
pub fn enumerate_grounded_candidates(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<alife_core::WorldEntityId>,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    enumerate_grounded_candidates_with_focus(grounded, profile, active_contact, None)
}

/// Reserve current observed contact and primary focal objects within the same
/// object budget. Identity alone cannot introduce an unobserved target.
pub fn enumerate_grounded_candidates_with_focus(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_object: Option<TrackedObjectId>,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    enumerate_grounded_candidates_impl(grounded, profile, active_contact, focal_object, false)
}

/// Fresh-genome V3 repertoire. This grants unscored body/head primitives, not
/// terrain sensing or target labels. World callers bind architecture to owner.
pub fn enumerate_grounded_candidates_with_orientation_v3(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_object: Option<TrackedObjectId>,
    architecture: &alife_core::genome::CognitiveArchitectureGenomeParameters,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    architecture.validate_contract()?;
    if !architecture.grounded_orientation_repertoire() || profile != SensorProfile::GroundedObjectSlotsV1 {
        return Err(ScaffoldContractError::InvalidPerceptionFrame);
    }
    enumerate_grounded_candidates_impl(grounded, profile, active_contact, focal_object, true)
}

fn enumerate_grounded_candidates_impl(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_object: Option<TrackedObjectId>,
    grounded_orientation_v3: bool,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    enumerate_grounded_candidates_selected(
        grounded,
        profile,
        active_contact,
        focal_object.as_slice(),
        grounded_orientation_v3,
    )
}

fn enumerate_grounded_candidates_selected(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_objects: &[TrackedObjectId],
    grounded_orientation_v3: bool,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    if profile == SensorProfile::PrivilegedAffordanceV1 || grounded.gaze_motion != profile.uses_gaze_motion() {
        return Err(ScaffoldContractError::SensorProfileMismatch);
    }
    if grounded.slots().len() != grounded.transports().len()
        || grounded.slots().len() > alife_core::MAX_GROUNDED_OBJECT_SLOTS
    {
        return Err(ScaffoldContractError::InvalidPerceptionFrame);
    }
    let terrain_vision = profile.has_terrain_vision() || grounded_orientation_v3;
    let object_limit = if terrain_vision {
        // Leave room for locomotion, body/head orientation, and an explicit
        // hold-gaze command within the frozen 32-candidate foundation ABI.
        3
    } else {
        MAX_CANDIDATE_OBJECTS
    };
    let mut candidates = Vec::with_capacity(
        INTRINSIC_CANDIDATE_COUNT
            + grounded.slots().len().min(object_limit) * 6
            + 3
            + if terrain_vision { 7 } else { 0 },
    );
    push_intrinsic_candidates(&mut candidates)?;
    if terrain_vision {
        for (action_id, kind, family, bearing_sin, bearing_cos) in [
            (HeadlessActionIds::STEP_FORWARD, ActionKind::Move, CandidateActionFamily::Approach, 0.0, 1.0),
            (HeadlessActionIds::TURN_LEFT, ActionKind::Look, CandidateActionFamily::Inspect, 1.0, 0.0),
            (HeadlessActionIds::TURN_RIGHT, ActionKind::Look, CandidateActionFamily::Inspect, -1.0, 0.0),
        ] {
            let mut features = [0.0; CANDIDATE_FEATURE_COUNT];
            features[CANDIDATE_FEATURE_BEARING_SIN_LANE] = bearing_sin;
            features[CANDIDATE_FEATURE_BEARING_COS_LANE] = bearing_cos;
            // Existing intrinsic body-primitive basis. Not an exclusive kind bit:
            // observed object lanes 19/23 can also be nonzero.
            features[CANDIDATE_FEATURE_RESERVED_START_LANE + 1] = 1.0;
            candidates.push(ActionCandidate::new(
                u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
                action_id,
                kind,
                family,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector(features).with_intrinsic_action_basis(kind),
                Confidence::new(1.0)?,
                NormalizedScalar::new(0.1)?,
                DurationTicks::new(1),
                DurationTicks::new(1),
            )?);
        }
        for (action_id, bearing_sin, bearing_cos) in [
            (HeadlessActionIds::LOOK_LEFT, 1.0, 0.0),
            (HeadlessActionIds::LOOK_RIGHT, -1.0, 0.0),
            (HeadlessActionIds::LOOK_CENTER, 0.0, 1.0),
            (HeadlessActionIds::HOLD_GAZE, 0.0, 0.0),
        ] {
            // The GPU decoder scores features, not ActionId. Without a
            // distinct feature vectors the gaze choices would tie forever.
            let mut look_features = [0.0; CANDIDATE_FEATURE_COUNT];
            look_features[CANDIDATE_FEATURE_BEARING_SIN_LANE] = bearing_sin;
            look_features[CANDIDATE_FEATURE_BEARING_COS_LANE] = bearing_cos;
            look_features[CANDIDATE_FEATURE_RESERVED_START_LANE] = 1.0;
            candidates.push(ActionCandidate::new(
                u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
                action_id,
                ActionKind::Look,
                CandidateActionFamily::Inspect,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector(look_features).with_intrinsic_action_basis(ActionKind::Look),
                Confidence::new(1.0)?,
                NormalizedScalar::new(0.02)?,
                DurationTicks::new(1),
                DurationTicks::new(1),
            )?);
        }
    }
    let mut selected = (0..grounded.slots().len().min(object_limit)).collect::<Vec<_>>();
    let contact_index = grounded
        .transports()
        .iter()
        .position(|transport| Some(transport.transport_entity) == active_contact)
        .filter(|index| grounded.slots()[*index].contact > 0.0);
    if let Some(index) = contact_index {
        if !selected.contains(&index) {
            if let Some(last) = selected.last_mut() {
                *last = index;
            }
        }
    }
    for (rank, focal) in focal_objects.iter().enumerate() {
        let Some(index) = grounded.slots().iter().position(|slot| slot.tracked_object_id == *focal) else {
            continue;
        };
        if !selected.contains(&index) {
            if let Some(replaced) = selected.iter_mut().rev().find(|i| {
                Some(**i) != contact_index
                    && !focal_objects[..rank].contains(&grounded.slots()[**i].tracked_object_id)
            }) {
                *replaced = index;
            }
        }
    }
    for index in selected {
        let slot = &grounded.slots()[index];
        let transport = &grounded.transports()[index];
        if slot.slot_index != transport.slot_index {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let features = slot.candidate_features()?;
        let target = ActionTarget::new(Some(transport.transport_entity), Some(transport.target_position));
        let observation = CandidateObservationRef::ObjectSlot(slot.slot_index);
        for (action_id, kind, family, effort) in OBJECT_ACTIONS {
            candidates.push(ActionCandidate::new(
                u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
                action_id,
                kind,
                family,
                observation,
                target,
                features,
                slot.confidence,
                NormalizedScalar::new(effort)?,
                DurationTicks::new(1),
                DurationTicks::new(1),
            )?);
        }
    }
    // A visible object must not force movement, rest, or manipulation. These
    // targetless choices remain in the existing motor channels.
    candidates.push(ActionCandidate::new(
        u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
        HeadlessActionIds::NO_LOCOMOTION,
        ActionKind::Move,
        CandidateActionFamily::Approach,
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Move),
        Confidence::new(1.0)?,
        NormalizedScalar::new(0.0)?,
        DurationTicks::new(1),
        DurationTicks::new(1),
    )?);
    candidates.push(ActionCandidate::new(
        u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
        HeadlessActionIds::NO_MANIPULATION,
        ActionKind::Interact,
        CandidateActionFamily::Contact,
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Interact),
        Confidence::new(1.0)?,
        NormalizedScalar::new(0.0)?,
        DurationTicks::new(1),
        DurationTicks::new(1),
    )?);
    candidates.push(ActionCandidate::new(
        u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
        HeadlessActionIds::NO_POSTURE,
        ActionKind::Hold,
        CandidateActionFamily::Other,
        CandidateObservationRef::None,
        ActionTarget::NONE,
        CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Hold),
        Confidence::new(1.0)?,
        NormalizedScalar::new(0.0)?,
        DurationTicks::new(1),
        DurationTicks::new(1),
    )?);
    Ok(candidates)
}

fn push_intrinsic_candidates(candidates: &mut Vec<ActionCandidate>) -> Result<(), ScaffoldContractError> {
    for (kind, family, effort) in [
        (ActionKind::Idle, CandidateActionFamily::Idle, 0.0),
        (ActionKind::Rest, CandidateActionFamily::Rest, 0.05),
        (ActionKind::Vocalize, CandidateActionFamily::Other, 0.05),
    ] {
        candidates.push(ActionCandidate::new(
            u16::try_from(candidates.len()).map_err(|_| ScaffoldContractError::InvalidActionCandidate)?,
            kind.canonical_id(),
            kind,
            family,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
            Confidence::new(1.0)?,
            NormalizedScalar::new(effort)?,
            DurationTicks::new(1),
            DurationTicks::new(1),
        )?);
    }
    Ok(())
}

fn validate_report(report: &HeadlessSensoryReport) -> Result<(), ScaffoldContractError> {
    report.core_snapshot.validate_contract().map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
    report.ecology.validate().map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
    let mut ids = BTreeSet::new();
    for entity in &report.visible_entities {
        entity.id.validate().map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
        entity.relative_position.validate().map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
        let measured_distance = length(entity.relative_position);
        if !entity.distance.is_finite()
            || entity.distance < 0.0
            || (entity.distance - measured_distance).abs() > 1e-5
            || entity.distance > HEADLESS_VISION_RADIUS
            || entity.affordances.raw() & !KNOWN_AFFORDANCE_MASK != 0
            || !ids.insert(entity.id.raw())
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
    }
    let mut contact_ids = BTreeSet::new();
    for contact_id in &report.contact_entities {
        contact_id.validate().map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
        let Some(visible) = report.visible_entities.iter().find(|entity| entity.id == *contact_id) else {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        };
        if !contact_ids.insert(contact_id.raw()) || visible.distance > HEADLESS_CONTACT_RADIUS {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
    }
    let geometric_contact_ids = report
        .visible_entities
        .iter()
        .filter(|entity| entity.distance <= HEADLESS_CONTACT_RADIUS)
        .map(|entity| entity.id.raw())
        .collect::<BTreeSet<_>>();
    if contact_ids != geometric_contact_ids {
        return Err(ScaffoldContractError::InvalidPerceptionFrame);
    }
    Ok(())
}

fn features_for(
    report: &HeadlessSensoryReport,
    entity: &VisibleWorldEntity,
) -> Result<CandidateFeatureVector, ScaffoldContractError> {
    debug_assert_eq!(CANDIDATE_FEATURE_RESERVED_START_LANE, 18);
    debug_assert_eq!(CANDIDATE_FEATURE_COUNT, 24);
    // Match the grounded profile and Y-up game space, preserving [sin, cos].
    let planar_length = entity.relative_position.x.hypot(entity.relative_position.z);
    let (bearing_sin, bearing_cos) = if planar_length > f32::EPSILON {
        (entity.relative_position.z / planar_length, entity.relative_position.x / planar_length)
    } else {
        (0.0, 1.0)
    };
    let mut values = [0.0_f32; CANDIDATE_FEATURE_COUNT];
    values[CANDIDATE_FEATURE_BEARING_SIN_LANE] = bearing_sin;
    values[CANDIDATE_FEATURE_BEARING_COS_LANE] = bearing_cos;
    values[CANDIDATE_FEATURE_DISTANCE_LANE] = entity.distance / HEADLESS_VISION_RADIUS;
    values[CANDIDATE_FEATURE_RELATIVE_VELOCITY_X_LANE] = 0.0;
    values[CANDIDATE_FEATURE_RELATIVE_VELOCITY_Y_LANE] = 0.0;
    values[CANDIDATE_FEATURE_RELATIVE_VELOCITY_Z_LANE] = 0.0;
    for lane_offset in 0..CANDIDATE_FEATURE_AFFORDANCE_COUNT {
        let bit = AffordanceBits(1 << lane_offset);
        values[CANDIDATE_FEATURE_AFFORDANCE_START_LANE + lane_offset] =
            if entity.affordances.contains(bit) { 1.0 } else { 0.0 };
    }
    values[CANDIDATE_FEATURE_CONTACT_LANE] = if report.contact_entities.contains(&entity.id) { 1.0 } else { 0.0 };
    values[CANDIDATE_FEATURE_EVIDENCE_LANE] = 1.0;
    let features = CandidateFeatureVector(values);
    features.validate()?;
    Ok(features)
}

fn add(left: Vec3f, right: Vec3f) -> Vec3f {
    Vec3f::new(left.x + right.x, left.y + right.y, left.z + right.z)
}

fn length(value: Vec3f) -> f32 {
    (value.x * value.x + value.y * value.y + value.z * value.z).sqrt()
}

#[cfg(test)]
mod founder_basis_tests {
    use super::*;
    use crate::HeadlessScenarioBuilder;
    use alife_core::{HomeostaticSnapshot, OrganismId, Tick};

    #[test]
    fn intrinsic_choices_have_learning_support_without_changing_object_evidence() {
        let mut world = HeadlessScenarioBuilder::new(60_011)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(3.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let frame = world
            .perception_frame_draft(
                OrganismId(1),
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        for candidate in frame.candidates() {
            if candidate.target == ActionTarget::NONE {
                assert_eq!(candidate.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], 1.0);
            } else if let CandidateObservationRef::ObjectSlot(index) = candidate.observation {
                let slot = frame.grounded_object_slots().iter().find(|s| s.slot_index == index).unwrap();
                assert_eq!(candidate.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], slot.terrain[1]);
                assert_eq!(candidate.features.0[15], 0.0, "distant taste stays absent");
            }
        }
        assert!(frame.sensory().channels.smell_chemistry.iter().any(|v| *v > 0.0));
        let rest = frame.candidates().iter().find(|c| c.family == CandidateActionFamily::Rest).unwrap();
        let vocal = frame.candidates().iter().find(|c| c.kind == ActionKind::Vocalize).unwrap();
        let hold = frame.candidates().iter().find(|c| c.action_id == HeadlessActionIds::NO_POSTURE).unwrap();
        assert_eq!(vocal.family, hold.family);
        assert_ne!(vocal.features, hold.features);
        // d(logit)/d(weight) = motor * feature is now nonzero for a nonzero
        // motor activation, so both offline and local action learning can act.
        assert_ne!(0.5 * rest.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], 0.0);
        let mut forged = frame.candidates().to_vec();
        forged[usize::from(rest.candidate_index)].features.0[22] = 1.0;
        assert_eq!(
            alife_core::PerceptionFrameDraft::new(
                frame.organism_id(),
                frame.tick(),
                frame.sensor_profile(),
                frame.sensory().clone(),
                frame.body(),
                *frame.homeostasis(),
                forged,
                frame.profile_provenance(),
                frame.grounded_object_slots().to_vec(),
            ),
            Err(ScaffoldContractError::InvalidPerceptionFrame),
            "the action descriptor cannot fabricate a different opportunity",
        );
    }
}

#[cfg(test)]
mod opportunity_coverage_tests {
    use super::*;
    use crate::{GroundedSensorExtractor, HeadlessScenarioBuilder, TrackedObjectRegistry};
    use alife_core::{OrganismId, Tick};
    fn fixture(count: usize, reverse: bool) -> GroundedSensingFrame {
        fixture_shape(count, reverse, false)
    }
    fn fixture_shape(count: usize, reverse: bool, ties: bool) -> GroundedSensingFrame {
        let mut builder = HeadlessScenarioBuilder::new(2313).agent("owner", OrganismId(1), Vec3f::ZERO);
        for i in 0..count {
            builder = builder.toy(&format!("o{i}"), Vec3f::new(0.5 + i as f32 * 0.4, 0.0, 0.0), true);
        }
        let world = builder.build().unwrap();
        let mut snapshot = world.physical_observation_snapshot(OrganismId(1), Tick::ZERO).unwrap();
        snapshot.visible.last_mut().unwrap().contact = true;
        if ties {
            for o in &mut snapshot.visible {
                o.position = Vec3f::new(1.0, 0.0, 0.0);
            }
        }
        if reverse {
            snapshot.visible.reverse();
        }
        GroundedSensorExtractor::extract(&snapshot, &mut TrackedObjectRegistry::new(2313, 16).unwrap()).unwrap()
    }
    #[test]
    fn expression_reserves_multiple_ranked_targets_but_never_evicts_contact() {
        let g = fixture(8, false);
        let foci = [6, 5, 4, 3].map(|i| g.slots()[i].tracked_object_id);
        for (profile, contact, expected) in [
            (SensorProfile::GroundedObjectSlotsV1, false, vec![3, 4, 5, 6]),
            (SensorProfile::GroundedObjectSlotsV1, true, vec![4, 5, 6, 7]),
            (SensorProfile::GroundedTerrainVisionV1, false, vec![4, 5, 6]),
            (SensorProfile::GroundedTerrainVisionV1, true, vec![5, 6, 7]),
        ] {
            let candidates = enumerate_grounded_candidates_selected(
                &g,
                profile,
                contact.then_some(g.transports()[7].transport_entity),
                &foci,
                false,
            )
            .unwrap();
            let observed = candidates
                .iter()
                .filter_map(|c| match c.observation {
                    CandidateObservationRef::ObjectSlot(slot) => Some(slot),
                    _ => None,
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(observed, expected.into_iter().collect());
            assert!(candidates.len() <= 32);
        }
    }
}

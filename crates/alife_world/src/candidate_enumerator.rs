//! Deterministic, score-free action candidates derived from one sensory report.

use std::collections::BTreeSet;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, AffordanceBits, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, Confidence, ContractError, ContractError::InvalidPerceptionFrame, ContractResult,
    DurationTicks, NormalizedScalar, PerceptionFrameDraft, SensorProfile, TrackedObjectId, Validate, Vec3f,
    WorldEntityId, CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES,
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
    pub fn candidates_for_foci(
        &self,
        draft: &PerceptionFrameDraft,
        focal_objects: &[TrackedObjectId],
    ) -> ContractResult<Vec<ActionCandidate>> {
        if focal_objects.len() > alife_core::attention::MAX_FOCAL_TARGETS {
            return Err(ContractError::InvalidDecisionEvidence);
        }
        bail_if!(
            draft.organism_id() != self.grounded.sensory().organism_id
                || draft.tick() != self.grounded.sensory().tick
                || draft.sensor_profile() != self.profile
                || draft.grounded_orientation_repertoire() != self.grounded_orientation_v3
                || draft.body() != self.grounded.body()
                || draft.grounded_object_slots() != self.grounded.slots()
                || draft.candidates()
                    != enumerate_grounded_candidates_selected(
                        &self.grounded,
                        self.profile,
                        self.active_contact,
                        &[],
                        self.grounded_orientation_v3,
                    )?,
            InvalidPerceptionFrame
        );
        enumerate_grounded_candidates_selected(
            &self.grounded,
            self.profile,
            self.active_contact,
            focal_objects,
            self.grounded_orientation_v3,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn push_candidate(
    out: &mut Vec<ActionCandidate>,
    action_id: ActionId,
    kind: ActionKind,
    family: CandidateActionFamily,
    observation: CandidateObservationRef,
    target: ActionTarget,
    features: CandidateFeatureVector,
    confidence: Confidence,
    effort: f32,
) -> ContractResult<()> {
    out.push(ActionCandidate::new(
        u16::try_from(out.len()).map_err(|_| ContractError::InvalidActionCandidate)?,
        action_id,
        kind,
        family,
        observation,
        target,
        features,
        confidence,
        NormalizedScalar::new(effort)?,
        DurationTicks::new(1),
        DurationTicks::new(1),
    )?);
    Ok(())
}

pub fn enumerate_privileged_candidates(
    report: &HeadlessSensoryReport,
    profile: SensorProfile,
) -> ContractResult<Vec<ActionCandidate>> {
    bail_if!(profile != SensorProfile::PrivilegedAffordanceV1, ContractError::SensorProfileMismatch);
    validate_report(report)?;
    let mut visible: Vec<_> = report.visible_entities.iter().collect();
    visible.sort_by(|l, r| l.distance.total_cmp(&r.distance).then_with(|| l.id.raw().cmp(&r.id.raw())));
    visible.truncate(MAX_CANDIDATE_OBJECTS);
    let mut candidates = Vec::with_capacity(INTRINSIC_CANDIDATE_COUNT + visible.len() * 6);
    push_intrinsic_candidates(&mut candidates)?;
    let full_conf = Confidence::new(1.0)?;
    for entity in visible {
        let features = features_for(report, entity)?;
        let pos = report.core_snapshot.observer_position;
        let target_pos = Vec3f::new(
            pos.x + entity.relative_position.x,
            pos.y + entity.relative_position.y,
            pos.z + entity.relative_position.z,
        );
        let target = ActionTarget::new(Some(entity.id), Some(target_pos));
        for (action_id, kind, family, effort) in OBJECT_ACTIONS {
            push_candidate(
                &mut candidates,
                action_id,
                kind,
                family,
                CandidateObservationRef::None,
                target,
                features,
                full_conf,
                effort,
            )?;
        }
    }
    Ok(candidates)
}

pub fn enumerate_grounded_candidates(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
) -> ContractResult<Vec<ActionCandidate>> {
    enumerate_grounded_candidates_selected(grounded, profile, active_contact, &[], false)
}

pub fn enumerate_grounded_candidates_with_orientation_v3(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_object: Option<TrackedObjectId>,
    architecture: &alife_core::genome::CognitiveArchitectureGenomeParameters,
) -> ContractResult<Vec<ActionCandidate>> {
    architecture.validate_contract()?;
    if !architecture.grounded_orientation_repertoire() || profile != SensorProfile::GroundedObjectSlotsV1 {
        return Err(InvalidPerceptionFrame);
    }
    enumerate_grounded_candidates_selected(grounded, profile, active_contact, focal_object.as_slice(), true)
}

fn enumerate_grounded_candidates_selected(
    grounded: &GroundedSensingFrame,
    profile: SensorProfile,
    active_contact: Option<WorldEntityId>,
    focal_objects: &[TrackedObjectId],
    grounded_orientation_v3: bool,
) -> ContractResult<Vec<ActionCandidate>> {
    if profile == SensorProfile::PrivilegedAffordanceV1 || grounded.gaze_motion != profile.uses_gaze_motion() {
        return Err(ContractError::SensorProfileMismatch);
    }
    bail_if!(
        grounded.slots().len() != grounded.transports().len()
            || grounded.slots().len() > alife_core::MAX_GROUNDED_OBJECT_SLOTS,
        InvalidPerceptionFrame
    );
    let terrain_vision = profile.has_terrain_vision() || grounded_orientation_v3;
    let object_limit = if terrain_vision { 3 } else { MAX_CANDIDATE_OBJECTS };
    let mut candidates = Vec::with_capacity(
        INTRINSIC_CANDIDATE_COUNT + grounded.slots().len().min(object_limit) * 6 + if terrain_vision { 10 } else { 3 },
    );
    let full_conf = Confidence::new(1.0)?;
    push_intrinsic_candidates(&mut candidates)?;
    if terrain_vision {
        for (action_id, kind, family, sin, cos, reserved_lane, effort) in [
            (HeadlessActionIds::STEP_FORWARD, ActionKind::Move, CandidateActionFamily::Approach, 0.0, 1.0, 1, 0.1),
            (HeadlessActionIds::TURN_LEFT, ActionKind::Look, CandidateActionFamily::Inspect, 1.0, 0.0, 1, 0.1),
            (HeadlessActionIds::TURN_RIGHT, ActionKind::Look, CandidateActionFamily::Inspect, -1.0, 0.0, 1, 0.1),
            (HeadlessActionIds::LOOK_LEFT, ActionKind::Look, CandidateActionFamily::Inspect, 1.0, 0.0, 0, 0.02),
            (HeadlessActionIds::LOOK_RIGHT, ActionKind::Look, CandidateActionFamily::Inspect, -1.0, 0.0, 0, 0.02),
            (HeadlessActionIds::LOOK_CENTER, ActionKind::Look, CandidateActionFamily::Inspect, 0.0, 1.0, 0, 0.02),
            (HeadlessActionIds::HOLD_GAZE, ActionKind::Look, CandidateActionFamily::Inspect, 0.0, 0.0, 0, 0.02),
        ] {
            let mut features = [0.0; CANDIDATE_FEATURE_COUNT];
            features[CANDIDATE_FEATURE_BEARING_SIN_LANE] = sin;
            features[CANDIDATE_FEATURE_BEARING_COS_LANE] = cos;
            features[CANDIDATE_FEATURE_RESERVED_START_LANE + reserved_lane] = 1.0;
            push_candidate(
                &mut candidates,
                action_id,
                kind,
                family,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector(features).with_intrinsic_action_basis(kind),
                full_conf,
                effort,
            )?;
        }
    }
    let mut selected: Vec<_> = (0..grounded.slots().len().min(object_limit)).collect();
    let contact_index = grounded
        .transports()
        .iter()
        .position(|t| Some(t.transport_entity) == active_contact)
        .filter(|i| grounded.slots()[*i].contact > 0.0);
    if let Some(index) = contact_index {
        if !selected.contains(&index) {
            if let Some(last) = selected.last_mut() {
                *last = index;
            }
        }
    }
    for (rank, focal) in focal_objects.iter().enumerate() {
        let Some(index) = grounded.slots().iter().position(|s| s.tracked_object_id == *focal) else { continue };
        if !selected.contains(&index) {
            if let Some(replaced) = selected.iter_mut().rev().find(|i| {
                Some(**i) != contact_index && !focal_objects[..rank].contains(&grounded.slots()[**i].tracked_object_id)
            }) {
                *replaced = index;
            }
        }
    }
    for index in selected {
        let (slot, transport) = (&grounded.slots()[index], &grounded.transports()[index]);
        bail_if!(slot.slot_index != transport.slot_index, InvalidPerceptionFrame);
        let features = slot.candidate_features()?;
        let target = ActionTarget::new(Some(transport.transport_entity), Some(transport.target_position));
        let observation = CandidateObservationRef::ObjectSlot(slot.slot_index);
        for (action_id, kind, family, effort) in OBJECT_ACTIONS {
            push_candidate(
                &mut candidates,
                action_id,
                kind,
                family,
                observation,
                target,
                features,
                slot.confidence,
                effort,
            )?;
        }
    }
    for (action_id, kind, family) in [
        (HeadlessActionIds::NO_LOCOMOTION, ActionKind::Move, CandidateActionFamily::Approach),
        (HeadlessActionIds::NO_MANIPULATION, ActionKind::Interact, CandidateActionFamily::Contact),
        (HeadlessActionIds::NO_POSTURE, ActionKind::Hold, CandidateActionFamily::Other),
    ] {
        push_candidate(
            &mut candidates,
            action_id,
            kind,
            family,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
            full_conf,
            0.0,
        )?;
    }
    Ok(candidates)
}

fn push_intrinsic_candidates(candidates: &mut Vec<ActionCandidate>) -> ContractResult<()> {
    let full_conf = Confidence::new(1.0)?;
    for (kind, family, effort) in [
        (ActionKind::Idle, CandidateActionFamily::Idle, 0.0),
        (ActionKind::Rest, CandidateActionFamily::Rest, 0.05),
        (ActionKind::Vocalize, CandidateActionFamily::Other, 0.05),
    ] {
        push_candidate(
            candidates,
            kind.canonical_id(),
            kind,
            family,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
            full_conf,
            effort,
        )?;
    }
    Ok(())
}

fn validate_report(report: &HeadlessSensoryReport) -> ContractResult<()> {
    let bad = |_| InvalidPerceptionFrame;
    report.core_snapshot.validate_contract().map_err(bad)?;
    report.ecology.validate().map_err(bad)?;
    let (mut ids, mut contact_ids) = (BTreeSet::new(), BTreeSet::new());
    for e in &report.visible_entities {
        e.id.validate().map_err(bad)?;
        e.relative_position.validate().map_err(bad)?;
        let measured = (e.relative_position.x * e.relative_position.x
            + e.relative_position.y * e.relative_position.y
            + e.relative_position.z * e.relative_position.z)
            .sqrt();
        bail_if!(
            !e.distance.is_finite()
                || e.distance < 0.0
                || (e.distance - measured).abs() > 1e-5
                || e.distance > HEADLESS_VISION_RADIUS
                || e.affordances.raw() & !KNOWN_AFFORDANCE_MASK != 0
                || !ids.insert(e.id.raw()),
            InvalidPerceptionFrame
        );
    }
    for &contact_id in &report.contact_entities {
        contact_id.validate().map_err(bad)?;
        let visible = report.visible_entities.iter().find(|e| e.id == contact_id).ok_or(InvalidPerceptionFrame)?;
        if !contact_ids.insert(contact_id.raw()) || visible.distance > HEADLESS_CONTACT_RADIUS {
            return Err(InvalidPerceptionFrame);
        }
    }
    let geometric: BTreeSet<_> =
        report.visible_entities.iter().filter(|e| e.distance <= HEADLESS_CONTACT_RADIUS).map(|e| e.id.raw()).collect();
    alife_core::reject_if(contact_ids != geometric, InvalidPerceptionFrame)
}

fn features_for(report: &HeadlessSensoryReport, entity: &VisibleWorldEntity) -> ContractResult<CandidateFeatureVector> {
    let planar = entity.relative_position.x.hypot(entity.relative_position.z);
    let (sin, cos) = if planar > f32::EPSILON {
        (entity.relative_position.z / planar, entity.relative_position.x / planar)
    } else {
        (0.0, 1.0)
    };
    let mut values = [0.0_f32; CANDIDATE_FEATURE_COUNT];
    values[CANDIDATE_FEATURE_BEARING_SIN_LANE] = sin;
    values[CANDIDATE_FEATURE_BEARING_COS_LANE] = cos;
    values[CANDIDATE_FEATURE_DISTANCE_LANE] = entity.distance / HEADLESS_VISION_RADIUS;
    for lane in 0..CANDIDATE_FEATURE_AFFORDANCE_COUNT {
        if entity.affordances.contains(AffordanceBits(1 << lane)) {
            values[CANDIDATE_FEATURE_AFFORDANCE_START_LANE + lane] = 1.0;
        }
    }
    values[CANDIDATE_FEATURE_CONTACT_LANE] = f32::from(report.contact_entities.contains(&entity.id));
    values[CANDIDATE_FEATURE_EVIDENCE_LANE] = 1.0;
    let features = CandidateFeatureVector(values);
    features.validate()?;
    Ok(features)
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
        for c in frame.candidates() {
            if c.target == ActionTarget::NONE {
                assert_eq!(c.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], 1.0);
            } else if let CandidateObservationRef::ObjectSlot(index) = c.observation {
                let slot = frame.grounded_object_slots().iter().find(|s| s.slot_index == index).unwrap();
                assert_eq!(c.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], slot.terrain[1]);
                assert_eq!(c.features.0[15], 0.0);
            }
        }
        assert!(frame.sensory().channels.smell_chemistry.iter().any(|&v| v > 0.0));
        let rest = frame.candidates().iter().find(|c| c.family == CandidateActionFamily::Rest).unwrap();
        let vocal = frame.candidates().iter().find(|c| c.kind == ActionKind::Vocalize).unwrap();
        let hold = frame.candidates().iter().find(|c| c.action_id == HeadlessActionIds::NO_POSTURE).unwrap();
        assert_eq!(vocal.family, hold.family);
        assert_ne!(vocal.features, hold.features);
        assert_ne!(0.5 * rest.features.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE], 0.0);
        let mut forged = frame.candidates().to_vec();
        forged[usize::from(rest.candidate_index)].features.0[22] = 1.0;
        assert_eq!(
            PerceptionFrameDraft::new(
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
            Err(InvalidPerceptionFrame),
        );
    }
}

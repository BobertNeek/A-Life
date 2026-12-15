//! Deterministic world simulation shared by graphical and headless hosts.
//!
//! Owns physical state, perception, action legality, and organism biology.

mod partial_observability_v1;
pub use partial_observability_v1::{GroundedAvailabilityFrameV1, GroundedSourceAvailabilityV1};
mod autonomous_critters;
mod awake_translation;
mod contact_withdrawal;
mod grounded_path;
mod orchard;
mod rolling_toys;
mod translation_endpoint;
pub use awake_translation::{
    AwakeTranslationIntervalReceipt, TranslationTimeMetric, VoluntaryTimeProvenance,
};

use serde::{Deserialize, Serialize};
use std::{
    cell::{Ref, RefCell},
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use alife_core::experience::ChannelPhysicalOutcome;
use alife_core::{
    ActionCommand, ActionId, ActionKind, AffordanceBits, BiochemistryState, BodyEventDelta,
    BodySnapshot, BrainTickInput, BrainTickOutput, CanonicalDigestBuilder, ChannelCommand,
    Confidence, ContextStreams, DriveDelta, EffectorCapability, EmbodimentState, EndocrineDelta,
    ExperiencePatch, HeardToken, HomeostaticDelta, HomeostaticSnapshot, Intensity,
    JointPhysicalOutcome, LanguageContextSnapshot, LanguageTokenId, MeasuredChannelObservation,
    MotorChannel, MotorCommandBundle, NeuralEmissionFrame, NormalizedScalar, OrganismId,
    PassiveBodyUpkeepPolicy, PerceptionContextBlock, PerceptionFrame, PerceptionFrameDraft,
    PhysicalActionOutcome, PhysicalContactKind, PlayerUtterance, Pose, Quatf,
    ReferenceActionExecution, ReferenceActionExecutor, ReferenceActionFailure,
    ReferenceOutcomeObservation, ReferenceOutcomeObserver, ReferenceOutcomeRequest,
    ReferenceSensoryAdapter, ReferenceSensoryRequest, ScaffoldContractError, SensorCapability,
    SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot,
    SignedValence, SocialAgentSnapshot, SocialProximityEntry, SpeechActKind, SpeechMotorPayload,
    TeacherPerceptionChannel, Tick, UtteranceId, UtteranceSourceKind, Validate, Vec3f, Velocity,
    WorldEntityId, MAX_HEARD_TOKENS, MAX_SOCIAL_AGENTS, SENSORY_AUDITORY_CHANNEL_COUNT,
    SENSORY_SMELL_CHANNEL_COUNT, SENSORY_TACTILE_CHANNEL_COUNT,
    SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT,
};

use crate::candidate_enumerator::{
    enumerate_grounded_candidates, enumerate_grounded_candidates_with_orientation_v3,
    enumerate_privileged_candidates, GroundedCandidateBinding, HEADLESS_VISION_RADIUS,
};
use crate::ecology::{
    deterministic_zone_position, EcologyConfig, EcologyMetrics, EcologySensorySummary,
    EcologyState, EcologyStepReport, EcologyZoneId, ResourceLifecycle, ResourceSpawnPolicy,
    TerrainZone, TerrainZoneKind,
};
use crate::habitat::{
    HabitatActor, HabitatAuthority, HabitatAuthorityError, HabitatBreedingKind,
    HabitatBreedingRequest, HabitatId,
};
use crate::organism::{
    FoundationComparisonProjection, OrganismRegistryError, WorldOrganismRecord,
    WorldOrganismRegistry,
};
use crate::presentation::{
    HabitatCreaturePresentation, HabitatPresentationProjection, PairwiseRelationshipProjection,
    PresentationEvidence,
};
use crate::{
    AudibleUtterance, GroundedPhysicalProperties, GroundedSensorExtractor,
    PhysicalObservationSnapshot, PhysicalObservedObject, PhysicalTrackingKey,
    PhysicalTrackingProvenance, SpatialSpeechBus, TrackedObjectRegistry,
    DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM, PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION,
};

const DEFAULT_ENTITY_ID_START: u64 = 1;
const DEFAULT_ORGANISM_ID_START: u64 = 1;
const DEFAULT_HEARING_RADIUS: f32 = 6.0;
pub(crate) const HEADLESS_CONTACT_RADIUS: f32 = 0.75;
const EAT_RADIUS: f32 = 1.25;
// A body-local grip stays in reach and remains visible at either head limit.
const CARRY_GRIP_DISTANCE: f32 = 0.5;
/// Physical interval shared by graphical and unpaced hosts. Acceleration changes
/// how quickly intervals execute, never the displacement within an interval.
pub use alife_core::WORLD_TICKS_PER_SECOND;
const WALK_SPEED_UNITS_PER_SECOND: f32 = 2.0;
const MOVE_STEP: f32 = WALK_SPEED_UNITS_PER_SECOND / WORLD_TICKS_PER_SECOND as f32;
// A second of peer touch supplies one small care-sized exposure. This is a
// physical source; the individual's inherited emitters own its chemical effect.
const PEER_TOUCH_PER_INTERVAL: f32 = 0.25 / WORLD_TICKS_PER_SECOND as f32;
const HEAD_SWIVEL_LIMIT: f32 = 70.0_f32.to_radians();
const BODY_TURN_STEP: f32 = 20.0_f32.to_radians();
const HEAD_SWIVEL_STEP: f32 = 20.0_f32.to_radians();
const VISION_HALF_ANGLE: f32 = 110.0_f32.to_radians();
const VISION_EYE_HEIGHT: f32 = 1.0;
const VISION_RAY_PITCH: f32 = -0.18;
// A horizontal lane is a vertical visual column, not a single elevation slice.
// Supplemental downward samples cover nearby low solids from the same eye.
const VISION_LOWER_RAY_PITCHES: [f32; 7] = [-0.35, -0.6, -1.0, -1.7, -3.0, -5.5, -10.0];
const MAX_VISIBLE_ENTITIES: usize = 16;
// A pathological contact radius must never enumerate an unbounded empty cube.
const MAX_NONVISUAL_QUERY_CELLS: u64 = 4_096;
// Small batches retain the canonical scan without unused nonvisual metadata.
const NONVISUAL_SMALL_WORLD_OBJECTS: usize = 16;
// A conservative occupancy budget, pending production crossover measurement.
const NONVISUAL_CANDIDATE_DENSITY_DIVISOR: usize = 16;
const VOCAL_TOKEN_ID_BASE: u32 = 400_000;
pub const SPONTANEOUS_SPEECH_COOLDOWN_TICKS: u64 = 32;
const PROMPTED_SPEECH_COOLDOWN_TICKS: u64 = 8;
const HEADLESS_WORLD_SIGNATURE_DOMAIN: &[u8] = b"alife.headless-world.signature.v8";
/// Current schema required by every fresh headless-world signature receipt.
///
/// Version 8 additionally binds activity grip provenance and local steering limits.
pub const HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION: u16 = 8;

fn map_organism_registry_error(error: OrganismRegistryError) -> ScaffoldContractError {
    match error {
        OrganismRegistryError::InvalidRecord(error) => error,
        _ => ScaffoldContractError::InvalidId,
    }
}

#[cfg(test)]
mod carry_pose_tests {
    use super::*;
    const ORGANISM: OrganismId = OrganismId(1);

    fn command(action: ActionId, kind: ActionKind, target: Option<WorldEntityId>) -> ActionCommand {
        HeadlessWorldCommand::structured(ORGANISM, action, kind, target, None).unwrap()
    }

    fn held_world() -> (HeadlessWorld, WorldEntityId, WorldEntityId) {
        let mut world = HeadlessScenarioBuilder::new(60_020)
            .agent("observer", ORGANISM, Vec3f::ZERO)
            .food("held", Vec3f::new(-0.6, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let agent = world.entity_id("observer").unwrap();
        let held = world.entity_id("held").unwrap();
        assert!(
            world
                .apply_command(&command(
                    HeadlessActionIds::GRAB,
                    ActionKind::Hold,
                    Some(held)
                ))
                .unwrap()
                .execution
                .succeeded
        );
        (world, agent, held)
    }

    fn close(actual: Vec3f, expected: Vec3f) {
        assert!(
            distance(actual, expected) < 0.00001,
            "{actual:?} != {expected:?}"
        );
    }

    fn draft(world: &mut HeadlessWorld) -> PerceptionFrameDraft {
        world
            .perception_frame_draft(
                ORGANISM,
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap()
    }

    fn terrain_wall(world: &mut HeadlessWorld, bounds: [f32; 6]) {
        world.terrain = Some(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 3,
                    depth: 3,
                    origin_x: -1.0,
                    origin_z: -1.0,
                    spacing: 1.0,
                    heights: vec![0.0; 9],
                    obstacles: vec![bounds],
                    water_level: None,
                },
                crate::LocomotionLimits::default(),
            )
            .unwrap(),
        );
    }

    #[test]
    fn carry_pose_tracks_body_turn_walk_and_independent_head_gaze() {
        let (mut world, agent, held) = held_world();
        close(
            world.entity(held).unwrap().position,
            Vec3f::new(0.5, 0.0, 0.0),
        );
        let turn = command(HeadlessActionIds::TURN_LEFT, ActionKind::Look, None);
        for _ in 0..18 {
            let before = world.entity(held).unwrap().position;
            assert!(world.apply_command(&turn).unwrap().execution.succeeded);
            let body = world.entity(agent).unwrap();
            let position = world.entity(held).unwrap().position;
            close(
                position,
                HeadlessWorld::carry_grip(body.position, body.body_yaw),
            );
            close(
                world.entity(held).unwrap().grounded_physical.velocity,
                subtract(position, before),
            );
            assert_eq!(body.grounded_physical.velocity, Vec3f::ZERO);
        }
        for action in [HeadlessActionIds::LOOK_LEFT, HeadlessActionIds::LOOK_RIGHT] {
            for _ in 0..7 {
                let pose = world.entity(held).unwrap().position;
                world
                    .apply_command(&command(action, ActionKind::Look, None))
                    .unwrap();
                assert_eq!(world.entity(held).unwrap().position, pose);
                assert_eq!(
                    world.entity(held).unwrap().grounded_physical.velocity,
                    Vec3f::ZERO
                );
                assert!(draft(&mut world).candidates().iter().any(|candidate| {
                    candidate.action_id == HeadlessActionIds::EAT
                        && candidate.target.entity == Some(held)
                }));
            }
        }
        world
            .apply_command(&command(
                HeadlessActionIds::LOOK_CENTER,
                ActionKind::Look,
                None,
            ))
            .unwrap();
        let before = world.entity(held).unwrap().position;
        world
            .apply_command(&command(
                HeadlessActionIds::STEP_FORWARD,
                ActionKind::Move,
                None,
            ))
            .unwrap();
        let body = world.entity(agent).unwrap();
        close(
            world.entity(held).unwrap().position,
            HeadlessWorld::carry_grip(body.position, body.body_yaw),
        );
        close(
            world.entity(held).unwrap().grounded_physical.velocity,
            subtract(world.entity(held).unwrap().position, before),
        );
        world
            .editor_move_object(agent, Vec3f::new(2.0, 0.0, 1.0))
            .unwrap();
        let body = world.entity(agent).unwrap();
        close(
            world.entity(held).unwrap().position,
            HeadlessWorld::carry_grip(body.position, body.body_yaw),
        );
    }

    #[test]
    fn carry_pose_reserves_visible_held_contact_among_nearer_contact_clutter() {
        let (mut world, _, held) = held_world();
        world.objects.get_mut(&held.raw()).unwrap().radius = 0.1;
        for index in 0..18 {
            let label = format!("clutter-{index}");
            world
                .spawn_toy(
                    &label,
                    Vec3f::new(0.1 + index as f32 * 0.015, 0.0, 0.0),
                    true,
                )
                .unwrap();
            let id = world.entity_id(&label).unwrap();
            world.editor_set_optical_opacity(id, 0.0).unwrap();
        }
        let frame = draft(&mut world);
        assert_eq!(frame.grounded_object_slots().len(), MAX_VISIBLE_ENTITIES);
        assert!(frame.candidates().len() <= alife_core::MAX_ACTION_CANDIDATES);
        let targets = frame
            .candidates()
            .iter()
            .filter(|candidate| candidate.action_id == HeadlessActionIds::EAT)
            .map(|candidate| candidate.target.entity.unwrap())
            .collect::<Vec<_>>();
        assert_eq!(targets.len(), 3);
        assert!(targets.contains(&held));
        let snapshot = world
            .physical_observation_snapshot_from_objects(
                ORGANISM,
                Tick::ZERO,
                world.agent_for(ORGANISM).unwrap(),
                world.objects.values(),
                true,
            )
            .unwrap();
        let grounded =
            GroundedSensorExtractor::extract(&snapshot, &mut world.tracked_objects).unwrap();
        let defaults =
            enumerate_grounded_candidates(&grounded, SensorProfile::GroundedTerrainVisionV1, None)
                .unwrap();
        assert!(!defaults
            .iter()
            .any(|candidate| candidate.target.entity == Some(held)));
        let missing = enumerate_grounded_candidates(
            &grounded,
            SensorProfile::GroundedTerrainVisionV1,
            Some(WorldEntityId(999)),
        )
        .unwrap();
        assert_eq!(defaults, missing);
        let mut without_contact = snapshot.clone();
        without_contact
            .visible
            .iter_mut()
            .find(|object| object.transport_entity == held)
            .unwrap()
            .contact = false;
        let grounded =
            GroundedSensorExtractor::extract(&without_contact, &mut world.tracked_objects).unwrap();
        let defaults =
            enumerate_grounded_candidates(&grounded, SensorProfile::GroundedTerrainVisionV1, None)
                .unwrap();
        let without_evidence = enumerate_grounded_candidates(
            &grounded,
            SensorProfile::GroundedTerrainVisionV1,
            Some(held),
        )
        .unwrap();
        assert_eq!(defaults, without_evidence);
    }

    #[test]
    fn carry_pose_rejects_solid_grip_turn_and_movement_before_mutating() {
        for turn in [false, true] {
            let (mut world, agent, held) = held_world();
            if turn {
                let mut half_turn = command(HeadlessActionIds::TURN_RIGHT, ActionKind::Look, None);
                half_turn.intensity = Intensity::new(0.5).unwrap();
                world.apply_command(&half_turn).unwrap();
            }
            let initial_body = world.entity(agent).unwrap().clone();
            let initial_held = world.entity(held).unwrap().position;
            if turn {
                // Both -10/+10 degree endpoints and their single chord clear
                // this thin wall. The arc through zero degrees must collide.
                terrain_wall(&mut world, [0.4995, -0.01, 0.5005, 0.01, -0.1, 0.2]);
            } else {
                terrain_wall(&mut world, [0.54, -0.02, 0.56, 0.02, -0.1, 0.2]);
            }
            let result = world
                .apply_command(&command(
                    if turn {
                        HeadlessActionIds::TURN_LEFT
                    } else {
                        HeadlessActionIds::STEP_FORWARD
                    },
                    if turn {
                        ActionKind::Look
                    } else {
                        ActionKind::Move
                    },
                    None,
                ))
                .unwrap();
            assert!(!result.execution.succeeded);
            assert_eq!(
                result.execution.failure,
                Some(ReferenceActionFailure::Blocked)
            );
            assert_eq!(world.entity(agent).unwrap().position, initial_body.position);
            assert_eq!(world.entity(agent).unwrap().body_yaw, initial_body.body_yaw);
            assert_eq!(world.entity(held).unwrap().position, initial_held);
            assert_eq!(
                world.entity(held).unwrap().grounded_physical.velocity,
                Vec3f::ZERO
            );
        }
        let mut world = HeadlessScenarioBuilder::new(60_021)
            .agent("observer", ORGANISM, Vec3f::ZERO)
            .food("food", Vec3f::new(-0.5, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let food = world.entity_id("food").unwrap();
        terrain_wall(&mut world, [0.24, -0.1, 0.26, 0.1, -0.1, 0.2]);
        assert!(
            !world
                .apply_command(&command(
                    HeadlessActionIds::GRAB,
                    ActionKind::Hold,
                    Some(food)
                ))
                .unwrap()
                .execution
                .succeeded
        );
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert_eq!(
            world.entity(food).unwrap().position,
            Vec3f::new(-0.5, 0.0, 0.0)
        );
    }
}

#[cfg(test)]
mod terrain_vision_tests {
    use super::*;

    #[test]
    fn object_port_profile_never_exposes_a_hidden_target() {
        use alife_core::visible_object_neural::{
            visible_object_neural_lanes, NEURAL_VISIBLE_OBJECT_WIDTH,
        };
        let mut world = HeadlessScenarioBuilder::new(91_006)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .food("hidden", Vec3f::new(2.5, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let food = world.entity_id("hidden").unwrap();
        let wall = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "barrier".into(),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: Vec3f::new(1.0, 0.0, 0.0),
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 0.5,
                token_id: None,
            })
            .unwrap();
        let capture = |w: &mut HeadlessWorld| {
            w.perception_frame(
                OrganismId(1),
                Tick::ZERO,
                SensorProfile::GroundedTerrainObjectPortsV2,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap()
        };
        let blocked = capture(&mut world);
        assert!(blocked
            .candidates()
            .iter()
            .all(|c| c.target.entity != Some(food)));
        let blocked_lanes =
            visible_object_neural_lanes(blocked.sensor_profile(), blocked.grounded_object_slots())
                .unwrap();
        world
            .editor_move_object(food, Vec3f::new(-4.0, 0.0, 0.0))
            .unwrap();
        let absent = capture(&mut world);
        assert_eq!(
            blocked_lanes,
            visible_object_neural_lanes(absent.sensor_profile(), absent.grounded_object_slots())
                .unwrap()
        );
        world
            .editor_move_object(food, Vec3f::new(2.5, 0.0, 0.0))
            .unwrap();
        world.editor_set_optical_opacity(wall, 0.0).unwrap();
        let clear = capture(&mut world);
        assert!(clear
            .candidates()
            .iter()
            .any(|c| c.target.entity == Some(food)));
        let clear_lanes =
            visible_object_neural_lanes(clear.sensor_profile(), clear.grounded_object_slots())
                .unwrap();
        assert!(clear_lanes[NEURAL_VISIBLE_OBJECT_WIDTH] > 0.0);
        assert_eq!(
            clear
                .body()
                .neural_projection(clear.sensor_profile())
                .pose
                .translation,
            Vec3f::ZERO
        );
    }

    #[test]
    fn solid_reach_blocks_grab_and_eat_even_when_transparent() {
        for terrain_wall in [false, true] {
            for opacity in [0.0, 1.0] {
                let mut world = HeadlessScenarioBuilder::new(60_010)
                    .agent("observer", OrganismId(1), Vec3f::ZERO)
                    .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
                    .build()
                    .unwrap();
                let food = world.entity_id("food").unwrap();
                if terrain_wall {
                    world
                        .enable_terrain_for_new_game(
                            crate::WorldTerrain::new(
                                crate::TerrainData {
                                    width: 3,
                                    depth: 3,
                                    origin_x: -1.0,
                                    origin_z: -1.0,
                                    spacing: 1.0,
                                    heights: vec![0.0; 9],
                                    obstacles: vec![[0.4, -0.1, 0.6, 0.1, 0.0, 2.0]],
                                    water_level: None,
                                },
                                crate::LocomotionLimits::default(),
                            )
                            .unwrap(),
                            Vec3f::ZERO,
                        )
                        .unwrap();
                } else {
                    world
                        .insert_object(SpawnSpec {
                            label: "wall",
                            kind: WorldObjectKind::Obstacle,
                            organism_id: None,
                            position: Vec3f::new(0.5, 0.0, 0.0),
                            nutrition: 0.0,
                            hazard_pain: 0.0,
                            token_id: None,
                            social_affinity: 0.0,
                            teacher_channel: None,
                        })
                        .unwrap();
                    let wall = world.entity_id("wall").unwrap();
                    world.editor_set_optical_opacity(wall, opacity).unwrap();
                }
                for (id, kind) in [
                    (HeadlessActionIds::GRAB, ActionKind::Interact),
                    (HeadlessActionIds::EAT, ActionKind::Interact),
                ] {
                    let command =
                        HeadlessWorldCommand::structured(OrganismId(1), id, kind, Some(food), None)
                            .unwrap();
                    let blocked = world.apply_command(&command).unwrap();
                    assert!(!blocked.execution.succeeded);
                    assert_eq!(
                        blocked.execution.physical.contact,
                        PhysicalContactKind::None
                    );
                    assert!(!world.objects[&food.raw()].consumed);
                    assert_eq!(world.objects[&food.raw()].carried_by, None);
                }
            }
        }
        let mut clear = HeadlessScenarioBuilder::new(60_011)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let food = clear.entity_id("food").unwrap();
        // Another creature's possession cannot be consumed, even within reach.
        clear.objects.get_mut(&food.raw()).unwrap().carried_by = Some(OrganismId(2));
        let eat = HeadlessWorldCommand::eat(OrganismId(1), food).unwrap();
        assert!(!clear.apply_command(&eat).unwrap().execution.succeeded);
        assert_eq!(clear.objects[&food.raw()].carried_by, Some(OrganismId(2)));
        assert!(!clear.objects[&food.raw()].consumed);
        clear.objects.get_mut(&food.raw()).unwrap().carried_by = None;
        let grab = HeadlessWorldCommand::structured(
            OrganismId(1),
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(food),
            None,
        )
        .unwrap();
        assert!(clear.apply_command(&grab).unwrap().execution.succeeded);
        assert!(clear.apply_command(&eat).unwrap().execution.succeeded);
        assert_eq!(clear.objects[&food.raw()].carried_by, None);
        assert!(!clear.apply_command(&eat).unwrap().execution.succeeded);
    }

    fn seen(world: &HeadlessWorld, target: WorldEntityId) -> bool {
        let observer = world.agent_for(OrganismId(1)).unwrap();
        world
            .physical_observation_snapshot_from_objects(
                OrganismId(1),
                Tick::ZERO,
                observer,
                world.objects.values(),
                true,
            )
            .unwrap()
            .visible
            .iter()
            .any(|object| object.transport_entity == target)
    }

    #[test]
    fn creatures_can_see_and_approach_past_each_other() {
        let world = HeadlessScenarioBuilder::new(60_002)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .agent("parent", OrganismId(2), Vec3f::new(1.5, 0.0, 0.0))
            .agent("peer", OrganismId(3), Vec3f::new(3.0, 0.0, 0.0))
            .food("fruit", Vec3f::new(4.5, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let index = world.build_perception_batch_index().unwrap();
        let observer = world.agent_for(OrganismId(1)).unwrap();
        for label in ["parent", "peer", "fruit"] {
            let id = world.entity_id(label).unwrap();
            let target = &world.objects[&id.raw()];
            assert!(seen(&world, id), "{label}");
            assert!(world.object_in_sight_indexed(observer, target, Some(&index)));
            assert_eq!(
                world.visible_motion_target(OrganismId(1), id).unwrap(),
                Some(target.position)
            );
        }
    }

    #[test]
    fn gaze_opaque_barriers_and_transparency_change_actual_sight() {
        let mut world = HeadlessScenarioBuilder::new(60_001)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .obstacle("barrier", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .food("ahead", Vec3f::new(4.0, 0.0, 0.0), 0.6)
            .food("behind", Vec3f::new(-4.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let barrier = world.entity_id("barrier").unwrap();
        let ahead = world.entity_id("ahead").unwrap();
        let behind = world.entity_id("behind").unwrap();
        assert!(seen(&world, barrier));
        assert!(!seen(&world, ahead));
        assert!(!seen(&world, behind));

        world.editor_set_optical_opacity(barrier, 0.0).unwrap();
        assert!(seen(&world, ahead));
        assert!(seen(&world, barrier));

        let frame = world
            .perception_frame(
                OrganismId(1),
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        let looks = frame
            .candidates()
            .iter()
            .filter(|candidate| {
                matches!(
                    candidate.action_id,
                    HeadlessActionIds::LOOK_LEFT
                        | HeadlessActionIds::LOOK_RIGHT
                        | HeadlessActionIds::LOOK_CENTER
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(looks.len(), 3);
        assert_ne!(looks[0].features, looks[1].features);
        assert_ne!(looks[0].features, looks[2].features);
        assert_ne!(looks[1].features, looks[2].features);

        let look = HeadlessWorldCommand::structured(
            OrganismId(1),
            HeadlessActionIds::LOOK_LEFT,
            ActionKind::Look,
            None,
            None,
        )
        .unwrap();
        assert!(world.apply_command(&look).unwrap().execution.succeeded);
        assert!(world.agent_for(OrganismId(1)).unwrap().head_yaw > 0.0);
        assert!(!seen(&world, behind));
    }

    #[test]
    fn terrain_obstacle_hides_food_and_shortens_depth_rays() {
        let mut world = HeadlessScenarioBuilder::new(60_002)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(4.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let terrain = crate::WorldTerrain::new(
            crate::TerrainData {
                width: 17,
                depth: 17,
                origin_x: -8.0,
                origin_z: -8.0,
                spacing: 1.0,
                heights: vec![0.0; 17 * 17],
                obstacles: vec![[1.5, -1.0, 2.0, 1.0, 0.0, 2.0]],
                water_level: None,
            },
            crate::LocomotionLimits::default(),
        )
        .unwrap();
        world
            .enable_terrain_for_new_game(terrain, Vec3f::ZERO)
            .unwrap();
        let food = world.entity_id("food").unwrap();
        let observer = world.agent_for(OrganismId(1)).unwrap();
        let blocked = world.terrain_vision_fan(observer);
        assert!(!seen(&world, food));
        assert!(blocked[7] < 0.5 || blocked[8] < 0.5);
        let step = HeadlessWorldCommand::structured(
            OrganismId(1),
            HeadlessActionIds::STEP_FORWARD,
            ActionKind::Move,
            None,
            None,
        )
        .unwrap();
        assert!(world.apply_command(&step).unwrap().execution.succeeded);
        // At 20 ticks/s a walking interval covers 0.1 units. Reach the
        // obstacle through actual successful intervals before testing collision.
        let mut collided = false;
        for _ in 0..WORLD_TICKS_PER_SECOND {
            let before = world.agent_for(OrganismId(1)).unwrap().position;
            if !world.apply_command(&step).unwrap().execution.succeeded {
                assert_eq!(world.agent_for(OrganismId(1)).unwrap().position, before);
                collided = true;
                break;
            }
        }
        assert!(collided, "walking must reach the occluding obstacle");
    }

    #[test]
    fn blind_exploration_primitives_survive_motor_translation_and_collision() {
        let mut world = HeadlessScenarioBuilder::new(60_003)
            .agent("observer", OrganismId(1), Vec3f::ZERO)
            .build()
            .unwrap();
        let observer = world.entity_id("observer").unwrap();
        world.objects.get_mut(&observer.raw()).unwrap().head_yaw = 0.35;
        let frame = world
            .perception_frame(
                OrganismId(1),
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        assert!(frame.grounded_object_slots().is_empty());
        for (id, channel) in [
            (HeadlessActionIds::STEP_FORWARD, MotorChannel::Locomotion),
            (HeadlessActionIds::TURN_LEFT, MotorChannel::Orientation),
            (HeadlessActionIds::HOLD_GAZE, MotorChannel::Orientation),
        ] {
            let candidate = frame
                .candidates()
                .iter()
                .find(|candidate| candidate.action_id == id)
                .unwrap();
            assert_eq!(candidate.target, alife_core::ActionTarget::NONE);
            let command = candidate
                .to_command(OrganismId(1), Confidence::new(1.0).unwrap())
                .unwrap();
            let channel = alife_core::channel_command_for_action(channel, &command).unwrap();
            let translated = legacy_action_for_motor_channel(OrganismId(1), &channel).unwrap();
            assert_eq!(translated.action_id, id);
            let result = world.execute_command(&translated).unwrap();
            assert!(result.execution.succeeded);
        }
        assert!(world.agent_for(OrganismId(1)).unwrap().position.x > 0.0);
        assert!(world.agent_for(OrganismId(1)).unwrap().body_yaw > 0.0);
        assert_eq!(world.agent_for(OrganismId(1)).unwrap().head_yaw, 0.35);
        let mut crowded = HeadlessScenarioBuilder::new(60_004)
            .agent("observer", OrganismId(1), Vec3f::new(0.1, 0.0, 0.0))
            .food("a", Vec3f::new(3.0, 0.0, 0.0), 0.5)
            .food("b", Vec3f::new(3.0, 0.0, 1.0), 0.5)
            .food("c", Vec3f::new(3.0, 0.0, -1.0), 0.5)
            .food("d", Vec3f::new(4.0, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let draft = crowded
            .perception_frame_draft(
                OrganismId(1),
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        let frame = draft
            .clone()
            .finalize(PerceptionContextBlock::empty())
            .unwrap();
        assert!(frame.candidates().len() <= alife_core::MAX_ACTION_CANDIDATES);
        frame.validate_contract().unwrap();
        for candidate in frame.candidates() {
            let query =
                alife_core::MemoryQueryEncoderV2::encode_candidate(&draft, candidate).unwrap();
            query.validate_against_frame(&frame, candidate).unwrap();
            let restored: alife_core::CandidateMemoryQueryV2 =
                serde_json::from_str(&serde_json::to_string(&query).unwrap()).unwrap();
            assert_eq!(query, restored);
        }
        assert_ne!(frame.body().pose.translation, Vec3f::ZERO);
        assert_eq!(
            frame
                .body()
                .neural_projection(frame.sensor_profile())
                .pose
                .translation,
            Vec3f::ZERO
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HeadlessWorldSignatureDigest {
    pub schema_version: u16,
    pub words: [u64; 4],
}

/// Separate comparison domain: only this subject's N2048 parameter payload
/// and its derived digests are excluded. This is not a canonical world ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadlessPolicyWeightComparisonSignatureV1 {
    pub schema_version: u16,
    pub subject: OrganismId,
    pub words: [u64; 4],
}

/// World component for fresh N2048 foundation-checkpoint replay assessment.
/// Excludes the subject's weights, inert training stage/promotion evidence and
/// their derived digests. All other state remains bound. This does not certify
/// runtime private-state equivalence or support learned-memory continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadlessFreshFoundationCheckpointComparisonSignatureV1 {
    pub schema_version: u16,
    pub subject: OrganismId,
    pub words: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadlessActionIds;

impl HeadlessActionIds {
    pub const APPROACH: ActionId = ActionId(101);
    pub const FLEE: ActionId = ActionId(102);
    pub const NO_LOCOMOTION: ActionId = ActionId(103);
    pub const NO_POSTURE: ActionId = ActionId(104);
    pub const STEP_FORWARD: ActionId = ActionId(105);
    pub const EAT: ActionId = ActionId(210);
    pub const GRAB: ActionId = ActionId(211);
    pub const NO_MANIPULATION: ActionId = ActionId(212);
    pub const PLAY: ActionId = ActionId(213);
    pub const LOOK_LEFT: ActionId = ActionId(601);
    pub const LOOK_RIGHT: ActionId = ActionId(602);
    pub const LOOK_CENTER: ActionId = ActionId(603);
    pub const TURN_LEFT: ActionId = ActionId(604);
    pub const TURN_RIGHT: ActionId = ActionId(605);
    pub const HOLD_GAZE: ActionId = ActionId(606);
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum WorldObjectKind {
    Agent,
    Food,
    Hazard,
    Obstacle,
    Token,
    Ball,
    ActivityToy,
    PressurePlate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldObject {
    pub id: WorldEntityId,
    pub label: String,
    pub kind: WorldObjectKind,
    pub organism_id: Option<OrganismId>,
    pub position: Vec3f,
    /// World-owned body heading in the horizontal X/Z plane.
    pub body_yaw: f32,
    /// Gaze offset from body heading, chosen through Orientation commands.
    pub head_yaw: f32,
    /// Optical opacity is independent of movement blocking.
    pub optical_opacity: f32,
    pub radius: f32,
    pub nutrition: f32,
    pub hazard_pain: f32,
    pub ingested_repair_v1: f32,
    pub token_id: Option<u32>,
    pub social_affinity: f32,
    pub teacher_channel: Option<TeacherPerceptionChannel>,
    pub consumed: bool,
    pub carried_by: Option<OrganismId>,
    /// Temporary possession acquired while preparing a hands-on activity.
    /// Historical provenance only; legacy false values do not veto a safe swap.
    pub activity_hold: bool,
    /// Bounded actuator non-progress state; contains no route or hidden pose.
    pub local_steering: Option<LocalSteeringState>,
    pub grounded_physical: GroundedPhysicalProperties,
    pub inspection_panel: Option<InspectionPanel>,
    pub tracking_provenance: PhysicalTrackingProvenance,
    pub tracking_key: PhysicalTrackingKey,
}

impl WorldObject {
    fn blocks_sight(&self) -> bool {
        // Peers are visible targets. Their contact spheres would otherwise
        // hide the rest of the group and food from a hatchling in a crowd.
        !self.consumed && self.kind != WorldObjectKind::Agent && self.optical_opacity > 0.0
    }

    fn sight_bounds(&self, world: &HeadlessWorld) -> SightBounds {
        use crate::island_dressing::IslandCareKind;

        // A nest's footprint is much wider than its rim is tall.
        let flat_shape = match self.kind {
            WorldObjectKind::PressurePlate => Some(crate::grounded_sensing::PRESSURE_PLATE_SHAPE),
            WorldObjectKind::Token
                if world
                    .island_care(self.id)
                    .is_some_and(|care| care.kind == IslandCareKind::Nest) =>
            {
                Some(ISLAND_NEST_SHAPE)
            }
            _ => None,
        };
        SightBounds {
            id: self.id,
            position: self.position,
            radius: self.radius,
            box_half_height: flat_shape.map(|[width, height, _]| self.radius * height / width),
        }
    }

    pub const fn is_consumed(&self) -> bool {
        self.consumed
    }

    fn affordances(&self) -> AffordanceBits {
        match self.kind {
            WorldObjectKind::Agent => AffordanceBits::SOCIAL_AGENT,
            WorldObjectKind::Food => AffordanceBits::FOOD,
            WorldObjectKind::Hazard => AffordanceBits::HAZARD,
            WorldObjectKind::Obstacle | WorldObjectKind::PressurePlate => AffordanceBits::RESOURCE,
            WorldObjectKind::Ball | WorldObjectKind::ActivityToy => AffordanceBits::RESOURCE,
            WorldObjectKind::Token => {
                let mut affordances = AffordanceBits::GLYPH_OR_WRITING;
                if self.teacher_channel.is_some() {
                    affordances |= AffordanceBits::TEACHER_OBJECT;
                }
                affordances
            }
        }
    }

    fn blocks_position(&self, position: Vec3f) -> bool {
        self.kind == WorldObjectKind::Obstacle
            && !self.consumed
            && distance(self.position, position) <= self.radius.max(HEADLESS_CONTACT_RADIUS)
    }

    fn blocks_segment(&self, start: Vec3f, end: Vec3f) -> bool {
        self.blocks_position(closest_point_on_segment(self.position, start, end))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisibleWorldEntity {
    pub id: WorldEntityId,
    pub kind: WorldObjectKind,
    pub relative_position: Vec3f,
    pub distance: f32,
    pub affordances: AffordanceBits,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessSensoryReport {
    pub core_snapshot: SensorySnapshot,
    pub visible_entities: Vec<VisibleWorldEntity>,
    pub contact_entities: Vec<WorldEntityId>,
    pub touched_entities: Vec<WorldEntityId>,
    pub ecology: EcologySensorySummary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessActionResult {
    pub command: ActionCommand,
    pub phase: ActionPhase,
    pub execution: ReferenceActionExecution,
    /// Learning observation only. Registered biology is advanced from
    /// `body_event` through the world organism registry.
    pub observation: ReferenceOutcomeObservation,
    pub body_event: BodyEventDelta,
    pub touched_entities: Vec<WorldEntityId>,
    /// Measured grip changes; these do not change the selected motor primitive.
    pub grip_transfers: Vec<GripTransfer>,
    pub emitted_utterance: Option<AudibleUtterance>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessActionBiologyReceipt {
    pub organism_id: OrganismId,
    pub world_entity_id: WorldEntityId,
    pub outcome_tick: Tick,
    pub action_result: HeadlessActionResult,
    pub biology_before: BiochemistryState,
    pub biology_after: BiochemistryState,
}

/// Which player-care dose the world applied. The four decided actions
/// (Cassidy + Bob prime, Nov 13, 2026): praise and pet are positive,
/// scold and slap are negative. Praise/scold are social feedback (the
/// player-reward / social-disapproval channels); pet/slap are distinct
/// physical interactions (the social-contact / damage channels). All four
/// are producible now: the dock queues them through
/// `queue_player_interaction_v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayerCareKind {
    /// Positive physical interaction. Was `Touch` in slice 2; the serde
    /// alias keeps branch-era saves loading.
    #[serde(alias = "Touch")]
    Pet,
    Praise,
    Scold,
    Slap,
}

impl PlayerCareKind {
    /// Whether the dose was a negative judgement (scold/slap). The
    /// presentation flinches for these and nods for the positive kinds.
    pub fn is_negative(self) -> bool {
        matches!(self, Self::Scold | Self::Slap)
    }
}

/// The set of player-care kinds actually applied in one consumed dose.
/// A receipt records every kind the dose carried, not a single exclusive
/// label: a pet and a praise queued before one tick arrive together, and
/// so can a scold with a slap. The bits are an implementation detail and
/// are never serialized raw: serde writes the set as a sequence of kind
/// names, and reads either a sequence or one old single-kind string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlayerCareKindSet {
    bits: u8,
}

impl PlayerCareKindSet {
    const PET: u8 = 1 << 0;
    const PRAISE: u8 = 1 << 1;
    const SCOLD: u8 = 1 << 2;
    const SLAP: u8 = 1 << 3;

    pub fn empty() -> Self {
        Self::default()
    }

    pub fn single(kind: PlayerCareKind) -> Self {
        let mut set = Self::empty();
        set.insert(kind);
        set
    }

    pub fn insert(&mut self, kind: PlayerCareKind) {
        self.bits |= match kind {
            PlayerCareKind::Pet => Self::PET,
            PlayerCareKind::Praise => Self::PRAISE,
            PlayerCareKind::Scold => Self::SCOLD,
            PlayerCareKind::Slap => Self::SLAP,
        };
    }

    pub fn contains(self, kind: PlayerCareKind) -> bool {
        self.bits
            & match kind {
                PlayerCareKind::Pet => Self::PET,
                PlayerCareKind::Praise => Self::PRAISE,
                PlayerCareKind::Scold => Self::SCOLD,
                PlayerCareKind::Slap => Self::SLAP,
            }
            != 0
    }

    pub fn is_empty(self) -> bool {
        self.bits == 0
    }

    /// The kinds in a consumed player-only dose. Each of the four dose
    /// fields maps to exactly one kind (see `PlayerInteractionV1::apply`),
    /// so a mixed dose yields the set it carried. Never call this on a
    /// merged body event: a collision's damage is not a slap, and a
    /// peer's touch is not a pet. A zero dose yields the empty set, and
    /// the dose is validated finite upstream, so NaN cannot reach the
    /// comparisons below.
    pub fn from_dose(applied: BodyEventDelta) -> Self {
        let mut kinds = Self::empty();
        if applied.player_reward > 0.0 {
            kinds.insert(PlayerCareKind::Praise);
        }
        if applied.social_contact > 0.0 {
            kinds.insert(PlayerCareKind::Pet);
        }
        if applied.social_disapproval_v1 > 0.0 {
            kinds.insert(PlayerCareKind::Scold);
        }
        if applied.damage > 0.0 {
            kinds.insert(PlayerCareKind::Slap);
        }
        kinds
    }

    /// The kinds in the set, in fixed order (pet, praise, scold, slap),
    /// for deterministic rendering and tests.
    pub fn iter(self) -> impl Iterator<Item = PlayerCareKind> {
        [
            PlayerCareKind::Pet,
            PlayerCareKind::Praise,
            PlayerCareKind::Scold,
            PlayerCareKind::Slap,
        ]
        .into_iter()
        .filter(move |kind| self.contains(*kind))
    }

    /// Whether any kind in the set is a negative judgement. Under the
    /// display rule below, a set containing a negative kind always
    /// displays as one, so this agrees with the display kind.
    pub fn is_negative(self) -> bool {
        self.contains(PlayerCareKind::Scold) || self.contains(PlayerCareKind::Slap)
    }

    /// The one kind the presentation answers with. Interpretive, not a
    /// measurement: negative dominates (a slap outranks a scold, either
    /// outranks a pet or praise), and among positives a pet outranks
    /// praise — the pair the follow-up slice pinned as "play". The debug
    /// readout, not the display, carries the full set.
    pub fn display_kind(self) -> Option<PlayerCareKind> {
        if self.contains(PlayerCareKind::Slap) {
            Some(PlayerCareKind::Slap)
        } else if self.contains(PlayerCareKind::Scold) {
            Some(PlayerCareKind::Scold)
        } else if self.contains(PlayerCareKind::Pet) {
            Some(PlayerCareKind::Pet)
        } else if self.contains(PlayerCareKind::Praise) {
            Some(PlayerCareKind::Praise)
        } else {
            None
        }
    }

    /// One kind name as it appears in an old single-kind receipt
    /// (`"Pet"`, `"Touch"`, `"Praise"`, `"Scold"`, `"Slap"`) or the
    /// removed pair (`"PetAndPraise"`, `"TouchAndPraise"` -> pet +
    /// praise). Unknown names are rejected, never silently mapped.
    fn from_single_name(name: &str) -> Option<Self> {
        match name {
            "Pet" | "Touch" => Some(Self::single(PlayerCareKind::Pet)),
            "Praise" => Some(Self::single(PlayerCareKind::Praise)),
            "Scold" => Some(Self::single(PlayerCareKind::Scold)),
            "Slap" => Some(Self::single(PlayerCareKind::Slap)),
            "PetAndPraise" | "TouchAndPraise" => {
                let mut set = Self::empty();
                set.insert(PlayerCareKind::Pet);
                set.insert(PlayerCareKind::Praise);
                Some(set)
            }
            _ => None,
        }
    }
}

impl Serialize for PlayerCareKindSet {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.iter().count()))?;
        for kind in self.iter() {
            seq.serialize_element(&kind)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for PlayerCareKindSet {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SetVisitor;

        impl<'de> serde::de::Visitor<'de> for SetVisitor {
            type Value = PlayerCareKindSet;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a player-care kind name or a sequence of kind names")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Self::Value::from_single_name(value)
                    .ok_or_else(|| E::custom(format!("unknown player-care kind: {value}")))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut set = PlayerCareKindSet::empty();
                while let Some(kind) = seq.next_element::<PlayerCareKind>()? {
                    set.insert(kind);
                }
                Ok(set)
            }
        }

        deserializer.deserialize_any(SetVisitor)
    }
}

/// World-owned record that a queued player-care dose was actually applied to
/// a creature's biology. This is the creature's response as a fact: the dose
/// entered its biochemistry and its sensory frame on the same tick boundary.
/// The before/after values are whole-tick snapshots around the biology
/// advance that consumed the dose, not isolated causal effects of player
/// care. The debug readout shows praise/loneliness snapshots only when the
/// dose includes the corresponding positive kind; no negative-response
/// channel is measured here. The user-facing game shows a receipt-driven
/// interpretive response, not these numbers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerCareReceipt {
    /// The kinds actually applied. Serialized as `kinds`; receipts from
    /// the slice-2 follow-up stored a single `kind` string and still load
    /// (see `PlayerCareKindSet`).
    #[serde(alias = "kind")]
    pub kinds: PlayerCareKindSet,
    pub applied_tick: Tick,
    pub praise_signal_before: f32,
    pub praise_signal_after: f32,
    pub loneliness_before: f32,
    pub loneliness_after: f32,
}

impl PlayerCareReceipt {
    /// The one kind the presentation answers with (see
    /// `PlayerCareKindSet::display_kind`). `None` only for an empty set,
    /// which the recorder never stores.
    pub fn display_kind(self) -> Option<PlayerCareKind> {
        self.kinds.display_kind()
    }
}

/// How much a creature trusts the player, from real interaction history.
/// The value runs from -1.0 (wary) through 0.0 (stranger) to +1.0
/// (trusting), and is the value at `last_interaction_tick`: it fades
/// toward 0 while the game runs without interaction (see `at_tick`),
/// never by a per-tick write. This is the player's standing with one
/// creature — not the memory bank's `object_familiarity`, which is a
/// creature's familiarity with a tracked object. The record is
/// world-side history; it never writes learning weights and never tells
/// the brain what to do. If a learning input is ever needed, that is a
/// Codex question, not a field here.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerFamiliarity {
    /// Disposition at `last_interaction_tick`, in [-1, 1].
    pub value: f32,
    /// The tick the last applied player-care dose was felt.
    pub last_interaction_tick: Tick,
    /// Applied doses felt so far (one per consumption event, not per kind).
    pub interactions: u32,
}

impl PlayerFamiliarity {
    /// Ticks for familiarity to halve without interaction: one game-hour
    /// at 20 world ticks per second. Ticks only advance while the game
    /// runs, so a creature does not forget the player while the game is
    /// off; it fades across a session spent ignoring it.
    pub const HALF_LIFE_TICKS: u64 = 72_000;

    /// The disposition as of `now`, decayed from the last interaction.
    /// The returned record keeps the original last-interaction tick and
    /// interaction count: only the value is current.
    pub fn at_tick(self, now: Tick) -> Self {
        let elapsed = now.raw().saturating_sub(self.last_interaction_tick.raw());
        let retention = 0.5f32.powf(elapsed as f32 / Self::HALF_LIFE_TICKS as f32);
        Self {
            value: (self.value * retention).clamp(-1.0, 1.0),
            ..self
        }
    }

    /// The interpretive band for the current value. Thresholds are
    /// presentation vocabulary, not measurements: the debug readout
    /// carries the exact value. A record decayed to ~0 reads Stranger
    /// (history netted neutral), which is distinct from no record at
    /// all (Unknown).
    pub fn band(self) -> PlayerFamiliarityBand {
        if self.value >= 0.5 {
            PlayerFamiliarityBand::Trusting
        } else if self.value >= 0.15 {
            PlayerFamiliarityBand::Familiar
        } else if self.value > -0.15 {
            PlayerFamiliarityBand::Stranger
        } else if self.value > -0.5 {
            PlayerFamiliarityBand::Uneasy
        } else {
            PlayerFamiliarityBand::Wary
        }
    }
}

/// The interpretive band of a familiarity value, for debug text only.
/// Bands are presentation vocabulary, never a brain input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayerFamiliarityBand {
    Trusting,
    Familiar,
    Stranger,
    Uneasy,
    Wary,
}

impl PlayerFamiliarityBand {
    pub fn label(self) -> &'static str {
        match self {
            Self::Trusting => "trusting",
            Self::Familiar => "familiar",
            Self::Stranger => "stranger",
            Self::Uneasy => "uneasy",
            Self::Wary => "wary",
        }
    }
}

/// Familiarity earned or lost per applied kind. Tuning, debug-visible
/// only: the player never sees these numbers. Positive kinds build
/// slowly; negative kinds cost roughly twice as much — one slap costs
/// more trust than one tickle builds, and a creature that has only ever
/// been scolded reads wary, not neutral.
const FAMILIARITY_PET_DELTA: f32 = 0.06;
const FAMILIARITY_PRAISE_DELTA: f32 = 0.04;
const FAMILIARITY_SCOLD_DELTA: f32 = -0.10;
const FAMILIARITY_SLAP_DELTA: f32 = -0.15;

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessMotorChannelReceipt {
    pub command: ChannelCommand,
    pub phase: ActionPhase,
    pub grip_transfers: Vec<GripTransfer>,
    pub play_stimulation: f32,
    /// Measured investigation from this channel after interaction novelty modulation.
    pub investigation: f32,
    pub observation: Option<MeasuredChannelObservation>,
    pub physical: PhysicalActionOutcome,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessMotorTransactionReceipt {
    pub bundle: MotorCommandBundle,
    pub outcome_tick: Tick,
    pub succeeded: bool,
    pub joint: JointPhysicalOutcome,
    pub channel_receipts: Vec<HeadlessMotorChannelReceipt>,
    pub grip_transfers: Vec<GripTransfer>,
    pub body_event: BodyEventDelta,
    pub biology_before: BiochemistryState,
    pub biology_after: BiochemistryState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawalDirectionBasis {
    LocalizedContact,
    AcuteDamageHeadingFallback,
}

/// Bounded, nonpersistent physical reflex evidence for the body-only candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactWithdrawalReceipt {
    pub direction_basis: WithdrawalDirectionBasis,
    pub sources: Vec<WorldEntityId>,
    pub displacement: Vec3f,
    pub blocked: bool,
    pub energy_cost: f32,
}

impl ContactWithdrawalReceipt {
    /// Maximum external contact sources admitted by one physical response.
    pub const MAX_SOURCES: usize = 256;
}

/// Body-only evidence has no voluntary command or policy-credit identity.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyOnlyContactResponse {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub outcome_tick: Tick,
    pub withdrawal: Option<ContactWithdrawalReceipt>,
    pub requested_sleep_recovery: f32,
    pub sleep_recovery_interrupted: bool,
    pub applied_body_event: BodyEventDelta,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyOnlyContactIntervalReceipt {
    pub schema_version: u16,
    pub outcome_tick: Tick,
    pub responses: Vec<BodyOnlyContactResponse>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum HeadlessMotorTransactionError {
    Contract(ScaffoldContractError),
    UnsupportedChannel(MotorChannel),
}

impl From<ScaffoldContractError> for HeadlessMotorTransactionError {
    fn from(error: ScaffoldContractError) -> Self {
        Self::Contract(error)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeadlessTelemetry {
    pub sealed_patches: Vec<ExperiencePatch>,
    pub packed_records: Vec<alife_core::PackedExperienceRecord>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessBrainTick {
    pub brain: BrainTickOutput,
    pub action_result: Option<HeadlessActionResult>,
}

#[derive(Debug, Clone, Copy)]
struct SpawnSpec<'a> {
    label: &'a str,
    kind: WorldObjectKind,
    organism_id: Option<OrganismId>,
    position: Vec3f,
    nutrition: f32,
    hazard_pain: f32,
    token_id: Option<u32>,
    social_affinity: f32,
    teacher_channel: Option<TeacherPerceptionChannel>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldEditorSpawnSpec {
    pub label: String,
    pub kind: WorldObjectKind,
    pub organism_id: Option<OrganismId>,
    pub position: Vec3f,
    pub nutrition: f32,
    pub hazard_pain: f32,
    pub radius: f32,
    pub token_id: Option<u32>,
}

/// A physical taste sample, retained through the next sensory tick only.
/// Stores sampled chemistry rather than a reference to food that may disappear.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IngestionObservation {
    pub ingested_at: Tick,
    pub taste: f32,
}

impl IngestionObservation {
    pub(crate) fn active_at(self, tick: Tick) -> bool {
        tick.raw()
            .checked_sub(self.ingested_at.raw())
            .is_some_and(|age| age <= 1)
    }

    pub(crate) fn validate_at(self, tick: Tick) -> Result<(), ScaffoldContractError> {
        if !self.taste.is_finite() || !(-1.0..=1.0).contains(&self.taste) || !self.active_at(tick) {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct HeadlessWorld {
    seed: u64,
    disable_age_death: bool,
    thermal_contact_candidate: Option<ThermalContactCandidate>,
    terrain: Option<crate::WorldTerrain>,
    island_climate: Option<crate::IslandClimate>,
    island_life: Option<IslandLife>,
    tick: Tick,
    next_entity_id: u64,
    next_organism_id: u64,
    next_spawn_sequence: u64,
    next_utterance_id: u64,
    objects: BTreeMap<u64, WorldObject>,
    labels: BTreeMap<String, WorldEntityId>,
    last_touched_entities: Vec<WorldEntityId>,
    last_action_result: Option<HeadlessActionResult>,
    ingestion_observations: BTreeMap<u64, IngestionObservation>,
    ecology: EcologyState,
    speech: SpatialSpeechBus,
    last_creature_utterance_ticks: BTreeMap<u64, Tick>,
    peer_pushes: BTreeMap<u64, PeerPush>,
    pending_player_care: BTreeMap<u64, BodyEventDelta>,
    /// Last applied player-care receipt per organism. Last-only history, not
    /// a pending obligation: a rejected queue never erases it.
    last_player_care: BTreeMap<u64, PlayerCareReceipt>,
    /// Last familiarity record per organism. History, not a pending
    /// obligation: a rejected queue never erases it, and a creature
    /// never yet cared for has no entry (unknown, not hostile).
    last_familiarity: BTreeMap<u64, PlayerFamiliarity>,
    player_hold: Option<player_hand::PlayerHold>,
    toy_rolls: BTreeMap<u64, [f32; 2]>,
    pressure_gates: BTreeMap<u64, PressureGate>,
    last_chime_strike: Option<(Tick, WorldEntityId)>,
    tracked_objects: TrackedObjectRegistry,
    habitats: HabitatAuthority,
    organism_registry: WorldOrganismRegistry,
    #[cfg(test)]
    injected_post_action_failure: bool,
    #[cfg(test)]
    injected_tick_late_failure_after_first_organism: bool,
}

mod awake_rest_research;
pub use awake_rest_research::{AwakeRestReceiptV1, AwakeRestRequestV1};
mod island_dressing;
mod island_life;
pub use island_dressing::{
    IslandCare, IslandDressingState, IslandEgg, Wildlife, WildlifeKind, WildlifeMode,
    DEFAULT_ISLAND_HATCH_LIMIT, ISLAND_EMBERSTONE_CHEMICAL, ISLAND_EMBERSTONE_COLOR,
    ISLAND_EMBERSTONE_MATERIAL, ISLAND_EMBERSTONE_SHAPE, ISLAND_EMBERSTONE_TEMPERATURE,
    ISLAND_HEARTH_CHEMICAL, ISLAND_HEARTH_COLOR, ISLAND_HEARTH_MATERIAL, ISLAND_HEARTH_SHAPE,
    ISLAND_HEARTH_TEMPERATURE, ISLAND_LANTERN_COLOR, ISLAND_LANTERN_MATERIAL, ISLAND_LANTERN_SHAPE,
    ISLAND_LANTERN_TEMPERATURE, ISLAND_NEST_COLOR, ISLAND_NEST_MATERIAL, ISLAND_NEST_SHAPE,
    ISLAND_NEST_TEMPERATURE, MAX_ISLAND_HATCH_LIMIT,
};
pub use island_life::{
    island_shelter_at, FoodStage, IslandFood, IslandLife, IslandShelter, IslandVitals,
};
mod thermal_contact_candidate;
pub use thermal_contact_candidate::ThermalContactCandidate;

mod hands;
pub use hands::{ActionPhase, GripTransfer, GripTransferKind};
mod pressure_gates;
pub use pressure_gates::{PressureGate, PressureGateActivation};
mod inspection_panel;
pub use inspection_panel::{InspectionPanel, InspectionReveal};
pub(crate) mod food_consequences;
pub use food_consequences::FoodConsequence;
mod local_steering;
mod mating_reach;
pub use local_steering::LocalSteeringState;
mod naming;
pub(crate) mod player_hand;
pub use naming::{RenameAgentError, MAX_AGENT_NAME_CHARS};

/// A world-validated embodied endpoint for learner-visible teacher signals.
/// The raw teacher speech/cue mutators are private so production callers must
/// bind every emission to an extant physical teacher entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundedTeacherActor {
    teacher_entity: WorldEntityId,
}

impl GroundedTeacherActor {
    pub const fn teacher_entity(self) -> WorldEntityId {
        self.teacher_entity
    }

    pub fn speak(
        self,
        world: &mut HeadlessWorld,
        addressee: Option<OrganismId>,
        tokens: Vec<LanguageTokenId>,
        teacher_channel: TeacherPerceptionChannel,
    ) -> Result<AudibleUtterance, ScaffoldContractError> {
        let source_position = world
            .validate_grounded_teacher(self.teacher_entity)?
            .position;
        world.emit_teacher_tokens_from_actor(addressee, source_position, tokens, teacher_channel)
    }

    pub fn emit_perceptual_cue(
        self,
        world: &mut HeadlessWorld,
        label: &str,
        signal_id: u32,
        channel: TeacherPerceptionChannel,
        grounded_target: Option<WorldEntityId>,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        if signal_id == 0 {
            return Err(ScaffoldContractError::InvalidId);
        }
        world.validate_grounded_teacher(self.teacher_entity)?;
        let anchor = grounded_target.unwrap_or(self.teacher_entity);
        let position = world
            .objects
            .get(&anchor.raw())
            .ok_or(ScaffoldContractError::InvalidId)?
            .position;
        world.insert_object(SpawnSpec {
            label,
            kind: WorldObjectKind::Token,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: Some(signal_id),
            social_affinity: 0.0,
            teacher_channel: Some(channel),
        })
    }
}

/// Wall times of the existing indexed observation and candidate stages.
#[derive(Default)]
pub struct HeadlessPerceptionTiming {
    pub visibility_ns: u64,
    pub candidates_ns: u64,
    pub terrain_vision_ns: u64,
}

impl HeadlessPerceptionTiming {
    fn add(total: &mut u64, started: std::time::Instant) {
        *total =
            total.saturating_add(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
}

#[derive(Debug, Clone, Copy)]
struct SightBounds {
    id: WorldEntityId,
    position: Vec3f,
    radius: f32,
    box_half_height: Option<f32>,
}

impl SightBounds {
    fn sample_height(self) -> f32 {
        self.box_half_height.unwrap_or(self.radius * 0.5)
    }

    fn hit(self, origin: Vec3f, direction: Vec3f, nearest: f32) -> Option<f32> {
        let p = self.position;
        let r = self.radius;
        if let Some(h) = self.box_half_height {
            sight_box_hit(
                origin,
                direction,
                [p.x - r, p.z - r, p.x + r, p.z + r, p.y, p.y + 2.0 * h],
                nearest,
            )
        } else {
            let center = Vec3f::new(p.x, p.y + self.sample_height(), p.z);
            sight_sphere_hit(origin, direction, center, r, nearest)
        }
    }
}

/// Immutable lookup built once for one same-snapshot perception batch.
/// Canonical world sensing assembles the observations from these physical bounds.
#[derive(Debug, Clone)]
pub struct HeadlessPerceptionBatchIndex {
    world_seed: u64,
    world_tick: Tick,
    object_count: usize,
    cells: BTreeMap<(i32, i32, i32), Vec<u64>>,
    opaque_cells: BTreeMap<(i32, i32, i32), Vec<SightBounds>>,
    max_opaque_reach: f32,
    organism_entities: BTreeMap<u64, u64>,
    obstacle_entities: Vec<u64>,
    max_contact_radius: f32,
    carried_entities: BTreeMap<u64, Vec<u64>>,
    nonvisual_requires_full_scan: bool,
}

#[derive(Debug, Clone, Default)]
pub(super) struct HeadlessMotorCache {
    pub(super) obstacles: Vec<u64>,
    pub(super) hazards: Vec<u64>,
    pub(super) agents: Vec<u64>,
    pub(super) opaque: Vec<u64>,
    pub(super) carried: Vec<(u64, u64)>,
}

impl HeadlessMotorCache {
    fn refresh_carried(&mut self, objects: &BTreeMap<u64, WorldObject>) {
        self.carried.clear();
        for object in objects.values() {
            if !object.consumed {
                if let Some(carrier) = object.carried_by {
                    self.carried.push((carrier.raw(), object.id.raw()));
                }
            }
        }
    }

    pub(super) fn has_carried(&self, carrier: OrganismId) -> bool {
        self.carried
            .iter()
            .any(|&(carrier_raw, _)| carrier_raw == carrier.raw())
    }

    pub(super) fn carried_ids_for(&self, carrier: OrganismId) -> impl Iterator<Item = u64> + '_ {
        let raw = carrier.raw();
        self.carried
            .iter()
            .filter_map(move |&(carrier_raw, object_raw)| {
                (carrier_raw == raw).then_some(object_raw)
            })
    }
}

/// Holds a validated cohort for the ordered motor portion of one staged tick.
/// Its mutation methods preserve organism-to-entity bindings. The caller owns rollback.
#[doc(hidden)]
pub struct HeadlessMotorBatch<'a> {
    world: &'a mut HeadlessWorld,
    cache: HeadlessMotorCache,
}

impl std::ops::Deref for HeadlessMotorBatch<'_> {
    type Target = HeadlessWorld;

    fn deref(&self) -> &Self::Target {
        self.world
    }
}

impl HeadlessMotorBatch<'_> {
    pub fn apply_with_perceived_novelty(
        &mut self,
        bundle: &MotorCommandBundle,
        entity: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.world.apply_motor_with_perceived_novelty_cached(
            bundle,
            entity,
            neural,
            novelty,
            object_novelty,
            true,
            false,
            Some(&mut self.cache),
        )
    }

    /// Applies motor bundle and biology step while deferring the intermediate
    /// `BiochemistryState` JSON digest until the immediate follow-up
    /// `commit_cognitive_work_and_prediction_pulse` finishes in the same tick.
    pub fn apply_with_perceived_novelty_deferred_digest(
        &mut self,
        bundle: &MotorCommandBundle,
        entity: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.world.apply_motor_with_perceived_novelty_cached(
            bundle,
            entity,
            neural,
            novelty,
            object_novelty,
            true,
            true,
            Some(&mut self.cache),
        )
    }

    pub fn commit_cognitive_work_and_prediction_pulse(
        &mut self,
        organism_id: OrganismId,
        receipt: alife_core::cognitive_work::CognitiveWorkReceipt,
        policy: alife_core::cognitive_work::CognitiveWorkCostPolicy,
        source_sequence_id: alife_core::ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> Result<f32, crate::OrganismRegistryError> {
        self.world
            .organism_registry
            .commit_cognitive_work_and_prediction_pulse(
                organism_id,
                receipt,
                policy,
                source_sequence_id,
                graph_epoch,
                activity,
                confidence,
            )
    }

    pub fn commit_precomputed_cognitive_work_and_prediction_pulse(
        &mut self,
        organism_id: OrganismId,
        receipt: alife_core::cognitive_work::CognitiveWorkReceipt,
        applied_debit: f32,
        biochemistry: alife_core::BiochemistryState,
        content_digest: [u64; 4],
    ) -> Result<(), crate::OrganismRegistryError> {
        self.world
            .organism_registry
            .commit_precomputed_cognitive_work_and_prediction_pulse(
                organism_id,
                receipt,
                applied_debit,
                biochemistry,
                content_digest,
            )
    }

    pub fn replace_organism_record_exact(
        &mut self,
        replacement: WorldOrganismRecord,
    ) -> Result<(), ScaffoldContractError> {
        self.world.replace_organism_record_exact(replacement)
    }
}

// Pushing a peer requires the same reach as using a hand on an object.
const HEADLESS_MATING_RADIUS: f32 = EAT_RADIUS;
const MATE_SCENT_RADIUS: f32 = 24.0;

/// A directed activation of a peer. Continuous pressure is a single gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerPush {
    target: OrganismId,
    tick: Tick,
    attempted: bool,
}

impl PeerPush {
    pub(crate) fn validate(&self, actor: u64, now: Tick) -> Result<(), ScaffoldContractError> {
        OrganismId(actor).validate()?;
        self.target.validate()?;
        if actor == self.target.raw()
            || self.tick.raw() > now.raw()
            || now.raw() - self.tick.raw() > 1
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct MateEncounter {
    maternal_id: OrganismId,
    paternal_id: OrganismId,
    maternal_position: Vec3f,
    paternal_position: Vec3f,
    habitat_id: HabitatId,
    in_contact: bool,
    scent: f32,
}

impl MateEncounter {
    fn stimulate(
        &self,
        event: &mut BodyEventDelta,
        own: &WorldOrganismRecord,
        other: &WorldOrganismRecord,
    ) {
        let response = own.phenotype().reproduction.mate_response(
            own.phenotype(),
            other.phenotype(),
            other.biochemistry().body.health,
        );
        if self.in_contact {
            event.mating_opportunity = event.mating_opportunity.max(response);
        }
        event.mate_scent = event.mate_scent.max(self.scent * response);
    }
}

#[derive(Debug)]
struct MatingOpportunityReport {
    alive_organism_ids: Vec<OrganismId>,
    eligible_pairs: Vec<MateEncounter>,
    mate_events: BTreeMap<u64, BodyEventDelta>,
}

impl HeadlessWorld {
    pub const fn age_death_disabled(&self) -> bool {
        self.disable_age_death
    }

    /// Configure future organ wear before the first tick. Development always advances.
    pub fn set_age_death_disabled_for_new_game(
        &mut self,
        disabled: bool,
    ) -> Result<(), ScaffoldContractError> {
        if self.tick != Tick::ZERO {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        self.disable_age_death = disabled;
        Ok(())
    }

    /// Explicit experimenter counterfactual COPY of a still-living world.
    /// Suspend further organ wear in the copy. Development, accrued damage
    /// and death from physiological failure continue normally.
    pub fn fork_without_age_death_for_research(&self) -> Result<Self, ScaffoldContractError> {
        if self.disable_age_death || self.organism_registry.iter().next().is_none() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for record in self.organism_registry.iter() {
            if !record.lifecycle().is_alive()
                || PassiveBodyUpkeepPolicy::body_has_failed(&record.biochemistry().body)
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        }
        let mut fork = self.clone();
        fork.disable_age_death = true;
        Ok(fork)
    }

    pub fn terrain_binding(&self) -> Option<crate::TerrainBinding> {
        self.terrain.as_ref().map(crate::WorldTerrain::binding)
    }

    pub fn terrain(&self) -> Option<&crate::WorldTerrain> {
        self.terrain.as_ref()
    }

    /// Attach a dry heightfield to a retained flat world, preserving every
    /// object's signed clearance above the old ground and all live state.
    pub fn attach_terrain_in_place(
        &mut self,
        terrain: crate::WorldTerrain,
    ) -> Result<(), ScaffoldContractError> {
        let surface = terrain.surface();
        let compatible = |p: Vec3f, r: f32| {
            !surface.obstacle_at(p.x, p.z, r)
                && [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)]
                    .iter()
                    .all(|(dx, dz)| surface.height(p.x + dx, p.z + dz) == Some(0.0))
        };
        if self.terrain.is_some()
            || !self.pressure_gates.is_empty()
            || terrain.water_level().is_some()
            || self.objects.values().any(|o| {
                !compatible(o.position, o.radius)
                    || (o.kind == WorldObjectKind::Agent
                        && !terrain.walkable(o.position.x, o.position.z))
            })
            || self
                .ecology
                .zones
                .iter()
                .any(|z| !compatible(z.center, z.radius))
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.terrain = Some(terrain);
        Ok(())
    }

    /// Check an unladen route against the same terrain and obstacle sweeps as
    /// locomotion. This witness never moves an object or submits a command.
    pub fn grounded_unladen_endpoint(&self, start: Vec3f, end: Vec3f) -> Option<Vec3f> {
        self.grounded_witness_endpoint(start, end, self.locomotion_body_radius())
    }

    /// Conservative route proof for a prop held at any body yaw, without changing custody.
    pub fn grounded_carry_endpoint(
        &self,
        start: Vec3f,
        end: Vec3f,
        prop_radius: f32,
    ) -> Option<Vec3f> {
        if !prop_radius.is_finite() || prop_radius <= 0.0 {
            return None;
        }
        self.grounded_witness_endpoint(
            start,
            end,
            self.locomotion_body_radius()
                .max(CARRY_GRIP_DISTANCE + prop_radius),
        )
    }

    fn grounded_witness_endpoint(&self, start: Vec3f, end: Vec3f, radius: f32) -> Option<Vec3f> {
        let terrain = self.terrain.as_ref()?;
        let mut limits = terrain.limits();
        limits.body_radius = radius;
        let resolved = terrain.surface().resolve_move_with(start, end, limits)?;
        let segments = terrain.surface().grounded_sweep_segments(start, resolved)?;
        let point = |p: [f64; 3]| Vec3f::new(p[0] as f32, p[1] as f32, p[2] as f32);
        if segments.iter().any(|s| {
            self.first_motion_blocker_with_radius(point(s.start), point(s.end), radius)
                .is_some()
        }) {
            return None;
        }
        Some(resolved)
    }

    /// Begin a fresh evaluation at adulthood, without simulating childhood.
    /// Founders retain their own genomes and start with ordinary mature chemistry.
    pub fn start_with_adult_founders(&mut self) -> Result<(), ScaffoldContractError> {
        if self.tick != Tick::ZERO {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut state = self.save_state();
        let records = state
            .organism_records
            .as_mut()
            .ok_or(ScaffoldContractError::InvalidId)?;
        let now = records
            .iter()
            .map(|r| u64::from(r.phenotype().development.maturation_duration_ticks))
            .max()
            .ok_or(ScaffoldContractError::InvalidId)?;
        for record in records {
            let phenotype = record.phenotype().clone();
            let age = u64::from(phenotype.development.maturation_duration_ticks);
            let biology =
                alife_core::BiochemistryState::new_with_age(&phenotype, Tick(now), Tick(age))?;
            let appearance = record.birth_appearance;
            *record = WorldOrganismRecord::new(
                record.organism_id(),
                record.world_entity_id(),
                record.genome().clone(),
                phenotype,
                biology,
                Tick(now - age),
            )
            .map_err(map_organism_registry_error)?;
            record.birth_appearance = appearance;
        }
        state.tick = Tick(now);
        if let Some(life) = &mut state.island_life {
            life.rebase_starting_food(state.tick);
        }
        if let Some(climate) = state.island_climate {
            let day = crate::ISLAND_DAY_TICKS;
            let offset = (u64::from(climate.start_offset) + day - now % day) % day;
            state.island_climate = Some(crate::IslandClimate::at(
                self.seed,
                state.tick,
                offset as u32,
            ));
        }
        *self = Self::from_save_state(&state)?;
        Ok(())
    }

    /// Place a newly created world on the playable island.
    pub fn enable_island_for_new_game(&mut self) -> Result<(), ScaffoldContractError> {
        self.enable_terrain_for_new_game(crate::island_terrain(), Vec3f::new(80.0, 0.0, 250.0))
    }

    pub fn enable_island_v2_for_new_game(&mut self) -> Result<(), ScaffoldContractError> {
        self.enable_island_v2_at_for_new_game(0)
    }

    /// Set the initial island clock without advancing organism or ecology ticks.
    pub fn enable_island_v2_at_for_new_game(
        &mut self,
        start_offset: u32,
    ) -> Result<(), ScaffoldContractError> {
        if u64::from(start_offset) >= crate::ISLAND_DAY_TICKS {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut candidate = self.clone();
        let terrain = crate::island_v2_terrain();
        let zones = crate::island_climate::zones(&terrain)?;
        for label in ["hazard-01", "obstacle-01", "obstacle-02"] {
            if let Some(id) = candidate.entity_id(label) {
                candidate.editor_remove_object(id)?;
            }
        }
        let mut origin = crate::NURSERY_CENTER;
        if let Some(founder) = candidate
            .entity_id("founder-01")
            .and_then(|id| candidate.entity(id))
        {
            origin.x -= founder.position.x;
            origin.z -= founder.position.y;
        }
        candidate.enable_terrain_for_new_game(terrain, origin)?;
        candidate.ecology.config.max_zones = candidate.ecology.config.max_zones.max(zones.len());
        candidate.ecology.config.max_world_objects = candidate
            .ecology
            .config
            .max_world_objects
            .max(1600 + island_life::NURSERY_FRUIT_COUNT);
        candidate.ecology.zones = zones;
        candidate.ecology.validate()?;
        candidate.rebuild_ecology_metrics();
        candidate.island_climate = Some(crate::IslandClimate::at(
            candidate.seed,
            candidate.tick,
            start_offset,
        ));
        candidate.start_island_life()?;
        *self = candidate;
        Ok(())
    }

    pub fn island_climate(&self) -> Option<crate::IslandClimate> {
        self.island_climate
    }

    pub fn island_water_at(&self, x: f32, z: f32) -> Option<crate::IslandWater> {
        let climate = self.island_climate?;
        let terrain = self.terrain.as_ref()?;
        crate::island_climate::water_at(terrain, x, z).or_else(|| {
            (climate.weather == crate::IslandWeather::Rain
                && crate::sanctuary::RAIN_PUDDLES
                    .iter()
                    .any(|(center, radius)| {
                        crate::sanctuary::within(Vec3f::new(x, 0., z), *center, *radius)
                    }))
            .then_some(crate::IslandWater::Fresh)
        })
    }

    pub fn island_microclimate_at(&self, x: f32, z: f32) -> Option<&crate::ZoneMicroclimate> {
        self.island_climate?;
        let distance =
            |zone: &TerrainZone| crate::island_climate::horizontal_distance(zone.center, x, z);
        if crate::island_climate::water_at(self.terrain.as_ref()?, x, z)
            == Some(crate::IslandWater::Fresh)
        {
            if let Some(zone) = self
                .ecology
                .zones
                .iter()
                .filter(|zone| {
                    zone.microclimate
                        .as_ref()
                        .is_some_and(|climate| climate.water == Some(crate::IslandWater::Fresh))
                        && distance(zone) <= zone.radius
                })
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            {
                return zone.microclimate.as_ref();
            }
            return self.ecology.zone(EcologyZoneId(4))?.microclimate.as_ref();
        }
        self.ecology
            .zones
            .iter()
            .filter(|zone| distance(zone) <= zone.radius)
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))?
            .microclimate
            .as_ref()
    }

    fn advance_island_climate(&mut self) {
        let start = self
            .island_climate
            .map_or(0, |climate| climate.start_offset);
        let climate = crate::IslandClimate::at(self.seed, self.tick, start);
        self.island_climate = Some(climate);
        if climate.weather == crate::IslandWeather::Rain {
            for bed in &mut self.ecology.orchard_beds {
                bed.watered = true;
            }
        }
    }

    /// Convert the existing flat scenario's X/Y layout into this heightfield's
    /// X/Z plane. Placement is transactional; movement never searches for routes.
    pub fn enable_terrain_for_new_game(
        &mut self,
        terrain: crate::WorldTerrain,
        origin: Vec3f,
    ) -> Result<(), ScaffoldContractError> {
        origin.validate()?;
        if self.tick != Tick::ZERO || self.terrain.is_some() || !self.pressure_gates.is_empty() {
            return Err(ScaffoldContractError::InvalidId);
        }
        let surface = terrain.surface();
        let place = |p: Vec3f| -> Result<Vec3f, ScaffoldContractError> {
            let x = origin.x + p.x;
            let z = origin.z + p.y;
            for ring in 0..25 {
                for direction in 0..8 {
                    let angle = direction as f32 * std::f32::consts::TAU / 8.0;
                    let x = x + angle.cos() * ring as f32 * 0.4;
                    let z = z + angle.sin() * ring as f32 * 0.4;
                    if terrain.walkable(x, z) {
                        return Ok(Vec3f::new(x, surface.height(x, z).unwrap(), z));
                    }
                }
            }
            Err(ScaffoldContractError::InvalidId)
        };
        let positions = self
            .objects
            .iter()
            .map(|(id, o)| Ok((*id, place(o.position)?)))
            .collect::<Result<Vec<_>, ScaffoldContractError>>()?;
        let zone_positions = self
            .ecology
            .zones
            .iter()
            .map(|zone| place(zone.center))
            .collect::<Result<Vec<_>, _>>()?;
        for (id, p) in positions {
            self.objects.get_mut(&id).unwrap().position = p;
        }
        for (zone, p) in self.ecology.zones.iter_mut().zip(zone_positions) {
            zone.center = p;
        }
        self.terrain = Some(terrain);
        let carriers = self
            .objects
            .values()
            .filter_map(|object| object.carried_by.map(OrganismId::raw))
            .collect::<BTreeSet<_>>();
        for carrier in carriers {
            self.sync_carried_pose(OrganismId(carrier))?;
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }

    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            disable_age_death: false,
            thermal_contact_candidate: None,
            terrain: None,
            island_climate: None,
            island_life: None,
            tick: Tick::ZERO,
            next_entity_id: DEFAULT_ENTITY_ID_START,
            next_organism_id: DEFAULT_ORGANISM_ID_START,
            next_spawn_sequence: 1,
            next_utterance_id: 1,
            objects: BTreeMap::new(),
            labels: BTreeMap::new(),
            last_touched_entities: Vec::new(),
            last_action_result: None,
            ingestion_observations: BTreeMap::new(),
            ecology: EcologyState::default(),
            speech: SpatialSpeechBus::default(),
            last_creature_utterance_ticks: BTreeMap::new(),
            peer_pushes: BTreeMap::new(),
            pending_player_care: BTreeMap::new(),
            last_player_care: BTreeMap::new(),
            last_familiarity: BTreeMap::new(),
            player_hold: None,
            toy_rolls: BTreeMap::new(),
            pressure_gates: BTreeMap::new(),
            last_chime_strike: None,
            tracked_objects: TrackedObjectRegistry::new(
                seed,
                DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM,
            )
            .expect("the canonical tracked-object capacity is valid"),
            habitats: HabitatAuthority::default(),
            organism_registry: WorldOrganismRegistry::default(),
            #[cfg(test)]
            injected_post_action_failure: false,
            #[cfg(test)]
            injected_tick_late_failure_after_first_organism: false,
        }
    }

    pub fn grounded_teacher_actor(
        &self,
        teacher_entity: WorldEntityId,
    ) -> Result<GroundedTeacherActor, ScaffoldContractError> {
        self.validate_grounded_teacher(teacher_entity)?;
        Ok(GroundedTeacherActor { teacher_entity })
    }

    fn validate_grounded_teacher(
        &self,
        teacher_entity: WorldEntityId,
    ) -> Result<&WorldObject, ScaffoldContractError> {
        teacher_entity.validate()?;
        let object = self
            .objects
            .get(&teacher_entity.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Agent || object.organism_id.is_none() {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(object)
    }

    pub const fn seed(&self) -> u64 {
        self.seed
    }

    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// The Hand supplies a local physical stimulus, not an action selection.
    /// Repeated input before one biological boundary cannot stack its dose.
    pub fn queue_player_care(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        praise: bool,
    ) -> Result<(), ScaffoldContractError> {
        self.queue_player_interaction_v1(
            organism,
            source,
            if praise {
                crate::PlayerInteractionV1::Praise
            } else {
                crate::PlayerInteractionV1::Pet
            },
        )
        .map(|_| ())
    }

    /// Queue a bounded local experience. Delivery is at the next biological
    /// boundary, not an authenticated verdict on a previous action.
    pub fn queue_player_interaction_v1(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: crate::PlayerInteractionV1,
    ) -> Result<crate::PlayerInteractionQueueOutcomeV1, ScaffoldContractError> {
        let praise = kind.is_social();
        source.validate()?;
        let record = self
            .organism_registry
            .get(organism)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let body = self
            .objects
            .get(&record.world_entity_id().raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let reach = if praise {
            HEADLESS_VISION_RADIUS
        } else {
            HEADLESS_CONTACT_RADIUS
        };
        if !record.lifecycle().is_alive()
            || distance(source, body.position) > reach
            || if praise {
                self.blocking_object_between(source, body.position, None)
                    .is_some()
            } else {
                !self.physical_contact_reachable(source, body.position)
            }
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        // New vocal disapproval reaches biology only through actual hearing.
        // Zero hearing is an accepted but unperceived input, not psychic stress.
        let received_social = record
            .embodiment()
            .sensor_gain(SensorCapability::Hearing)
            .clamp(0.0, 1.0);
        if kind == crate::PlayerInteractionV1::Scold && received_social == 0.0 {
            return Ok(crate::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
        }
        let event = self
            .pending_player_care
            .entry(organism.raw())
            .or_insert_with(BodyEventDelta::zero);
        kind.apply(event);
        if kind == crate::PlayerInteractionV1::Scold {
            event.social_disapproval_v1 = received_social;
        }
        Ok(crate::PlayerInteractionQueueOutcomeV1::Queued)
    }

    /// The last player-care dose this organism actually felt, if any.
    /// `None` means the world holds no recorded receipt for it — unknown,
    /// not a confirmed absence. A save from before receipts existed and a
    /// creature never yet cared for both read as `None`; neither may be
    /// presented as "this creature felt nothing".
    pub fn last_player_care(&self, organism: OrganismId) -> Option<PlayerCareReceipt> {
        self.last_player_care.get(&organism.raw()).copied()
    }

    /// The last familiarity record for this organism, if any. `None`
    /// means the world holds no record for it — unknown, not a confirmed
    /// absence. The stored value is the value at the last interaction;
    /// use `PlayerFamiliarity::at_tick` or the presentation snapshot
    /// for the decayed current value.
    pub fn last_player_familiarity(&self, organism: OrganismId) -> Option<PlayerFamiliarity> {
        self.last_familiarity.get(&organism.raw()).copied()
    }

    /// Record that a queued player-care dose was applied to this organism's
    /// biology on `tick`. Call immediately after the biology advance that
    /// consumed the dose; `before`/`after` are the biochemistry states around
    /// that advance. A zero applied delta records nothing: the dose never
    /// arrived, so there is no response to report.
    fn record_player_care_receipt(
        &mut self,
        organism: OrganismId,
        applied: BodyEventDelta,
        tick: Tick,
        before: &BiochemistryState,
        after: &BiochemistryState,
    ) {
        // The kinds come from the four fields of the player-only dose
        // that was actually consumed, never from which button was pressed
        // and never from the merged body event: a collision's damage is
        // not a slap, and a peer's touch is not a pet. Each field maps to
        // exactly one kind (see `PlayerCareKindSet::from_dose`), so a
        // mixed dose records the set of kinds it carried — no dose is
        // unattributable, and the old both-negative/mixed-sign ambiguity
        // is gone. A zero dose records nothing: the dose never arrived,
        // so there is no response to report.
        let kinds = PlayerCareKindSet::from_dose(applied);
        if kinds.is_empty() {
            return;
        }
        self.last_player_care.insert(
            organism.raw(),
            PlayerCareReceipt {
                kinds,
                applied_tick: tick,
                praise_signal_before: before.homeostasis.hormones.extension[0],
                praise_signal_after: after.homeostasis.hormones.extension[0],
                loneliness_before: before.homeostasis.drives.loneliness,
                loneliness_after: after.homeostasis.drives.loneliness,
            },
        );
        let delta = kinds
            .iter()
            .map(|kind| match kind {
                PlayerCareKind::Pet => FAMILIARITY_PET_DELTA,
                PlayerCareKind::Praise => FAMILIARITY_PRAISE_DELTA,
                PlayerCareKind::Scold => FAMILIARITY_SCOLD_DELTA,
                PlayerCareKind::Slap => FAMILIARITY_SLAP_DELTA,
            })
            .sum::<f32>();
        let record = self
            .last_familiarity
            .entry(organism.raw())
            .or_insert(PlayerFamiliarity {
                value: 0.0,
                last_interaction_tick: tick,
                interactions: 0,
            });
        let current = record.at_tick(tick).value;
        record.value = (current + delta).clamp(-1.0, 1.0);
        record.last_interaction_tick = tick;
        record.interactions = record.interactions.saturating_add(1);
    }

    pub fn habitat_authority(&self) -> &HabitatAuthority {
        &self.habitats
    }

    pub fn replace_habitat_authority(
        &mut self,
        authority: HabitatAuthority,
    ) -> Result<(), HabitatAuthorityError> {
        let known_creatures = if self.organism_registry.is_empty() {
            authority
                .memberships()
                .iter()
                .map(|membership| membership.organism_id)
                .collect::<Vec<_>>()
        } else {
            self.organism_registry
                .iter()
                .map(WorldOrganismRecord::organism_id)
                .collect::<Vec<_>>()
        };
        authority.validate_at_tick(&known_creatures, self.tick)?;
        self.habitats = authority;
        Ok(())
    }

    pub fn habitat_presentation_projection(
        &self,
    ) -> Result<HabitatPresentationProjection, ScaffoldContractError> {
        let stable_entities = self
            .organism_entity_ids()
            .into_iter()
            .map(|(organism_id, entity_id)| (organism_id.raw(), entity_id))
            .collect::<BTreeMap<_, _>>();
        let mut creatures = Vec::with_capacity(self.habitats.memberships().len());

        for membership in self.habitats.memberships() {
            let habitat_mode = self
                .habitats
                .habitat(membership.habitat_id)
                .map(|habitat| habitat.mode)
                .ok_or(ScaffoldContractError::InvalidId)?;
            // Audible speech proves emission, not learned grounding. Keep this
            // unknown until world state owns an utterance-level grounding
            // receipt that can support the token sequence and evidence tick.
            let latest_grounded_utterance = PresentationEvidence::Unknown;

            let mut relationships = Vec::new();
            if stable_entities.contains_key(&membership.organism_id.raw()) {
                let report = self.sensory_report(membership.organism_id, self.tick)?;
                for agent in report.core_snapshot.social_context.nearest_agents {
                    let Some(agent) = agent else {
                        continue;
                    };
                    relationships.push(PairwiseRelationshipProjection {
                        source_organism_id: membership.organism_id,
                        target_organism_id: agent.agent_id,
                        target_stable_world_entity_id: agent.body_entity,
                        affinity: PresentationEvidence::Observed {
                            value: agent.affinity,
                            tick: self.tick,
                        },
                        trust: PresentationEvidence::Unknown,
                        fear: PresentationEvidence::Unknown,
                    });
                }
                relationships.sort_by_key(|edge| edge.target_organism_id.raw());
            }

            creatures.push(HabitatCreaturePresentation {
                organism_id: membership.organism_id,
                stable_world_entity_id: stable_entities.get(&membership.organism_id.raw()).copied(),
                habitat_id: membership.habitat_id,
                habitat_mode,
                latest_grounded_utterance,
                relationships,
            });
        }

        Ok(HabitatPresentationProjection {
            tick: self.tick,
            creatures,
        })
    }

    pub fn try_advance_tick(&mut self) -> Result<Tick, ScaffoldContractError> {
        self.try_advance_tick_with_body_events(&BTreeMap::new())
    }

    /// Advances the world clock while composing one authoritative body event
    /// for each organism that has not already advanced through an action.
    pub fn try_advance_tick_with_body_events(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> Result<Tick, ScaffoldContractError> {
        let mut candidate = self.clone();
        let next_tick = candidate.try_advance_tick_with_body_events_in_staged_tick(body_events)?;
        *self = candidate;
        Ok(next_tick)
    }

    /// Advances one tick without creating a nested rollback snapshot.
    ///
    /// This is reserved for a caller that already owns a complete
    /// `HeadlessWorld` rollback snapshot for the enclosing tick transaction.
    #[doc(hidden)]
    pub fn try_advance_tick_with_body_events_in_staged_tick(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> Result<Tick, ScaffoldContractError> {
        self.advance_body_events_with_contact_mode(body_events, None, None, None)
    }

    /// Explicit body-only candidate. A real contact dose can withdraw the body
    /// and interrupt physical recovery without manufacturing a cognitive action.
    pub fn try_advance_tick_with_body_contact_candidate(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> Result<BodyOnlyContactIntervalReceipt, ScaffoldContractError> {
        let mut candidate = self.clone();
        let receipt =
            candidate.try_advance_tick_with_body_contact_candidate_in_staged_tick(body_events)?;
        *self = candidate;
        Ok(receipt)
    }

    /// Caller owns the full enclosing world rollback transaction.
    #[doc(hidden)]
    pub fn try_advance_tick_with_body_contact_candidate_in_staged_tick(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> Result<BodyOnlyContactIntervalReceipt, ScaffoldContractError> {
        let mut responses = Vec::new();
        let outcome_tick = self.advance_body_events_with_contact_mode(
            body_events,
            None,
            Some(&mut responses),
            None,
        )?;
        Ok(BodyOnlyContactIntervalReceipt {
            schema_version: 1,
            outcome_tick,
            responses,
        })
    }

    /// Advances the ordinary body interval, allowing contact withdrawal only for
    /// the explicit scheduled, non-decision organisms selected by the caller.
    /// This set is independent of recovery doses: a completed sleep transaction
    /// held for durability can still have a due body without a recovery event.
    /// The caller owns the full enclosing world rollback transaction. Organisms
    /// already advanced by a voluntary action are never advanced or moved twice.
    #[doc(hidden)]
    pub fn try_advance_tick_with_selected_body_contacts_in_staged_tick(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        contact_organisms: &BTreeSet<u64>,
    ) -> Result<BodyOnlyContactIntervalReceipt, ScaffoldContractError> {
        self.advance_selected_body_contacts(body_events, contact_organisms, None)
    }

    /// Measures ecology and autonomous world updates inside the same body interval.
    #[doc(hidden)]
    pub fn advance_selected_body_contacts(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        contact_organisms: &BTreeSet<u64>,
        ecology_ns: Option<&mut u64>,
    ) -> Result<BodyOnlyContactIntervalReceipt, ScaffoldContractError> {
        for &raw in contact_organisms {
            let id = OrganismId(raw);
            id.validate()?;
            let record = self
                .organism_registry
                .get(id)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if !record.lifecycle().is_alive() {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let mut responses = Vec::new();
        let outcome_tick = self.advance_body_events_with_contact_mode(
            body_events,
            Some(contact_organisms),
            Some(&mut responses),
            ecology_ns,
        )?;
        Ok(BodyOnlyContactIntervalReceipt {
            schema_version: 1,
            outcome_tick,
            responses,
        })
    }

    fn advance_body_events_with_contact_mode(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        contact_organisms: Option<&BTreeSet<u64>>,
        mut contact_responses: Option<&mut Vec<BodyOnlyContactResponse>>,
        ecology_ns: Option<&mut u64>,
    ) -> Result<Tick, ScaffoldContractError> {
        let candidate = self;
        let current_tick = candidate.tick;
        let next_tick = Tick::new(
            current_tick
                .raw()
                .checked_add(1)
                .ok_or(ScaffoldContractError::InvalidId)?,
        );
        candidate.validate_organism_bindings()?;
        for (organism_raw, event) in body_events {
            let organism_id = OrganismId(*organism_raw);
            organism_id.validate()?;
            event.validate_contract()?;
            let record = candidate
                .organism_registry
                .get(organism_id)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if !record.lifecycle().is_alive() {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let MatingOpportunityReport {
            alive_organism_ids,
            eligible_pairs,
            mate_events,
        } = candidate.collect_mating_opportunities(next_tick)?;

        #[cfg(test)]
        let mut advanced_organism = false;
        for organism_id in alive_organism_ids.iter().copied() {
            let biology_tick = candidate
                .organism_registry
                .get(organism_id)
                .ok_or(ScaffoldContractError::InvalidId)?
                .biochemistry()
                .tick;
            match biology_tick {
                tick if tick == current_tick => {
                    let ambient_event = mate_events
                        .get(&organism_id.raw())
                        .copied()
                        .unwrap_or_else(BodyEventDelta::zero);
                    let entity = candidate
                        .organism_registry
                        .get(organism_id)
                        .ok_or(ScaffoldContractError::InvalidId)?
                        .world_entity_id();
                    let position = candidate.objects[&entity.raw()].position;
                    let (hazard_contact, peer_touch) = candidate.body_contacts_at(entity, position);
                    let ambient_event = BodyEventDelta {
                        social_contact: peer_touch_dose(peer_touch),
                        ..ambient_event
                    };
                    let body_event = combine_body_event(
                        ambient_event,
                        body_events
                            .get(&organism_id.raw())
                            .copied()
                            .unwrap_or_else(BodyEventDelta::zero),
                    );
                    let applied_care = candidate
                        .pending_player_care
                        .remove(&organism_id.raw())
                        .unwrap_or_else(BodyEventDelta::zero);
                    let body_event = combine_body_event(body_event, applied_care);
                    let unlocalized_damage = body_event.damage;
                    // Stationary/body-only intervals receive the same actual
                    // surface-contact dose as action intervals, exactly once.
                    let mut body_event = hazard_contact.map_or(body_event, |(_, pain)| {
                        merge_hazard_contact_body_event(body_event, pain)
                    });
                    let mut contact_response = None;
                    if contact_responses.is_some()
                        && contact_organisms.is_none_or(|ids| ids.contains(&organism_id.raw()))
                    {
                        let (event, response) = candidate.apply_body_only_contact_response(
                            organism_id,
                            entity,
                            next_tick,
                            body_event,
                            unlocalized_damage,
                        )?;
                        body_event = event;
                        contact_response = response;
                    }
                    // The physical-only response can translate this body too.
                    // Match voluntary intervals: sample both endpoints and dose
                    // at most once, without erasing a contact just left behind.
                    let final_position = candidate.objects[&entity.raw()].position;
                    let island = candidate.island_body_interval_with_sync(
                        organism_id,
                        final_position,
                        body_event,
                    );
                    let thermal = candidate
                        .thermal_contact_severity_at(entity, position)
                        .max(candidate.thermal_contact_severity_at(entity, final_position));
                    let (body_event, mut relief) =
                        candidate.thermal_interval_event(island.body_event, thermal);
                    if !relief.suppress_sleep_thermal_relief && island.thermal_passive_relief > 0.0
                    {
                        relief.passive_relief =
                            (relief.passive_relief + island.thermal_passive_relief).min(1.0);
                    }
                    if let (Some(responses), Some(mut response)) =
                        (contact_responses.as_deref_mut(), contact_response)
                    {
                        // Preserve the receipt's actual final biology input,
                        // including the independently configured thermal dose.
                        response.applied_body_event = body_event;
                        responses.push(response);
                    }
                    let care_biology_before = *candidate
                        .organism_registry
                        .get(organism_id)
                        .ok_or(ScaffoldContractError::InvalidId)?
                        .biochemistry();
                    candidate.advance_biology_with_thermal_candidate(
                        organism_id,
                        next_tick,
                        body_event,
                        None,
                        relief,
                        false,
                    )?;
                    let care_biology_after = *candidate
                        .organism_registry
                        .get(organism_id)
                        .ok_or(ScaffoldContractError::InvalidId)?
                        .biochemistry();
                    candidate.record_player_care_receipt(
                        organism_id,
                        applied_care,
                        next_tick,
                        &care_biology_before,
                        &care_biology_after,
                    );

                    #[cfg(test)]
                    {
                        advanced_organism = true;
                    }
                }
                tick if tick == next_tick => {
                    if body_events
                        .get(&organism_id.raw())
                        .is_some_and(|event| *event != BodyEventDelta::zero())
                    {
                        return Err(ScaffoldContractError::NonMonotonicTick);
                    }
                }
                _ => return Err(ScaffoldContractError::NonMonotonicTick),
            }

            #[cfg(test)]
            if advanced_organism && candidate.injected_tick_late_failure_after_first_organism {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        }

        // All interval exposure observes the same pre-boundary living peers.
        // Retire terminal bodies only after every due biology update, using the
        // already collected IDs without another snapshot or contact traversal.
        for organism_id in alive_organism_ids {
            let terminal = {
                let record = candidate
                    .organism_registry
                    .get(organism_id)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                PassiveBodyUpkeepPolicy::body_has_failed(&record.biochemistry().body)
            };
            if terminal {
                candidate
                    .organism_registry
                    .mark_dead(organism_id, next_tick)
                    .map_err(map_organism_registry_error)?;
                candidate.detach_carried_objects(organism_id);
                candidate.ingestion_observations.remove(&organism_id.raw());
            }
        }

        let living_capacity = candidate
            .ecology
            .config
            .max_world_objects
            .saturating_sub(candidate.ecology.config.max_resource_records);
        let alive_count = candidate
            .organism_registry
            .iter()
            .filter(|record| record.lifecycle().is_alive())
            .count();

        // Only a creature's directed push this tick can initiate courtship.
        // A pair gets one fertility trial per press, even when both push.
        candidate
            .peer_pushes
            .retain(|_, push| push.tick == current_tick);
        let mut conception_pair = None;
        if alive_count < living_capacity {
            for pair in eligible_pairs {
                let directions = [
                    (pair.maternal_id, pair.paternal_id),
                    (pair.paternal_id, pair.maternal_id),
                ];
                if !directions.iter().any(|(actor, target)| {
                    candidate
                        .peer_pushes
                        .get(&actor.raw())
                        .is_some_and(|p| p.target == *target && !p.attempted)
                }) {
                    continue;
                }
                let Some(pair) = candidate.eligible_mating_pair(
                    pair.maternal_id,
                    pair.paternal_id,
                    next_tick,
                )?
                else {
                    continue;
                };
                let maternal = candidate
                    .organism_registry
                    .get(pair.maternal_id)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                let paternal = candidate
                    .organism_registry
                    .get(pair.paternal_id)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                let maternal_age = maternal.age_at(next_tick)?;
                let paternal_age = paternal.age_at(next_tick)?;
                let trial = conception_trial(
                    candidate.seed,
                    pair.maternal_id,
                    pair.paternal_id,
                    next_tick,
                );
                let fertility = (maternal.phenotype().reproduction.fertility
                    * paternal.phenotype().reproduction.fertility)
                    .sqrt();
                if maternal.lifecycle().is_alive()
                    && paternal.lifecycle().is_alive()
                    && maternal.biochemistry().is_reproduction_ready_at(
                        next_tick,
                        maternal_age,
                        maternal.phenotype(),
                    )
                    && paternal.biochemistry().is_reproduction_ready_at(
                        next_tick,
                        paternal_age,
                        paternal.phenotype(),
                    )
                {
                    for (actor, target) in directions {
                        if let Some(push) = candidate
                            .peer_pushes
                            .get_mut(&actor.raw())
                            .filter(|p| p.target == target)
                        {
                            push.attempted = true;
                        }
                    }
                    if trial >= fertility {
                        continue;
                    }
                    let midpoint = Vec3f::new(
                        (pair.maternal_position.x + pair.paternal_position.x) * 0.5,
                        (pair.maternal_position.y + pair.paternal_position.y) * 0.5,
                        (pair.maternal_position.z + pair.paternal_position.z) * 0.5,
                    );
                    midpoint.validate()?;
                    // Nearby parents can stand around a terrain obstacle corner
                    // whose midpoint is unwalkable. Prefer that midpoint, then
                    // a supported parent position, without aborting the tick
                    // or reserving an identity when no position is available.
                    if let Some(position) =
                        [midpoint, pair.maternal_position, pair.paternal_position]
                            .into_iter()
                            .find(|position| {
                                candidate
                                    .terrain
                                    .as_ref()
                                    .is_none_or(|terrain| terrain.walkable(position.x, position.z))
                            })
                    {
                        conception_pair = Some((pair, position));
                        break;
                    }
                }
            }
        }

        // All existing organisms now hold next-tick biology. Advance the
        // staged world's causal clock before admitting a next-tick newborn or
        // its habitat membership. The transaction still publishes atomically.
        candidate.tick = next_tick;
        if candidate.island_climate.is_some() {
            candidate.advance_island_climate();
            candidate.advance_island_food()?;
        }
        candidate.prune_ingestion_observations();

        if let Some((pair, child_position)) = conception_pair {
            let maternal_id = pair.maternal_id;
            let paternal_id = pair.paternal_id;
            let habitat_id = pair.habitat_id;
            let mut conception_seed = candidate.seed
                ^ next_tick.raw().rotate_left(17)
                ^ maternal_id.raw().rotate_left(31)
                ^ paternal_id.raw().rotate_right(11)
                ^ 0xC0A1_CE71_4A2D_0001;
            conception_seed =
                (conception_seed ^ (conception_seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            conception_seed =
                (conception_seed ^ (conception_seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            conception_seed ^= conception_seed >> 31;
            if conception_seed == 0 {
                conception_seed = 1;
            }

            let maternal_genome = candidate
                .organism_registry
                .get(maternal_id)
                .ok_or(ScaffoldContractError::InvalidId)?
                .genome();
            let paternal_genome = candidate
                .organism_registry
                .get(paternal_id)
                .ok_or(ScaffoldContractError::InvalidId)?
                .genome();
            let allow_mutation = !candidate
                .island_dressing_state()
                .is_some_and(|island| island.offspring_mutations_disabled);
            let conception = alife_core::CreatureGenome::reproduce_with_mutation(
                maternal_genome,
                paternal_genome,
                conception_seed,
                allow_mutation,
            )
            .and_then(|genome| {
                let phenotype = genome.express()?;
                Ok((genome, phenotype))
            });
            let conception = match conception {
                Ok(child) => Some(child),
                Err(
                    ScaffoldContractError::InvalidGeneticBounds
                    | ScaffoldContractError::IncompatibleGeneticClass
                    | ScaffoldContractError::MutationOverflow,
                ) => None,
                Err(error) => return Err(error),
            };
            if let Some((child_genome, child_phenotype)) = conception {
                // Resolve the actual individuals at conception. Genome IDs can
                // be shared by clones, and either parent may die before hatch.
                let parent = |id| candidate.organism_registry.get(id)?.birth_appearance;
                let appearance = parent(maternal_id).zip(parent(paternal_id)).map(|(a, b)| {
                    crate::CreatureAppearanceGenome::offspring_with_mutation(
                        a,
                        b,
                        conception_seed,
                        allow_mutation,
                    )
                    .with_body_phenotype(&child_phenotype.body)
                });
                let mut provision = 0.0;
                for parent_id in [maternal_id, paternal_id] {
                    let phenotype = candidate
                        .organism_registry
                        .get(parent_id)
                        .ok_or(ScaffoldContractError::InvalidId)?
                        .phenotype()
                        .clone();
                    provision += candidate
                        .organism_registry
                        .with_biology_mut(parent_id, |biology| {
                            biology
                                .pay_egg_cost(&phenotype)
                                .map_err(OrganismRegistryError::InvalidRecord)
                        })
                        .map_err(map_organism_registry_error)?;
                }
                if candidate.island_dressing_state().is_some() {
                    candidate.lay_island_egg(
                        child_position,
                        habitat_id,
                        child_genome,
                        appearance,
                        provision.min(1.0),
                    )?;
                } else {
                    let child_id = OrganismId(candidate.next_organism_id);
                    child_id.validate()?;
                    candidate.next_organism_id = child_id
                        .raw()
                        .checked_add(1)
                        .ok_or(ScaffoldContractError::InvalidId)?;
                    let child_label = format!("organism-{}", child_id.raw());
                    let child_entity_id = candidate.spawn_social_agent(
                        &child_label,
                        child_id,
                        child_position,
                        0.0,
                    )?;
                    let mut child_record = WorldOrganismRecord::newborn(
                        child_id,
                        child_entity_id,
                        child_genome,
                        child_phenotype,
                        next_tick,
                    )
                    .map_err(map_organism_registry_error)?;
                    child_record.birth_appearance = appearance;
                    child_record
                        .fill_birth_reserves()
                        .map_err(map_organism_registry_error)?;
                    candidate.register_organism_record(child_record)?;
                    let mut child_habitats = candidate.habitats.clone();
                    child_habitats
                        .register_creature(child_id, habitat_id, next_tick)
                        .map_err(|_| ScaffoldContractError::InvalidId)?;
                    candidate
                        .replace_habitat_authority(child_habitats)
                        .map_err(|_| ScaffoldContractError::InvalidId)?;
                    candidate.validate_complete_organism_bindings(true)?;
                }
            }
        }

        let ecology_started = ecology_ns.as_ref().map(|_| std::time::Instant::now());
        candidate.advance_autonomous_critters()?;
        candidate.advance_toy_rolls();
        candidate.advance_pressure_gates();
        if candidate.island_climate.is_some() {
            candidate.advance_island_dressing()?;
        }
        candidate.speech.retire_expired(candidate.tick);
        let _ = candidate.advance_ecology();
        if let (Some(started), Some(total)) = (ecology_started, ecology_ns) {
            *total = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        Ok(next_tick)
    }

    fn collect_mating_opportunities(
        &self,
        next_tick: Tick,
    ) -> Result<MatingOpportunityReport, ScaffoldContractError> {
        let alive_organism_ids = self.alive_organism_ids();

        let mut eligible_pairs = Vec::new();
        let mut mate_events = BTreeMap::new();
        for (maternal_index, maternal_id) in alive_organism_ids.iter().enumerate() {
            let candidates = std::cell::OnceCell::new();
            for paternal_id in alive_organism_ids.iter().skip(maternal_index + 1) {
                let Some(pair) = self.mate_encounter_with_reach(
                    *maternal_id,
                    *paternal_id,
                    next_tick,
                    |start, end| self.mating_segment_clear(start, start, end, None, &candidates),
                )?
                else {
                    continue;
                };
                let first = self
                    .organism_registry
                    .get(pair.maternal_id)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                let second = self
                    .organism_registry
                    .get(pair.paternal_id)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                for (own, other) in [(first, second), (second, first)] {
                    let event = mate_events
                        .entry(own.organism_id().raw())
                        .or_insert_with(BodyEventDelta::zero);
                    pair.stimulate(event, own, other);
                }
                if pair.in_contact {
                    eligible_pairs.push(pair);
                }
            }
        }

        Ok(MatingOpportunityReport {
            alive_organism_ids,
            eligible_pairs,
            mate_events,
        })
    }

    fn alive_organism_ids(&self) -> Vec<OrganismId> {
        let mut alive_organism_ids = self
            .organism_registry
            .iter()
            .filter(|record| record.lifecycle().is_alive())
            .map(|record| record.organism_id())
            .collect::<Vec<_>>();
        alive_organism_ids.sort_unstable_by_key(|organism_id| organism_id.raw());
        alive_organism_ids
    }

    fn inherited_word_gain(&self, organism: OrganismId, token: u32) -> f32 {
        self.organism_registry.get(organism).map_or(1.0, |record| {
            if record
                .phenotype()
                .predisposition
                .starter_tokens
                .iter()
                .any(|code| u32::from(code.raw()) == token)
            {
                1.0
            } else {
                0.85
            }
        })
    }

    fn eligible_mating_pair(
        &self,
        maternal_id: OrganismId,
        paternal_id: OrganismId,
        next_tick: Tick,
    ) -> Result<Option<MateEncounter>, ScaffoldContractError> {
        Ok(self
            .mate_encounter_with_reach(maternal_id, paternal_id, next_tick, |start, end| {
                self.solid_segment_clear(start, end)
            })?
            .filter(|pair| pair.in_contact))
    }

    fn mate_encounter_with_reach(
        &self,
        maternal_id: OrganismId,
        paternal_id: OrganismId,
        next_tick: Tick,
        mut reachable: impl FnMut(Vec3f, Vec3f) -> bool,
    ) -> Result<Option<MateEncounter>, ScaffoldContractError> {
        if maternal_id == paternal_id {
            return Ok(None);
        }
        let maternal = self
            .organism_registry
            .get(maternal_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let maternal_object = self
            .objects
            .get(&maternal.world_entity_id().raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let paternal = self
            .organism_registry
            .get(paternal_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if !maternal.biochemistry().development.puberty_reached
            || !paternal.biochemistry().development.puberty_reached
        {
            return Ok(None);
        }
        let paternal_object = self
            .objects
            .get(&paternal.world_entity_id().raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let separation = distance(maternal_object.position, paternal_object.position);
        if separation > MATE_SCENT_RADIUS {
            return Ok(None);
        }
        let in_contact = separation <= HEADLESS_MATING_RADIUS;
        let opposite = maternal
            .birth_appearance()
            .zip(paternal.birth_appearance())
            .is_some_and(|(a, b)| a.sex() != b.sex());
        if !in_contact && !opposite {
            return Ok(None);
        }
        let maternal_expressed_brain_class = maternal.genome().expressed_brain_class()?;
        let paternal_expressed_brain_class = paternal.genome().expressed_brain_class()?;
        if !maternal
            .genome()
            .compatible_n2048_foundation_assets(paternal.genome())
            || maternal.genome().nano512_readout_candidate
                != paternal.genome().nano512_readout_candidate
            || maternal.genome().nano512_action_credit_candidate_v2
                != paternal.genome().nano512_action_credit_candidate_v2
            || maternal.genome().foundation.compatibility_family_id
                != paternal.genome().foundation.compatibility_family_id
            || maternal.genome().foundation.brain_class_id
                != paternal.genome().foundation.brain_class_id
            || maternal_expressed_brain_class != paternal_expressed_brain_class
            || maternal_expressed_brain_class != maternal.genome().foundation.brain_class_id
            || paternal_expressed_brain_class != paternal.genome().foundation.brain_class_id
        {
            return Ok(None);
        }
        let Some(maternal_membership) = self.habitats.membership(maternal_id) else {
            // Habitat membership gates reproduction, but it is not a
            // prerequisite for an otherwise valid world organism.
            return Ok(None);
        };
        let habitat_id = maternal_membership.habitat_id;
        if self
            .habitats
            .authorize_breeding(HabitatBreedingRequest {
                habitat_id,
                first_parent: maternal_id,
                second_parent: paternal_id,
                kind: HabitatBreedingKind::CreatureChosen,
                actor: HabitatActor::Organism(maternal_id),
                tick: next_tick,
            })
            .is_err()
        {
            return Ok(None);
        }

        // Nearby adults can detect each other without looking, but the cue
        // and physical contact both stop at solid barriers.
        if !reachable(maternal_object.position, paternal_object.position) {
            return Ok(None);
        }

        Ok(Some(MateEncounter {
            maternal_id,
            paternal_id,
            maternal_position: maternal_object.position,
            paternal_position: paternal_object.position,
            habitat_id,
            in_contact,
            scent: if opposite {
                1.0 - separation / MATE_SCENT_RADIUS
            } else {
                0.0
            },
        }))
    }

    #[cfg(test)]
    fn mating_response(
        &self,
        organism_id: OrganismId,
        next_tick: Tick,
    ) -> Result<f32, ScaffoldContractError> {
        Ok(self
            .mate_event_cached(organism_id, next_tick, None)?
            .mating_opportunity)
    }

    fn mate_event_cached(
        &self,
        organism_id: OrganismId,
        next_tick: Tick,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<BodyEventDelta, ScaffoldContractError> {
        let mut event = BodyEventDelta::zero();
        self.visit_mates(
            organism_id,
            next_tick,
            motor_cache,
            |pair, own, other, _| {
                pair.stimulate(&mut event, own, other);
            },
        )?;
        Ok(event)
    }

    fn visit_mates(
        &self,
        organism_id: OrganismId,
        next_tick: Tick,
        motor_cache: Option<&HeadlessMotorCache>,
        mut visit: impl FnMut(MateEncounter, &WorldOrganismRecord, &WorldOrganismRecord, Vec3f),
    ) -> Result<(), ScaffoldContractError> {
        let own = self
            .organism_registry
            .get(organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if !own.biochemistry().development.puberty_reached
            || self.habitats.membership(organism_id).is_none()
        {
            return Ok(());
        }
        let own_object = self
            .objects
            .get(&own.world_entity_id().raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let own_pos = own_object.position;
        let candidates = std::cell::OnceCell::new();
        let mut evaluate_partner = |partner_id: OrganismId| -> Result<(), ScaffoldContractError> {
            if partner_id.raw() == organism_id.raw() {
                return Ok(());
            }
            let Some(other) = self.organism_registry.get(partner_id) else {
                return Ok(());
            };
            if !other.lifecycle().is_alive() || !other.biochemistry().development.puberty_reached {
                return Ok(());
            }
            let Some(other_obj) = self.objects.get(&other.world_entity_id().raw()) else {
                return Ok(());
            };
            if (other_obj.position.x - own_pos.x).abs() > MATE_SCENT_RADIUS
                || (other_obj.position.z - own_pos.z).abs() > MATE_SCENT_RADIUS
                || (other_obj.position.y - own_pos.y).abs() > MATE_SCENT_RADIUS
            {
                return Ok(());
            }
            let (maternal_id, paternal_id) = if organism_id.raw() < partner_id.raw() {
                (organism_id, partner_id)
            } else {
                (partner_id, organism_id)
            };
            if let Some(pair) = self.mate_encounter_with_reach(
                maternal_id,
                paternal_id,
                next_tick,
                |start, end| {
                    let center = if maternal_id == organism_id {
                        start
                    } else {
                        end
                    };
                    self.mating_segment_clear(center, start, end, None, &candidates)
                },
            )? {
                visit(pair, own, other, other_obj.position);
            }
            Ok(())
        };
        if let Some(cache) = motor_cache {
            for &agent_raw in &cache.agents {
                let Some(object) = self.objects.get(&agent_raw) else {
                    continue;
                };
                if object.consumed {
                    continue;
                }
                if (object.position.x - own_pos.x).abs() > MATE_SCENT_RADIUS
                    || (object.position.z - own_pos.z).abs() > MATE_SCENT_RADIUS
                    || (object.position.y - own_pos.y).abs() > MATE_SCENT_RADIUS
                {
                    continue;
                }
                if let Some(partner_id) = object.organism_id {
                    evaluate_partner(partner_id)?;
                }
            }
        } else {
            for partner_id in self.alive_organism_ids() {
                evaluate_partner(partner_id)?;
            }
        }
        Ok(())
    }

    pub fn advance_tick(&mut self) -> Tick {
        self.try_advance_tick()
            .expect("authoritative world tick scheduling failed")
    }

    #[cfg(test)]
    fn inject_tick_late_failure_after_first_organism_for_test(&mut self) {
        self.injected_tick_late_failure_after_first_organism = true;
    }

    pub fn emit_player_utterance(
        &mut self,
        utterance: PlayerUtterance,
    ) -> Result<(), ScaffoldContractError> {
        let next_utterance_id = utterance
            .utterance_id
            .raw()
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let audible = AudibleUtterance::from_player(utterance, self.tick)?;
        self.speech.emit(audible)?;
        self.next_utterance_id = self.next_utterance_id.max(next_utterance_id);
        Ok(())
    }

    pub fn emit_player_tokens(
        &mut self,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<alife_core::LanguageTokenId>,
    ) -> Result<AudibleUtterance, ScaffoldContractError> {
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let next_utterance_id = self
            .next_utterance_id
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let audible = AudibleUtterance::from_player(
            PlayerUtterance::try_new(utterance_id, addressee, source_position, tokens)?,
            self.tick,
        )?;
        self.speech.emit(audible.clone())?;
        self.next_utterance_id = next_utterance_id;
        Ok(audible)
    }

    pub fn audible_utterances(&self) -> Vec<AudibleUtterance> {
        self.speech.snapshot()
    }

    pub fn emit_creature_utterance(
        &mut self,
        utterance_id: UtteranceId,
        speaker_id: OrganismId,
        addressee: Option<OrganismId>,
        payload: SpeechMotorPayload,
    ) -> Result<AudibleUtterance, ScaffoldContractError> {
        let position = self.agent_for(speaker_id)?.position;
        let utterance = AudibleUtterance::from_creature(
            utterance_id,
            speaker_id,
            addressee,
            position,
            payload,
            self.tick,
        )?;
        let next_utterance_id = utterance_id
            .raw()
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.speech.emit(utterance.clone())?;
        self.next_utterance_id = self.next_utterance_id.max(next_utterance_id);
        Ok(utterance)
    }

    fn emit_teacher_tokens_from_actor(
        &mut self,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<alife_core::LanguageTokenId>,
        teacher_channel: TeacherPerceptionChannel,
    ) -> Result<AudibleUtterance, ScaffoldContractError> {
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let next_utterance_id = self
            .next_utterance_id
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let utterance = AudibleUtterance::from_teacher(
            utterance_id,
            addressee,
            source_position,
            tokens,
            teacher_channel,
            self.tick,
        )?;
        self.speech.emit(utterance.clone())?;
        self.next_utterance_id = next_utterance_id;
        Ok(utterance)
    }

    pub fn ecology(&self) -> &EcologyState {
        &self.ecology
    }

    pub fn ecology_metrics(&self) -> EcologyMetrics {
        self.ecology.metrics()
    }

    pub fn configure_ecology(
        &mut self,
        ecology: EcologyState,
    ) -> Result<(), ScaffoldContractError> {
        ecology.validate()?;
        if ecology
            .orchard_beds
            .iter()
            .any(|bed| bed.cycle_started.raw() > self.tick.raw())
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        for resource in &ecology.resources {
            let Some(object) = self.objects.get(&resource.object_id.raw()) else {
                return Err(ScaffoldContractError::InvalidId);
            };
            if object.kind != WorldObjectKind::Food {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        for c in &ecology.autonomous_critters {
            let o = self
                .entity(c.object_id)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if o.kind != WorldObjectKind::Food
                || o.organism_id.is_some()
                || c.last_tick.raw() > self.tick.raw()
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        self.ecology = ecology;
        self.rebuild_ecology_metrics();
        Ok(())
    }

    pub fn add_terrain_zone(&mut self, zone: TerrainZone) -> Result<(), ScaffoldContractError> {
        self.ecology.add_zone(zone)?;
        self.rebuild_ecology_metrics();
        Ok(())
    }

    pub fn track_resource_lifecycle(
        &mut self,
        object_id: WorldEntityId,
        home_zone: EcologyZoneId,
        regrow_after_ticks: u32,
        decay_after_ticks: u32,
    ) -> Result<(), ScaffoldContractError> {
        let Some(object) = self.objects.get(&object_id.raw()) else {
            return Err(ScaffoldContractError::InvalidId);
        };
        if object.kind != WorldObjectKind::Food || self.ecology.zone(home_zone).is_none() {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.ecology.add_resource(ResourceLifecycle {
            object_id,
            home_zone,
            base_nutrition: object.nutrition,
            regrow_after_ticks,
            decay_after_ticks,
            consumed_at_tick: object.consumed.then_some(self.tick),
            last_regrown_tick: None,
            low_salience_marker: object.consumed,
        })?;
        self.rebuild_ecology_metrics();
        Ok(())
    }

    pub fn add_resource_spawn_policy(
        &mut self,
        policy: ResourceSpawnPolicy,
    ) -> Result<(), ScaffoldContractError> {
        self.ecology.add_spawn_policy(policy)?;
        Ok(())
    }

    pub fn entity_id(&self, label: &str) -> Option<WorldEntityId> {
        self.labels.get(label).copied()
    }

    pub fn entity(&self, id: WorldEntityId) -> Option<&WorldObject> {
        self.objects.get(&id.raw())
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Canonical identity of the complete caller-visible world state before an
    /// action. It binds ticks as well as object, ecology, habitat, speech, and
    /// per-organism tracked-object state, so a same-seed later world is not the
    /// same causal input.
    pub fn canonical_signature_digest(
        &self,
    ) -> Result<HeadlessWorldSignatureDigest, ScaffoldContractError> {
        self.signature_digest(
            HEADLESS_WORLD_SIGNATURE_DOMAIN,
            HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION,
            None,
        )
    }

    pub fn policy_weight_comparison_signature_v1(
        &self,
        subject: OrganismId,
    ) -> Result<HeadlessPolicyWeightComparisonSignatureV1, ScaffoldContractError> {
        if !self
            .organism_entity_ids()
            .iter()
            .any(|(id, _)| *id == subject)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let signature = self.signature_digest(
            b"alife.world.subject-n2048-policy-weight-comparison.v1",
            1,
            Some((subject, FoundationComparisonProjection::PolicyWeights)),
        )?;
        Ok(HeadlessPolicyWeightComparisonSignatureV1 {
            schema_version: 1,
            subject,
            words: signature.words,
        })
    }

    pub fn fresh_foundation_checkpoint_comparison_signature_v1(
        &self,
        subject: OrganismId,
    ) -> Result<HeadlessFreshFoundationCheckpointComparisonSignatureV1, ScaffoldContractError> {
        if !self
            .organism_entity_ids()
            .iter()
            .any(|(id, _)| *id == subject)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let signature = self.signature_digest(
            b"alife.world.fresh-n2048-foundation-checkpoint-comparison.v1",
            1,
            Some((subject, FoundationComparisonProjection::FreshCheckpoint)),
        )?;
        Ok(HeadlessFreshFoundationCheckpointComparisonSignatureV1 {
            schema_version: 1,
            subject,
            words: signature.words,
        })
    }

    fn signature_digest(
        &self,
        domain: &[u8],
        schema_version: u16,
        comparison_subject: Option<(OrganismId, FoundationComparisonProjection)>,
    ) -> Result<HeadlessWorldSignatureDigest, ScaffoldContractError> {
        let mut digest = CanonicalDigestBuilder::new(domain);
        digest.write_u16(schema_version);
        if let Some((subject, _)) = comparison_subject {
            digest.write_u16(HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION);
            digest.write_u64(subject.raw());
        }
        digest.write_u64(self.seed);
        digest.write_u64(self.tick.raw());
        digest.write_u64(self.next_entity_id);
        digest.write_u64(self.next_organism_id);
        digest.write_u64(self.next_spawn_sequence);
        digest.write_u64(self.next_utterance_id);
        match self.terrain.as_ref() {
            Some(terrain) => {
                digest.write_some();
                digest.write_u16(terrain.binding().version);
                digest.write_u64(terrain.binding().digest);
                let limits = terrain.limits();
                write_f32_bits(&mut digest, limits.body_radius);
                write_f32_bits(&mut digest, limits.max_slope);
                write_f32_bits(&mut digest, limits.max_wading_depth);
            }
            None => digest.write_none(),
        }

        digest.write_sequence_len(self.objects.len());
        if let Some(hold) = &self.player_hold {
            digest.write_bytes(b"player-hold-v1");
            digest.write_bytes(
                &serde_json::to_vec(hold).map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        if !self.toy_rolls.is_empty() {
            // An unplayed world retains its historical canonical signature.
            digest.write_bytes(b"rolling-toys-v1");
            digest.write_sequence_len(self.toy_rolls.len());
            for (&id, &[x, z]) in &self.toy_rolls {
                digest.write_u64(id);
                write_f32_bits(&mut digest, x);
                write_f32_bits(&mut digest, z);
            }
        }
        if !self.pressure_gates.is_empty() {
            digest.write_bytes(b"pressure-gates-v1");
            digest.write_bytes(
                &serde_json::to_vec(&self.pressure_gates)
                    .map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        for object in self.objects.values() {
            write_world_object_signature(&mut digest, object)?;
        }
        if let Some((subject, projection)) = comparison_subject {
            if projection == FoundationComparisonProjection::FreshCheckpoint {
                self.organism_registry
                    .write_fresh_foundation_checkpoint_comparison_signature(&mut digest, subject)?;
            } else {
                self.organism_registry
                    .write_policy_weight_comparison_signature(&mut digest, subject)?;
            }
        } else {
            self.organism_registry
                .write_canonical_signature(&mut digest)?;
        }
        digest.write_bytes(
            &serde_json::to_vec(&self.ecology).map_err(|_| ScaffoldContractError::InvalidId)?,
        );
        digest.write_bytes(
            &serde_json::to_vec(&self.habitats).map_err(|_| ScaffoldContractError::InvalidId)?,
        );
        digest.write_bytes(
            &serde_json::to_vec(&self.speech.snapshot())
                .map_err(|_| ScaffoldContractError::InvalidId)?,
        );

        digest.write_sequence_len(self.last_touched_entities.len());
        for entity_id in &self.last_touched_entities {
            digest.write_u64(entity_id.raw());
        }
        digest.write_sequence_len(self.last_creature_utterance_ticks.len());
        for (organism_id, tick) in &self.last_creature_utterance_ticks {
            digest.write_u64(*organism_id);
            digest.write_u64(tick.raw());
        }
        if !self.ingestion_observations.is_empty() {
            digest.write_bytes(b"ingestion-observations-v1");
            digest.write_bytes(
                &serde_json::to_vec(&self.ingestion_observations)
                    .map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        if !self.peer_pushes.is_empty() {
            digest.write_bytes(b"peer-push-v1");
            digest.write_sequence_len(self.peer_pushes.len());
            for (actor, push) in &self.peer_pushes {
                digest.write_u64(*actor);
                digest.write_u64(push.target.raw());
                digest.write_u64(push.tick.raw());
                digest.write_u64(u64::from(push.attempted));
            }
        }
        if !self.pending_player_care.is_empty() {
            digest.write_bytes(b"player-care-v1");
            digest.write_bytes(
                &serde_json::to_vec(&self.pending_player_care)
                    .map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        if !self.last_player_care.is_empty() {
            digest.write_bytes(b"player-care-receipt-v1");
            digest.write_bytes(
                &serde_json::to_vec(&self.last_player_care)
                    .map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        if !self.last_familiarity.is_empty() {
            digest.write_bytes(b"player-familiarity-v1");
            digest.write_bytes(
                &serde_json::to_vec(&self.last_familiarity)
                    .map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }

        let organisms = self.organism_entity_ids();
        digest.write_sequence_len(organisms.len());
        for (organism_id, _) in organisms {
            let tracked = self.tracked_objects.save_state(organism_id)?;
            digest.write_bytes(
                &serde_json::to_vec(&tracked).map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        // Keep legacy/default signatures byte-identical; explicitly bind the
        // opt-in rule when it changes this world's future lifecycle behavior.
        if self.disable_age_death {
            digest.write_bytes(b"alife.world.disable-age-death.v1");
        }
        if let Some(climate) = self.island_climate {
            digest.write_bytes(b"alife.world.island-climate.v1");
            digest.write_bytes(
                &serde_json::to_vec(&climate).map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        if let Some(life) = &self.island_life {
            digest.write_bytes(b"alife.world.island-life.v1");
            digest.write_bytes(
                &serde_json::to_vec(life).map_err(|_| ScaffoldContractError::InvalidId)?,
            );
        }
        Ok(HeadlessWorldSignatureDigest {
            schema_version,
            words: digest.finish256(),
        })
    }

    pub fn stable_signature(&self) -> Vec<String> {
        self.objects
            .values()
            .map(|object| {
                format!(
                    "{}:{:?}:{}:{:.3}:{:.3}:{:.3}:{:.3}:{:.3}:{:?}:{:.3}:{:?}:{}:{:?}:{}:{}:{:?}",
                    object.id.raw(),
                    object.kind,
                    object.label,
                    object.position.x,
                    object.position.y,
                    object.position.z,
                    object.nutrition,
                    object.hazard_pain,
                    object.token_id,
                    object.social_affinity,
                    object.teacher_channel,
                    object.consumed,
                    object.carried_by,
                    grounded_identity_signature(object),
                    object.activity_hold,
                    object.local_steering,
                )
            })
            .collect()
    }

    pub fn object_snapshots(&self) -> Vec<WorldObject> {
        self.objects.values().cloned().collect()
    }

    /// Intentional recipe changes also define tracked resource regrowth.
    /// Consumption and decay do not pass through this construction boundary.
    pub(crate) fn set_food_recipe_nutrition(
        &mut self,
        id: WorldEntityId,
        nutrition: f32,
    ) -> Result<(), ScaffoldContractError> {
        let object = self
            .objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Food
            || !nutrition.is_finite()
            || !(0.0..=1.0).contains(&nutrition)
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        object.nutrition = nutrition;
        if let Some(resource) = self.ecology.resource_by_object_mut(id) {
            resource.base_nutrition = nutrition;
        }
        Ok(())
    }

    pub fn build_perception_batch_index(
        &self,
    ) -> Result<HeadlessPerceptionBatchIndex, ScaffoldContractError> {
        let mut cells = BTreeMap::<(i32, i32, i32), Vec<u64>>::new();
        let mut opaque_cells = BTreeMap::<(i32, i32, i32), Vec<SightBounds>>::new();
        let mut max_opaque_reach = 0.0_f32;
        let mut organism_entities = BTreeMap::new();
        let mut obstacle_entities = Vec::new();
        let mut max_contact_radius = HEADLESS_CONTACT_RADIUS;
        let mut carried_entities = BTreeMap::<u64, Vec<u64>>::new();
        let collect_nonvisual_metadata = self.objects.len() > NONVISUAL_SMALL_WORLD_OBJECTS;
        let mut nonvisual_requires_full_scan = !collect_nonvisual_metadata;
        for object in self.objects.values() {
            object.position.validate()?;
            let cell = perception_cell(object.position);
            if object.kind == WorldObjectKind::Obstacle && !object.consumed {
                obstacle_entities.push(object.id.raw());
            }
            if object.blocks_sight() {
                let bounds = object.sight_bounds(self);
                let reach = object
                    .radius
                    .max(2.0 * bounds.sample_height() + object.radius);
                if reach.is_finite() {
                    max_opaque_reach = max_opaque_reach.max(reach);
                } else {
                    max_opaque_reach = f32::INFINITY;
                }
                opaque_cells.entry(cell).or_default().push(bounds);
            }
            cells.entry(cell).or_default().push(object.id.raw());
            if collect_nonvisual_metadata && !object.consumed {
                max_contact_radius = max_contact_radius.max(object.radius);
                // Even a remote nonfinite chemical can affect the canonical
                // sum through NaN * 0 or infinity * 0. Preserve that behavior.
                nonvisual_requires_full_scan |= !object.radius.is_finite()
                    || object.grounded_physical.chemical[..2]
                        .iter()
                        .any(|value| !value.is_finite());
                if let Some(owner) = object.carried_by {
                    carried_entities
                        .entry(owner.raw())
                        .or_default()
                        .push(object.id.raw());
                }
            }
            if let Some(organism_id) = object.organism_id {
                if organism_entities
                    .insert(organism_id.raw(), object.id.raw())
                    .is_some()
                {
                    return Err(ScaffoldContractError::InvalidId);
                }
            }
        }
        Ok(HeadlessPerceptionBatchIndex {
            world_seed: self.seed,
            world_tick: self.tick,
            object_count: self.objects.len(),
            cells,
            opaque_cells,
            max_opaque_reach,
            organism_entities,
            obstacle_entities,
            max_contact_radius,
            carried_entities,
            nonvisual_requires_full_scan,
        })
    }

    pub fn tracked_objects(&self) -> &TrackedObjectRegistry {
        &self.tracked_objects
    }

    pub fn restore_tracked_object_states(
        &mut self,
        states: impl IntoIterator<Item = crate::TrackedObjectRegistrySaveState>,
    ) -> Result<(), ScaffoldContractError> {
        let restored = TrackedObjectRegistry::from_save_states(
            self.seed,
            self.tracked_objects.per_organism_capacity(),
            states,
        )?;
        self.tracked_objects = restored;
        Ok(())
    }

    pub fn set_grounded_physical_properties(
        &mut self,
        id: WorldEntityId,
        properties: GroundedPhysicalProperties,
    ) -> Result<(), ScaffoldContractError> {
        id.validate()?;
        properties.validate_contract()?;
        let object = self
            .objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if let Some(panel) = object.inspection_panel {
            panel.validate(object.kind, properties.material)?;
        }
        object.grounded_physical = properties;
        Ok(())
    }

    pub fn organism_entity_ids(&self) -> Vec<(OrganismId, WorldEntityId)> {
        self.objects
            .values()
            .filter_map(|object| object.organism_id.map(|organism| (organism, object.id)))
            .collect()
    }

    /// The next unused world-owned identity for a staged organism admission.
    /// Spawning the actor advances this allocator in the candidate world.
    pub const fn next_organism_id(&self) -> OrganismId {
        OrganismId(self.next_organism_id)
    }

    /// Change a resident's physical adapter at the ordinary sealed body
    /// boundary. Brain and chemistry references remain bound to that life.
    pub fn bind_simulated_embodiment(
        &mut self,
        organism: OrganismId,
        candidate: alife_core::EmbodimentState,
    ) -> Result<(), ScaffoldContractError> {
        if candidate.source_tick() != self.tick {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let mut record = self
            .organism_registry
            .get(organism)
            .filter(|resident| resident.lifecycle().is_alive())
            .cloned()
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        record.replace_embodiment_state(candidate)?;
        self.organism_registry
            .replace_existing_exact(record)
            .map_err(|_| ScaffoldContractError::BrainOwnershipMismatch)
    }

    /// Set the authored initial heading of a resident born at this boundary.
    /// Later orientation belongs to the resident's ordinary motor commands.
    pub fn editor_face_newborn(
        &mut self,
        organism: OrganismId,
        toward: Vec3f,
    ) -> Result<(), ScaffoldContractError> {
        toward.validate()?;
        let id = self
            .organism_registry
            .get(organism)
            .filter(|record| record.birth_tick() == self.tick)
            .ok_or(ScaffoldContractError::InvalidId)?
            .world_entity_id();
        let body = self
            .objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let delta = subtract(toward, body.position);
        if delta.x == 0.0 && delta.z == 0.0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        body.body_yaw = delta.z.atan2(delta.x);
        Ok(())
    }

    pub fn organism_registry(&self) -> &WorldOrganismRegistry {
        &self.organism_registry
    }

    pub fn register_organism_record(
        &mut self,
        record: WorldOrganismRecord,
    ) -> Result<(), ScaffoldContractError> {
        record.validate_contract()?;
        let registered_next_organism_id = record
            .organism_id()
            .raw()
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.organism_registry
            .validate_contract()
            .map_err(map_organism_registry_error)?;
        if self.organism_registry.get(record.organism_id()).is_some()
            || self
                .organism_registry
                .get_by_world_entity_id(record.world_entity_id())
                .is_some()
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let object = self
            .objects
            .get(&record.world_entity_id().raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.id != record.world_entity_id()
            || object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(record.organism_id())
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.organism_registry
            .insert(record)
            .map_err(map_organism_registry_error)?;
        self.next_organism_id = self.next_organism_id.max(registered_next_organism_id);
        Ok(())
    }

    pub fn link_life_manifest(
        &mut self,
        organism_id: OrganismId,
        digest: alife_core::Blake3Digest,
    ) -> Result<(), ScaffoldContractError> {
        let mut candidate = self.clone();
        candidate.validate_organism_bindings()?;
        candidate
            .organism_registry
            .link_life_manifest(organism_id, digest)
            .map_err(map_organism_registry_error)?;
        candidate.validate_organism_bindings()?;
        *self = candidate;
        Ok(())
    }

    pub fn link_birth_manifest(
        &mut self,
        organism_id: OrganismId,
        digest: alife_core::Blake3Digest,
    ) -> Result<(), ScaffoldContractError> {
        let mut candidate = self.clone();
        candidate.validate_organism_bindings()?;
        candidate
            .organism_registry
            .link_birth_manifest(organism_id, digest)
            .map_err(map_organism_registry_error)?;
        candidate.validate_organism_bindings()?;
        *self = candidate;
        Ok(())
    }

    pub fn retire_dead_organism(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<(WorldOrganismRecord, WorldObject), ScaffoldContractError> {
        let mut candidate = self.clone();
        candidate.validate_organism_bindings()?;
        let record = candidate
            .organism_registry
            .get(organism_id)
            .cloned()
            .ok_or(ScaffoldContractError::InvalidId)?;
        let object = candidate
            .objects
            .get(&record.world_entity_id().raw())
            .cloned()
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.id != record.world_entity_id()
            || object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(organism_id)
            || candidate.labels.get(&object.label) != Some(&object.id)
        {
            return Err(ScaffoldContractError::InvalidId);
        }

        let final_record = candidate
            .organism_registry
            .remove_dead(organism_id)
            .map_err(map_organism_registry_error)?;
        let final_object = candidate.remove_agent_entity(object.id)?;
        candidate.habitats.retire_creature(organism_id);
        if candidate
            .last_action_result
            .as_ref()
            .is_some_and(|result| result.command.organism_id == organism_id)
        {
            candidate.last_action_result = None;
        }
        candidate
            .peer_pushes
            .retain(|actor, push| *actor != organism_id.raw() && push.target != organism_id);
        candidate
            .last_creature_utterance_ticks
            .remove(&organism_id.raw());
        candidate.validate_organism_bindings()?;
        *self = candidate;
        Ok((final_record, final_object))
    }

    fn prune_ingestion_observations(&mut self) {
        self.ingestion_observations.retain(|id, observation| {
            observation.active_at(self.tick)
                && self
                    .organism_registry
                    .get(OrganismId(*id))
                    .is_none_or(|record| record.lifecycle().is_alive())
        });
    }

    fn validate_ingestion_observations(&self) -> Result<(), ScaffoldContractError> {
        for (id, observation) in &self.ingestion_observations {
            observation.validate_at(self.tick)?;
            self.agent_entity_id(OrganismId(*id))?;
            if self
                .organism_registry
                .get(OrganismId(*id))
                .is_some_and(|record| !record.lifecycle().is_alive())
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        Ok(())
    }

    pub fn replace_organism_registry_exact<I>(
        &mut self,
        records: I,
    ) -> Result<(), ScaffoldContractError>
    where
        I: IntoIterator<Item = WorldOrganismRecord>,
    {
        let registry = WorldOrganismRegistry::from_exact_records(records)
            .map_err(map_organism_registry_error)?;
        let replacement_next_organism_id = registry
            .iter()
            .map(|record| record.organism_id().raw())
            .max()
            .map(|organism_id| {
                organism_id
                    .checked_add(1)
                    .ok_or(ScaffoldContractError::InvalidId)
            })
            .transpose()?;
        let mut replacement = self.clone();
        replacement.organism_registry = registry;
        replacement.prune_ingestion_observations();
        if let Some(next_organism_id) = replacement_next_organism_id {
            replacement.next_organism_id = replacement.next_organism_id.max(next_organism_id);
        }
        replacement.validate_complete_organism_bindings(false)?;
        *self = replacement;
        Ok(())
    }

    /// Harness/training chemical override helper. Mutates the organism's
    /// biochemistry transactionally and reseals its authoritative state digest.
    pub fn apply_organism_chemical_overrides(
        &mut self,
        organism_id: OrganismId,
        overrides: &alife_core::ChemicalOverrides,
    ) -> Result<(), ScaffoldContractError> {
        overrides.validate_contract()?;
        if overrides.is_empty() {
            return Ok(());
        }
        let phenotype = self
            .organism_registry
            .get(organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .phenotype()
            .clone();
        self.organism_registry
            .with_biology_mut(organism_id, |bio| {
                bio.apply_chemical_overrides(&phenotype, overrides)
                    .map_err(OrganismRegistryError::InvalidRecord)
            })
            .map_err(map_organism_registry_error)
    }

    pub fn replace_organism_record_exact(
        &mut self,
        replacement: WorldOrganismRecord,
    ) -> Result<(), ScaffoldContractError> {
        replacement.validate_contract()?;
        let organism_id = replacement.organism_id();
        let world_entity_id = replacement.world_entity_id();
        let current = self
            .organism_registry
            .get(organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if current.world_entity_id() != world_entity_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        let object = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.id != world_entity_id
            || object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(organism_id)
            || self.labels.get(&object.label) != Some(&world_entity_id)
        {
            return Err(ScaffoldContractError::InvalidId);
        }

        self.organism_registry
            .replace_existing_validated(replacement)
            .map_err(map_organism_registry_error)?;
        self.prune_ingestion_observations();
        Ok(())
    }

    fn validate_complete_organism_bindings(
        &self,
        allow_external_actors: bool,
    ) -> Result<(), ScaffoldContractError> {
        self.validate_organism_bindings()?;

        let mut agent_cohort = BTreeMap::new();
        for object in self.objects.values() {
            if object.kind != WorldObjectKind::Agent {
                continue;
            }
            let organism_id = object.organism_id.ok_or(ScaffoldContractError::InvalidId)?;
            organism_id.validate()?;
            if agent_cohort.insert(organism_id.raw(), object.id).is_some() {
                return Err(ScaffoldContractError::InvalidId);
            }
        }

        let registered_ids = self
            .organism_registry
            .iter()
            .map(|record| record.organism_id().raw())
            .collect::<BTreeSet<_>>();
        let cohort_ids = agent_cohort.keys().copied().collect::<BTreeSet<_>>();
        if if allow_external_actors {
            !registered_ids.is_subset(&cohort_ids)
        } else {
            registered_ids != cohort_ids
        } {
            return Err(ScaffoldContractError::InvalidId);
        }

        for record in self.organism_registry.iter() {
            if agent_cohort.get(&record.organism_id().raw()) != Some(&record.world_entity_id()) {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        Ok(())
    }

    /// Validates each registered organism's world-object binding. Unregistered
    /// scenario agents and external actors are outside this check.
    pub fn validate_organism_bindings(&self) -> Result<(), ScaffoldContractError> {
        self.organism_registry
            .validate_contract()
            .map_err(map_organism_registry_error)?;
        for record in self.organism_registry.iter() {
            let object = self
                .objects
                .get(&record.world_entity_id().raw())
                .ok_or(ScaffoldContractError::InvalidId)?;
            if object.id != record.world_entity_id()
                || object.kind != WorldObjectKind::Agent
                || object.organism_id != Some(record.organism_id())
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        Ok(())
    }

    fn validate_single_organism_binding(
        &self,
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
    ) -> Result<(), ScaffoldContractError> {
        let record = self
            .organism_registry
            .get(organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        record.validate_contract()?;
        if record.world_entity_id() != world_entity_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        let object = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.id != world_entity_id
            || object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(organism_id)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }

    pub fn remove_organism(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<WorldObject, ScaffoldContractError> {
        organism_id.validate()?;
        let entity_id = self
            .organism_entity_ids()
            .into_iter()
            .find_map(|(candidate, entity_id)| (candidate == organism_id).then_some(entity_id))
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.remove_agent_entity(entity_id)
    }

    pub fn spawn_social_agent(
        &mut self,
        label: &str,
        organism_id: OrganismId,
        position: Vec3f,
        affinity: f32,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        organism_id.validate()?;
        self.insert_object(SpawnSpec {
            label,
            kind: WorldObjectKind::Agent,
            organism_id: Some(organism_id),
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: affinity,
            teacher_channel: None,
        })
    }

    pub fn remove_agent_entity(
        &mut self,
        id: WorldEntityId,
    ) -> Result<WorldObject, ScaffoldContractError> {
        id.validate()?;
        let object = self
            .objects
            .get(&id.raw())
            .cloned()
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Agent {
            return Err(ScaffoldContractError::InvalidId);
        }
        if self.organism_registry.get_by_world_entity_id(id).is_some() {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.objects.remove(&id.raw());
        if self.player_held_object() == Some(id) {
            self.player_hold = None;
        }
        self.labels.remove(&object.label);
        self.last_touched_entities.retain(|touched| *touched != id);
        if self
            .last_action_result
            .as_ref()
            .is_some_and(|result| result.touched_entities.contains(&id))
        {
            self.last_action_result = None;
        }
        if let Some(organism_id) = object.organism_id {
            self.detach_carried_objects(organism_id);
            self.ingestion_observations.remove(&organism_id.raw());
        }
        Ok(object)
    }

    pub fn editor_spawn_object(
        &mut self,
        spec: WorldEditorSpawnSpec,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        if matches!(spec.kind, WorldObjectKind::Agent) && spec.organism_id.is_none() {
            return Err(ScaffoldContractError::InvalidId);
        }
        if !matches!(spec.kind, WorldObjectKind::Agent) && spec.organism_id.is_some() {
            return Err(ScaffoldContractError::InvalidId);
        }
        if matches!(spec.kind, WorldObjectKind::Token) && spec.token_id.is_none() {
            return Err(ScaffoldContractError::InvalidId);
        }
        if !spec.radius.is_finite() || spec.radius <= 0.0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        let id = self.insert_object(SpawnSpec {
            label: &spec.label,
            kind: spec.kind,
            organism_id: spec.organism_id,
            position: spec.position,
            nutrition: spec.nutrition,
            hazard_pain: spec.hazard_pain,
            token_id: spec.token_id,
            social_affinity: 0.0,
            teacher_channel: None,
        })?;
        if let Some(object) = self.objects.get_mut(&id.raw()) {
            object.radius = spec.radius.max(0.1);
        }
        self.rebuild_ecology_metrics();
        Ok(id)
    }

    pub fn editor_remove_object(
        &mut self,
        id: WorldEntityId,
    ) -> Result<WorldObject, ScaffoldContractError> {
        id.validate()?;
        if self
            .ecology
            .resources
            .iter()
            .any(|resource| resource.object_id == id)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        if self.objects.get(&id.raw()).is_some_and(|object| {
            object.kind == WorldObjectKind::Agent
                && self.organism_registry.get_by_world_entity_id(id).is_some()
        }) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let object = self
            .objects
            .remove(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.toy_rolls.remove(&id.raw());
        self.detach_pressure_gate_for(id);
        self.remove_island_care(id);
        if let Some(life) = &mut self.island_life {
            life.foods.remove(&id.raw());
        }
        self.labels.remove(&object.label);
        self.last_touched_entities.retain(|touched| *touched != id);
        if self
            .last_action_result
            .as_ref()
            .is_some_and(|result| result.touched_entities.contains(&id))
        {
            self.last_action_result = None;
        }
        if let Some(organism_id) = object.organism_id {
            self.detach_carried_objects(organism_id);
            self.ingestion_observations.remove(&organism_id.raw());
        }
        self.ecology
            .autonomous_critters
            .retain(|c| c.object_id != id);
        self.rebuild_ecology_metrics();
        Ok(object)
    }

    pub fn editor_move_object(
        &mut self,
        id: WorldEntityId,
        mut position: Vec3f,
    ) -> Result<(), ScaffoldContractError> {
        id.validate()?;
        position.validate()?;
        // The player hand owns the raised pose and its ground release point.
        // Other repositioning paths must not leave that saved constraint stale.
        if self.player_held_object() == Some(id) {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        if let Some(terrain) = self.terrain.as_ref() {
            position.y = terrain
                .surface()
                .height(position.x, position.z)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if self
                .objects
                .get(&id.raw())
                .is_some_and(|o| o.kind == WorldObjectKind::Agent)
                && !terrain.walkable(position.x, position.z)
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let (start, carrier) = self
            .objects
            .get(&id.raw())
            .map(|object| (object.position, object.organism_id))
            .ok_or(ScaffoldContractError::InvalidId)?;
        let displacement = subtract(position, start);
        let object = self
            .objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        object.grounded_physical.velocity = displacement;
        object.position = position;
        self.toy_rolls.remove(&id.raw());
        self.detach_pressure_gate_for(id);
        if let Some(carrier) = carrier {
            self.sync_carried_pose(carrier)?;
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }

    pub fn editor_set_optical_opacity(
        &mut self,
        id: WorldEntityId,
        opacity: f32,
    ) -> Result<(), ScaffoldContractError> {
        id.validate()?;
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?
            .optical_opacity = opacity;
        Ok(())
    }

    fn carry_grip(position: Vec3f, body_yaw: f32) -> Vec3f {
        add(
            position,
            Vec3f::new(
                body_yaw.cos() * CARRY_GRIP_DISTANCE,
                0.0,
                body_yaw.sin() * CARRY_GRIP_DISTANCE,
            ),
        )
    }

    fn sync_carried_pose(&mut self, carrier: OrganismId) -> Result<(), ScaffoldContractError> {
        self.sync_carried_pose_cached(carrier, None)
    }

    fn sync_carried_pose_cached(
        &mut self,
        carrier: OrganismId,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<(), ScaffoldContractError> {
        if let Some(cache) = motor_cache {
            if !cache.has_carried(carrier) {
                return Ok(());
            }
            let agent = self.agent_for(carrier)?;
            let grip = Self::carry_grip(agent.position, agent.body_yaw);
            for id in cache.carried_ids_for(carrier) {
                if let Some(object) = self.objects.get_mut(&id) {
                    if object.carried_by == Some(carrier) {
                        let displacement = subtract(grip, object.position);
                        object.position = grip;
                        object.grounded_physical.velocity = displacement;
                    }
                }
            }
            return Ok(());
        }
        let agent = self.agent_for(carrier)?;
        let grip = Self::carry_grip(agent.position, agent.body_yaw);
        for object in self.objects.values_mut() {
            if object.carried_by == Some(carrier) {
                let displacement = subtract(grip, object.position);
                object.position = grip;
                object.grounded_physical.velocity = displacement;
            }
        }
        Ok(())
    }

    fn carried_interval_positions(
        &self,
        carrier: OrganismId,
        grab_target: Option<WorldEntityId>,
    ) -> Vec<(WorldEntityId, Vec3f, bool)> {
        self.carried_interval_positions_cached(carrier, grab_target, None)
    }

    fn carried_interval_positions_cached(
        &self,
        carrier: OrganismId,
        grab_target: Option<WorldEntityId>,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Vec<(WorldEntityId, Vec3f, bool)> {
        if let Some(cache) = motor_cache {
            let mut result = Vec::new();
            let mut saw_grab = false;
            for id in cache.carried_ids_for(carrier) {
                if let Some(object) = self.objects.get(&id) {
                    if object.carried_by == Some(carrier) {
                        if grab_target == Some(object.id) {
                            saw_grab = true;
                        }
                        result.push((object.id, object.position, true));
                    }
                }
            }
            if let Some(target_id) = grab_target {
                if !saw_grab {
                    if let Some(object) = self.objects.get(&target_id.raw()) {
                        let held = object.carried_by == Some(carrier);
                        result.push((object.id, object.position, held));
                    }
                }
            }
            return result;
        }
        self.objects
            .values()
            .filter_map(|object| {
                let held = object.carried_by == Some(carrier);
                (held || Some(object.id) == grab_target).then_some((
                    object.id,
                    object.position,
                    held,
                ))
            })
            .collect()
    }

    fn commit_carried_interval_velocity(
        &mut self,
        carrier: OrganismId,
        positions: &[(WorldEntityId, Vec3f, bool)],
    ) {
        for &(id, position, was_held) in positions {
            if let Some(object) = self.objects.get_mut(&id.raw()) {
                if !object.consumed && (was_held || object.carried_by == Some(carrier)) {
                    object.grounded_physical.velocity = subtract(object.position, position);
                }
            }
        }
    }

    fn carried_pose_reachable(&self, carrier: OrganismId, position: Vec3f, yaw: f32) -> bool {
        self.carried_pose_reachable_cached(carrier, position, yaw, None)
    }

    fn carried_pose_reachable_cached(
        &self,
        carrier: OrganismId,
        position: Vec3f,
        yaw: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        if let Some(cache) = motor_cache {
            if !cache.has_carried(carrier) {
                return self.agent_for(carrier).is_ok();
            }
        }
        let Ok(agent) = self.agent_for(carrier) else {
            return false;
        };
        let delta_yaw = (yaw - agent.body_yaw + std::f32::consts::PI)
            .rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        // At most a 5-degree arc per segment, including movement that reorients
        // the body. Check the grip and the body-to-grip reach throughout.
        let steps = (delta_yaw.abs() / 5.0_f32.to_radians()).ceil().max(1.0) as usize;
        let check_object = |object: &WorldObject| -> bool {
            let mut previous = object.position;
            for step in 1..=steps {
                let fraction = step as f32 / steps as f32;
                let body = add(
                    agent.position,
                    scale(subtract(position, agent.position), fraction),
                );
                let grip = Self::carry_grip(body, agent.body_yaw + delta_yaw * fraction);
                if !self.solid_segment_clear_for_cache(body, grip, motor_cache)
                    || !self.solid_segment_clear_for_cache(previous, grip, motor_cache)
                {
                    return false;
                }
                previous = grip;
            }
            true
        };
        if let Some(cache) = motor_cache {
            cache.carried_ids_for(carrier).all(|id| {
                self.objects
                    .get(&id)
                    .filter(|object| object.carried_by == Some(carrier))
                    .is_none_or(check_object)
            })
        } else {
            self.objects
                .values()
                .filter(|object| object.carried_by == Some(carrier))
                .all(check_object)
        }
    }

    fn detach_carried_objects(&mut self, carrier: OrganismId) {
        for object in self.objects.values_mut() {
            if object.carried_by == Some(carrier) {
                object.carried_by = None;
                object.activity_hold = false;
            }
        }
    }

    pub(crate) fn save_state(&self) -> crate::WorldSaveState {
        let mut organism_records: Vec<_> = self.organism_registry.iter().cloned().collect();
        organism_records.sort_unstable_by_key(|record| record.organism_id().raw());
        let has_agent_objects = self
            .objects
            .values()
            .any(|object| object.kind == WorldObjectKind::Agent);
        let organism_records = if organism_records.is_empty() && has_agent_objects {
            None
        } else {
            Some(organism_records)
        };
        let max_present_organism_id = self
            .objects
            .values()
            .filter_map(|object| object.organism_id.map(OrganismId::raw))
            .chain(
                self.organism_registry
                    .iter()
                    .map(|record| record.organism_id().raw()),
            )
            .max()
            .unwrap_or(0);
        let next_organism_id = max_present_organism_id
            .checked_add(1)
            .map_or(self.next_organism_id, |derived| {
                self.next_organism_id.max(derived)
            });
        let external_actor_ids = organism_records.as_ref().map(|records| {
            let registered_ids = records
                .iter()
                .map(|record| record.organism_id().raw())
                .collect::<BTreeSet<_>>();
            self.objects
                .values()
                .filter(|object| object.kind == WorldObjectKind::Agent)
                .filter_map(|object| object.organism_id.map(OrganismId::raw))
                .filter(|id| !registered_ids.contains(id))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(OrganismId)
                .collect()
        });
        crate::WorldSaveState {
            seed: self.seed,
            disable_age_death: self.disable_age_death,
            terrain: self.terrain_binding(),
            terrain_state: self.terrain.as_ref().map(crate::WorldTerrain::state),
            island_climate: self.island_climate,
            island_life: self.island_life.clone(),
            tick: self.tick,
            next_entity_id: self.next_entity_id,
            next_organism_id,
            next_spawn_sequence: self.next_spawn_sequence,
            next_utterance_id: self.next_utterance_id,
            objects: self
                .objects
                .values()
                .cloned()
                .map(crate::WorldObjectSaveState::from)
                .collect(),
            last_touched_entities: self.last_touched_entities.clone(),
            ecology: self.ecology.clone(),
            audible_utterances: self.speech.snapshot(),
            peer_pushes: self.peer_pushes.clone(),
            pending_player_care: self.pending_player_care.clone(),
            last_player_care: self.last_player_care.clone(),
            last_familiarity: self.last_familiarity.clone(),
            ingestion_observations: self.ingestion_observations.clone(),
            player_hold: self.player_hold.clone(),
            toy_rolls: self.toy_rolls.clone(),
            pressure_gates: self.pressure_gates.clone(),
            last_creature_utterance_ticks: self
                .last_creature_utterance_ticks
                .iter()
                .map(|(organism, tick)| (OrganismId(*organism), *tick))
                .collect(),
            habitats: self.habitats.clone(),
            organism_records,
            external_actor_ids,
            voxel_backend: None,
            habitat_authority_was_missing: false,
        }
    }

    pub(crate) fn from_save_state(
        state: &crate::WorldSaveState,
    ) -> Result<Self, ScaffoldContractError> {
        if let Some(hold) = &state.player_hold {
            hold.last_ground.validate()?;
            let object = state
                .objects
                .iter()
                .find(|o| o.id == hold.object_id)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if object.consumed
                || object.carried_by.is_some()
                || (!matches!(
                    object.kind,
                    WorldObjectKind::Agent
                        | WorldObjectKind::Food
                        | WorldObjectKind::Ball
                        | WorldObjectKind::Token
                ) && !player_hand::saved_original_player_chime(object, &state.objects))
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let terrain = crate::WorldTerrain::restore(state.terrain, state.terrain_state.as_ref())?;
        if state.island_climate.is_some_and(|climate| {
            terrain
                .as_ref()
                .is_none_or(|terrain| terrain.binding() != crate::island_v2_terrain().binding())
                || u64::from(climate.start_offset) >= crate::ISLAND_DAY_TICKS
                || climate != crate::IslandClimate::at(state.seed, state.tick, climate.start_offset)
        }) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let max_present_organism_id = state
            .objects
            .iter()
            .filter_map(|object| object.organism_id.map(OrganismId::raw))
            .chain(
                state
                    .organism_records
                    .as_ref()
                    .into_iter()
                    .flat_map(|records| records.iter())
                    .map(|record| record.organism_id().raw()),
            )
            .max()
            .unwrap_or(0);
        if state.next_organism_id == 0
            || max_present_organism_id == u64::MAX
            || state.next_organism_id <= max_present_organism_id
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let organism_records = state.organism_records.clone();
        let has_authoritative_organism_records = organism_records.is_some();
        let organism_registry = match organism_records {
            Some(records) => WorldOrganismRegistry::from_exact_records(records)
                .map_err(map_organism_registry_error)?,
            None => WorldOrganismRegistry::default(),
        };
        let mut objects = BTreeMap::new();
        let mut labels = BTreeMap::new();
        let mut tracking_keys = std::collections::BTreeSet::new();
        let mut spawn_sequences = std::collections::BTreeSet::new();
        let mut max_id = 0_u64;
        for object in state.objects.iter().cloned().map(WorldObject::from) {
            validate_persisted_object(&object)?;
            if let Some(panel) = object.inspection_panel {
                panel.validate(object.kind, object.grounded_physical.material)?;
                if panel
                    .reveal
                    .is_some_and(|r| r.tick > state.tick || r.actor.raw() >= state.next_organism_id)
                {
                    return Err(ScaffoldContractError::InvalidId);
                }
            }
            let raw_id = object.id.raw();
            if object.tracking_provenance.world_seed != state.seed
                || objects.contains_key(&raw_id)
                || labels.contains_key(&object.label)
                || !tracking_keys.insert(object.tracking_key)
                || !spawn_sequences.insert(object.tracking_provenance.spawn_sequence)
            {
                return Err(ScaffoldContractError::InvalidId);
            }
            max_id = max_id.max(raw_id);
            labels.insert(object.label.clone(), object.id);
            objects.insert(raw_id, object);
        }
        if state.next_entity_id <= max_id
            || (objects.is_empty() && state.next_entity_id < DEFAULT_ENTITY_ID_START)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let max_spawn_sequence = objects
            .values()
            .map(|object| object.tracking_provenance.spawn_sequence)
            .max()
            .unwrap_or(0);
        if state.next_spawn_sequence <= max_spawn_sequence || state.next_spawn_sequence == 0 {
            return Err(ScaffoldContractError::InvalidId);
        }
        let max_utterance_id = state
            .audible_utterances
            .iter()
            .map(|utterance| utterance.utterance_id.raw())
            .max()
            .unwrap_or(0);
        if state.next_utterance_id == 0 || state.next_utterance_id <= max_utterance_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        state.validate_toy_rolls()?;
        state.validate_pressure_gates(terrain.as_ref())?;
        let mut cooldown_organisms = std::collections::BTreeSet::new();
        for (organism, tick) in &state.last_creature_utterance_ticks {
            organism.validate()?;
            if tick.raw() > state.tick.raw() || !cooldown_organisms.insert(organism.raw()) {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        state.ecology.validate()?;
        if state
            .ecology
            .orchard_beds
            .iter()
            .any(|b| b.cycle_started.raw() > state.tick.raw())
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        for c in &state.ecology.autonomous_critters {
            let o = objects
                .get(&c.object_id.raw())
                .ok_or(ScaffoldContractError::InvalidId)?;
            if o.kind != WorldObjectKind::Food
                || o.organism_id.is_some()
                || c.last_tick.raw() > state.tick.raw()
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        for resource in &state.ecology.resources {
            let Some(object) = objects.get(&resource.object_id.raw()) else {
                return Err(ScaffoldContractError::InvalidId);
            };
            if object.kind != WorldObjectKind::Food {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        for touched in &state.last_touched_entities {
            touched.validate()?;
            if !objects.contains_key(&touched.raw()) {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        for (&actor, push) in &state.peer_pushes {
            push.validate(actor, state.tick)?;
        }
        for (id, event) in &state.pending_player_care {
            event.validate_contract()?;
            if !organism_registry
                .get(OrganismId(*id))
                .is_some_and(|record| record.lifecycle().is_alive())
                || event.energy != 0.0
                || (event.damage != 0.0 && event.damage != 0.02)
                || event.temperature_stress != 0.0
                || event.nutrition != 0.0
                || event.ingested_repair_v1 != 0.0
                || event.play_stimulation != 0.0
                || event.perceived_novelty != 0.0
                || event.investigation != 0.0
                || event.sleep_recovery != 0.0
                || event.mating_opportunity != 0.0
                || event.mate_scent != 0.0
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        let world = Self {
            thermal_contact_candidate: None,
            seed: state.seed,
            disable_age_death: state.disable_age_death,
            terrain,
            island_climate: state.island_climate,
            island_life: state.island_life.clone(),
            tick: state.tick,
            next_entity_id: state.next_entity_id,
            next_organism_id: state.next_organism_id,
            next_spawn_sequence: state.next_spawn_sequence,
            next_utterance_id: state.next_utterance_id,
            objects,
            labels,
            last_touched_entities: state.last_touched_entities.clone(),
            last_action_result: None,
            ingestion_observations: state.ingestion_observations.clone(),
            ecology: state.ecology.clone(),
            speech: SpatialSpeechBus::restore(state.audible_utterances.clone(), state.tick)?,
            peer_pushes: state.peer_pushes.clone(),
            pending_player_care: state.pending_player_care.clone(),
            last_player_care: state.last_player_care.clone(),
            last_familiarity: state.last_familiarity.clone(),
            player_hold: state.player_hold.clone(),
            toy_rolls: state.toy_rolls.clone(),
            pressure_gates: state.pressure_gates.clone(),
            last_chime_strike: None,
            last_creature_utterance_ticks: state
                .last_creature_utterance_ticks
                .iter()
                .map(|(organism, tick)| (organism.raw(), *tick))
                .collect(),
            tracked_objects: TrackedObjectRegistry::new(
                state.seed,
                DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM,
            )?,
            habitats: state.habitats.clone(),
            organism_registry,
            #[cfg(test)]
            injected_post_action_failure: false,
            #[cfg(test)]
            injected_tick_late_failure_after_first_organism: false,
        };
        if has_authoritative_organism_records {
            world.validate_complete_organism_bindings(true)?;
        }
        world.validate_ingestion_observations()?;
        world.validate_player_hold()?;
        world.validate_island_life()?;
        Ok(world)
    }

    pub fn perception_frame_draft(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
        self.perception_frame_draft_with_bindings(organism_id, tick, profile, homeostasis)
            .map(|(draft, _)| draft)
    }

    pub fn perception_frame_draft_indexed(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<PerceptionFrameDraft, ScaffoldContractError> {
        self.perception_frame_draft_indexed_with_bindings(
            organism_id,
            tick,
            profile,
            homeostasis,
            index,
        )
        .map(|(draft, _)| draft)
    }

    /// Capture optional world-owned transport for subsequent focal reservation.
    /// Both values come from one visibility-filtered, calibrated observation.
    pub fn perception_frame_draft_with_bindings(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        self.perception_frame_draft_with_index(organism_id, tick, profile, homeostasis, None)
    }

    pub fn perception_frame_draft_indexed_with_bindings(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        self.perception_frame_draft_with_index(organism_id, tick, profile, homeostasis, Some(index))
    }

    pub fn perception_frame_draft_profiled(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
        timing: &mut HeadlessPerceptionTiming,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        self.perception_frame_draft_with_availability_and_coverage(
            organism_id,
            tick,
            profile,
            homeostasis,
            Some(index),
            None,
            None,
            false,
            Some(timing),
        )
    }

    fn perception_frame_draft_with_index(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        self.perception_frame_draft_with_availability_sink(
            organism_id,
            tick,
            profile,
            homeostasis,
            index,
            None,
        )
    }

    pub fn perception_frame_draft_with_candidate_coverage2313(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        phase: u64,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        if profile != SensorProfile::GroundedObjectSlotsV1 {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        self.perception_frame_draft_with_availability_and_coverage(
            organism_id,
            tick,
            profile,
            homeostasis,
            None,
            None,
            Some(crate::CandidateOpportunityCoveragePlan::new(phase)),
            false,
            None,
        )
    }
    pub fn perception_frame_draft_with_maze_heading2346(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        phase: u64,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        if profile != SensorProfile::GroundedObjectSlotsV1 {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        self.perception_frame_draft_with_availability_and_coverage(
            organism_id,
            tick,
            profile,
            homeostasis,
            None,
            None,
            Some(crate::CandidateOpportunityCoveragePlan::new(phase)),
            true,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn perception_frame_draft_with_availability_sink(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: Option<&HeadlessPerceptionBatchIndex>,
        availability: Option<&mut Vec<GroundedSourceAvailabilityV1>>,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        self.perception_frame_draft_with_availability_and_coverage(
            organism_id,
            tick,
            profile,
            homeostasis,
            index,
            availability,
            None,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn perception_frame_draft_with_availability_and_coverage(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: Option<&HeadlessPerceptionBatchIndex>,
        availability: Option<&mut Vec<GroundedSourceAvailabilityV1>>,
        coverage: Option<crate::CandidateOpportunityCoveragePlan>,
        maze_heading2346: bool,
        mut timing: Option<&mut HeadlessPerceptionTiming>,
    ) -> Result<(PerceptionFrameDraft, Option<GroundedCandidateBinding>), ScaffoldContractError>
    {
        homeostasis
            .validate_contract()
            .map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
        if homeostasis.tick != tick {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let provenance = SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick)?;
        match profile {
            SensorProfile::PrivilegedAffordanceV1 => {
                let report = match index {
                    Some(index) => self.sensory_report_indexed(organism_id, tick, index)?,
                    None => self.sensory_report(organism_id, tick)?,
                };
                let candidates = enumerate_privileged_candidates(&report, profile)?;
                let body = BodySnapshot {
                    pose: Pose {
                        translation: report.core_snapshot.observer_position,
                        rotation: Quatf::IDENTITY,
                    },
                    velocity: Velocity::ZERO,
                };
                PerceptionFrameDraft::new(
                    organism_id,
                    tick,
                    profile,
                    report.core_snapshot,
                    body,
                    homeostasis,
                    candidates,
                    provenance,
                    Vec::new(),
                )
                .map(|draft| (draft, None))
            }
            SensorProfile::GroundedObjectSlotsV1
            | SensorProfile::GroundedTerrainVisionV1
            | SensorProfile::GroundedTerrainObjectPortsV2 => {
                let terrain_vision = profile.has_terrain_vision();
                let started = timing.as_ref().map(|_| std::time::Instant::now());
                let snapshot = match (index, terrain_vision) {
                    (Some(index), true) => {
                        let observer = self.indexed_agent_for(organism_id, index)?;
                        self.physical_observation_snapshot_from_objects_indexed(
                            organism_id,
                            tick,
                            observer,
                            self.indexed_nearby_objects(observer, index)?.into_iter(),
                            true,
                            Some(index),
                        )?
                    }
                    (None, true) => {
                        let observer = self.agent_for(organism_id)?;
                        self.physical_observation_snapshot_from_objects(
                            organism_id,
                            tick,
                            observer,
                            self.objects.values(),
                            true,
                        )?
                    }
                    (Some(index), false) => {
                        self.physical_observation_snapshot_indexed(organism_id, tick, index)?
                    }
                    (None, false) => self.physical_observation_snapshot(organism_id, tick)?,
                };
                let mut grounded =
                    GroundedSensorExtractor::extract(&snapshot, &mut self.tracked_objects)?;
                let embodiment = self
                    .organism_registry
                    .get(organism_id)
                    .map(WorldOrganismRecord::embodiment);
                if terrain_vision {
                    grounded.calibrate(embodiment)?;
                }
                if let Some(sink) = availability {
                    partial_observability_v1::capture_calibrated_sources(
                        sink, &snapshot, &grounded, embodiment,
                    )?;
                }
                if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                    HeadlessPerceptionTiming::add(&mut timing.visibility_ns, started);
                }
                // Possession is a real grip contact. Nominate only a target
                // already present in this visual snapshot, after calibration;
                // the enumerator independently requires its contact evidence.
                let active_contact = grounded
                    .transports()
                    .iter()
                    .find(|transport| {
                        self.objects[&transport.transport_entity.raw()].carried_by
                            == Some(organism_id)
                    })
                    .map(|transport| transport.transport_entity)
                    .or_else(|| {
                        grounded
                            .slots()
                            .iter()
                            .zip(grounded.transports())
                            .find(|(slot, _)| slot.contact > 0.0)
                            .map(|(_, transport)| transport.transport_entity)
                    });
                // Private registry genotype/expression is authoritative. No fixture,
                // hidden object class, or current food state selects this repertoire.
                let architecture = self
                    .organism_registry
                    .get(organism_id)
                    .map(|record| *record.phenotype().brain_genome.cognitive_architecture());
                let orientation_architecture = architecture.filter(|a| {
                    profile == SensorProfile::GroundedObjectSlotsV1
                        && a.grounded_orientation_repertoire()
                });
                let started = timing.as_ref().map(|_| std::time::Instant::now());
                let (candidates, opportunity_receipt) = if maze_heading2346 {
                    crate::enumerate_maze_heading2346(
                        &grounded,
                        profile,
                        active_contact,
                        None,
                        coverage.ok_or(ScaffoldContractError::InvalidPerceptionFrame)?,
                        0,
                    )?
                } else if let Some(plan) = coverage {
                    crate::enumerate_grounded_candidates_with_coverage(
                        &grounded,
                        profile,
                        active_contact,
                        None,
                        orientation_architecture.is_some(),
                        plan,
                        0,
                    )?
                } else {
                    (
                        if let Some(a) = &orientation_architecture {
                            enumerate_grounded_candidates_with_orientation_v3(
                                &grounded,
                                profile,
                                active_contact,
                                None,
                                a,
                            )?
                        } else {
                            enumerate_grounded_candidates(&grounded, profile, active_contact)?
                        },
                        None,
                    )
                };
                if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                    HeadlessPerceptionTiming::add(&mut timing.candidates_ns, started);
                }
                let binding = GroundedCandidateBinding::new(
                    grounded.clone(),
                    profile,
                    active_contact,
                    orientation_architecture.is_some(),
                );
                let binding = if maze_heading2346 {
                    binding.with_maze_heading2346()
                } else {
                    binding
                };
                let binding = match coverage {
                    Some(plan) => binding.with_coverage(plan),
                    None => binding,
                };
                let (mut sensory, body, slots, transports) = grounded.into_parts();
                // Bind only already observed bodies to personal recognition.
                // Physical identity is not a friendly label or learned affinity.
                let mut social_index = 0;
                for transport in &transports {
                    let object = &self.objects[&transport.transport_entity.raw()];
                    let Some(agent_id) = object.organism_id else {
                        continue;
                    };
                    if object.kind != WorldObjectKind::Agent
                        || self
                            .organism_registry
                            .get(agent_id)
                            .is_some_and(|record| !record.lifecycle().is_alive())
                    {
                        continue;
                    }
                    let yaw = object.body_yaw + object.head_yaw;
                    sensory.social_context.nearest_agents[social_index] =
                        Some(SocialAgentSnapshot {
                            agent_id,
                            body_entity: Some(object.id),
                            relative_position: subtract(object.position, body.pose.translation),
                            gaze_direction: Vec3f::new(yaw.cos(), 0.0, yaw.sin()),
                            orientation_forward: Vec3f::new(
                                object.body_yaw.cos(),
                                0.0,
                                object.body_yaw.sin(),
                            ),
                            affinity: SignedValence::ZERO,
                            proximity: NormalizedScalar::new(proximity_salience(
                                distance(object.position, body.pose.translation),
                                HEADLESS_VISION_RADIUS,
                            ))?,
                        });
                    social_index += 1;
                    if social_index == MAX_SOCIAL_AGENTS {
                        break;
                    }
                }
                if terrain_vision {
                    let started = timing.as_ref().map(|_| std::time::Instant::now());
                    let observer = self.agent_for(organism_id)?;
                    // Occluders are complete, independent of the source query.
                    // Resolve them once per observer, never once per contact.
                    let obstacles = match index {
                        Some(index) => index
                            .obstacle_entities
                            .iter()
                            .map(|id| {
                                self.objects
                                    .get(id)
                                    .ok_or(ScaffoldContractError::InvalidPerceptionFrame)
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                        None => self
                            .objects
                            .values()
                            .filter(|object| {
                                object.kind == WorldObjectKind::Obstacle && !object.consumed
                            })
                            .collect(),
                    };
                    sensory.channels.visual_affordance =
                        self.terrain_vision_fan_indexed(observer, index);
                    let vision_gain =
                        embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Vision));
                    scale_sensory_group(&mut sensory.channels.visual_affordance, vision_gain);
                    if let Some(objects) = index
                        .map(|index| self.indexed_nonvisual_objects(observer, index))
                        .transpose()?
                        .flatten()
                    {
                        self.grounded_nonvisual_channels_from_objects(
                            observer,
                            &mut sensory,
                            objects.into_iter(),
                            &obstacles,
                        )?;
                    } else {
                        self.grounded_nonvisual_channels_from_objects(
                            observer,
                            &mut sensory,
                            self.objects.values(),
                            &obstacles,
                        )?;
                    }
                    if let (Some(timing), Some(started)) = (timing, started) {
                        HeadlessPerceptionTiming::add(&mut timing.terrain_vision_ns, started);
                    }
                }
                // Explicit inherited self-proprioception. This reports occupancy of
                // the organism's own grip, not object kind or candidate identity.
                // Count a complete authoritative scan, including entries that do
                // not match, so accounting does not depend on iteration order.
                let grip_proprioception = if profile == SensorProfile::GroundedObjectSlotsV1
                    && architecture.is_some_and(|a| a.grip_proprioception())
                {
                    let mut inspected_objects = 0_u64;
                    let mut held = false;
                    for object in self.objects.values() {
                        inspected_objects += 1;
                        held |= object.carried_by == Some(organism_id);
                    }
                    let gain =
                        embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Touch));
                    let receipt =
                        alife_core::GripProprioceptionV1::new(inspected_objects, held, gain)?;
                    sensory.channels.tactile_contact[2] = receipt.calibrated_output();
                    Some(receipt)
                } else {
                    None
                };
                // Player cues are present in every grounded profile. Environmental touch
                // is already calibrated by the terrain helper; calibrate each
                // player touch once, then max-mix without attenuating that contact.
                // Praise retains its legacy received-dose contract (no extra hearing gain).
                if let Some(event) = self.pending_player_care.get(&organism_id.raw()) {
                    sensory.channels.auditory_acoustic[1] = event.player_reward;
                    sensory.channels.auditory_acoustic[2] = event.social_disapproval_v1;
                    let touch_gain =
                        embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Touch));
                    sensory.channels.tactile_contact[0] = sensory.channels.tactile_contact[0]
                        .max((event.social_contact * touch_gain).clamp(0.0, 1.0))
                        .max((event.damage * touch_gain).clamp(0.0, 1.0));
                }
                let hearing_gain =
                    embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Hearing));
                let heard = if hearing_gain > 0.0 {
                    self.speech
                        .heard_tokens(organism_id, body.pose.translation, tick)?
                } else {
                    Vec::new()
                };
                let mut language_context = LanguageContextSnapshot::default();
                for (index, mut token) in heard.into_iter().take(MAX_HEARD_TOKENS).enumerate() {
                    if terrain_vision {
                        token.confidence = Confidence::new(
                            (token.confidence.raw() * hearing_gain).clamp(0.0, 1.0),
                        )?;
                    }
                    token.confidence = Confidence::new(
                        (token.confidence.raw()
                            * self.inherited_word_gain(organism_id, token.token_id))
                        .clamp(0.0, 1.0),
                    )?;
                    sensory.channels.auditory_acoustic[0] =
                        sensory.channels.auditory_acoustic[0].max(token.confidence.raw());
                    language_context.teacher_channel_marker = language_context
                        .teacher_channel_marker
                        .or(token.teacher_channel);
                    language_context.heard_tokens[index] = Some(token);
                }
                if language_context.heard_tokens.iter().any(Option::is_some) {
                    language_context.word_confidence = Confidence::new(0.8)?;
                }
                alife_core::ScopedDialogueAcousticV1::apply(
                    &language_context,
                    &mut sensory.channels,
                );
                sensory.language_context = language_context;
                sensory.validate_contract()?;
                let draft = if maze_heading2346 {
                    PerceptionFrameDraft::new_with_maze_heading2346(
                        organism_id,
                        tick,
                        profile,
                        sensory,
                        body,
                        homeostasis,
                        candidates,
                        provenance,
                        slots,
                    )
                } else if let Some(a) = &orientation_architecture {
                    PerceptionFrameDraft::new_with_grounded_orientation_v3(
                        organism_id,
                        tick,
                        profile,
                        sensory,
                        body,
                        homeostasis,
                        candidates,
                        provenance,
                        slots,
                        a,
                    )
                } else {
                    PerceptionFrameDraft::new(
                        organism_id,
                        tick,
                        profile,
                        sensory,
                        body,
                        homeostasis,
                        candidates,
                        provenance,
                        slots,
                    )
                };
                let draft = draft?;
                let draft = match grip_proprioception {
                    Some(receipt) => draft.with_grip_proprioception(receipt)?,
                    None => draft,
                };
                let draft = match opportunity_receipt {
                    Some(receipt) => draft.with_opportunity_coverage(receipt)?,
                    None => draft,
                };
                Ok((draft, Some(binding)))
            }
        }
    }

    pub fn physical_observation_snapshot(
        &self,
        organism_id: OrganismId,
        tick: Tick,
    ) -> Result<PhysicalObservationSnapshot, ScaffoldContractError> {
        organism_id.validate()?;
        let observer = self.agent_for(organism_id)?;
        self.physical_observation_snapshot_from_objects(
            organism_id,
            tick,
            observer,
            self.objects.values(),
            false,
        )
    }

    fn physical_observation_snapshot_indexed(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<PhysicalObservationSnapshot, ScaffoldContractError> {
        organism_id.validate()?;
        let observer = self.indexed_agent_for(organism_id, index)?;
        self.physical_observation_snapshot_from_objects_indexed(
            organism_id,
            tick,
            observer,
            self.indexed_nearby_objects(observer, index)?.into_iter(),
            false,
            Some(index),
        )
    }

    fn physical_observation_snapshot_from_objects<'a>(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        observer: &WorldObject,
        objects: impl Iterator<Item = &'a WorldObject>,
        terrain_vision: bool,
    ) -> Result<PhysicalObservationSnapshot, ScaffoldContractError> {
        self.physical_observation_snapshot_from_objects_indexed(
            organism_id,
            tick,
            observer,
            objects,
            terrain_vision,
            None,
        )
    }

    fn physical_observation_snapshot_from_objects_indexed<'a>(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        observer: &WorldObject,
        objects: impl Iterator<Item = &'a WorldObject>,
        terrain_vision: bool,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> Result<PhysicalObservationSnapshot, ScaffoldContractError> {
        let gaze_yaw = observer.body_yaw + observer.head_yaw;
        let observer_pose = Pose {
            translation: observer.position,
            rotation: if terrain_vision {
                Quatf::new(0.0, (gaze_yaw * 0.5).sin(), 0.0, (gaze_yaw * 0.5).cos())
            } else {
                Quatf::IDENTITY
            },
        };
        let observer_velocity = Velocity {
            linear: observer.grounded_physical.velocity,
            angular: Vec3f::ZERO,
        };
        let reach_check = |start: Vec3f, end: Vec3f| -> bool {
            if distance(start, end) > EAT_RADIUS {
                return false;
            }
            match index {
                Some(index) => self.solid_segment_clear_from(
                    start,
                    end,
                    None,
                    index
                        .obstacle_entities
                        .iter()
                        .filter_map(|id| self.objects.get(id)),
                ),
                None => self.solid_segment_clear(start, end),
            }
        };
        let mut visible = objects
            .filter(|object| object.id != observer.id && !object.consumed)
            .filter_map(|object| {
                let measured_distance = distance(observer.position, object.position);
                (measured_distance <= HEADLESS_VISION_RADIUS
                    && (!terrain_vision || self.object_in_sight_indexed(observer, object, index)))
                .then(|| {
                    let reachable = if terrain_vision || measured_distance <= object.radius {
                        reach_check(observer.position, object.position)
                    } else {
                        false
                    };
                    Ok((
                        measured_distance,
                        PhysicalObservedObject {
                            transport_entity: object.id,
                            tracking_provenance: object.tracking_provenance,
                            tracking_key: object.tracking_key,
                            position: object.position,
                            properties: {
                                let mut properties = object.grounded_physical;
                                if terrain_vision && !reachable {
                                    properties.chemical[2] = 0.0;
                                }
                                properties
                            },
                            contact: object.carried_by == Some(organism_id)
                                || (measured_distance <= object.radius && reachable),
                            confidence: Confidence::new(
                                proximity_salience(measured_distance, HEADLESS_VISION_RADIUS)
                                    .max(0.1),
                            )?,
                        },
                    ))
                })
            })
            .collect::<Result<Vec<_>, ScaffoldContractError>>()?;
        visible.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.tracking_key.cmp(&right.1.tracking_key))
        });
        if visible.len() > MAX_VISIBLE_ENTITIES {
            if let Some(index) = visible
                .iter()
                .position(|(_, observed)| {
                    self.objects[&observed.transport_entity.raw()].carried_by == Some(organism_id)
                })
                .filter(|index| *index >= MAX_VISIBLE_ENTITIES)
            {
                visible.swap(MAX_VISIBLE_ENTITIES - 1, index);
            }
        }
        visible.truncate(MAX_VISIBLE_ENTITIES);
        let snapshot = PhysicalObservationSnapshot {
            observer: organism_id,
            tick,
            observer_pose,
            observer_velocity,
            visible: visible.into_iter().map(|(_, object)| object).collect(),
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    /// Two local samples of four physical odor bands. No source identity,
    /// object kind, exact bearing, or target is returned to cognition.
    fn grounded_nonvisual_channels_from_objects<'a>(
        &self,
        observer: &WorldObject,
        sensory: &mut SensorySnapshot,
        objects: impl Iterator<Item = &'a WorldObject>,
        obstacles: &[&WorldObject],
    ) -> Result<(), ScaffoldContractError> {
        let record = observer
            .organism_id
            .and_then(|id| self.organism_registry.get(id));
        let gain =
            |capability| record.map_or(1.0, |record| record.embodiment().sensor_gain(capability));
        let yaw = observer.body_yaw + observer.head_yaw;
        let lateral = Vec3f::new(-yaw.sin() * 0.25, 0.0, yaw.cos() * 0.25);
        let samples = [
            add(observer.position, lateral),
            subtract(observer.position, lateral),
        ];
        for object in objects.filter(|object| object.id != observer.id && !object.consumed) {
            #[cfg(test)]
            nonvisual_perception_tests::record_object_evaluation();
            for (side, sample) in samples.iter().enumerate() {
                let attenuation =
                    proximity_salience(distance(*sample, object.position), HEADLESS_VISION_RADIUS);
                for (component, chemical) in
                    object.grounded_physical.chemical.iter().take(2).enumerate()
                {
                    let band = component * 2 + usize::from(*chemical < 0.0);
                    sensory.channels.smell_chemistry[band * 2 + side] +=
                        chemical.abs() * attenuation;
                }
            }
            // Contact survives turning away, but cannot cross another obstacle
            // entity or terrain AABB. Height-field reach uses the same existing
            // contract as physical actions below.
            // The contacted object itself must not occlude its own surface.
            let object_distance = distance(observer.position, object.position);
            let mut segment_clear = None;
            let mut is_clear = || {
                *segment_clear.get_or_insert_with(|| {
                    self.tactile_segment_clear_from(
                        observer.position,
                        object.position,
                        Some(object.id),
                        obstacles.iter().copied(),
                    )
                })
            };
            if object_distance <= object.radius.max(HEADLESS_CONTACT_RADIUS) && is_clear() {
                sensory.channels.tactile_contact[0] = 1.0;
                let heat = object.grounded_physical.surface_temperature;
                sensory.channels.tactile_contact[3] =
                    sensory.channels.tactile_contact[3].max(heat.max(0.0));
                sensory.channels.tactile_contact[4] =
                    sensory.channels.tactile_contact[4].max((-heat).max(0.0));
            }
            // Island radiant warmth from hearths, volcanic emberstones, and dusk/night lanterns.
            if let Some(climate) = self.island_climate {
                let radiant_source = if object.label == "island-landmark-pavilion_hearth" {
                    Some((
                        island_life::PAVILION_HEARTH_WARMTH_RADIUS,
                        object.grounded_physical.surface_temperature.max(0.0),
                    ))
                } else if object
                    .label
                    .starts_with("island-landmark-volcanic_emberstone-")
                {
                    Some((
                        island_life::EMBERSTONE_WARMTH_RADIUS,
                        object.grounded_physical.surface_temperature.max(0.0),
                    ))
                } else if matches!(
                    climate.phase(),
                    crate::DayPhase::Dusk | crate::DayPhase::Night
                ) && self.player_held_object() != Some(object.id)
                    && self.island_care(object.id).is_some_and(|care| {
                        care.kind == crate::island_dressing::IslandCareKind::Lantern
                    })
                {
                    Some((island_life::LANTERN_WARMTH_RADIUS, 0.50))
                } else {
                    None
                };
                if let Some((radius, peak)) = radiant_source {
                    if object_distance < radius && peak > 0.0 && is_clear() {
                        let radiant = peak * (1.0 - object_distance / radius);
                        sensory.channels.tactile_contact[3] =
                            sensory.channels.tactile_contact[3].max(radiant);
                    }
                }
            }
            if object.carried_by == observer.organism_id && observer.organism_id.is_some() {
                sensory.channels.tactile_contact[2] = 1.0;
            }
        }
        if self.island_climate.is_some() {
            // Fallback radiant warmth for pre-hook Island saves lacking the hearth landmark.
            if let Some(terrain) = &self.terrain {
                if self.entity_id("island-landmark-pavilion_hearth").is_none() {
                    let [hx, hz] = island_life::PAVILION_HEARTH_XZ;
                    let hearth_pos = Vec3f::new(
                        hx,
                        terrain
                            .surface()
                            .height(hx, hz)
                            .unwrap_or(observer.position.y),
                        hz,
                    );
                    let dist = distance(observer.position, hearth_pos);
                    if dist < island_life::PAVILION_HEARTH_WARMTH_RADIUS
                        && self.tactile_segment_clear_from(
                            observer.position,
                            hearth_pos,
                            None,
                            obstacles.iter().copied(),
                        )
                    {
                        let radiant = ISLAND_HEARTH_TEMPERATURE
                            * (1.0 - dist / island_life::PAVILION_HEARTH_WARMTH_RADIUS);
                        sensory.channels.tactile_contact[3] =
                            sensory.channels.tactile_contact[3].max(radiant);
                    }
                }
                if self
                    .entity_id("island-landmark-volcanic_emberstone-spring")
                    .is_none()
                {
                    let [ex, ez] = crate::sanctuary::EMBERSTONE_XZ;
                    let ember_pos = Vec3f::new(
                        ex,
                        terrain
                            .surface()
                            .height(ex, ez)
                            .unwrap_or(observer.position.y),
                        ez,
                    );
                    let dist = distance(observer.position, ember_pos);
                    if dist < island_life::EMBERSTONE_WARMTH_RADIUS
                        && self.tactile_segment_clear_from(
                            observer.position,
                            ember_pos,
                            None,
                            obstacles.iter().copied(),
                        )
                    {
                        let radiant = ISLAND_EMBERSTONE_TEMPERATURE
                            * (1.0 - dist / island_life::EMBERSTONE_WARMTH_RADIUS);
                        sensory.channels.tactile_contact[3] =
                            sensory.channels.tactile_contact[3].max(radiant);
                    }
                }
            }
            if let Some(site) = self.island_thermal_site(observer.position) {
                if site.hot_spring {
                    sensory.channels.tactile_contact[3] =
                        sensory.channels.tactile_contact[3].max(0.65);
                }
                let vitals = observer.organism_id.and_then(|id| self.island_vitals(id));
                let wetness = vitals.map_or(0.0, |v| v.wetness);
                let warmth_bonus = vitals.map_or(0.0, |v| v.warmth_bonus);
                let air = site.ambient_air(observer.position.y, wetness, warmth_bonus);
                if air < island_life::ISLAND_COMFORT_AIR_MIN {
                    let ambient_cold =
                        ((island_life::ISLAND_COMFORT_AIR_MIN - air) / 0.45).clamp(0.0, 1.0);
                    sensory.channels.tactile_contact[4] =
                        sensory.channels.tactile_contact[4].max(ambient_cold);
                } else if air > island_life::ISLAND_COMFORT_AIR_MAX {
                    let ambient_hot =
                        ((air - island_life::ISLAND_COMFORT_AIR_MAX) / 0.30).clamp(0.0, 1.0);
                    sensory.channels.tactile_contact[3] =
                        sensory.channels.tactile_contact[3].max(ambient_hot);
                }
            }
        }
        let ground = self.terrain.as_ref().map_or(Some(0.0), |terrain| {
            terrain
                .surface()
                .height(observer.position.x, observer.position.z)
        });
        sensory.channels.tactile_contact[1] =
            f32::from(ground.is_some_and(|height| (observer.position.y - height).abs() <= 0.1));
        if let Some(record) = record {
            sensory.channels.pain_signal = NormalizedScalar::new(
                (record.biochemistry().homeostasis.drives.pain
                    * gain(SensorCapability::Interoception))
                .clamp(0.0, 1.0),
            )?;
        }
        if let Some(observation) = observer
            .organism_id
            .and_then(|id| self.ingestion_observations.get(&id.raw()))
            .filter(|observation| observation.active_at(sensory.tick))
            .filter(|_| record.is_none_or(|record| record.lifecycle().is_alive()))
        {
            let taste = observation.taste * gain(SensorCapability::Chemical);
            sensory.channels.tactile_contact[5] = taste.max(0.0);
            sensory.channels.tactile_contact[6] = (-taste).max(0.0);
        }
        // Sample the same volatile cue as the reproductive emitter. Each
        // nostril gets a concentration, never a target, bearing or action.
        if let Some(own) = record.filter(|r| r.lifecycle().is_alive()) {
            self.visit_mates(
                own.organism_id(),
                sensory.tick,
                None,
                |pair, _, _, position| {
                    if pair.scent > 0.0 {
                        for (sample, band) in samples
                            .iter()
                            .zip(&mut sensory.channels.smell_chemistry[6..8])
                        {
                            *band = band.max(proximity_salience(
                                distance(*sample, position),
                                MATE_SCENT_RADIUS,
                            ));
                        }
                    }
                },
            )?;
        }
        for value in &mut sensory.channels.smell_chemistry {
            *value = (*value * gain(SensorCapability::Chemical)).clamp(0.0, 1.0);
        }
        for value in &mut sensory.channels.tactile_contact {
            *value = (*value * gain(SensorCapability::Touch)).clamp(0.0, 1.0);
        }
        Ok(())
    }

    fn object_in_sight_indexed(
        &self,
        observer: &WorldObject,
        target: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> bool {
        self.object_in_sight_with_opaque(observer, target, index, None)
    }

    pub(super) fn object_in_sight_with_opaque(
        &self,
        observer: &WorldObject,
        target: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
        opaque_ids: Option<&[u64]>,
    ) -> bool {
        let relative = subtract(target.position, observer.position);
        // Coincident X/Z has no azimuth. Do not let atan2(0, 0) assign an
        // arbitrary world bearing; keep range and physical occlusion below.
        if relative.x != 0.0 || relative.z != 0.0 {
            let bearing = relative.z.atan2(relative.x);
            let gaze = observer.body_yaw + observer.head_yaw;
            let angular_delta = (bearing - gaze + std::f32::consts::PI)
                .rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            if angular_delta.abs() > VISION_HALF_ANGLE {
                return false;
            }
        }
        let eye = Vec3f::new(
            observer.position.x,
            observer.position.y + VISION_EYE_HEIGHT,
            observer.position.z,
        );
        let target_point = Vec3f::new(
            target.position.x,
            target.position.y + target.sight_bounds(self).sample_height(),
            target.position.z,
        );
        let to_target = subtract(target_point, eye);
        let range = distance(eye, target_point);
        if range <= target.radius {
            return true;
        }
        let direction = scale(to_target, 1.0 / range);
        self.first_sight_hit_with_surface_inner(
            eye,
            direction,
            range,
            observer.id,
            Some(target.id),
            index,
            opaque_ids,
        )
        .map(|(hit, _)| hit)
        .is_none_or(|hit| hit >= range - target.radius * 0.25)
    }

    /// Terrain vision uses the 16 visual lanes as a
    /// profile-bound fan of nearest solid-surface ranges, not food labels.
    #[cfg(test)]
    fn terrain_vision_fan(
        &self,
        observer: &WorldObject,
    ) -> [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT] {
        self.terrain_vision_fan_indexed(observer, None)
    }

    fn terrain_vision_fan_indexed(
        &self,
        observer: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT] {
        let mut rays = [1.0; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT];
        let eye = Vec3f::new(
            observer.position.x,
            observer.position.y + VISION_EYE_HEIGHT,
            observer.position.z,
        );
        for (ray_index, range) in rays.iter_mut().enumerate() {
            let fraction = ray_index as f32 / (SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT - 1) as f32;
            let yaw =
                observer.body_yaw + observer.head_yaw + (2.0 * fraction - 1.0) * VISION_HALF_ANGLE;
            let direction = normalize(Vec3f::new(yaw.cos(), VISION_RAY_PITCH, yaw.sin()));
            if let Some(hit) = self.first_sight_hit_indexed(
                eye,
                direction,
                HEADLESS_VISION_RADIUS,
                observer.id,
                None,
                index,
            ) {
                *range = (hit / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0);
            }
            // Keep the original terrain-floor baseline. Taking the minimum of
            // all downward ground hits would make empty flat ground look like
            // an obstacle. Only an opaque object/box winning the SAME ray's
            // nearest-hit test contributes supplemental range; ground still
            // occludes it, including slopes and objects below the surface.
            for pitch in VISION_LOWER_RAY_PITCHES {
                let direction = normalize(Vec3f::new(yaw.cos(), pitch, yaw.sin()));
                if let Some((hit, true)) = self.first_sight_hit_with_surface_indexed(
                    eye,
                    direction,
                    HEADLESS_VISION_RADIUS,
                    observer.id,
                    None,
                    index,
                ) {
                    *range = range.min((hit / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0));
                }
            }
        }
        rays
    }

    fn first_sight_hit(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
    ) -> Option<f32> {
        self.first_sight_hit_with_surface_indexed(
            origin, direction, max_range, observer, target, None,
        )
        .map(|(distance, _)| distance)
    }

    fn first_sight_hit_indexed(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> Option<f32> {
        self.first_sight_hit_with_surface_indexed(
            origin, direction, max_range, observer, target, index,
        )
        .map(|(distance, _)| distance)
    }

    /// Return range and whether the nearest surface is an opaque object/box.
    /// Ground has priority on equal-distance intersections.
    fn first_sight_hit_with_surface_indexed(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> Option<(f32, bool)> {
        self.first_sight_hit_with_surface_inner(
            origin, direction, max_range, observer, target, index, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn first_sight_hit_with_surface_inner(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
        index: Option<&HeadlessPerceptionBatchIndex>,
        opaque_ids: Option<&[u64]>,
    ) -> Option<(f32, bool)> {
        let mut nearest = max_range;
        let mut found = false;
        let mut solid_surface = false;
        let mut used_index = false;
        let ray_bounds_2d = max_range.is_finite().then(|| {
            let end_x = origin.x + direction.x * max_range;
            let end_z = origin.z + direction.z * max_range;
            (
                origin.x.min(end_x) - 1e-4,
                origin.x.max(end_x) + 1e-4,
                origin.z.min(end_z) - 1e-4,
                origin.z.max(end_z) + 1e-4,
            )
        });
        if let Some(index) = index {
            if index.max_opaque_reach.is_finite() && max_range.is_finite() {
                let end = add(origin, scale(direction, max_range));
                let pad = index.max_opaque_reach;
                let min_cell = perception_cell(Vec3f::new(
                    origin.x.min(end.x) - pad,
                    origin.y.min(end.y) - pad,
                    origin.z.min(end.z) - pad,
                ));
                let max_cell = perception_cell(Vec3f::new(
                    origin.x.max(end.x) + pad,
                    origin.y.max(end.y) + pad,
                    origin.z.max(end.z) + pad,
                ));
                let dx = i64::from(max_cell.0) - i64::from(min_cell.0) + 1;
                let dy = i64::from(max_cell.1) - i64::from(min_cell.1) + 1;
                let dz = i64::from(max_cell.2) - i64::from(min_cell.2) + 1;
                if dx > 0 && dy > 0 && dz > 0 && dx * dy * dz <= 64 {
                    used_index = true;
                    for cx in min_cell.0..=max_cell.0 {
                        for cy in min_cell.1..=max_cell.1 {
                            for cz in min_cell.2..=max_cell.2 {
                                if let Some(occluders) = index.opaque_cells.get(&(cx, cy, cz)) {
                                    for occluder in occluders {
                                        if occluder.id == observer || Some(occluder.id) == target {
                                            continue;
                                        }
                                        let p = occluder.position;
                                        let r = occluder.radius;
                                        if let Some((min_x, max_x, min_z, max_z)) = ray_bounds_2d {
                                            if p.x + r < min_x
                                                || p.x - r > max_x
                                                || p.z + r < min_z
                                                || p.z - r > max_z
                                            {
                                                continue;
                                            }
                                        }
                                        let hit = occluder.hit(origin, direction, nearest);
                                        if let Some(hit) = hit {
                                            nearest = hit;
                                            found = true;
                                            solid_surface = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !used_index {
            let mut test_object = |object: &WorldObject| {
                if object.id == observer || Some(object.id) == target || !object.blocks_sight() {
                    return;
                }
                let p = object.position;
                let r = object.radius;
                if let Some((min_x, max_x, min_z, max_z)) = ray_bounds_2d {
                    if p.x + r < min_x || p.x - r > max_x || p.z + r < min_z || p.z - r > max_z {
                        return;
                    }
                }
                let hit = object.sight_bounds(self).hit(origin, direction, nearest);
                if let Some(hit) = hit {
                    nearest = hit;
                    found = true;
                    solid_surface = true;
                }
            };
            if let Some(ids) = opaque_ids {
                for &id in ids {
                    if let Some(object) = self.objects.get(&id) {
                        test_object(object);
                    }
                }
            } else {
                for object in self.objects.values() {
                    test_object(object);
                }
            }
        }
        if let Some(terrain) = self.terrain.as_ref() {
            for bounds in &terrain.surface().obstacles {
                if let Some((min_x, max_x, min_z, max_z)) = ray_bounds_2d {
                    if bounds[2] < min_x
                        || bounds[0] > max_x
                        || bounds[3] < min_z
                        || bounds[1] > max_z
                    {
                        continue;
                    }
                }
                if let Some(hit) = sight_box_hit(origin, direction, *bounds, nearest) {
                    nearest = hit;
                    found = true;
                    solid_surface = true;
                }
            }
        }
        let mut previous = 0.0;
        let mut distance_along = 0.25_f32.min(nearest);
        loop {
            let point = add(origin, scale(direction, distance_along));
            let ground = self.terrain.as_ref().map_or(Some(0.0), |terrain| {
                terrain.surface().height(point.x, point.z)
            });
            if ground.is_some_and(|height| point.y <= height) {
                let mut low = previous;
                let mut high = distance_along;
                for _ in 0..8 {
                    let middle = (low + high) * 0.5;
                    let point = add(origin, scale(direction, middle));
                    let surface = self.terrain.as_ref().map_or(Some(0.0), |terrain| {
                        terrain.surface().height(point.x, point.z)
                    });
                    if surface.is_some_and(|height| point.y <= height) {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                nearest = high;
                found = true;
                solid_surface = false;
                break;
            }
            if distance_along >= nearest {
                break;
            }
            previous = distance_along;
            distance_along = (distance_along + 0.25).min(nearest);
        }
        found.then_some((nearest, solid_surface))
    }

    pub fn perception_frame(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<PerceptionFrame, ScaffoldContractError> {
        self.perception_frame_draft(organism_id, tick, profile, homeostasis)?
            .finalize(PerceptionContextBlock::empty())
    }

    pub fn sensory_report(
        &self,
        organism_id: OrganismId,
        tick: Tick,
    ) -> Result<HeadlessSensoryReport, ScaffoldContractError> {
        organism_id.validate()?;
        let agent = self.agent_for(organism_id)?;
        let visible_entities = Self::visible_entities_from_objects(agent, self.objects.values());
        self.sensory_report_from_visible(organism_id, tick, agent, visible_entities)
    }

    fn sensory_report_indexed(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<HeadlessSensoryReport, ScaffoldContractError> {
        organism_id.validate()?;
        let agent = self.indexed_agent_for(organism_id, index)?;
        let visible_entities = Self::visible_entities_from_objects(
            agent,
            self.indexed_nearby_objects(agent, index)?.into_iter(),
        );
        self.sensory_report_from_visible(organism_id, tick, agent, visible_entities)
    }

    fn sensory_report_from_visible(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        agent: &WorldObject,
        visible_entities: Vec<VisibleWorldEntity>,
    ) -> Result<HeadlessSensoryReport, ScaffoldContractError> {
        let embodiment = self
            .organism_registry
            .get(organism_id)
            .map(WorldOrganismRecord::embodiment);
        if embodiment.is_some_and(|state| state.source_tick() > tick) {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        let sensor_gain =
            |capability| embodiment.map_or(1.0, |state| state.sensor_gain(capability));
        let vision_gain = sensor_gain(SensorCapability::Vision);
        let hearing_gain = sensor_gain(SensorCapability::Hearing);
        let chemical_gain = sensor_gain(SensorCapability::Chemical);
        let touch_gain = sensor_gain(SensorCapability::Touch);
        let pain = self
            .organism_registry
            .get(organism_id)
            .map_or(0.0, |record| {
                record.biochemistry().homeostasis.drives.pain
                    * sensor_gain(SensorCapability::Interoception)
            });
        let proprioceptive_gain = embodiment.map_or(1.0, EmbodimentState::proprioceptive_gain);
        let contact_entities = visible_entities
            .iter()
            .filter(|visible| visible.distance <= HEADLESS_CONTACT_RADIUS)
            .map(|visible| visible.id)
            .collect::<Vec<_>>();

        let mut visual = [0.0_f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT];
        let mut auditory = [0.0_f32; SENSORY_AUDITORY_CHANNEL_COUNT];
        let mut smell = [0.0_f32; SENSORY_SMELL_CHANNEL_COUNT];
        let mut tactile = [0.0_f32; SENSORY_TACTILE_CHANNEL_COUNT];
        let mut affordances = AffordanceBits::NONE;
        let mut vocal_tokens = [None; MAX_HEARD_TOKENS];
        let mut social_proximity = [None; MAX_SOCIAL_AGENTS];
        let mut heard_index = 0;
        let mut social_index = 0;
        let mut teacher_channel_marker = None;

        for visible in &visible_entities {
            affordances |= visible.affordances;
            let salience = proximity_salience(visible.distance, HEADLESS_VISION_RADIUS);
            match visible.kind {
                WorldObjectKind::Food => {
                    visual[0] = visual[0].max(salience);
                    smell[0] = smell[0].max(salience);
                }
                WorldObjectKind::Hazard => {
                    visual[1] = visual[1].max(salience);
                    smell[1] = smell[1].max(salience);
                }
                WorldObjectKind::Ball
                | WorldObjectKind::ActivityToy
                | WorldObjectKind::PressurePlate => {
                    visual[2] = visual[2].max(salience);
                }
                WorldObjectKind::Obstacle => {
                    visual[2] = visual[2].max(salience);
                    tactile[0] = tactile[0].max(if visible.distance <= HEADLESS_CONTACT_RADIUS {
                        1.0
                    } else {
                        0.0
                    });
                }
                WorldObjectKind::Agent => {
                    visual[3] = visual[3].max(salience);
                    if social_index < MAX_SOCIAL_AGENTS {
                        let object = self
                            .objects
                            .get(&visible.id.raw())
                            .expect("visible id exists");
                        if let Some(agent_id) = object.organism_id {
                            social_proximity[social_index] = Some(SocialProximityEntry {
                                agent_id,
                                proximity: NormalizedScalar::new(salience)?,
                                confidence: Confidence::new(0.8)?,
                            });
                            social_index += 1;
                        }
                    }
                }
                WorldObjectKind::Token => {
                    visual[7] = visual[7].max(salience);
                    auditory[0] = auditory[0].max(salience);
                    if hearing_gain > 0.0
                        && heard_index < MAX_HEARD_TOKENS
                        && visible.distance <= DEFAULT_HEARING_RADIUS
                    {
                        let object = self
                            .objects
                            .get(&visible.id.raw())
                            .expect("visible id exists");
                        if let Some(token_id) = object.token_id {
                            vocal_tokens[heard_index] = Some(HeardToken {
                                utterance_id: UtteranceId::new(visible.id.raw())?,
                                sequence_position: 0,
                                source_kind: UtteranceSourceKind::Teacher,
                                speaker_id: None,
                                addressee: None,
                                source_entity: Some(visible.id),
                                token_id,
                                source_position: object.position,
                                confidence: Confidence::new(
                                    (salience.max(0.1) * hearing_gain).clamp(0.0, 1.0),
                                )?,
                                teacher_channel: object.teacher_channel,
                            });
                            teacher_channel_marker =
                                teacher_channel_marker.or(object.teacher_channel);
                            heard_index += 1;
                        }
                    }
                }
            }
        }

        if hearing_gain > 0.0 {
            for mut heard in self
                .speech
                .heard_tokens(organism_id, agent.position, tick)?
            {
                if heard_index >= MAX_HEARD_TOKENS {
                    break;
                }
                let confidence = (heard.confidence.raw() * hearing_gain).clamp(0.0, 1.0);
                heard.confidence = Confidence::new(confidence)?;
                auditory[0] = auditory[0].max(confidence);
                teacher_channel_marker = teacher_channel_marker.or(heard.teacher_channel);
                vocal_tokens[heard_index] = Some(heard);
                heard_index += 1;
            }
        }

        for token in vocal_tokens.iter_mut().flatten() {
            token.confidence = Confidence::new(
                (token.confidence.raw() * self.inherited_word_gain(organism_id, token.token_id))
                    .clamp(0.0, 1.0),
            )?;
        }
        if !contact_entities.is_empty() {
            tactile[1] = 1.0;
        }

        scale_sensory_group(&mut visual, vision_gain);
        scale_sensory_group(&mut auditory, hearing_gain);
        scale_sensory_group(&mut smell, chemical_gain);
        scale_sensory_group(&mut tactile, touch_gain);
        if vision_gain == 0.0 && chemical_gain == 0.0 && touch_gain == 0.0 {
            affordances = AffordanceBits::NONE;
        }
        let channels = SensoryChannels::try_from_groups(
            visual,
            auditory,
            smell,
            tactile,
            NormalizedScalar::new(pain.clamp(0.0, 1.0))?,
            NormalizedScalar::new(
                ((visible_entities.len() as f32 / MAX_VISIBLE_ENTITIES as f32)
                    * proprioceptive_gain)
                    .clamp(0.0, 1.0),
            )?,
            affordances,
        )?;
        let context_streams = ContextStreams {
            vocal_tokens,
            social_proximity,
            ambient_light: NormalizedScalar::new(self.ambient_light_for_tick())?,
            ..ContextStreams::default()
        };
        context_streams.validate_contract()?;

        let mut core_snapshot =
            SensorySnapshot::new(organism_id, tick, agent.position, channels, context_streams)?;
        core_snapshot.language_context = LanguageContextSnapshot {
            heard_tokens: vocal_tokens,
            word_confidence: Confidence::new(if heard_index > 0 {
                (0.8 * hearing_gain).clamp(0.0, 1.0)
            } else {
                0.0
            })?,
            teacher_channel_marker,
            ..LanguageContextSnapshot::default()
        };
        for (index, entry) in social_proximity.iter().flatten().enumerate() {
            let object = visible_entities
                .iter()
                .filter_map(|visible| self.objects.get(&visible.id.raw()))
                .find(|object| object.organism_id == Some(entry.agent_id))
                .expect("social proximity object exists");
            core_snapshot.social_context.nearest_agents[index] = Some(SocialAgentSnapshot {
                agent_id: entry.agent_id,
                body_entity: Some(object.id),
                relative_position: subtract(object.position, agent.position),
                gaze_direction: Vec3f::new(0.0, 1.0, 0.0),
                orientation_forward: Vec3f::new(0.0, 1.0, 0.0),
                affinity: SignedValence::new(object.social_affinity)?,
                proximity: entry.proximity,
            });
        }
        core_snapshot.validate_contract()?;

        let ecology = self.ecology.sensory_summary(
            agent.position,
            tick,
            self.active_food_count(),
            self.active_hazard_count(),
        );
        ecology.validate()?;
        Ok(HeadlessSensoryReport {
            core_snapshot,
            visible_entities,
            contact_entities,
            touched_entities: self.last_touched_entities.clone(),
            ecology,
        })
    }

    pub fn apply_command(
        &mut self,
        command: &ActionCommand,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        command.validate_contract()?;
        let result = self.execute_command(command)?;
        self.last_touched_entities = result.touched_entities.clone();
        self.last_action_result = Some(result.clone());
        Ok(result)
    }

    /// Executes a bounded factorized command bundle as one world transaction.
    ///
    /// The compatibility adapter may execute several legacy physical actions
    /// in deterministic channel order, but authoritative biology advances only
    /// once and the returned outcome remains joint.
    pub fn apply_registered_motor_bundle(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        let before = self.clone();
        let result = self.apply_registered_motor_bundle_inner(
            bundle,
            world_entity_id,
            None,
            None,
            None,
            None,
        );
        if let Err(error) = result {
            *self = before;
            return Err(error);
        }
        result
    }

    pub fn apply_registered_motor_bundle_with_neural_emission(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        let before = self.clone();
        let result = self.apply_registered_motor_bundle_inner(
            bundle,
            world_entity_id,
            Some(neural),
            None,
            None,
            None,
        );
        if let Err(error) = result {
            *self = before;
            return Err(error);
        }
        result
    }

    /// Organism-owned perception/memory evidence modulates inherited chemistry;
    /// it supplies no reward or action. The enclosing runtime owns rollback.
    pub fn apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.apply_motor_with_perceived_novelty(
            bundle,
            world_entity_id,
            neural,
            novelty,
            object_novelty,
            false,
        )
    }

    #[doc(hidden)]
    pub fn begin_registered_motor_batch(
        &mut self,
    ) -> Result<HeadlessMotorBatch<'_>, ScaffoldContractError> {
        self.validate_organism_bindings()?;
        let mut cache = HeadlessMotorCache::default();
        for object in self.objects.values() {
            if object.consumed {
                continue;
            }
            if object.blocks_sight() {
                cache.opaque.push(object.id.raw());
            }
            if let Some(carrier) = object.carried_by {
                cache.carried.push((carrier.raw(), object.id.raw()));
            }
            match object.kind {
                WorldObjectKind::Obstacle => cache.obstacles.push(object.id.raw()),
                WorldObjectKind::Hazard => cache.hazards.push(object.id.raw()),
                WorldObjectKind::Agent => cache.agents.push(object.id.raw()),
                _ => {}
            }
        }
        Ok(HeadlessMotorBatch { world: self, cache })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_motor_with_perceived_novelty_cached(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
        cohort_validated: bool,
        defer_biochemistry_digest: bool,
        motor_cache: Option<&mut HeadlessMotorCache>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        if !novelty.is_finite()
            || !(0.0..=1.0).contains(&novelty)
            || object_novelty.len() > bundle.channels.len()
            || object_novelty.iter().any(|(id, value)| {
                id.raw() == 0 || !value.is_finite() || !(0.0..=1.0).contains(value)
            })
        {
            return Err(ScaffoldContractError::ScalarOutOfRange.into());
        }
        self.execute_registered_motor_bundle(
            bundle,
            world_entity_id,
            Some(neural),
            Some((novelty, object_novelty)),
            None,
            None,
            cohort_validated,
            defer_biochemistry_digest,
            motor_cache,
        )
    }

    fn apply_motor_with_perceived_novelty(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
        cohort_validated: bool,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.apply_motor_with_perceived_novelty_cached(
            bundle,
            world_entity_id,
            neural,
            novelty,
            object_novelty,
            cohort_validated,
            false,
            None,
        )
    }

    fn apply_registered_motor_bundle_inner(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: Option<&NeuralEmissionFrame>,
        novelty: Option<(f32, &[(WorldEntityId, f32)])>,
        translation: Option<&mut awake_translation::AwakeTranslationState>,
        awake_rest: Option<&mut alife_core::AwakeRestEventV1>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.execute_registered_motor_bundle(
            bundle,
            world_entity_id,
            neural,
            novelty,
            translation,
            awake_rest,
            false,
            false,
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The checked cohort and evidence are independent."
    )]
    fn execute_registered_motor_bundle(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: Option<&NeuralEmissionFrame>,
        novelty: Option<(f32, &[(WorldEntityId, f32)])>,
        mut translation: Option<&mut awake_translation::AwakeTranslationState>,
        awake_rest: Option<&mut alife_core::AwakeRestEventV1>,
        cohort_validated: bool,
        defer_biochemistry_digest: bool,
        mut motor_cache: Option<&mut HeadlessMotorCache>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        // No unqualified composition with the separate reflex experiment.
        if awake_rest.is_some() && translation.is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let outcome_tick =
            self.validate_motor_subject(bundle, world_entity_id, cohort_validated)?;
        let record = self
            .organism_registry
            .get(bundle.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let embodiment = record.embodiment().clone();
        let biology_before = *record.biochemistry();
        let phenotype = record.phenotype();
        let locomotor_capacity = biology_before
            .graph_state()
            .locomotor_capacity(&phenotype.chemistry.biochemical)?
            .map(|chemical| {
                let organ = biology_before.body.organ(alife_core::OrganKind::Locomotor);
                let reserve = (organ.energy / (0.5 + 0.5 * phenotype.body.metabolic_efficiency))
                    .clamp(0.0, 1.0);
                chemical * reserve * organ.integrity
            });
        let initial_position = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?
            .position;
        let carried_positions = self.carried_interval_positions_cached(
            bundle.organism_id,
            bundle
                .channels
                .iter()
                .find(|channel| channel.channel == MotorChannel::Manipulation)
                .and_then(|channel| channel.target.and_then(|target| target.entity)),
            motor_cache.as_deref(),
        );
        let (initial_hazard_contact, initial_peer_touch) =
            self.body_contacts_at_cached(world_entity_id, initial_position, motor_cache.as_deref());
        let initial_thermal = self.thermal_contact_severity_at_cached(
            world_entity_id,
            initial_position,
            motor_cache.as_deref(),
        );

        let drives = biology_before.homeostasis.drives;
        let carrying = carried_positions.iter().any(|entry| entry.2);
        let mut channels = bundle
            .channels
            .iter()
            .map(|command| {
                let mut adapted =
                    adapt_motor_channel_to_embodiment(command, &embodiment, locomotor_capacity)?;
                if command.channel == MotorChannel::Locomotion
                    && command.primitive != HeadlessActionIds::NO_LOCOMOTION
                {
                    let stage = crate::presentation::life_stage(
                        phenotype,
                        record.birth_tick(),
                        self.tick(),
                    )
                    .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
                    let mut arousal = drives
                        .fear
                        .max(drives.pain)
                        .max(drives.hunger)
                        .max(drives.temperature_stress)
                        .max(drives.loneliness);
                    if command.primitive == HeadlessActionIds::APPROACH {
                        // Curiosity and boredom quicken a chosen approach.
                        arousal = arousal.max(drives.curiosity).max(drives.extension[0]);
                    }
                    let speed = voluntary_speed(
                        stage,
                        carrying,
                        arousal,
                        command.primitive == HeadlessActionIds::FLEE,
                    );
                    adapted.intensity = Intensity::new(adapted.intensity.raw() * (speed / 2.0))?;
                }
                Ok::<_, HeadlessMotorTransactionError>(adapted)
            })
            .collect::<Result<Vec<_>, _>>()?;
        channels.sort_by_key(|command| motor_channel_order(command.channel));
        if let Some(state) = translation.as_deref_mut() {
            state.begin(
                self,
                bundle.organism_id,
                world_entity_id,
                locomotor_capacity,
                &embodiment,
            )?;
        }
        // Locomotion executes first. Charge only its accepted rotation, including
        // across the compass seam. Head swivel has its own independent allowance.
        let initial_yaw = self.objects[&world_entity_id.raw()].body_yaw;
        let mut executed = Vec::with_capacity(channels.len());
        for channel in &mut channels {
            if matches!(
                channel.primitive,
                HeadlessActionIds::TURN_LEFT | HeadlessActionIds::TURN_RIGHT
            ) {
                let used =
                    signed_turn(initial_yaw, self.objects[&world_entity_id.raw()].body_yaw).abs();
                let remaining = (1.0 - used / BODY_TURN_STEP).max(0.0);
                channel.intensity = Intensity::new(channel.intensity.raw().min(remaining))?;
            }
            let command = legacy_action_for_motor_channel(bundle.organism_id, channel)?;
            let action_kind = classify_action(&command);
            let mut result = if translation
                .as_ref()
                .is_some_and(|state| state.preempts(&command))
            {
                self.finish_action(
                    command,
                    false,
                    Some(ReferenceActionFailure::ActionRejected),
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                    OutcomeProfile::no_manipulation(),
                    Vec::new(),
                )?
            } else if translation.is_some()
                && matches!(
                    action_kind,
                    HeadlessAction::StepForward
                        | HeadlessAction::Move
                        | HeadlessAction::Approach
                        | HeadlessAction::Flee
                )
            {
                self.execute_awake_translation(&command, translation.as_deref_mut().unwrap())?
            } else if channel.channel == MotorChannel::Vocal {
                match decode_vocal_channel_payload(channel)? {
                    Some((payload, prompted)) => {
                        self.apply_neural_command(&command, Some(payload), prompted)?
                    }
                    None => self.apply_neural_command(&command, None, false)?,
                }
            } else {
                self.execute_command_cached(&command, motor_cache.as_deref())?
            };
            if let Some(cache) = motor_cache.as_deref_mut() {
                if !result.grip_transfers.is_empty()
                    || matches!(action_kind, HeadlessAction::Grab | HeadlessAction::Eat)
                {
                    cache.refresh_carried(&self.objects);
                }
            }
            if let Some((_, objects)) = novelty {
                let interaction_novelty = objects
                    .iter()
                    .find(|(id, _)| Some(*id) == result.command.target_entity)
                    .map_or(0.0, |(_, value)| *value);
                if result.execution.succeeded
                    && result.phase == ActionPhase::Completed
                    && !result.grip_transfers.iter().any(|transfer| {
                        matches!(
                            transfer.kind,
                            GripTransferKind::Released | GripTransferKind::Placed
                        )
                    })
                    && matches!(
                        classify_action(&result.command),
                        HeadlessAction::Inspect
                            | HeadlessAction::Play
                            | HeadlessAction::Grab
                            | HeadlessAction::Eat
                    )
                {
                    result.body_event.investigation = interaction_novelty;
                    result.body_event.play_stimulation *= 1.0 - interaction_novelty;
                }
            }
            if let Some(state) = translation.as_deref_mut() {
                state.observe_voluntary(&command, &result)?;
            }
            executed.push((channel.clone(), result));
        }

        let action_body_event = executed
            .iter()
            .fold(BodyEventDelta::zero(), |total, (_, result)| {
                combine_body_event(total, result.body_event)
            });
        if let Some(state) = translation.as_deref_mut() {
            // Only fresh action damage is unlocalized. A harmful held object
            // is not an escapable source. Ingestion has already consumed and
            // released the food, so its new internal dose permits fallback.
            let acute_damage = executed
                .iter()
                .filter(|(_, result)| {
                    !result
                        .execution
                        .physical
                        .target_entity
                        .is_some_and(|target| {
                            self.objects.get(&target.raw()).is_some_and(|object| {
                                object.kind == WorldObjectKind::Hazard
                                    && object.carried_by == Some(bundle.organism_id)
                            })
                        })
                })
                .map(|(_, result)| result.body_event.damage)
                .fold(0.0_f32, f32::max);
            let voluntary_displacement = executed.iter().fold(Vec3f::ZERO, |sum, (_, result)| {
                add(sum, result.execution.physical.displacement)
            });
            state.finish_late_response(
                self,
                bundle.organism_id,
                world_entity_id,
                acute_damage,
                voluntary_displacement,
            )?;
        }
        let final_position = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?
            .position;
        let (final_hazard_contact, final_peer_touch) = if final_position == initial_position {
            (initial_hazard_contact, initial_peer_touch)
        } else {
            self.body_contacts_at_cached(world_entity_id, final_position, motor_cache.as_deref())
        };
        let hazard_contact = initial_hazard_contact.or(final_hazard_contact);
        let action_and_hazard_event = hazard_contact.map_or(action_body_event, |(_, pain)| {
            merge_hazard_contact_body_event(action_body_event, pain)
        });
        let mut ambient_event =
            self.mate_event_cached(bundle.organism_id, outcome_tick, motor_cache.as_deref())?;
        ambient_event.social_contact = peer_touch_dose(initial_peer_touch || final_peer_touch);
        let body_event = combine_body_event(ambient_event, action_and_hazard_event);
        let applied_care = self
            .pending_player_care
            .remove(&bundle.organism_id.raw())
            .unwrap_or_else(BodyEventDelta::zero);
        let mut body_event = combine_body_event(body_event, applied_care);
        if let Some((novelty, _)) = novelty {
            body_event.perceived_novelty = novelty;
        }
        let ordinary_body_event = normalize_sleep_recovery_for_motion(
            body_event,
            executed
                .iter()
                .map(|(_, result)| result.execution.physical.displacement),
        );
        if let Some(state) = translation.as_ref() {
            if let Some(reflex) = &state.withdrawal {
                body_event.energy = (body_event.energy - reflex.energy_cost).clamp(-1.0, 1.0);
                for source in &reflex.sources {
                    body_event.damage = body_event
                        .damage
                        .max(self.objects[&source.raw()].hazard_pain);
                }
            }
            if body_event.damage > 0.0 {
                body_event.sleep_recovery = 0.0;
            }
        }
        body_event = normalize_sleep_recovery_for_motion(
            body_event,
            executed
                .iter()
                .map(|(_, result)| result.execution.physical.displacement)
                .chain(
                    translation
                        .as_ref()
                        .and_then(|state| state.withdrawal.as_ref())
                        .map(|r| r.displacement),
                ),
        );
        if let Some(state) = translation.as_deref_mut() {
            state.bind_ordinary_body_equivalence(ordinary_body_event, body_event);
        }
        let final_thermal = self
            .thermal_contact_severity_at_cached(
                world_entity_id,
                final_position,
                motor_cache.as_deref(),
            )
            .max(translation.as_ref().map_or(0.0, |state| state.thermal_peak));
        let island =
            self.island_body_interval_with_sync(bundle.organism_id, final_position, body_event);
        let (body_event, mut relief) =
            self.thermal_interval_event(island.body_event, initial_thermal.max(final_thermal));
        if !relief.suppress_sleep_thermal_relief && island.thermal_passive_relief > 0.0 {
            relief.passive_relief =
                (relief.passive_relief + island.thermal_passive_relief).min(1.0);
        }
        body_event.validate_contract()?;
        let care_biology_before = *self
            .organism_registry
            .get(bundle.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .biochemistry();
        if let Some(recovery) = awake_rest {
            // The typed entry validated the inherited recipe and neutral posture.
            // Every realized segment counts, including cancelled net paths. Fresh
            // damage/failed work cancels recovery but retains its complete costs.
            let stationary = executed
                .iter()
                .all(|(_, result)| result.execution.physical.displacement == Vec3f::ZERO);
            let quiet = executed
                .iter()
                .all(|(_, result)| result.execution.succeeded)
                && body_event.damage == 0.0
                && body_event.sleep_recovery == 0.0;
            let dose = if stationary && quiet {
                channels
                    .iter()
                    .find(|channel| channel.channel == MotorChannel::Posture)
                    .map_or(0.0, |channel| channel.intensity.raw())
            } else {
                0.0
            };
            *recovery = alife_core::AwakeRestEventV1::new(dose)?;
            self.organism_registry
                .advance_biology_body_research_v1(
                    bundle.organism_id,
                    outcome_tick,
                    body_event,
                    neural,
                    relief,
                    *recovery,
                    !self.disable_age_death,
                )
                .map_err(map_organism_registry_error)?;
        } else {
            self.advance_biology_with_thermal_candidate(
                bundle.organism_id,
                outcome_tick,
                body_event,
                neural,
                relief,
                defer_biochemistry_digest,
            )?;
        }
        if cohort_validated {
            if !defer_biochemistry_digest {
                self.validate_single_organism_binding(bundle.organism_id, world_entity_id)?;
            }
        } else {
            self.validate_organism_bindings()?;
        }
        let biology_after = *self
            .organism_registry
            .get(bundle.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .biochemistry();
        self.record_player_care_receipt(
            bundle.organism_id,
            applied_care,
            outcome_tick,
            &care_biology_before,
            &biology_after,
        );

        let mut touched = BTreeSet::new();
        let mut channel_observations = Vec::new();
        let mut channel_outcomes = Vec::new();
        let mut channel_receipts = Vec::new();
        for (channel, result) in &executed {
            for entity in &result.touched_entities {
                touched.insert(entity.raw());
            }
            let observation = measured_motor_channel_observation(channel, result)?;
            let physical = result.execution.physical;
            if let Some(observation) = observation {
                channel_observations.push(observation);
            }
            channel_outcomes.push(
                ChannelPhysicalOutcome::new(channel.channel, physical)?.with_execution_evidence(
                    alife_core::ExecutedChannelEvidenceV1::new(
                        channel.primitive,
                        channel.target.and_then(|target| target.entity),
                        result.execution.succeeded,
                        result.body_event,
                    )?,
                )?,
            );
            channel_receipts.push(HeadlessMotorChannelReceipt {
                command: channel.clone(),
                phase: result.phase,
                grip_transfers: result.grip_transfers.clone(),
                play_stimulation: result.body_event.play_stimulation,
                investigation: result.body_event.investigation,
                observation,
                physical,
            });
        }
        if let Some((hazard_id, _)) = hazard_contact {
            touched.insert(hazard_id.raw());
        }
        self.last_touched_entities = touched.into_iter().map(WorldEntityId).collect();
        self.last_action_result = executed.last().map(|(_, result)| result.clone());

        let physical = aggregate_motor_physical_outcome(&executed)?;
        let actual_displacement = translation
            .as_ref()
            .and_then(|state| state.withdrawal.as_ref())
            .map_or(physical.displacement, |reflex| {
                add(physical.displacement, reflex.displacement)
            });
        self.commit_current_interval_velocity(bundle.organism_id, actual_displacement)?;
        self.commit_carried_interval_velocity(bundle.organism_id, &carried_positions);
        let joint = JointPhysicalOutcome::new(physical, channel_observations)?
            .with_channel_outcomes(channel_outcomes)?;
        let succeeded = executed
            .iter()
            .all(|(_, result)| result.execution.succeeded);

        #[cfg(test)]
        if self.injected_post_action_failure {
            return Err(HeadlessMotorTransactionError::Contract(
                ScaffoldContractError::InvalidDecisionEvidence,
            ));
        }

        Ok(HeadlessMotorTransactionReceipt {
            bundle: bundle.clone(),
            outcome_tick,
            succeeded,
            joint,
            channel_receipts,
            grip_transfers: executed
                .iter()
                .flat_map(|(_, result)| result.grip_transfers.iter().copied())
                .collect(),
            body_event,
            biology_before,
            biology_after,
        })
    }

    fn validate_registered_motor_bundle(
        &self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
    ) -> Result<Tick, HeadlessMotorTransactionError> {
        self.validate_motor_subject(bundle, world_entity_id, false)
    }

    fn validate_motor_subject(
        &self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        cohort_validated: bool,
    ) -> Result<Tick, HeadlessMotorTransactionError> {
        bundle.validate_contract()?;
        world_entity_id.validate()?;
        if !cohort_validated {
            self.validate_organism_bindings()?;
        }
        if bundle.tick != self.tick {
            return Err(HeadlessMotorTransactionError::Contract(
                ScaffoldContractError::NonMonotonicTick,
            ));
        }
        let outcome_tick = self
            .tick
            .raw()
            .checked_add(1)
            .map(Tick::new)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let record = self
            .organism_registry
            .get(bundle.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if !record.lifecycle().is_alive()
            || record.world_entity_id() != world_entity_id
            || record.biochemistry().tick != self.tick
        {
            return Err(HeadlessMotorTransactionError::Contract(
                if record.biochemistry().tick != self.tick {
                    ScaffoldContractError::NonMonotonicTick
                } else {
                    ScaffoldContractError::InvalidId
                },
            ));
        }
        for command in &bundle.channels {
            if record
                .embodiment()
                .effector_gain(effector_capability_for_motor_channel(command))
                == 0.0
            {
                return Err(HeadlessMotorTransactionError::UnsupportedChannel(
                    command.channel,
                ));
            }
        }
        let object = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(bundle.organism_id)
            || self
                .organism_registry
                .get_by_world_entity_id(world_entity_id)
                .is_none_or(|bound| bound.organism_id() != bundle.organism_id)
        {
            return Err(HeadlessMotorTransactionError::Contract(
                ScaffoldContractError::InvalidId,
            ));
        }
        Ok(outcome_tick)
    }

    pub fn apply_registered_command(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
    ) -> Result<HeadlessActionBiologyReceipt, ScaffoldContractError> {
        self.apply_registered_transaction(
            command,
            world_entity_id,
            outcome_tick,
            RegisteredCommandMode::Legacy,
        )
    }

    pub fn apply_registered_neural_command(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
        speech_payload: Option<SpeechMotorPayload>,
        prompted: bool,
    ) -> Result<HeadlessActionBiologyReceipt, ScaffoldContractError> {
        self.apply_registered_transaction(
            command,
            world_entity_id,
            outcome_tick,
            RegisteredCommandMode::Neural {
                speech_payload,
                prompted,
            },
        )
    }

    fn apply_registered_transaction(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
        mode: RegisteredCommandMode,
    ) -> Result<HeadlessActionBiologyReceipt, ScaffoldContractError> {
        let before = self.clone();
        let result =
            self.apply_registered_transaction_inner(command, world_entity_id, outcome_tick, mode);
        if let Err(error) = result {
            *self = before;
            return Err(error);
        }
        result
    }

    fn apply_registered_transaction_inner(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
        mode: RegisteredCommandMode,
    ) -> Result<HeadlessActionBiologyReceipt, ScaffoldContractError> {
        let biology_before =
            self.validate_registered_action(command, world_entity_id, outcome_tick)?;
        let initial_position = self.objects[&world_entity_id.raw()].position;
        let (_, initial_peer_touch) = self.body_contacts_at(world_entity_id, initial_position);
        let initial_thermal = self.thermal_contact_severity_at(world_entity_id, initial_position);
        let mut action_result = match mode {
            RegisteredCommandMode::Legacy => self.apply_command(command)?,
            RegisteredCommandMode::Neural {
                speech_payload,
                prompted,
            } => self.apply_neural_command(command, speech_payload, prompted)?,
        };
        let final_position = self.objects[&world_entity_id.raw()].position;
        let final_peer_touch = if final_position == initial_position {
            initial_peer_touch
        } else {
            self.body_contacts_at(world_entity_id, final_position).1
        };
        action_result.body_event.social_contact =
            peer_touch_dose(initial_peer_touch || final_peer_touch);
        let applied_care = self
            .pending_player_care
            .remove(&command.organism_id.raw())
            .unwrap_or_else(BodyEventDelta::zero);
        action_result.body_event = combine_body_event(action_result.body_event, applied_care);
        let island = self.island_body_interval_with_sync(
            command.organism_id,
            final_position,
            action_result.body_event,
        );
        let final_thermal = self.thermal_contact_severity_at(world_entity_id, final_position);
        let (body_event, mut relief) =
            self.thermal_interval_event(island.body_event, initial_thermal.max(final_thermal));
        if !relief.suppress_sleep_thermal_relief && island.thermal_passive_relief > 0.0 {
            relief.passive_relief =
                (relief.passive_relief + island.thermal_passive_relief).min(1.0);
        }
        action_result.body_event = body_event;
        self.last_action_result = Some(action_result.clone());
        let care_biology_before = *self
            .organism_registry
            .get(command.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .biochemistry();
        self.advance_biology_with_thermal_candidate(
            command.organism_id,
            outcome_tick,
            body_event,
            None,
            relief,
            false,
        )?;
        self.validate_organism_bindings()?;
        let biology_after = *self
            .organism_registry
            .get(command.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .biochemistry();
        if biology_after.tick != outcome_tick || action_result.command != *command {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        self.record_player_care_receipt(
            command.organism_id,
            applied_care,
            outcome_tick,
            &care_biology_before,
            &biology_after,
        );

        #[cfg(test)]
        if self.injected_post_action_failure {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(HeadlessActionBiologyReceipt {
            organism_id: command.organism_id,
            world_entity_id,
            outcome_tick,
            action_result,
            biology_before,
            biology_after,
        })
    }

    fn validate_registered_action(
        &self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
    ) -> Result<BiochemistryState, ScaffoldContractError> {
        command.validate_contract()?;
        world_entity_id.validate()?;
        self.validate_organism_bindings()?;
        let expected_tick = self
            .tick
            .raw()
            .checked_add(1)
            .map(Tick::new)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if outcome_tick != expected_tick {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        let record = self
            .organism_registry
            .get(command.organism_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if !record.lifecycle().is_alive()
            || record.world_entity_id() != world_entity_id
            || record.biochemistry().tick != self.tick
        {
            return Err(if record.biochemistry().tick != self.tick {
                ScaffoldContractError::NonMonotonicTick
            } else {
                ScaffoldContractError::InvalidId
            });
        }
        let object = self
            .objects
            .get(&world_entity_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Agent
            || object.organism_id != Some(command.organism_id)
            || self
                .organism_registry
                .get_by_world_entity_id(world_entity_id)
                .is_none_or(|bound| bound.organism_id() != command.organism_id)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(*record.biochemistry())
    }

    #[cfg(test)]
    fn inject_post_action_failure(&mut self) {
        self.injected_post_action_failure = true;
    }

    /// Executes a neural action while accepting speech content only from the
    /// GPU-authored payload receipt. A missing payload cannot fall through to
    /// the legacy deterministic token emitter.
    pub fn apply_neural_command(
        &mut self,
        command: &ActionCommand,
        speech_payload: Option<SpeechMotorPayload>,
        prompted: bool,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        command.validate_contract()?;
        if command.kind != ActionKind::Vocalize {
            if speech_payload.is_some() {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            return self.apply_command(command);
        }
        let Some(payload) = speech_payload else {
            let result = self.finish_action(
                *command,
                false,
                Some(ReferenceActionFailure::ActionRejected),
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            )?;
            self.last_touched_entities.clear();
            self.last_action_result = Some(result.clone());
            return Ok(result);
        };
        let cooldown = if prompted {
            PROMPTED_SPEECH_COOLDOWN_TICKS
        } else {
            SPONTANEOUS_SPEECH_COOLDOWN_TICKS
        };
        if self
            .last_creature_utterance_ticks
            .get(&command.organism_id.raw())
            .is_some_and(|last| self.tick.raw().saturating_sub(last.raw()) < cooldown)
        {
            let result = self.finish_action(
                *command,
                false,
                Some(ReferenceActionFailure::ActionRejected),
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            )?;
            self.last_touched_entities.clear();
            self.last_action_result = Some(result.clone());
            return Ok(result);
        }
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let addressee = command
            .target_entity
            .and_then(|entity| {
                self.organism_registry
                    .get_by_world_entity_id(entity)
                    .filter(|resident| {
                        resident.lifecycle().is_alive()
                            && resident.organism_id() != command.organism_id
                    })
                    .map(WorldOrganismRecord::organism_id)
            })
            .or_else(|| self.directed_speech_receiver(command.organism_id, payload.speech_act));
        let utterance =
            self.emit_creature_utterance(utterance_id, command.organism_id, addressee, payload)?;
        self.last_creature_utterance_ticks
            .insert(command.organism_id.raw(), self.tick);
        let mut result = self.finish_action(
            *command,
            true,
            None,
            physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.02)?,
            OutcomeProfile::vocalize(),
            Vec::new(),
        )?;
        result.emitted_utterance = Some(utterance);
        self.last_touched_entities.clear();
        self.last_action_result = Some(result.clone());
        Ok(result)
    }

    fn directed_speech_receiver(
        &self,
        speaker: OrganismId,
        act: SpeechActKind,
    ) -> Option<OrganismId> {
        if !matches!(
            act,
            SpeechActKind::Request
                | SpeechActKind::Respond
                | SpeechActKind::Acknowledge
                | SpeechActKind::Refuse
        ) {
            return None;
        }
        let source = self.agent_for(speaker).ok()?;
        let yaw = source.body_yaw + source.head_yaw;
        let mut listeners = self.organism_registry.iter().filter_map(|candidate| {
            if candidate.organism_id() == speaker || !candidate.lifecycle().is_alive() {
                return None;
            }
            let listener = self.entity(candidate.world_entity_id())?;
            let delta = subtract(listener.position, source.position);
            let horizontal = delta.x.hypot(delta.z);
            let facing = delta.x * yaw.cos() + delta.z * yaw.sin();
            (horizontal > 0.0
                && facing >= 0.92 * horizontal
                && horizontal.hypot(delta.y) <= crate::DEFAULT_SPEECH_HEARING_RADIUS
                && self.solid_segment_clear(source.position, listener.position))
            .then(|| candidate.organism_id())
        });
        let receiver = listeners.next()?;
        listeners.next().is_none().then_some(receiver)
    }

    fn insert_object(
        &mut self,
        mut spec: SpawnSpec<'_>,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        spec.position.validate()?;
        if let Some(organism_id) = spec.organism_id {
            organism_id.validate()?;
        }
        if [spec.nutrition, spec.hazard_pain, spec.social_affinity]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(ScaffoldContractError::NonFiniteFloat);
        }
        if let Some(terrain) = self.terrain.as_ref() {
            spec.position.y = terrain
                .surface()
                .height(spec.position.x, spec.position.z)
                .ok_or(ScaffoldContractError::InvalidId)?;
            if spec.kind == WorldObjectKind::Agent
                && !terrain.walkable(spec.position.x, spec.position.z)
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        if spec.label.is_empty() || self.labels.contains_key(spec.label) {
            return Err(ScaffoldContractError::InvalidId);
        }
        if matches!(spec.kind, WorldObjectKind::Agent)
            && spec.organism_id.is_some_and(|organism_id| {
                self.objects
                    .values()
                    .any(|object| object.organism_id == Some(organism_id))
            })
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let id = WorldEntityId(self.next_entity_id);
        // Reserve supplied external actor identities immediately, so a future
        // birth and a save/load normalization cannot reuse or change them.
        let next_organism_id = match spec.organism_id {
            Some(organism) => self.next_organism_id.max(
                organism
                    .raw()
                    .checked_add(1)
                    .ok_or(ScaffoldContractError::InvalidId)?,
            ),
            None => self.next_organism_id,
        };
        let next_entity_id = self
            .next_entity_id
            .checked_add(1)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let spawn_sequence = self.next_spawn_sequence;
        let next_spawn_sequence = self
            .next_spawn_sequence
            .checked_add(1)
            .ok_or(ScaffoldContractError::TrackedObjectIdentityExhausted)?;
        let tracking_provenance = PhysicalTrackingProvenance {
            schema_version: PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION,
            world_seed: self.seed,
            zone_id: self
                .ecology
                .zone_at(spec.position)
                .map_or(0, |zone| zone.id.raw()),
            spawn_sequence,
            lineage_key: spec.organism_id.map_or(0, OrganismId::raw),
        };
        tracking_provenance.validate_contract()?;
        let tracking_key = tracking_provenance.canonical_key();
        let object = WorldObject {
            id,
            label: spec.label.to_string(),
            kind: spec.kind,
            organism_id: spec.organism_id,
            position: spec.position,
            body_yaw: 0.0,
            head_yaw: 0.0,
            optical_opacity: 1.0,
            radius: HEADLESS_CONTACT_RADIUS,
            nutrition: spec.nutrition.clamp(0.0, 1.0),
            hazard_pain: spec.hazard_pain.clamp(0.0, 1.0),
            ingested_repair_v1: 0.0,
            token_id: spec.token_id,
            social_affinity: spec.social_affinity.clamp(-1.0, 1.0),
            teacher_channel: spec.teacher_channel,
            consumed: false,
            carried_by: None,
            activity_hold: false,
            local_steering: None,
            grounded_physical: GroundedPhysicalProperties::deterministic_for_kind(
                spec.kind,
                spawn_sequence,
            ),
            inspection_panel: None,
            tracking_provenance,
            tracking_key,
        };
        self.next_entity_id = next_entity_id;
        self.next_organism_id = next_organism_id;
        self.next_spawn_sequence = next_spawn_sequence;
        self.objects.insert(id.raw(), object);
        self.labels.insert(spec.label.to_string(), id);
        Ok(id)
    }

    fn execute_command(
        &mut self,
        command: &ActionCommand,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.execute_command_cached(command, None)
    }

    fn execute_command_cached(
        &mut self,
        command: &ActionCommand,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let positions = self.carried_interval_positions_cached(
            command.organism_id,
            matches!(
                classify_action(command),
                HeadlessAction::Grab | HeadlessAction::Eat | HeadlessAction::Play
            )
            .then_some(command.target_entity)
            .flatten(),
            motor_cache,
        );
        let result = self.execute_command_inner(command, motor_cache)?;
        self.commit_carried_interval_velocity(command.organism_id, &positions);
        Ok(result)
    }

    fn execute_command_inner(
        &mut self,
        command: &ActionCommand,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let agent_id = self.agent_entity_id(command.organism_id)?;
        let action = classify_action(command);
        match action {
            HeadlessAction::Idle => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::idle(),
                Vec::new(),
            ),
            HeadlessAction::NoManipulation => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::no_manipulation(),
                Vec::new(),
            ),
            HeadlessAction::NoLocomotion => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::no_manipulation(),
                Vec::new(),
            ),
            HeadlessAction::NoPosture => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::no_manipulation(),
                Vec::new(),
            ),
            HeadlessAction::Rest => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::rest(),
                Vec::new(),
            ),
            HeadlessAction::LookLeft | HeadlessAction::LookRight | HeadlessAction::LookCenter => {
                let agent = self
                    .objects
                    .get_mut(&agent_id.raw())
                    .ok_or(ScaffoldContractError::InvalidId)?;
                agent.head_yaw = match action {
                    HeadlessAction::LookLeft => (agent.head_yaw
                        + HEAD_SWIVEL_STEP * command.intensity.raw())
                    .min(HEAD_SWIVEL_LIMIT),
                    HeadlessAction::LookRight => (agent.head_yaw
                        - HEAD_SWIVEL_STEP * command.intensity.raw())
                    .max(-HEAD_SWIVEL_LIMIT),
                    HeadlessAction::LookCenter => 0.0,
                    _ => unreachable!(),
                };
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.005)?,
                    OutcomeProfile::look(),
                    Vec::new(),
                )
            }
            HeadlessAction::TurnLeft | HeadlessAction::TurnRight => {
                let agent = self
                    .objects
                    .get(&agent_id.raw())
                    .ok_or(ScaffoldContractError::InvalidId)?;
                let sign = if matches!(action, HeadlessAction::TurnLeft) {
                    1.0
                } else {
                    -1.0
                };
                let yaw = (agent.body_yaw
                    + sign * BODY_TURN_STEP * command.intensity.raw()
                    + std::f32::consts::PI)
                    .rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                if !self.carried_pose_reachable_cached(
                    command.organism_id,
                    agent.position,
                    yaw,
                    motor_cache,
                ) {
                    return self.finish_action(
                        *command,
                        false,
                        Some(ReferenceActionFailure::Blocked),
                        physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.01)?,
                        OutcomeProfile::blocked(),
                        Vec::new(),
                    );
                }
                self.objects.get_mut(&agent_id.raw()).unwrap().body_yaw = yaw;
                self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.01)?,
                    OutcomeProfile::look(),
                    Vec::new(),
                )
            }
            HeadlessAction::HoldGaze => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::no_manipulation(),
                Vec::new(),
            ),
            HeadlessAction::StepForward => {
                self.execute_move_cached(*command, agent_id, MoveIntent::Forward, motor_cache)
            }
            HeadlessAction::Inspect => {
                let target = match self.require_target(command) {
                    Ok(target) => target,
                    Err(_) => return self.invalid_target(*command, command.target_entity),
                };
                let agent_position = self
                    .objects
                    .get(&agent_id.raw())
                    .ok_or(ScaffoldContractError::InvalidId)?
                    .position;
                let (in_reach, target_is_live, hazard_pain) = self
                    .objects
                    .get(&target.raw())
                    .map(|object| {
                        (
                            self.physical_contact_reachable_cached(
                                agent_position,
                                object.position,
                                motor_cache,
                            ),
                            !object.consumed
                                && object.organism_id.is_none_or(|organism_id| {
                                    self.organism_registry
                                        .get(organism_id)
                                        .is_none_or(|record| record.lifecycle().is_alive())
                                }),
                            (object.kind == WorldObjectKind::Hazard).then_some(object.hazard_pain),
                        )
                    })
                    .ok_or(ScaffoldContractError::InvalidId)?;
                if !target_is_live {
                    return self.finish_action(
                        *command,
                        false,
                        Some(ReferenceActionFailure::MissingAffordance),
                        physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.02)?,
                        OutcomeProfile::missing_affordance(),
                        Vec::new(),
                    );
                }
                let profile = if in_reach {
                    hazard_pain.map_or_else(OutcomeProfile::inspect, OutcomeProfile::hazard)
                } else {
                    OutcomeProfile::inspect()
                };
                let contact = if in_reach {
                    PhysicalContactKind::Touch
                } else {
                    PhysicalContactKind::None
                };
                let touched = if in_reach { vec![target] } else { Vec::new() };
                let result = self.finish_action(
                    *command,
                    true,
                    None,
                    physical(contact, Some(target), Vec3f::ZERO, 0.02)?,
                    profile,
                    touched,
                )?;
                if in_reach {
                    self.reveal_inspection_panel(target, command.organism_id);
                }
                Ok(result)
            }
            HeadlessAction::Eat => self.execute_eat(*command),
            HeadlessAction::Move => {
                self.execute_move_cached(*command, agent_id, MoveIntent::Absolute, motor_cache)
            }
            HeadlessAction::Approach => {
                self.execute_move_cached(*command, agent_id, MoveIntent::Approach, motor_cache)
            }
            HeadlessAction::Flee => {
                self.execute_move_cached(*command, agent_id, MoveIntent::Flee, motor_cache)
            }
            HeadlessAction::Grab => self.execute_grab(*command, agent_id),
            HeadlessAction::Play => self.execute_play(*command, agent_id),
            HeadlessAction::Vocalize => {
                let token = self.emit_vocalization_token(command.organism_id)?;
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, Some(token), Vec3f::ZERO, 0.02)?,
                    OutcomeProfile::vocalize(),
                    vec![token],
                )
            }
        }
    }

    fn execute_play(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        if let Some(preparation) = self.prepare_hands_on(command, agent_id, target, false)? {
            return Ok(preparation);
        }
        let agent = self
            .objects
            .get(&agent_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let toy = self
            .objects
            .get(&target.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let effector = self
            .organism_registry
            .get(command.organism_id)
            .is_none_or(|record| {
                record
                    .embodiment()
                    .effector_gain(EffectorCapability::Manipulation)
                    > 0.0
            });
        // The existing activation motor pushes a peer or operates a toy.
        // An untargeted step, mere proximity or player touch cannot push.
        if let Some(peer) = toy.organism_id {
            let actor = command.organism_id;
            if !effector
                || command.intensity.raw() <= 0.0
                || actor == peer
                || toy.consumed
                || !self.physical_contact_reachable(agent.position, toy.position)
                || [actor, peer].iter().any(|id| {
                    self.organism_registry
                        .get(*id)
                        .is_none_or(|r| !r.lifecycle().is_alive())
                })
            {
                return self.invalid_target(command, Some(target));
            }
            let attempted = self
                .peer_pushes
                .get(&actor.raw())
                .is_some_and(|p| p.target == peer && p.attempted);
            let mut profile = OutcomeProfile::grab();
            profile.body_event.social_contact = peer_touch_dose(true);
            let result = self.finish_action(
                command,
                true,
                None,
                physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
                profile,
                vec![target],
            )?;
            self.peer_pushes.insert(
                actor.raw(),
                PeerPush {
                    target: peer,
                    tick: self.tick,
                    attempted,
                },
            );
            return Ok(result);
        }
        if !effector
            || toy.consumed
            || !matches!(
                toy.kind,
                WorldObjectKind::Ball | WorldObjectKind::ActivityToy
            )
            || toy.carried_by.is_some_and(|id| id != command.organism_id)
            || !self.physical_contact_reachable(agent.position, toy.position)
        {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.06)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            );
        }
        // A voluntary physical activation. Stimulation is a measured event;
        // the inherited emitter/receptor/value circuit determines its effect.
        let mut profile = OutcomeProfile::grab();
        profile.body_event.play_stimulation = command.intensity.raw();
        self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
            profile,
            vec![target],
        )
    }

    fn grasp_target_is_reachable(
        &self,
        organism_id: OrganismId,
        agent_id: WorldEntityId,
        target: WorldEntityId,
    ) -> bool {
        let Some(agent) = self.objects.get(&agent_id.raw()) else {
            return false;
        };
        let agent_position = agent.position;
        let agent_is_live = !agent.consumed
            && self
                .organism_registry
                .get(organism_id)
                .is_none_or(|record| record.lifecycle().is_alive());
        let Some(object) = self.objects.get(&target.raw()) else {
            return false;
        };
        let target_position = object.position;
        let target_kind = object.kind;
        let target_organism = object.organism_id;
        let target_carried_by = object.carried_by;
        let target_consumed = object.consumed;
        let has_manipulation_effector =
            self.organism_registry
                .get(organism_id)
                .is_none_or(|record| {
                    record
                        .embodiment()
                        .effector_gain(EffectorCapability::Manipulation)
                        > 0.0
                });
        let target_is_live = !target_consumed
            && target_organism.is_none_or(|organism_id| {
                self.organism_registry
                    .get(organism_id)
                    .is_none_or(|record| record.lifecycle().is_alive())
            });
        let target_is_mobile = matches!(
            target_kind,
            WorldObjectKind::Food
                | WorldObjectKind::Hazard
                | WorldObjectKind::Token
                | WorldObjectKind::Ball
        );
        let target_is_self = target == agent_id || target_organism == Some(organism_id);
        let owned_by_other = target_carried_by.is_some_and(|owner| owner != organism_id);
        let grip = Self::carry_grip(agent.position, agent.body_yaw);
        let within_reach = self.physical_contact_reachable(agent_position, target_position)
            && (target_carried_by == Some(organism_id)
                || (self.solid_segment_clear(agent_position, grip)
                    && self.solid_segment_clear(target_position, grip)));
        agent_is_live
            && has_manipulation_effector
            && target_is_live
            && target_is_mobile
            && !target_is_self
            && !owned_by_other
            && self.player_held_object() != Some(target)
            && within_reach
    }

    /// Read-only world admission for acquiring a currently unheld object.
    pub fn can_acquire_with_grab(&self, organism: OrganismId, target: WorldEntityId) -> bool {
        self.entity(target).is_some_and(|o| o.carried_by.is_none())
            && self
                .agent_entity_id(organism)
                .is_ok_and(|body| self.grab_target_is_legal(organism, body, target))
    }

    fn grab_target_is_legal(
        &self,
        organism_id: OrganismId,
        agent_id: WorldEntityId,
        target: WorldEntityId,
    ) -> bool {
        self.grasp_target_is_reachable(organism_id, agent_id, target)
            // Corrupt extra possession must not prevent detaching this exact
            // legacy hold. Capacity constrains acquisition, not release.
            && (self.objects[&target.raw()].carried_by == Some(organism_id)
                || self.activity_grip_available(organism_id, target))
    }

    /// Read-only eligibility for opt-in offline safe-food supervision. This
    /// authorizes a real Eat preparation/meal opportunity, never consumption.
    /// Perception and production decoder masks must still ground the label.
    pub fn safe_food_eat_is_available(
        &self,
        organism_id: OrganismId,
        target: WorldEntityId,
    ) -> bool {
        let Some(food) = self.objects.get(&target.raw()) else {
            return false;
        };
        let Ok(agent) = self.agent_entity_id(organism_id) else {
            return false;
        };
        let Some(record) = self.organism_registry.get(organism_id) else {
            return false;
        };
        food.kind == WorldObjectKind::Food
            && !food.consumed
            && food.nutrition.is_finite()
            && food.nutrition > 0.0
            && food.hazard_pain == 0.0
            && self.player_held_object() != Some(target)
            && record.lifecycle().is_alive()
            && record
                .embodiment()
                .effector_gain(EffectorCapability::Ingestion)
                > 0.0
            && self.grasp_target_is_reachable(organism_id, agent, target)
            && self.activity_grip_available(organism_id, target)
            && food.carried_by.is_none_or(|owner| owner == organism_id)
    }

    fn eat_can_pick_up(&self, organism_id: OrganismId, target: WorldEntityId) -> bool {
        let Some(food) = self.objects.get(&target.raw()) else {
            return false;
        };
        let Ok(agent_id) = self.agent_entity_id(organism_id) else {
            return false;
        };
        food.kind == WorldObjectKind::Food
            && food.carried_by.is_none()
            && self.player_held_object() != Some(target)
            && self.grasp_target_is_reachable(organism_id, agent_id, target)
            && self.activity_grip_available(organism_id, target)
    }

    fn execute_grab(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        let target_carried_by = self.objects[&target.raw()].carried_by;
        let previous_position = self.objects[&target.raw()].position;
        if !self.grab_target_is_legal(command.organism_id, agent_id, target) {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.06)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            );
        }
        if target_carried_by != Some(command.organism_id) {
            let held = self
                .objects
                .values()
                .find(|object| !object.consumed && object.carried_by == Some(command.organism_id))
                .map(|object| object.id);
            let placement = if let Some(held) = held {
                let Some(position) = self.hand_placement(command.organism_id, held, Some(target))
                else {
                    return self.finish_action(
                        command,
                        false,
                        Some(ReferenceActionFailure::MissingAffordance),
                        physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.06)?,
                        OutcomeProfile::missing_affordance(),
                        Vec::new(),
                    );
                };
                Some((held, position))
            } else {
                None
            };
            return self.commit_hand_transition(command, agent_id, target, placement, true);
        }
        // Same-target legacy Grab is still release, never a swap. Construct
        // the receipt before detaching so a contract error preserves the hold.
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
            OutcomeProfile::grab(),
            vec![target],
        )?;
        let object = self
            .objects
            .get_mut(&target.raw())
            .expect("validated held target exists");
        object.carried_by = None;
        object.activity_hold = false;
        result.grip_transfers.push(GripTransfer {
            object: target,
            previous_owner: target_carried_by,
            new_owner: None,
            previous_position,
            new_position: previous_position,
            kind: GripTransferKind::Released,
        });
        Ok(result)
    }

    fn emit_vocalization_token(
        &mut self,
        organism_id: OrganismId,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        let position = self.agent_for(organism_id)?.position;
        let label = format!("voice-token-{}", organism_id.raw());
        let token_id = VOCAL_TOKEN_ID_BASE.saturating_add((organism_id.raw() % 10_000) as u32);
        if let Some(existing) = self.labels.get(&label).copied() {
            if let Some(object) = self.objects.get_mut(&existing.raw()) {
                object.position = position;
                object.token_id = Some(token_id);
                object.consumed = false;
            }
            return Ok(existing);
        }
        self.insert_object(SpawnSpec {
            label: &label,
            kind: WorldObjectKind::Token,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: Some(token_id),
            social_affinity: 0.0,
            teacher_channel: None,
        })
    }

    fn execute_eat(
        &mut self,
        command: ActionCommand,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        let Some(target_position) = self
            .objects
            .get(&target.raw())
            .map(|object| object.position)
        else {
            return self.invalid_target(command, Some(target));
        };
        let agent = self.agent_for(command.organism_id)?;
        if !self.physical_contact_reachable(agent.position, target_position) {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.04)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            );
        }
        let agent_id = self.agent_entity_id(command.organism_id)?;
        if self.objects[&target.raw()].kind == WorldObjectKind::Food {
            if let Some(preparation) = self.prepare_hands_on(command, agent_id, target, true)? {
                return Ok(preparation);
            }
        }
        // Non-food attempts retain their ordinary reachable contact and hazard
        // consequences, without acquiring or releasing any possession.
        let Some(object) = self.objects.get(&target.raw()) else {
            return self.invalid_target(command, Some(target));
        };
        if object.kind != WorldObjectKind::Food
            || object.consumed
            || object.carried_by != Some(command.organism_id)
        {
            let consumed = object.consumed;
            let kind = object.kind;
            let hazard_pain = object.hazard_pain;
            let touched = (!consumed).then_some(target).into_iter().collect();
            let profile = if kind == WorldObjectKind::Hazard && !consumed {
                OutcomeProfile::hazard(hazard_pain)
            } else {
                OutcomeProfile::missing_affordance()
            };
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(
                    if consumed {
                        PhysicalContactKind::None
                    } else {
                        PhysicalContactKind::Touch
                    },
                    Some(target),
                    Vec3f::ZERO,
                    0.04,
                )?,
                profile,
                touched,
            );
        }
        let (fraction, finished) = self
            .island_bite(command.organism_id, target)
            .unwrap_or((1., true));
        let object = self
            .objects
            .get_mut(&target.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let nutrition = object.nutrition;
        let pain = object.hazard_pain;
        let repair = object.ingested_repair_v1;
        let taste = object.grounded_physical.chemical[2];
        if finished {
            object.consumed = true;
            object.carried_by = None;
            object.activity_hold = false;
        }
        self.ingestion_observations.insert(
            command.organism_id.raw(),
            IngestionObservation {
                ingested_at: self.tick,
                taste,
            },
        );
        if finished {
            self.ecology.record_consumed(target, self.tick);
            self.rebuild_ecology_metrics();
        }
        let mut profile = OutcomeProfile::food(nutrition * fraction, pain * fraction);
        profile.body_event.ingested_repair_v1 = repair * fraction;
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(
                PhysicalContactKind::Consumed,
                Some(target),
                Vec3f::ZERO,
                0.03,
            )?,
            profile,
            vec![target],
        )?;
        if finished {
            result.grip_transfers.push(GripTransfer {
                object: target,
                previous_owner: Some(command.organism_id),
                new_owner: None,
                previous_position: target_position,
                new_position: target_position,
                kind: GripTransferKind::Consumed,
            });
        }
        Ok(result)
    }

    fn execute_move_cached(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
        intent: MoveIntent,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.execute_move_with_interval_cached(command, agent_id, intent, None, motor_cache)
    }

    fn execute_move_with_interval(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
        intent: MoveIntent,
        translation: Option<&mut awake_translation::AwakeTranslationState>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.execute_move_with_interval_cached(command, agent_id, intent, translation, None)
    }

    fn execute_move_with_interval_cached(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
        intent: MoveIntent,
        mut translation: Option<&mut awake_translation::AwakeTranslationState>,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        if self.player_held_object() == Some(agent_id) {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::Blocked),
                physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::blocked(),
                vec![],
            );
        }
        let start = self
            .objects
            .get(&agent_id.raw())
            .expect("agent exists")
            .position;
        if command
            .target_entity
            .is_some_and(|target| !self.objects.contains_key(&target.raw()))
        {
            return self.invalid_target(command, command.target_entity);
        }
        let mut observed_goal = None;
        let max_step = MOVE_STEP * command.intensity.raw();
        let mut planned_time = awake_translation::PlannedTranslationTime::full(max_step);
        let destination = match intent {
            MoveIntent::Forward => {
                let yaw = self
                    .objects
                    .get(&agent_id.raw())
                    .expect("agent exists")
                    .body_yaw;
                Some(add(
                    start,
                    Vec3f::new(yaw.cos() * max_step, 0.0, yaw.sin() * max_step),
                ))
            }
            MoveIntent::Absolute if command.target_position.is_some() => {
                command.target_position.map(|target| {
                    planned_time = awake_translation::PlannedTranslationTime::toward(
                        subtract(target, start),
                        max_step,
                    );
                    step_toward(start, target, max_step)
                })
            }
            MoveIntent::Absolute | MoveIntent::Approach => {
                let Some(target) = command.target_entity else {
                    return self.invalid_target(command, None);
                };
                if let Some(relative) =
                    self.visible_motion_target_cached(command.organism_id, target, motor_cache)?
                {
                    observed_goal = Some((target, relative));
                    planned_time =
                        awake_translation::PlannedTranslationTime::toward(relative, max_step);
                    Some(step_toward(start, add(start, relative), max_step))
                } else if let Some(remembered) = command.target_position {
                    // A creature-supplied remembered point permits a straight
                    // movement only. It cannot authorize a local detour.
                    planned_time = awake_translation::PlannedTranslationTime::toward(
                        subtract(remembered, start),
                        max_step,
                    );
                    Some(step_toward(start, remembered, max_step))
                } else {
                    return self.blocked_local_move(command);
                }
            }
            MoveIntent::Flee => {
                let observed = match command.target_entity {
                    Some(target) => {
                        self.visible_motion_target_cached(command.organism_id, target, motor_cache)?
                    }
                    None => None,
                };
                observed
                    .map(|relative| add(start, relative))
                    .or(command.target_position)
                    .map(|target| step_away(start, target, max_step))
            }
        };
        let Some(mut destination) = destination else {
            return self.invalid_target(command, command.target_entity);
        };
        destination.validate()?;
        let mut detour = false;
        if let Some((target, relative)) = observed_goal {
            let Some((selected, diverted)) = self.steer_visible_step_cached(
                command.organism_id,
                target,
                relative,
                destination,
                max_step,
                planned_time.duration,
                motor_cache,
            )?
            else {
                return self.blocked_local_move(command);
            };
            destination = selected;
            detour = diverted;
        }
        // Select a local bearing before imposing the actuator limit. Keep exact
        // aligned endpoints (including short arrivals and perpendicular escapes).
        let initial_yaw = self.objects[&agent_id.raw()].body_yaw;
        let delta = subtract(destination, start);
        let planar = delta.x.hypot(delta.z);
        // A chosen retreat can start with a backward step while still in contact.
        let recoil = intent == MoveIntent::Flee
            && command
                .target_entity
                .and_then(|id| self.objects.get(&id.raw()))
                .is_some_and(|object| {
                    !object.consumed && distance(start, object.position) <= object.radius
                });
        let error = if recoil || matches!(intent, MoveIntent::Forward) || planar <= f32::EPSILON {
            0.0
        } else {
            signed_turn(initial_yaw, delta.z.atan2(delta.x))
        };
        let taper = ((90.0 - error.to_degrees().abs()) / 60.0).clamp(0.0, 1.0);
        let turn = error.clamp(-BODY_TURN_STEP, BODY_TURN_STEP);
        let yaw = if turn == 0. {
            initial_yaw
        } else {
            signed_turn(0., initial_yaw + turn)
        };
        let max_step = max_step * taper;
        if turn != error {
            let toward = match intent {
                MoveIntent::Approach | MoveIntent::Absolute => observed_goal
                    .map(|(_, v)| v)
                    .or_else(|| command.target_position.map(|v| subtract(v, start))),
                _ => None,
            };
            planned_time = toward.map_or_else(
                || awake_translation::PlannedTranslationTime::full(max_step),
                |relative| awake_translation::PlannedTranslationTime::toward(relative, max_step),
            );
            let ratio = if self.terrain.is_some() {
                1.0
            } else {
                planar / distance(Vec3f::ZERO, delta)
            };
            let travel = max_step * planned_time.duration;
            let horizontal = travel * ratio;
            destination = add(
                start,
                Vec3f::new(
                    yaw.cos() * horizontal,
                    if self.terrain.is_some() {
                        0.0
                    } else {
                        travel * delta.y / distance(Vec3f::ZERO, delta)
                    },
                    yaw.sin() * horizontal,
                ),
            );
        }
        if let Some(state) = translation.as_deref_mut() {
            state.set_planned_time(planned_time, max_step);
        }
        // If the selected detour is clear but our current tangent isn't,
        // plant the feet and turn. Never search for a second route.
        if turn != 0.0
            && (destination == start
                || (detour
                    && turn != error
                    && (self.terrain.as_ref().is_some_and(|terrain| {
                        terrain.resolve_move(start, destination).is_none()
                    }) || self
                        .first_motion_blocker_cached(start, destination, motor_cache)
                        .is_some())))
        {
            if !self.carried_pose_reachable_cached(command.organism_id, start, yaw, motor_cache) {
                return self.blocked_local_move(command);
            }
            if let Some(state) = translation.as_deref_mut() {
                state.set_planned_time(awake_translation::PlannedTranslationTime::full(0.), 0.);
            }
            self.objects.get_mut(&agent_id.raw()).unwrap().body_yaw = yaw;
            self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
            return self.finish_action(
                command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.01)?,
                OutcomeProfile::look(),
                Vec::new(),
            );
        }
        // Bound coordinate rounding before terrain's own swept legality checks.
        // Recheck the resolved endpoint below before body/contact/carry checks.
        let Some(bounded) =
            self.bounded_translation_endpoint(start, destination, max_step, planned_time.duration)
        else {
            return self.blocked_local_move(command);
        };
        destination = bounded;
        if let Some(terrain) = self.terrain.as_ref() {
            let Some(grounded) = terrain.resolve_move(start, destination) else {
                return self.finish_action(
                    command,
                    false,
                    Some(ReferenceActionFailure::Blocked),
                    physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.08)?,
                    OutcomeProfile::blocked(),
                    vec![],
                );
            };
            destination = grounded;
        }
        let Some(bounded) =
            self.bounded_translation_endpoint(start, destination, max_step, planned_time.duration)
        else {
            return self.blocked_local_move(command);
        };
        destination = bounded;
        if let Some(blocker) = self.first_motion_blocker_cached(start, destination, motor_cache) {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::Blocked),
                physical(
                    PhysicalContactKind::Blocked,
                    Some(blocker),
                    Vec3f::ZERO,
                    0.08,
                )?,
                OutcomeProfile::blocked(),
                vec![blocker],
            );
        }

        let contact_plan = match translation.as_ref() {
            Some(state) => {
                state.swept_contact_plan(self, &command, agent_id, start, destination)?
            }
            None => None,
        };
        if let Some(plan) = &contact_plan {
            // From this point onward, even a fail-closed terrain/carry return
            // is candidate intervention, not the ordinary selected execution.
            if let Some(state) = translation.as_deref_mut() {
                state.mark_voluntary_execution_altered();
            }
            if let Some(terrain) = &self.terrain {
                // Never place a clipped swept contact above/below the actual
                // ground. Until the path is grounded exactly, reject this
                // staged move rather than invent an intermediate surface.
                if terrain
                    .resolve_move(start, plan.position)
                    .is_none_or(|grounded| distance(grounded, plan.position) > 1e-5)
                {
                    return self.blocked_local_move(command);
                }
            }
            destination = plan.position;
        }
        // The dose and the reflex now use the same real grounded trajectory.
        // Ordinary movement adopts this physical law too; no neural action is added.
        let grounded_hazards = self.grounded_hazard_contacts_cached(
            command.organism_id,
            start,
            destination,
            motor_cache,
        )?;
        let mut touched = self
            .objects
            .iter()
            .filter(|(id, object)| {
                **id != agent_id.raw()
                    && !object.consumed
                    && (if object.kind == WorldObjectKind::Hazard {
                        match &grounded_hazards {
                            Some(contacts) => contacts.contains(&object.id),
                            None => {
                                distance(object.position, destination) <= object.radius
                                    || distance(
                                        object.position,
                                        closest_point_on_segment(
                                            object.position,
                                            start,
                                            destination,
                                        ),
                                    ) <= object.radius
                            }
                        }
                    } else {
                        (object.position.x - destination.x).abs() <= object.radius
                            && (object.position.z - destination.z).abs() <= object.radius
                            && (object.position.y - destination.y).abs() <= object.radius
                            && distance(object.position, destination) <= object.radius
                    })
            })
            .map(|(id, _)| WorldEntityId(*id))
            .collect::<Vec<_>>();
        if let Some(plan) = &contact_plan {
            for id in &plan.sources {
                if !touched.contains(id) {
                    touched.push(*id);
                }
            }
            touched.sort_unstable_by_key(|id| id.raw());
        }
        // Prefer endpoint contacts, matching body-contact proximity. Keep the
        // nearest swept-only contact as a fallback and entity-ID ties stable.
        let hazard = touched
            .iter()
            .filter_map(|id| {
                self.objects
                    .get(&id.raw())
                    .filter(|object| object.kind == WorldObjectKind::Hazard)
                    .map(|object| {
                        let separation = distance(object.position, destination);
                        let endpoint_contact = separation <= object.radius;
                        (*id, object.hazard_pain, !endpoint_contact, separation)
                    })
            })
            .min_by(|left, right| {
                left.2
                    .cmp(&right.2)
                    .then_with(|| left.3.total_cmp(&right.3))
                    .then_with(|| left.0.raw().cmp(&right.0.raw()))
            })
            .map(|(id, pain, _, _)| (id, pain));
        let displacement = subtract(destination, start);
        if !self.carried_pose_reachable_cached(command.organism_id, destination, yaw, motor_cache) {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::Blocked),
                physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.08)?,
                OutcomeProfile::blocked(),
                Vec::new(),
            );
        }
        if let Some(agent) = self.objects.get_mut(&agent_id.raw()) {
            agent.position = destination;
            agent.body_yaw = yaw;
        }
        self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
        self.commit_local_steering(
            command.organism_id,
            observed_goal,
            displacement,
            detour && taper == 1.0,
        )?;
        let zone_hazard = self
            .ecology
            .zone_at(destination)
            .map_or(0.0, |zone| zone.hazard_pressure);
        let agent_contact = touched.iter().find(|id| {
            self.objects
                .get(&id.raw())
                .is_some_and(|object| object.kind == WorldObjectKind::Agent)
        });
        let (profile, contact, target) = if let Some((hazard_id, pain)) = hazard {
            (
                OutcomeProfile::hazard(pain),
                PhysicalContactKind::Collision,
                Some(hazard_id),
            )
        } else if zone_hazard > 0.0 {
            (
                OutcomeProfile::hazard(zone_hazard),
                PhysicalContactKind::Moved,
                command.target_entity,
            )
        } else if matches!(intent, MoveIntent::Absolute) && agent_contact.is_some() {
            (
                OutcomeProfile::movement(),
                PhysicalContactKind::Collision,
                agent_contact.copied(),
            )
        } else {
            (
                OutcomeProfile::movement(),
                PhysicalContactKind::Moved,
                command.target_entity,
            )
        };
        // Peer exposure is measured once at the biology boundary, independently
        // of static affinity and how many motor channels report the same touch.
        // The swept-contact path allocates the elapsed fraction separately.
        let effort = max_step / MOVE_STEP
            * if contact_plan.is_some() {
                1.0
            } else {
                planned_time.duration
            };
        let mut profile = profile;
        profile.energy *= effort;
        profile.body_event.energy *= effort;
        profile.homeostatic_delta.drives.brain_atp *= effort;
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(contact, target, displacement, 0.08 * effort)?,
            profile,
            touched,
        )?;
        if let (Some(state), Some(plan)) = (translation, contact_plan) {
            state.finish_swept_contact(self, &command, agent_id, &mut result, plan)?;
        }
        Ok(result)
    }

    fn finish_action(
        &mut self,
        command: ActionCommand,
        succeeded: bool,
        failure: Option<ReferenceActionFailure>,
        physical: PhysicalActionOutcome,
        profile: OutcomeProfile,
        touched_entities: Vec<WorldEntityId>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let execution = if succeeded {
            ReferenceActionExecution::succeeded(physical)?
        } else {
            ReferenceActionExecution::failed(
                failure.unwrap_or(ReferenceActionFailure::ActionRejected),
                physical,
            )?
        };
        let mut observation = ReferenceOutcomeObservation::new(
            succeeded,
            profile.homeostatic_delta,
            SignedValence::ZERO,
            NormalizedScalar::new(profile.frustration)?,
            NormalizedScalar::new(profile.pain)?,
            SignedValence::new(profile.energy)?,
            NormalizedScalar::new(profile.prediction_error)?,
        )?;
        observation.contradiction_observed = profile.contradiction || !succeeded;
        let result = HeadlessActionResult {
            command,
            phase: if succeeded {
                ActionPhase::Completed
            } else {
                ActionPhase::Attempt
            },
            execution,
            observation,
            body_event: profile.body_event,
            touched_entities,
            grip_transfers: Vec::new(),
            emitted_utterance: None,
        };
        self.commit_current_interval_velocity(command.organism_id, physical.displacement)?;
        Ok(result)
    }

    fn require_target(
        &self,
        command: &ActionCommand,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        let Some(target) = command.target_entity else {
            return Err(ScaffoldContractError::InvalidId);
        };
        if self.objects.contains_key(&target.raw()) {
            Ok(target)
        } else {
            Err(ScaffoldContractError::InvalidId)
        }
    }

    fn invalid_target(
        &mut self,
        command: ActionCommand,
        target: Option<WorldEntityId>,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::ActionRejected),
            physical(PhysicalContactKind::None, target, Vec3f::ZERO, 0.03)?,
            OutcomeProfile::invalid_target(),
            Vec::new(),
        )
    }

    fn commit_current_interval_velocity(
        &mut self,
        organism_id: OrganismId,
        displacement: Vec3f,
    ) -> Result<(), ScaffoldContractError> {
        let agent_id = self.agent_entity_id(organism_id)?;
        self.objects
            .get_mut(&agent_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?
            .grounded_physical
            .velocity = displacement;
        // Single-action and joint boundaries then commit actual held-object
        // displacement. Clear stale motion even for direct neural vocalization.
        for object in self.objects.values_mut() {
            if object.carried_by == Some(organism_id) {
                object.grounded_physical.velocity = Vec3f::ZERO;
            }
        }
        Ok(())
    }

    fn agent_entity_id(
        &self,
        organism_id: OrganismId,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        self.objects
            .iter()
            .find_map(|(id, object)| {
                (object.organism_id == Some(organism_id)).then_some(WorldEntityId(*id))
            })
            .ok_or(ScaffoldContractError::InvalidId)
    }

    fn agent_for(&self, organism_id: OrganismId) -> Result<&WorldObject, ScaffoldContractError> {
        let id = self.agent_entity_id(organism_id)?;
        self.objects
            .get(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)
    }

    fn indexed_agent_for(
        &self,
        organism_id: OrganismId,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<&WorldObject, ScaffoldContractError> {
        self.validate_perception_batch_index(index)?;
        let entity = index
            .organism_entities
            .get(&organism_id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.objects
            .get(entity)
            .ok_or(ScaffoldContractError::InvalidId)
    }

    fn validate_perception_batch_index(
        &self,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<(), ScaffoldContractError> {
        if index.world_seed != self.seed
            || index.world_tick != self.tick
            || index.object_count != self.objects.len()
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Ok(())
    }

    fn indexed_nearby_objects<'a>(
        &'a self,
        observer: &WorldObject,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<Vec<&'a WorldObject>, ScaffoldContractError> {
        self.validate_perception_batch_index(index)?;
        let (cell_x, cell_y, cell_z) = perception_cell(observer.position);
        let mut nearby = Vec::new();
        for x in cell_x.saturating_sub(1)..=cell_x.saturating_add(1) {
            for y in cell_y.saturating_sub(1)..=cell_y.saturating_add(1) {
                for z in cell_z.saturating_sub(1)..=cell_z.saturating_add(1) {
                    if let Some(ids) = index.cells.get(&(x, y, z)) {
                        for id in ids {
                            nearby.push(
                                self.objects
                                    .get(id)
                                    .ok_or(ScaffoldContractError::InvalidPerceptionFrame)?,
                            );
                        }
                    }
                }
            }
        }
        Ok(nearby)
    }

    /// Complete physical odor/contact candidates from this immutable batch.
    /// None selects the canonical full scan when the query is unsafe or costly.
    fn indexed_nonvisual_objects<'a>(
        &'a self,
        observer: &WorldObject,
        index: &HeadlessPerceptionBatchIndex,
    ) -> Result<Option<Vec<&'a WorldObject>>, ScaffoldContractError> {
        self.validate_perception_batch_index(index)?;
        if index.object_count <= NONVISUAL_SMALL_WORLD_OBJECTS || index.nonvisual_requires_full_scan
        {
            return Ok(None);
        }
        let candidate_limit = index
            .object_count
            .div_ceil(NONVISUAL_CANDIDATE_DENSITY_DIVISOR);
        // The observer cell is inside any successful query bounds: the
        // bounds include its center with at least HEADLESS_CONTACT_RADIUS.
        // A dense own cell therefore proves the unchanged occupancy fallback
        // before trigonometry, bounds construction, or empty-cell probes.
        if index
            .cells
            .get(&perception_cell(observer.position))
            .is_some_and(|cell| cell.len() >= candidate_limit)
        {
            return Ok(None);
        }
        let yaw = observer.body_yaw + observer.head_yaw;
        let lateral = Vec3f::new(-yaw.sin() * 0.25, 0.0, yaw.cos() * 0.25);
        let samples = [
            add(observer.position, lateral),
            subtract(observer.position, lateral),
        ];
        let Some(NonvisualCellBounds {
            minimum,
            maximum,
            cell_count,
        }) = nonvisual_cell_bounds(observer.position, samples, index.max_contact_radius)
        else {
            return Ok(None);
        };
        // Avoid probing more empty cells than the canonical scan has objects.
        if cell_count > MAX_NONVISUAL_QUERY_CELLS || cell_count > index.object_count as u64 {
            return Ok(None);
        }
        let mut ids = Vec::new();
        for x in minimum.0..=maximum.0 {
            for y in minimum.1..=maximum.1 {
                for z in minimum.2..=maximum.2 {
                    if let Some(cell) = index.cells.get(&(x, y, z)) {
                        // Check occupancy before copying IDs, sorting, or resolving
                        // objects. Self/consumed IDs conservatively count too.
                        if cell.len() >= candidate_limit.saturating_sub(ids.len()) {
                            return Ok(None);
                        }
                        ids.extend_from_slice(cell);
                    }
                }
            }
        }
        // Restored carried poses need not be near their owner. Possession is
        // physical contact even when no smell/radius bound reaches the center.
        if let Some(carried) = observer
            .organism_id
            .and_then(|owner| index.carried_entities.get(&owner.raw()))
        {
            // Duplicate spatial/ownership IDs may select an earlier safe scan.
            if carried.len() >= candidate_limit.saturating_sub(ids.len()) {
                return Ok(None);
            }
            ids.extend_from_slice(carried);
        }
        // Match the canonical BTreeMap order before floating-point addition.
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .map(|id| {
                self.objects
                    .get(&id)
                    .ok_or(ScaffoldContractError::InvalidPerceptionFrame)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    fn visible_entities_from_objects<'a>(
        observer: &WorldObject,
        objects: impl Iterator<Item = &'a WorldObject>,
    ) -> Vec<VisibleWorldEntity> {
        let mut visible = objects
            .filter(|object| object.id != observer.id && !object.consumed)
            .filter_map(|object| {
                let distance = distance(observer.position, object.position);
                (distance <= HEADLESS_VISION_RADIUS).then_some(VisibleWorldEntity {
                    id: object.id,
                    kind: object.kind,
                    relative_position: subtract(object.position, observer.position),
                    distance,
                    affordances: object.affordances(),
                })
            })
            .collect::<Vec<_>>();
        visible.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.raw().cmp(&b.id.raw()))
        });
        visible.truncate(MAX_VISIBLE_ENTITIES);
        visible
    }

    fn blocking_object_between(
        &self,
        start: Vec3f,
        end: Vec3f,
        ignored: Option<WorldEntityId>,
    ) -> Option<WorldEntityId> {
        self.objects.iter().find_map(|(id, object)| {
            (Some(object.id) != ignored && object.blocks_segment(start, end))
                .then_some(WorldEntityId(*id))
        })
    }

    /// Terrain owns the declared locomotion limits; worlds without a heightfield
    /// use the same default body envelope.
    fn locomotion_body_radius(&self) -> f32 {
        self.terrain
            .as_ref()
            .map_or(crate::LocomotionLimits::default().body_radius, |terrain| {
                terrain.limits().body_radius
            })
    }

    fn first_motion_blocker(&self, start: Vec3f, end: Vec3f) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(
            start,
            end,
            self.locomotion_body_radius(),
            None,
        )
    }

    fn first_motion_blocker_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(
            start,
            end,
            self.locomotion_body_radius(),
            motor_cache,
        )
    }

    /// Read-only route witness under the ordinary body and terrain envelope.
    pub fn route_segment_is_clear(&self, start: Vec3f, end: Vec3f) -> bool {
        start.validate().is_ok()
            && end.validate().is_ok()
            && self.first_motion_blocker(start, end).is_none()
            && self.terrain.as_ref().is_none_or(|terrain| {
                terrain
                    .surface()
                    .resolve_move_with(start, end, terrain.limits())
                    == Some(end)
            })
    }

    fn first_motion_blocker_with_radius(
        &self,
        start: Vec3f,
        end: Vec3f,
        body_radius: f32,
    ) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(start, end, body_radius, None)
    }

    fn first_motion_blocker_with_radius_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        body_radius: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Option<WorldEntityId> {
        if let Some(cache) = motor_cache {
            cache
                .obstacles
                .iter()
                .filter_map(|id| self.objects.get(id))
                .filter(|object| object.kind == WorldObjectKind::Obstacle && !object.consumed)
                .filter_map(|object| {
                    motion_sphere_entry(start, end, object.position, object.radius + body_radius)
                        .map(|entry| (entry, object.id))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
                .map(|(_, id)| id)
        } else {
            self.objects
                .values()
                .filter(|object| object.kind == WorldObjectKind::Obstacle && !object.consumed)
                .filter_map(|object| {
                    motion_sphere_entry(start, end, object.position, object.radius + body_radius)
                        .map(|entry| (entry, object.id))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
                .map(|(_, id)| id)
        }
    }

    /// Contact legality checks obstacle entities and terrain AABBs independently
    /// of gaze and opacity. Ground-level poses do not yet define effector height
    /// for height-field reach.
    fn physical_contact_reachable(&self, start: Vec3f, end: Vec3f) -> bool {
        self.physical_contact_reachable_cached(start, end, None)
    }

    fn physical_contact_reachable_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        distance(start, end) <= EAT_RADIUS
            && self.solid_segment_clear_for_cache(start, end, motor_cache)
    }

    fn solid_segment_clear(&self, start: Vec3f, end: Vec3f) -> bool {
        self.solid_segment_clear_from(start, end, None, self.objects.values())
    }

    fn solid_segment_clear_for_cache(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        if let Some(cache) = motor_cache {
            self.solid_segment_clear_from(
                start,
                end,
                None,
                cache.obstacles.iter().filter_map(|id| self.objects.get(id)),
            )
        } else {
            self.solid_segment_clear(start, end)
        }
    }

    // Touch occlusion uses actual geometry, not the broad action-reach
    // envelope: neighboring small tiles must not hide contacted surfaces.
    fn tactile_segment_clear_from<'a>(
        &self,
        start: Vec3f,
        end: Vec3f,
        ignored: Option<WorldEntityId>,
        mut obstacles: impl Iterator<Item = &'a WorldObject>,
    ) -> bool {
        if obstacles.any(|object| {
            Some(object.id) != ignored
                && object.kind == WorldObjectKind::Obstacle
                && !object.consumed
                && distance(
                    object.position,
                    closest_point_on_segment(object.position, start, end),
                ) <= object.radius
        }) {
            return false;
        }
        solid_segment_clear_among(
            start,
            end,
            ignored,
            std::iter::empty::<&WorldObject>(),
            self.terrain
                .iter()
                .flat_map(|terrain| terrain.surface().obstacles.iter()),
        )
    }

    fn solid_segment_clear_from<'a>(
        &self,
        start: Vec3f,
        end: Vec3f,
        ignored: Option<WorldEntityId>,
        obstacles: impl Iterator<Item = &'a WorldObject>,
    ) -> bool {
        solid_segment_clear_among(
            start,
            end,
            ignored,
            obstacles,
            self.terrain
                .iter()
                .flat_map(|terrain| terrain.surface().obstacles.iter()),
        )
    }

    /// Reuse the endpoint hazard scan for peer overlap, including stationary
    /// bodies. No contact list, relationship state, or extra bundle scan is built.
    /// Read the source and dose used by the ordinary stationary contact path.
    /// Unlike the sensory contact list, this uses each hazard's physical radius.
    pub fn hazard_contact_at_body(
        &self,
        organism: OrganismId,
    ) -> Result<Option<(WorldEntityId, f32)>, ScaffoldContractError> {
        let body = self.agent_for(organism)?;
        Ok(self.body_contacts_at(body.id, body.position).0)
    }

    fn body_contacts_at(
        &self,
        own_entity: WorldEntityId,
        position: Vec3f,
    ) -> (Option<(WorldEntityId, f32)>, bool) {
        self.body_contacts_at_cached(own_entity, position, None)
    }

    fn body_contacts_at_cached(
        &self,
        own_entity: WorldEntityId,
        position: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> (Option<(WorldEntityId, f32)>, bool) {
        let mut hazard: Option<(&WorldObject, f32)> = None;
        let mut peer_touch = false;
        fn consider_hazard<'a>(
            position: Vec3f,
            object: &'a WorldObject,
            hazard: &mut Option<(&'a WorldObject, f32)>,
        ) {
            let separation = distance(object.position, position);
            if separation <= object.radius
                && hazard.is_none_or(|(previous, previous_distance)| {
                    separation
                        .total_cmp(&previous_distance)
                        .then_with(|| object.id.raw().cmp(&previous.id.raw()))
                        .is_lt()
                })
            {
                *hazard = Some((object, separation));
            }
        }
        if let Some(cache) = motor_cache {
            for id in &cache.hazards {
                let Some(object) = self.objects.get(id) else {
                    continue;
                };
                if object.id == own_entity
                    || object.consumed
                    || object.kind != WorldObjectKind::Hazard
                {
                    continue;
                }
                consider_hazard(position, object, &mut hazard);
            }
            for id in &cache.agents {
                if peer_touch {
                    break;
                }
                let Some(object) = self.objects.get(id) else {
                    continue;
                };
                if object.id == own_entity
                    || object.consumed
                    || object.kind != WorldObjectKind::Agent
                {
                    continue;
                }
                peer_touch = distance(object.position, position)
                    <= object.radius.min(HEADLESS_CONTACT_RADIUS)
                    && object.organism_id.is_some_and(|id| {
                        self.organism_registry
                            .get(id)
                            .is_none_or(|record| record.lifecycle().is_alive())
                    })
                    && distance(position, object.position) <= EAT_RADIUS
                    && self.solid_segment_clear_from(
                        position,
                        object.position,
                        None,
                        cache
                            .obstacles
                            .iter()
                            .filter_map(|oid| self.objects.get(oid)),
                    );
            }
        } else {
            for object in self.objects.values() {
                if object.id == own_entity || object.consumed {
                    continue;
                }
                match object.kind {
                    WorldObjectKind::Hazard => consider_hazard(position, object, &mut hazard),
                    WorldObjectKind::Agent if !peer_touch => {
                        peer_touch = distance(object.position, position)
                            <= object.radius.min(HEADLESS_CONTACT_RADIUS)
                            && object.organism_id.is_some_and(|id| {
                                self.organism_registry
                                    .get(id)
                                    .is_none_or(|record| record.lifecycle().is_alive())
                            })
                            && self.physical_contact_reachable(position, object.position);
                    }
                    _ => {}
                }
            }
        }
        (
            hazard.map(|(object, _)| (object.id, object.hazard_pain)),
            peer_touch,
        )
    }

    pub fn advance_ecology(&mut self) -> EcologyStepReport {
        let mut report = EcologyStepReport {
            tick: self.tick,
            ..EcologyStepReport::default()
        };
        if self.ecology.zones.is_empty() && self.ecology.resources.is_empty() {
            self.rebuild_ecology_metrics();
            report.metrics = self.ecology.metrics();
            return report;
        }

        let resource_ids = self
            .ecology
            .resources
            .iter()
            .map(|resource| resource.object_id)
            .collect::<Vec<_>>();
        for object_id in resource_ids {
            if self.island_food(object_id).is_some() {
                continue;
            }
            let Some(object) = self.objects.get_mut(&object_id.raw()) else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let Some(resource) = self.ecology.resource_by_object_mut(object_id) else {
                continue;
            };
            if object.consumed {
                if let Some(consumed_at) = resource.consumed_at_tick {
                    let elapsed = self.tick.raw().saturating_sub(consumed_at.raw());
                    if elapsed >= resource.regrow_after_ticks as u64 {
                        object.consumed = false;
                        object.nutrition = resource.base_nutrition.clamp(0.0, 1.0);
                        resource.last_regrown_tick = Some(self.tick);
                        resource.consumed_at_tick = None;
                        resource.low_salience_marker = false;
                        report.regrown_entities.push(object_id);
                        self.ecology.metrics.resources_regrown =
                            self.ecology.metrics.resources_regrown.saturating_add(1);
                    }
                }
            } else if let Some(regrown_at) = resource.last_regrown_tick {
                let elapsed = self.tick.raw().saturating_sub(regrown_at.raw());
                if elapsed >= resource.decay_after_ticks as u64 {
                    resource.low_salience_marker = true;
                    report.cleanup_marked_entities.push(object_id);
                    self.ecology.metrics.cleanup_marked =
                        self.ecology.metrics.cleanup_marked.saturating_add(1);
                }
            }
        }

        self.spawn_ecology_resources(&mut report);
        self.rebuild_ecology_metrics();
        report.metrics = self.ecology.metrics();
        report
    }

    fn spawn_ecology_resources(&mut self, report: &mut EcologyStepReport) {
        let mut spawned_this_tick = 0_usize;
        let policies = self.ecology.spawn_policies.clone();
        for (policy_index, mut policy) in policies.into_iter().enumerate() {
            if spawned_this_tick >= self.ecology.config.max_spawn_per_tick {
                break;
            }
            if self.tick.raw() < policy.next_spawn_tick.raw() {
                continue;
            }
            let generated_prefix = format!("{}-", policy.label_prefix);
            let active_for_prefix = self
                .objects
                .values()
                .filter(|object| {
                    object.kind == WorldObjectKind::Food
                        && !object.consumed
                        && object
                            .label
                            .strip_prefix(&generated_prefix)
                            .is_some_and(|suffix| suffix.parse::<u32>().is_ok())
                })
                .count();
            if active_for_prefix >= policy.max_active
                || self.objects.len() >= self.ecology.config.max_world_objects
                || self.ecology.resources.len() >= self.ecology.config.max_resource_records
            {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                self.ecology.metrics.cap_rejections =
                    self.ecology.metrics.cap_rejections.saturating_add(1);
                continue;
            }
            let Some(zone) = self.ecology.zone(policy.zone_id).cloned() else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let label = format!("{}-{}", policy.label_prefix, policy.spawned_count);
            let mut position = deterministic_zone_position(&zone, policy.spawned_count);
            if let Some(terrain) = self.terrain.as_ref() {
                position.z = zone.center.z + position.y - zone.center.y;
                position.y = zone.center.y;
                // Keep a blocked sample from permanently starving this spawn policy.
                let safe = [1.0, 0.75, 0.5, 0.25, 0.0]
                    .into_iter()
                    .find_map(|fraction| {
                        let x = zone.center.x + (position.x - zone.center.x) * fraction;
                        let z = zone.center.z + (position.z - zone.center.z) * fraction;
                        terrain
                            .walkable(x, z)
                            .then_some(Vec3f::new(x, position.y, z))
                    });
                let Some(safe) = safe else {
                    report.cap_rejections = report.cap_rejections.saturating_add(1);
                    continue;
                };
                position = safe;
            }
            let Ok(id) = self.insert_object(SpawnSpec {
                label: &label,
                kind: WorldObjectKind::Food,
                organism_id: None,
                position,
                nutrition: policy.nutrition,
                hazard_pain: 0.0,
                token_id: None,
                social_affinity: 0.0,
                teacher_channel: None,
            }) else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let lifecycle = ResourceLifecycle {
                object_id: id,
                home_zone: policy.zone_id,
                base_nutrition: policy.nutrition.clamp(0.0, 1.0),
                regrow_after_ticks: policy.interval_ticks.max(1),
                decay_after_ticks: policy.interval_ticks.saturating_mul(3).max(1),
                consumed_at_tick: None,
                last_regrown_tick: Some(self.tick),
                low_salience_marker: false,
            };
            if self.ecology.add_resource(lifecycle).is_err() {
                if let Some(removed) = self.objects.remove(&id.raw()) {
                    self.labels.remove(&removed.label);
                }
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            }
            policy.spawned_count = policy.spawned_count.saturating_add(1);
            policy.next_spawn_tick =
                Tick::new(self.tick.raw().saturating_add(policy.interval_ticks as u64));
            if let Some(slot) = self.ecology.spawn_policies.get_mut(policy_index) {
                *slot = policy;
            }
            report.spawned_labels.push(label);
            spawned_this_tick += 1;
            self.ecology.metrics.resources_spawned =
                self.ecology.metrics.resources_spawned.saturating_add(1);
        }
    }

    fn active_food_count(&self) -> usize {
        self.objects
            .values()
            .filter(|object| object.kind == WorldObjectKind::Food && !object.consumed)
            .count()
    }

    fn active_hazard_count(&self) -> usize {
        self.objects
            .values()
            .filter(|object| object.kind == WorldObjectKind::Hazard && !object.consumed)
            .count()
    }

    fn rebuild_ecology_metrics(&mut self) {
        if self.player_hold.as_ref().is_some_and(|hold| {
            self.entity(hold.object_id)
                .is_none_or(|o| o.consumed || o.carried_by.is_some())
        }) {
            self.player_hold = None;
        }
        let object_kinds = self
            .objects
            .values()
            .filter(|object| matches!(object.kind, WorldObjectKind::Food | WorldObjectKind::Hazard))
            .map(|object| (object.kind == WorldObjectKind::Food, object.consumed));
        self.ecology.rebuild_metrics(object_kinds);
    }

    fn ambient_light_for_tick(&self) -> f32 {
        let phase = crate::ecology::cycle_phase(self.tick, self.ecology.config.cycle_length_ticks);
        if phase < 0.5 {
            0.85
        } else {
            0.35
        }
    }
}

fn write_world_object_signature(
    digest: &mut CanonicalDigestBuilder,
    object: &WorldObject,
) -> Result<(), ScaffoldContractError> {
    validate_persisted_object(object)?;
    digest.write_u64(object.id.raw());
    digest.write_utf8(&object.label);
    digest.write_u8(match object.kind {
        WorldObjectKind::Agent => 0,
        WorldObjectKind::Food => 1,
        WorldObjectKind::Hazard => 2,
        WorldObjectKind::Obstacle => 3,
        WorldObjectKind::Token => 4,
        WorldObjectKind::Ball => 5,
        WorldObjectKind::ActivityToy => 6,
        WorldObjectKind::PressurePlate => 7,
    });
    write_optional_u64(digest, object.organism_id.map(OrganismId::raw));
    write_vec3_bits(digest, object.position);
    write_f32_bits(digest, object.body_yaw);
    write_f32_bits(digest, object.head_yaw);
    write_f32_bits(digest, object.optical_opacity);
    write_f32_bits(digest, object.radius);
    write_f32_bits(digest, object.nutrition);
    write_f32_bits(digest, object.hazard_pain);
    write_optional_u32(digest, object.token_id);
    write_f32_bits(digest, object.social_affinity);
    match object.teacher_channel {
        Some(channel) => {
            digest.write_some();
            digest.write_u8(channel.raw());
        }
        None => digest.write_none(),
    }
    digest.write_bool(object.consumed);
    write_optional_u64(digest, object.carried_by.map(OrganismId::raw));
    digest.write_bool(object.activity_hold);
    match object.local_steering {
        Some(state) => {
            digest.write_some();
            digest.write_u64(state.target.raw());
            digest.write_u8(state.non_progress_steps);
            write_f32_bits(digest, state.best_observed_distance);
        }
        None => digest.write_none(),
    }

    let physical = object.grounded_physical;
    write_vec3_bits(digest, physical.velocity);
    for value in physical
        .color
        .into_iter()
        .chain(physical.material)
        .chain(physical.shape)
        .chain(physical.chemical)
    {
        write_f32_bits(digest, value);
    }
    write_f32_bits(digest, physical.surface_temperature);
    for value in physical.terrain {
        write_f32_bits(digest, value);
    }

    let tracking = object.tracking_provenance;
    digest.write_u16(tracking.schema_version);
    digest.write_u64(tracking.world_seed);
    digest.write_u32(tracking.zone_id);
    digest.write_u64(tracking.spawn_sequence);
    digest.write_u64(tracking.lineage_key);
    for word in object.tracking_key.0 {
        digest.write_u64(word);
    }
    if let Some(panel) = object.inspection_panel {
        panel.validate(object.kind, physical.material)?;
        digest.write_bytes(b"covered-inspection-panel-v1");
        for value in panel
            .covered_material
            .into_iter()
            .chain(panel.inner_material)
        {
            write_f32_bits(digest, value);
        }
        if let Some(reveal) = panel.reveal {
            digest.write_some();
            digest.write_u64(reveal.actor.raw());
            digest.write_u64(reveal.tick.raw());
        } else {
            digest.write_none();
        }
    }
    if object.ingested_repair_v1 != 0.0 {
        digest.write_bytes(b"food-repair-v1");
        write_f32_bits(digest, object.ingested_repair_v1);
    }
    Ok(())
}

fn write_f32_bits(digest: &mut CanonicalDigestBuilder, value: f32) {
    digest.write_u32(value.to_bits());
}

fn write_vec3_bits(digest: &mut CanonicalDigestBuilder, value: Vec3f) {
    write_f32_bits(digest, value.x);
    write_f32_bits(digest, value.y);
    write_f32_bits(digest, value.z);
}

fn write_optional_u32(digest: &mut CanonicalDigestBuilder, value: Option<u32>) {
    match value {
        Some(value) => {
            digest.write_some();
            digest.write_u32(value);
        }
        None => digest.write_none(),
    }
}

fn write_optional_u64(digest: &mut CanonicalDigestBuilder, value: Option<u64>) {
    match value {
        Some(value) => {
            digest.write_some();
            digest.write_u64(value);
        }
        None => digest.write_none(),
    }
}

fn grounded_identity_signature(object: &WorldObject) -> String {
    let physical = object.grounded_physical;
    let provenance = object.tracking_provenance;
    format!(
        concat!(
            "physical=",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6};{:.6},{:.6}|",
            "tracking={},{},{},{}"
        ),
        physical.velocity.x,
        physical.velocity.y,
        physical.velocity.z,
        physical.color[0],
        physical.color[1],
        physical.color[2],
        physical.material[0],
        physical.material[1],
        physical.material[2],
        physical.shape[0],
        physical.shape[1],
        physical.shape[2],
        physical.chemical[0],
        physical.chemical[1],
        physical.chemical[2],
        physical.surface_temperature,
        physical.terrain[0],
        physical.terrain[1],
        provenance.schema_version,
        provenance.zone_id,
        provenance.spawn_sequence,
        provenance.lineage_key,
    )
}

#[derive(Debug)]
pub struct HeadlessScenarioBuilder {
    world: HeadlessWorld,
    rng: DeterministicRng,
    error: Option<ScaffoldContractError>,
}

impl HeadlessScenarioBuilder {
    pub fn new(seed: u64) -> Self {
        Self {
            world: HeadlessWorld::new(seed),
            rng: DeterministicRng::new(seed),
            error: None,
        }
    }

    pub fn agent(mut self, label: &str, organism_id: OrganismId, position: Vec3f) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Agent,
            organism_id: Some(organism_id),
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn social_agent(
        mut self,
        label: &str,
        organism_id: OrganismId,
        position: Vec3f,
        affinity: f32,
    ) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Agent,
            organism_id: Some(organism_id),
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: affinity,
            teacher_channel: None,
        });
        self
    }

    pub fn food(mut self, label: &str, position: Vec3f, nutrition: f32) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            nutrition,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn hazard(mut self, label: &str, position: Vec3f, pain: f32) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: pain,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn obstacle(mut self, label: &str, position: Vec3f, radius: f32) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        if let Some(id) = self.world.entity_id(label) {
            if let Some(object) = self.world.objects.get_mut(&id.raw()) {
                object.radius = radius.max(0.1);
            }
        }
        self
    }

    pub fn toy(mut self, label: &str, position: Vec3f, movable: bool) -> Self {
        if self.error.is_none() {
            if let Err(error) = self.world.spawn_toy(label, position, movable) {
                self.error = Some(error);
            }
        }
        self
    }

    pub fn pressure_plate(mut self, label: &str, position: Vec3f, radius: f32) -> Self {
        if self.error.is_none() {
            if let Err(error) = self.world.editor_spawn_object(WorldEditorSpawnSpec {
                label: label.to_owned(),
                kind: WorldObjectKind::PressurePlate,
                organism_id: None,
                position,
                radius,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            }) {
                self.error = Some(error);
            }
        }
        self
    }

    pub fn token(mut self, label: &str, position: Vec3f, token_id: u32) -> Self {
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Token,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: Some(token_id),
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn grounded_physical(
        mut self,
        label: &str,
        properties: GroundedPhysicalProperties,
    ) -> Self {
        if self.error.is_some() {
            return self;
        }
        let Some(id) = self.world.entity_id(label) else {
            self.error = Some(ScaffoldContractError::InvalidId);
            return self;
        };
        if let Err(error) = self.world.set_grounded_physical_properties(id, properties) {
            self.error = Some(error);
        }
        self
    }

    pub fn ecology_config(mut self, config: EcologyConfig) -> Self {
        if self.error.is_some() {
            return self;
        }
        match self.world.ecology.clone().with_config(config) {
            Ok(ecology) => {
                if let Err(error) = self.world.configure_ecology(ecology) {
                    self.error = Some(error);
                }
            }
            Err(error) => self.error = Some(error),
        }
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn terrain_zone(
        mut self,
        id: u32,
        label: &str,
        kind: TerrainZoneKind,
        center: Vec3f,
        radius: f32,
        resource_bias: f32,
        hazard_pressure: f32,
    ) -> Self {
        if self.error.is_some() {
            return self;
        }
        match TerrainZone::new(
            EcologyZoneId(id),
            label,
            kind,
            center,
            radius,
            resource_bias,
            hazard_pressure,
        ) {
            Ok(zone) => {
                if let Err(error) = self.world.add_terrain_zone(zone) {
                    self.error = Some(error);
                }
            }
            Err(error) => self.error = Some(error),
        }
        self
    }

    pub fn track_resource(
        mut self,
        label: &str,
        zone_id: u32,
        regrow_after_ticks: u32,
        decay_after_ticks: u32,
    ) -> Self {
        if self.error.is_some() {
            return self;
        }
        let Some(object_id) = self.world.entity_id(label) else {
            self.error = Some(ScaffoldContractError::InvalidId);
            return self;
        };
        if let Err(error) = self.world.track_resource_lifecycle(
            object_id,
            EcologyZoneId(zone_id),
            regrow_after_ticks,
            decay_after_ticks,
        ) {
            self.error = Some(error);
        }
        self
    }

    pub fn resource_spawn_policy(
        mut self,
        label_prefix: &str,
        zone_id: u32,
        interval_ticks: u32,
        max_active: usize,
        nutrition: f32,
    ) -> Self {
        if self.error.is_some() {
            return self;
        }
        let policy = ResourceSpawnPolicy {
            label_prefix: label_prefix.to_string(),
            zone_id: EcologyZoneId(zone_id),
            interval_ticks,
            max_active,
            nutrition,
            next_spawn_tick: self.world.tick(),
            spawned_count: 0,
        };
        if let Err(error) = self.world.add_resource_spawn_policy(policy) {
            self.error = Some(error);
        }
        self
    }

    pub fn random_food(mut self, label: &str, nutrition: f32) -> Self {
        let position = self.random_position();
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            nutrition,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn random_hazard(mut self, label: &str, pain: f32) -> Self {
        let position = self.random_position();
        self.insert(SpawnSpec {
            label,
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: pain,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        });
        self
    }

    pub fn build(self) -> Result<HeadlessWorld, ScaffoldContractError> {
        if let Some(error) = self.error {
            Err(error)
        } else {
            Ok(self.world)
        }
    }

    fn insert(&mut self, spec: SpawnSpec<'_>) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = self.world.insert_object(spec) {
            self.error = Some(error);
        }
    }

    fn random_position(&mut self) -> Vec3f {
        let x = self.rng.next_range(-3.0, 3.0);
        let y = self.rng.next_range(-3.0, 3.0);
        Vec3f::new(x, y, 0.0)
    }
}

pub struct HeadlessWorldCommand;

impl HeadlessWorldCommand {
    pub fn eat(
        organism_id: OrganismId,
        target: WorldEntityId,
    ) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            HeadlessActionIds::EAT,
            ActionKind::Interact,
            Some(target),
            None,
        )
    }

    /// Use the activation motor on a specific peer.
    pub fn push(
        organism_id: OrganismId,
        target: WorldEntityId,
    ) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            HeadlessActionIds::PLAY,
            ActionKind::Interact,
            Some(target),
            None,
        )
    }

    pub fn approach(
        organism_id: OrganismId,
        target: WorldEntityId,
    ) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            HeadlessActionIds::APPROACH,
            ActionKind::Move,
            Some(target),
            None,
        )
    }

    pub fn rest(organism_id: OrganismId) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            ActionKind::Rest.canonical_id(),
            ActionKind::Rest,
            None,
            None,
        )
    }

    pub fn vocalize(organism_id: OrganismId) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            ActionKind::Vocalize.canonical_id(),
            ActionKind::Vocalize,
            None,
            None,
        )
    }

    pub fn idle(organism_id: OrganismId) -> Result<ActionCommand, ScaffoldContractError> {
        Self::structured(
            organism_id,
            ActionKind::Idle.canonical_id(),
            ActionKind::Idle,
            None,
            None,
        )
    }

    fn structured(
        organism_id: OrganismId,
        action_id: ActionId,
        kind: ActionKind,
        target_entity: Option<WorldEntityId>,
        target_position: Option<Vec3f>,
    ) -> Result<ActionCommand, ScaffoldContractError> {
        ActionCommand::structured(
            organism_id,
            action_id,
            kind,
            alife_core::ActionTarget::new(target_entity, target_position),
            Intensity::new(1.0)?,
            alife_core::DurationTicks::new(1),
            Confidence::new(0.9)?,
            0,
            None,
            None,
            None,
        )
    }
}

#[derive(Debug, Clone)]
pub struct HeadlessBrainHarness {
    world: Rc<RefCell<HeadlessWorld>>,
    telemetry: HeadlessTelemetry,
}

impl HeadlessBrainHarness {
    pub fn new(world: HeadlessWorld) -> Self {
        Self {
            world: Rc::new(RefCell::new(world)),
            telemetry: HeadlessTelemetry::default(),
        }
    }

    pub fn world(&self) -> Ref<'_, HeadlessWorld> {
        self.world.borrow()
    }

    pub const fn telemetry(&self) -> &HeadlessTelemetry {
        &self.telemetry
    }

    pub fn spawn_social_agent(
        &mut self,
        label: &str,
        organism_id: OrganismId,
        position: Vec3f,
        affinity: f32,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        self.world
            .borrow_mut()
            .spawn_social_agent(label, organism_id, position, affinity)
    }

    pub fn remove_agent_entity(
        &mut self,
        id: WorldEntityId,
    ) -> Result<WorldObject, ScaffoldContractError> {
        self.world.borrow_mut().remove_agent_entity(id)
    }

    pub fn tick_mind(
        &mut self,
        mind: &mut alife_core::CreatureMind,
        input: BrainTickInput,
    ) -> HeadlessBrainTick {
        let mut sensory = SharedSensoryAdapter {
            world: Rc::clone(&self.world),
        };
        let mut executor = SharedActionExecutor {
            world: Rc::clone(&self.world),
        };
        let mut observer = SharedOutcomeObserver {
            world: Rc::clone(&self.world),
        };
        let brain = mind.tick(input, &mut sensory, &mut executor, &mut observer);
        if let Some(patch) = &brain.experience_patch {
            self.telemetry.sealed_patches.push(patch.clone());
        }
        if let Some(record) = &brain.packed_record {
            self.telemetry.packed_records.push(record.clone());
        }
        let action_result = if brain.selected_action.is_some() {
            self.world.borrow().last_action_result.clone()
        } else {
            None
        };
        self.world.borrow_mut().advance_tick();
        HeadlessBrainTick {
            brain,
            action_result,
        }
    }
}

impl crate::ActionLegalityChecker for HeadlessWorld {
    fn check_action(&self, action: &ActionCommand) -> crate::ActionLegality {
        if action
            .target_entity
            .is_some_and(|id| !self.objects.contains_key(&id.raw()))
        {
            return crate::ActionLegality::ImpossibleTarget;
        }
        if classify_action(action) == HeadlessAction::Eat {
            let Some(target) = action.target_entity else {
                return crate::ActionLegality::ImpossibleTarget;
            };
            let Some(object) = self.objects.get(&target.raw()) else {
                return crate::ActionLegality::ImpossibleTarget;
            };
            let Ok(agent) = self.agent_for(action.organism_id) else {
                return crate::ActionLegality::BlockedByWorldState;
            };
            if object.kind != WorldObjectKind::Food
                || object.consumed
                || !self.grab_target_is_legal(action.organism_id, agent.id, target)
                || (object.carried_by != Some(action.organism_id)
                    && !self.eat_can_pick_up(action.organism_id, target))
                || !self.physical_contact_reachable(agent.position, object.position)
            {
                return crate::ActionLegality::BlockedByWorldState;
            }
        }
        crate::ActionLegality::Legal
    }
}

#[derive(Clone)]
struct SharedSensoryAdapter {
    world: Rc<RefCell<HeadlessWorld>>,
}

impl ReferenceSensoryAdapter for SharedSensoryAdapter {
    fn gather_sensory(
        &mut self,
        request: ReferenceSensoryRequest,
    ) -> Result<SensorySnapshot, ScaffoldContractError> {
        self.world
            .borrow()
            .sensory_report(request.organism_id, request.tick)
            .map(|report| report.core_snapshot)
    }
}

#[derive(Clone)]
struct SharedActionExecutor {
    world: Rc<RefCell<HeadlessWorld>>,
}

impl ReferenceActionExecutor for SharedActionExecutor {
    fn execute_action(
        &mut self,
        command: &ActionCommand,
    ) -> Result<ReferenceActionExecution, ScaffoldContractError> {
        self.world
            .borrow_mut()
            .apply_command(command)
            .map(|result| result.execution)
    }
}

#[derive(Clone)]
struct SharedOutcomeObserver {
    world: Rc<RefCell<HeadlessWorld>>,
}

impl ReferenceOutcomeObserver for SharedOutcomeObserver {
    fn observe_outcome(
        &mut self,
        request: ReferenceOutcomeRequest<'_>,
    ) -> Result<ReferenceOutcomeObservation, ScaffoldContractError> {
        let world = self.world.borrow();
        let Some(result) = &world.last_action_result else {
            return Err(ScaffoldContractError::InvalidActionDecision);
        };
        if result.command.action_id != request.command.action_id
            || result.command.target_entity != request.command.target_entity
            || result.execution != *request.execution
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        Ok(result.observation.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeadlessAction {
    Idle,
    NoManipulation,
    NoLocomotion,
    NoPosture,
    Rest,
    LookLeft,
    LookRight,
    LookCenter,
    TurnLeft,
    TurnRight,
    StepForward,
    HoldGaze,
    Inspect,
    Move,
    Approach,
    Flee,
    Eat,
    Grab,
    Play,
    Vocalize,
}

enum RegisteredCommandMode {
    Legacy,
    Neural {
        speech_payload: Option<SpeechMotorPayload>,
        prompted: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveIntent {
    Forward,
    Absolute,
    Approach,
    Flee,
}

fn classify_action(command: &ActionCommand) -> HeadlessAction {
    if command.action_id == HeadlessActionIds::STEP_FORWARD {
        HeadlessAction::StepForward
    } else if command.action_id == HeadlessActionIds::TURN_LEFT {
        HeadlessAction::TurnLeft
    } else if command.action_id == HeadlessActionIds::TURN_RIGHT {
        HeadlessAction::TurnRight
    } else if command.action_id == HeadlessActionIds::HOLD_GAZE {
        HeadlessAction::HoldGaze
    } else if command.action_id == HeadlessActionIds::EAT {
        HeadlessAction::Eat
    } else if command.action_id == HeadlessActionIds::APPROACH {
        HeadlessAction::Approach
    } else if command.action_id == HeadlessActionIds::FLEE {
        HeadlessAction::Flee
    } else if command.action_id == HeadlessActionIds::GRAB {
        HeadlessAction::Grab
    } else if command.action_id == HeadlessActionIds::PLAY {
        HeadlessAction::Play
    } else if command.action_id == HeadlessActionIds::NO_MANIPULATION {
        HeadlessAction::NoManipulation
    } else if command.action_id == HeadlessActionIds::NO_LOCOMOTION {
        HeadlessAction::NoLocomotion
    } else if command.action_id == HeadlessActionIds::NO_POSTURE {
        HeadlessAction::NoPosture
    } else if command.action_id == HeadlessActionIds::LOOK_LEFT {
        HeadlessAction::LookLeft
    } else if command.action_id == HeadlessActionIds::LOOK_RIGHT {
        HeadlessAction::LookRight
    } else if command.action_id == HeadlessActionIds::LOOK_CENTER {
        HeadlessAction::LookCenter
    } else {
        match command.kind {
            ActionKind::Idle => HeadlessAction::Idle,
            ActionKind::Rest => HeadlessAction::Rest,
            ActionKind::Inspect => HeadlessAction::Inspect,
            ActionKind::Look => HeadlessAction::LookCenter,
            ActionKind::Move => HeadlessAction::Move,
            ActionKind::Hold | ActionKind::Interact => HeadlessAction::Grab,
            ActionKind::Vocalize | ActionKind::Write | ActionKind::Gesture => {
                HeadlessAction::Vocalize
            }
        }
    }
}

fn motor_channel_order(channel: MotorChannel) -> u16 {
    match channel {
        MotorChannel::Locomotion => 0,
        MotorChannel::Orientation => 1,
        MotorChannel::Manipulation => 2,
        MotorChannel::Vocal => 3,
        MotorChannel::Posture => 4,
        MotorChannel::SpeciesSpecific(id) => 0x100 + u16::from(id),
    }
}

fn effector_capability_for_motor_channel(command: &ChannelCommand) -> EffectorCapability {
    match command.channel {
        MotorChannel::Locomotion => EffectorCapability::Translation,
        MotorChannel::Orientation => EffectorCapability::Rotation,
        MotorChannel::Manipulation if command.primitive == HeadlessActionIds::EAT => {
            EffectorCapability::Ingestion
        }
        MotorChannel::Manipulation | MotorChannel::SpeciesSpecific(_) => {
            EffectorCapability::Manipulation
        }
        MotorChannel::Vocal => EffectorCapability::Vocalization,
        MotorChannel::Posture => EffectorCapability::Rest,
    }
}

fn conception_trial(seed: u64, maternal: OrganismId, paternal: OrganismId, tick: Tick) -> f32 {
    let mut bits =
        seed ^ maternal.raw().rotate_left(17) ^ paternal.raw().rotate_left(31) ^ tick.raw();
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    bits ^= bits >> 31;
    (bits >> 40) as f32 / (1_u32 << 24) as f32
}

fn voluntary_speed(
    stage: alife_core::DevelopmentStage,
    carrying: bool,
    arousal: f32,
    flee: bool,
) -> f32 {
    use alife_core::DevelopmentStage::*;
    let scale = match stage {
        Hatchling => 0.56,
        Juvenile => 0.68,
        Adolescent => 0.86,
        Adult => 1.0,
        Elder => 0.99,
    };
    let t = ((arousal - 0.35) / 0.45).clamp(0., 1.);
    let urgency = if flee { 1. } else { t * t * (3. - 2. * t) };
    let walk = if carrying { 0.60 } else { 0.80 };
    scale * (walk + (2.0 - walk) * urgency)
}

fn adapt_motor_channel_to_embodiment(
    command: &ChannelCommand,
    embodiment: &EmbodimentState,
    locomotor_capacity: Option<f32>,
) -> Result<ChannelCommand, HeadlessMotorTransactionError> {
    let capability = effector_capability_for_motor_channel(command);
    let mut gain = embodiment.effector_gain(capability);
    if gain == 0.0 {
        return Err(HeadlessMotorTransactionError::UnsupportedChannel(
            command.channel,
        ));
    }
    if matches!(
        capability,
        EffectorCapability::Translation | EffectorCapability::Rotation
    ) {
        gain *= embodiment.proprioceptive_gain();
    }
    let mut adapted = command.clone();
    let intensity = (adapted.intensity.raw() * gain).clamp(0.0, 1.0);
    adapted.intensity = Intensity::new(if capability == EffectorCapability::Translation {
        intensity * locomotor_capacity.unwrap_or(1.0)
    } else {
        intensity
    })?;
    adapted.validate_contract()?;
    Ok(adapted)
}

const VOCAL_CHANNEL_PAYLOAD_MAGIC_V1: u32 = 0x5348_5031;

fn decode_vocal_channel_payload(
    command: &ChannelCommand,
) -> Result<Option<(SpeechMotorPayload, bool)>, ScaffoldContractError> {
    let values = &command.payload.values;
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() < 5 || values[0] != VOCAL_CHANNEL_PAYLOAD_MAGIC_V1 {
        return Err(ScaffoldContractError::InvalidDecisionEvidence);
    }
    let speech_act = SpeechActKind::try_from_raw(
        u8::try_from(values[1]).map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?,
    )?;
    let prompted = match values[2] {
        0 => false,
        1 => true,
        _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
    };
    let confidence = Confidence::new(values[3] as f32 / 65_535.0)?;
    let tokens = values[4..]
        .iter()
        .map(|raw| {
            LanguageTokenId::new(
                u16::try_from(*raw).map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    SpeechMotorPayload::try_new(speech_act, tokens, confidence)
        .map(|payload| Some((payload, prompted)))
}

fn legacy_action_for_motor_channel(
    organism_id: OrganismId,
    command: &ChannelCommand,
) -> Result<ActionCommand, HeadlessMotorTransactionError> {
    let (action_id, kind, target) = match command.channel {
        MotorChannel::Locomotion => (
            if command.primitive == HeadlessActionIds::APPROACH
                || command.primitive == HeadlessActionIds::FLEE
                || command.primitive == HeadlessActionIds::NO_LOCOMOTION
                || command.primitive == HeadlessActionIds::STEP_FORWARD
            {
                command.primitive
            } else {
                ActionKind::Move.canonical_id()
            },
            ActionKind::Move,
            if command.primitive == HeadlessActionIds::NO_LOCOMOTION {
                alife_core::ActionTarget::NONE
            } else {
                command
                    .target
                    .unwrap_or_else(|| alife_core::ActionTarget::new(None, Some(command.direction)))
            },
        ),
        MotorChannel::Manipulation => (
            if command.primitive == HeadlessActionIds::EAT
                || command.primitive == HeadlessActionIds::GRAB
                || command.primitive == HeadlessActionIds::PLAY
                || command.primitive == HeadlessActionIds::NO_MANIPULATION
            {
                command.primitive
            } else {
                ActionKind::Interact.canonical_id()
            },
            if command.primitive == HeadlessActionIds::GRAB {
                ActionKind::Hold
            } else {
                ActionKind::Interact
            },
            if command.primitive == HeadlessActionIds::NO_MANIPULATION {
                alife_core::ActionTarget::NONE
            } else {
                command
                    .target
                    .unwrap_or_else(|| alife_core::ActionTarget::new(None, Some(command.direction)))
            },
        ),
        MotorChannel::Vocal => (
            ActionKind::Vocalize.canonical_id(),
            ActionKind::Vocalize,
            command.target.unwrap_or(alife_core::ActionTarget::NONE),
        ),
        MotorChannel::Posture if command.primitive == ActionKind::Idle.canonical_id() => (
            ActionKind::Idle.canonical_id(),
            ActionKind::Idle,
            alife_core::ActionTarget::NONE,
        ),
        MotorChannel::Posture if command.primitive == ActionKind::Rest.canonical_id() => (
            ActionKind::Rest.canonical_id(),
            ActionKind::Rest,
            alife_core::ActionTarget::NONE,
        ),
        MotorChannel::Posture if command.primitive == ActionKind::Inspect.canonical_id() => (
            ActionKind::Inspect.canonical_id(),
            ActionKind::Inspect,
            command.target.unwrap_or(alife_core::ActionTarget::NONE),
        ),
        MotorChannel::Posture if command.primitive == HeadlessActionIds::NO_POSTURE => (
            HeadlessActionIds::NO_POSTURE,
            ActionKind::Hold,
            alife_core::ActionTarget::NONE,
        ),
        MotorChannel::Posture => {
            return Err(HeadlessMotorTransactionError::UnsupportedChannel(
                command.channel,
            ));
        }
        MotorChannel::Orientation
            if matches!(
                command.primitive,
                HeadlessActionIds::LOOK_LEFT
                    | HeadlessActionIds::LOOK_RIGHT
                    | HeadlessActionIds::LOOK_CENTER
                    | HeadlessActionIds::TURN_LEFT
                    | HeadlessActionIds::TURN_RIGHT
                    | HeadlessActionIds::HOLD_GAZE
            ) =>
        {
            (
                command.primitive,
                ActionKind::Look,
                alife_core::ActionTarget::NONE,
            )
        }
        MotorChannel::Orientation | MotorChannel::SpeciesSpecific(_) => {
            return Err(HeadlessMotorTransactionError::UnsupportedChannel(
                command.channel,
            ));
        }
    };
    Ok(ActionCommand::structured(
        organism_id,
        action_id,
        kind,
        target,
        command.intensity,
        command.duration_ticks,
        command.confidence,
        0,
        None,
        None,
        None,
    )?)
}

fn peer_touch_dose(touching: bool) -> f32 {
    if touching {
        PEER_TOUCH_PER_INTERVAL
    } else {
        0.0
    }
}

/// Sleep is a stationary interval, not merely a selected posture. Inspect each
/// realized path segment, since opposite voluntary/reflex movements can cancel
/// in the net outcome while still doing physical work. Preserve all other costs
/// and doses, including failed attempts that produced no displacement.
fn normalize_sleep_recovery_for_motion(
    mut event: BodyEventDelta,
    displacements: impl IntoIterator<Item = Vec3f>,
) -> BodyEventDelta {
    if displacements.into_iter().any(|step| step != Vec3f::ZERO) {
        event.sleep_recovery = 0.0;
    }
    event
}

fn combine_body_event(total: BodyEventDelta, event: BodyEventDelta) -> BodyEventDelta {
    BodyEventDelta {
        energy: (total.energy + event.energy).clamp(-1.0, 1.0),
        damage: (total.damage + event.damage).clamp(0.0, 1.0),
        temperature_stress: (total.temperature_stress + event.temperature_stress).clamp(0.0, 1.0),
        nutrition: (total.nutrition + event.nutrition).clamp(0.0, 1.0),
        ingested_repair_v1: (total.ingested_repair_v1 + event.ingested_repair_v1).clamp(0.0, 1.0),
        // Contact is exposure in this interval, not a count of reporting channels.
        social_contact: total.social_contact.max(event.social_contact),
        player_reward: (total.player_reward + event.player_reward).clamp(0.0, 1.0),
        social_disapproval_v1: total.social_disapproval_v1.max(event.social_disapproval_v1),
        play_stimulation: (total.play_stimulation + event.play_stimulation).clamp(0.0, 1.0),
        perceived_novelty: (total.perceived_novelty + event.perceived_novelty).clamp(0.0, 1.0),
        investigation: (total.investigation + event.investigation).clamp(0.0, 1.0),
        sleep_recovery: (total.sleep_recovery + event.sleep_recovery).clamp(0.0, 1.0),
        mating_opportunity: (total.mating_opportunity + event.mating_opportunity).clamp(0.0, 1.0),
        mate_scent: total.mate_scent.max(event.mate_scent),
    }
}

fn merge_hazard_contact_body_event(total: BodyEventDelta, hazard_pain: f32) -> BodyEventDelta {
    BodyEventDelta {
        damage: total.damage.max(hazard_pain.clamp(0.0, 1.0)),
        ..total
    }
}

fn measured_motor_channel_observation(
    command: &ChannelCommand,
    result: &HeadlessActionResult,
) -> Result<Option<MeasuredChannelObservation>, ScaffoldContractError> {
    if command.channel != MotorChannel::Locomotion {
        return Ok(None);
    }
    let displacement = result.execution.physical.displacement;
    let measured_intensity = (distance(Vec3f::ZERO, displacement) / MOVE_STEP).clamp(0.0, 1.0);
    Ok(Some(MeasuredChannelObservation::new(
        command.channel,
        result.execution.succeeded,
        NormalizedScalar::new(measured_intensity)?,
        displacement,
    )?))
}

fn aggregate_motor_physical_outcome(
    executed: &[(ChannelCommand, HeadlessActionResult)],
) -> Result<PhysicalActionOutcome, ScaffoldContractError> {
    let mut displacement = Vec3f::ZERO;
    let mut contact = PhysicalContactKind::None;
    let mut target_entity = None;
    let mut collision_normal = None;
    let mut contact_priority = 0;
    let mut energy_cost = 0.0;

    for (_, result) in executed {
        let physical = result.execution.physical;
        displacement = Vec3f::new(
            displacement.x + physical.displacement.x,
            displacement.y + physical.displacement.y,
            displacement.z + physical.displacement.z,
        );
        energy_cost = (energy_cost + physical.energy_cost.raw()).clamp(0.0, 1.0);
        let priority = physical_contact_priority(physical.contact);
        if priority >= contact_priority && (priority > 0 || physical.target_entity.is_some()) {
            contact = physical.contact;
            target_entity = physical.target_entity;
            collision_normal = physical.collision_normal;
            contact_priority = priority;
        }
    }

    let outcome = PhysicalActionOutcome {
        contact,
        target_entity,
        displacement,
        collision_normal,
        energy_cost: NormalizedScalar::new(energy_cost)?,
    };
    outcome.validate_contract()?;
    Ok(outcome)
}

fn physical_contact_priority(contact: PhysicalContactKind) -> u8 {
    match contact {
        PhysicalContactKind::None => 0,
        PhysicalContactKind::Moved => 1,
        PhysicalContactKind::Touch => 2,
        PhysicalContactKind::Consumed => 3,
        PhysicalContactKind::Blocked => 4,
        PhysicalContactKind::Collision => 5,
    }
}

fn validate_persisted_object(object: &WorldObject) -> Result<(), ScaffoldContractError> {
    food_consequences::validate_food_repair(object.kind, object.ingested_repair_v1)?;
    object.id.validate()?;
    if object.label.is_empty() {
        return Err(ScaffoldContractError::InvalidId);
    }
    if let Some(organism_id) = object.organism_id {
        organism_id.validate()?;
    }
    if let Some(carried_by) = object.carried_by {
        carried_by.validate()?;
    }
    if object.activity_hold && (object.carried_by.is_none() || object.consumed) {
        return Err(ScaffoldContractError::InvalidId);
    }
    if let Some(state) = object.local_steering {
        state.validate()?;
        if object.kind != WorldObjectKind::Agent {
            return Err(ScaffoldContractError::InvalidId);
        }
    }
    object.position.validate()?;
    object.grounded_physical.validate_contract()?;
    object.tracking_provenance.validate_contract()?;
    if object.tracking_key != object.tracking_provenance.canonical_key() {
        return Err(ScaffoldContractError::InvalidId);
    }
    if !object.radius.is_finite() || object.radius <= 0.0 {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    for value in [
        object.nutrition,
        object.hazard_pain,
        object.social_affinity,
        object.body_yaw,
        object.head_yaw,
        object.optical_opacity,
    ] {
        if !value.is_finite() {
            return Err(ScaffoldContractError::NonFiniteFloat);
        }
    }
    if !(0.0..=1.0).contains(&object.nutrition)
        || !(0.0..=1.0).contains(&object.hazard_pain)
        || !(-1.0..=1.0).contains(&object.social_affinity)
        || object.head_yaw.abs() > HEAD_SWIVEL_LIMIT
        || !(0.0..=1.0).contains(&object.optical_opacity)
    {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct OutcomeProfile {
    homeostatic_delta: HomeostaticDelta,
    frustration: f32,
    pain: f32,
    energy: f32,
    prediction_error: f32,
    contradiction: bool,
    body_event: BodyEventDelta,
}

impl OutcomeProfile {
    fn look() -> Self {
        Self::new(
            DriveDelta::zero(),
            EndocrineDelta::zero(),
            0.0,
            0.0,
            -0.002,
            0.0,
            false,
        )
    }

    fn no_manipulation() -> Self {
        Self::new(
            DriveDelta::zero(),
            EndocrineDelta::zero(),
            0.0,
            0.0,
            0.0,
            0.0,
            false,
        )
    }

    fn idle() -> Self {
        Self::new(
            DriveDelta::zero(),
            EndocrineDelta::zero(),
            0.0,
            0.0,
            -0.01,
            0.05,
            false,
        )
    }

    fn rest() -> Self {
        Self::new(
            DriveDelta {
                fatigue: -0.35,
                brain_atp: 0.12,
                ..DriveDelta::zero()
            },
            EndocrineDelta {
                sleep_pressure: -0.1,
                serotonin: 0.05,
                ..EndocrineDelta::zero()
            },
            0.0,
            0.0,
            // Rest relieves fatigue through sleep_recovery below. It supplies
            // no nutrients; basal upkeep and tissue repair still spend reserve.
            0.0,
            0.05,
            false,
        )
        .with_body_event(BodyEventDelta {
            sleep_recovery: 1.0,
            ..BodyEventDelta::zero()
        })
    }

    fn inspect() -> Self {
        Self::new(
            DriveDelta {
                curiosity: -0.03,
                brain_atp: -0.01,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            0.0,
            0.0,
            -0.01,
            0.1,
            false,
        )
    }

    fn food(nutrition: f32, pain: f32) -> Self {
        let nutrition = nutrition.clamp(0.0, 1.0);
        let pain = pain.clamp(0.0, 1.0);
        let energy = (nutrition * 0.5 - pain * 0.25).clamp(-1.0, 1.0);
        Self::new(
            DriveDelta {
                hunger: -nutrition,
                fear: pain * 0.5,
                pain: pain * 0.8,
                brain_atp: nutrition * 0.35,
                ..DriveDelta::zero()
            },
            EndocrineDelta {
                dopamine: (0.15 - pain * 0.2).clamp(-1.0, 1.0),
                cortisol: pain * 0.7,
                serotonin: 0.05,
                ..EndocrineDelta::zero()
            },
            0.0,
            pain,
            energy,
            (0.05 + pain * 0.75).clamp(0.0, 1.0),
            pain > 0.0,
        )
        .with_body_event(BodyEventDelta {
            energy,
            nutrition,
            damage: pain,
            ..BodyEventDelta::zero()
        })
    }

    fn movement() -> Self {
        Self::new(
            DriveDelta {
                brain_atp: -0.04,
                curiosity: 0.01,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            0.0,
            0.0,
            -0.04,
            0.08,
            false,
        )
    }

    fn hazard(pain: f32) -> Self {
        let pain = pain.clamp(0.0, 1.0);
        Self::new(
            DriveDelta {
                fear: pain * 0.45,
                pain,
                brain_atp: -0.08,
                ..DriveDelta::zero()
            },
            EndocrineDelta {
                adrenaline: pain * 0.25,
                cortisol: pain * 0.2,
                dopamine: -0.1,
                ..EndocrineDelta::zero()
            },
            0.25,
            pain,
            -0.08,
            0.8,
            true,
        )
        .with_body_event(BodyEventDelta {
            damage: pain,
            ..BodyEventDelta::zero()
        })
    }

    fn blocked() -> Self {
        Self::new(
            DriveDelta {
                brain_atp: -0.03,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            1.0,
            0.0,
            -0.03,
            0.6,
            true,
        )
    }

    fn missing_affordance() -> Self {
        Self::new(
            DriveDelta {
                curiosity: 0.1,
                brain_atp: -0.02,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            1.0,
            0.0,
            -0.02,
            0.85,
            true,
        )
    }

    fn invalid_target() -> Self {
        Self::new(
            DriveDelta {
                curiosity: 0.05,
                brain_atp: -0.01,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            1.0,
            0.0,
            -0.01,
            0.9,
            true,
        )
    }

    fn grab() -> Self {
        Self::new(
            DriveDelta {
                brain_atp: -0.03,
                ..DriveDelta::zero()
            },
            EndocrineDelta::zero(),
            0.0,
            0.0,
            -0.03,
            0.1,
            false,
        )
    }

    fn vocalize() -> Self {
        Self::new(
            DriveDelta {
                loneliness: -0.02,
                brain_atp: -0.01,
                ..DriveDelta::zero()
            },
            EndocrineDelta {
                oxytocin: 0.03,
                ..EndocrineDelta::zero()
            },
            0.0,
            0.0,
            -0.01,
            0.1,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        drives: DriveDelta,
        hormones: EndocrineDelta,
        frustration: f32,
        pain: f32,
        energy: f32,
        prediction_error: f32,
        contradiction: bool,
    ) -> Self {
        Self {
            homeostatic_delta: HomeostaticDelta { drives, hormones },
            frustration,
            pain,
            energy,
            prediction_error,
            contradiction,
            body_event: BodyEventDelta {
                energy,
                ..BodyEventDelta::zero()
            },
        }
    }

    fn with_body_event(mut self, body_event: BodyEventDelta) -> Self {
        self.body_event = BodyEventDelta {
            energy: self.body_event.energy,
            ..body_event
        };
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0xA5A5_5A5A_D3C1_B2E1,
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 32) as u32
    }

    fn next_unit(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }

    fn next_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_unit()
    }
}

fn physical(
    contact: PhysicalContactKind,
    target_entity: Option<WorldEntityId>,
    displacement: Vec3f,
    energy_cost: f32,
) -> Result<PhysicalActionOutcome, ScaffoldContractError> {
    let outcome = PhysicalActionOutcome {
        contact,
        target_entity,
        displacement,
        collision_normal: None,
        energy_cost: NormalizedScalar::new(energy_cost.clamp(0.0, 1.0))?,
    };
    outcome.validate_contract()?;
    Ok(outcome)
}

fn solid_segment_clear_among<'a, 'b>(
    start: Vec3f,
    end: Vec3f,
    ignored: Option<WorldEntityId>,
    mut obstacles: impl Iterator<Item = &'a WorldObject>,
    mut boxes: impl Iterator<Item = &'b [f32; 6]>,
) -> bool {
    let length = distance(start, end);
    if obstacles.any(|object| {
        Some(object.id) != ignored
            && object.kind == WorldObjectKind::Obstacle
            && !object.consumed
            && object.blocks_segment(start, end)
    }) {
        return false;
    }
    if length <= f32::EPSILON {
        return !boxes.any(|bounds| sight_box_hit(start, Vec3f::ZERO, *bounds, 0.0).is_some());
    }
    let direction = scale(subtract(end, start), 1.0 / length);
    !boxes.any(|bounds| sight_box_hit(start, direction, *bounds, length).is_some())
}

fn closest_point_on_segment(point: Vec3f, start: Vec3f, end: Vec3f) -> Vec3f {
    let segment = subtract(end, start);
    let segment_length_squared =
        segment.x * segment.x + segment.y * segment.y + segment.z * segment.z;
    if segment_length_squared == 0.0 {
        return start;
    }
    let from_start = subtract(point, start);
    let projection =
        (from_start.x * segment.x + from_start.y * segment.y + from_start.z * segment.z)
            / segment_length_squared;
    let clamped_projection = projection.clamp(0.0, 1.0);
    Vec3f::new(
        start.x + segment.x * clamped_projection,
        start.y + segment.y * clamped_projection,
        start.z + segment.z * clamped_projection,
    )
}

fn distance(a: Vec3f, b: Vec3f) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn add(a: Vec3f, b: Vec3f) -> Vec3f {
    Vec3f::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

fn scale(value: Vec3f, factor: f32) -> Vec3f {
    Vec3f::new(value.x * factor, value.y * factor, value.z * factor)
}

fn normalize(value: Vec3f) -> Vec3f {
    let length = distance(value, Vec3f::ZERO);
    scale(value, 1.0 / length)
}

fn sight_sphere_hit(
    origin: Vec3f,
    direction: Vec3f,
    center: Vec3f,
    radius: f32,
    max_range: f32,
) -> Option<f32> {
    let relative = subtract(origin, center);
    let projection = relative.x * direction.x + relative.y * direction.y + relative.z * direction.z;
    let offset = relative.x * relative.x + relative.y * relative.y + relative.z * relative.z
        - radius * radius;
    let discriminant = projection * projection - offset;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    // Both intersections behind the origin miss the forward ray. Keep a
    // zero-distance hit when the eye is inside or on the sphere.
    if -projection + root < 0.0 {
        return None;
    }
    let hit = (-projection - root).max(0.0);
    (hit <= max_range).then_some(hit)
}

#[cfg(test)]
mod sight_ray_direction_tests {
    use super::*;

    #[test]
    fn rear_opaque_sphere_does_not_hide_front_food_in_actual_perception() {
        let organism = OrganismId(1);
        let mut world = HeadlessScenarioBuilder::new(60_016)
            .agent("observer", organism, Vec3f::ZERO)
            .food("food", Vec3f::new(4.0, 0.0, 0.0), 0.6)
            // Center is (-4, 1.625, 0), opposite the eye-to-food ray.
            .obstacle("rear", Vec3f::new(-4.0, 1.25, 0.0), 0.75)
            .build()
            .unwrap();
        let food = world.entity_id("food").unwrap();
        let rear = world.entity_id("rear").unwrap();
        for opacity in [0.0, 1.0] {
            world.editor_set_optical_opacity(rear, opacity).unwrap();
            let index = world.build_perception_batch_index().unwrap();
            for indexed in [false, true] {
                let tick = world.tick();
                let draft = if indexed {
                    world.perception_frame_draft_indexed(
                        organism,
                        tick,
                        SensorProfile::GroundedTerrainVisionV1,
                        HomeostaticSnapshot::baseline(tick),
                        &index,
                    )
                } else {
                    world.perception_frame_draft(
                        organism,
                        tick,
                        SensorProfile::GroundedTerrainVisionV1,
                        HomeostaticSnapshot::baseline(tick),
                    )
                }
                .unwrap();
                assert!(
                    draft.candidates().iter().any(|candidate| {
                        candidate.action_id == HeadlessActionIds::APPROACH
                            && candidate.target.entity == Some(food)
                    }),
                    "front food disappeared: opacity={opacity}, indexed={indexed}"
                );
                assert_eq!(draft.grounded_object_slots().len(), 1);
            }
        }
    }
}

fn sight_box_hit(origin: Vec3f, direction: Vec3f, bounds: [f32; 6], max_range: f32) -> Option<f32> {
    let mut entry = 0.0_f32;
    let mut exit = max_range;
    for (position, velocity, minimum, maximum) in [
        (origin.x, direction.x, bounds[0], bounds[2]),
        (origin.y, direction.y, bounds[4], bounds[5]),
        (origin.z, direction.z, bounds[1], bounds[3]),
    ] {
        if velocity.abs() <= f32::EPSILON {
            if position < minimum || position > maximum {
                return None;
            }
        } else {
            let near = (minimum - position) / velocity;
            let far = (maximum - position) / velocity;
            entry = entry.max(near.min(far));
            exit = exit.min(near.max(far));
            if entry > exit {
                return None;
            }
        }
    }
    Some(entry)
}

fn perception_cell(position: Vec3f) -> (i32, i32, i32) {
    let scale = 1.0 / HEADLESS_VISION_RADIUS;
    (
        (position.x * scale).floor() as i32,
        (position.y * scale).floor() as i32,
        (position.z * scale).floor() as i32,
    )
}

struct NonvisualCellBounds {
    minimum: (i32, i32, i32),
    maximum: (i32, i32, i32),
    cell_count: u64,
}

/// Union of touch support and both actual rounded lateral odor samples.
/// Widen in f64 before flooring so f32 distance/subtraction rounding cannot
/// drop a boundary contact. Eight f32 epsilons cover the three squared terms,
/// their additions and sqrt. Effective support radii are at least 0.75, so
/// squared-distance underflow cannot remove a boundary candidate.
/// The odor cube reaches at least 8.25 from the observer at ordinary positions.
fn nonvisual_cell_bounds(
    observer: Vec3f,
    samples: [Vec3f; 2],
    contact_radius: f32,
) -> Option<NonvisualCellBounds> {
    let mut minimum = [i32::MAX; 3];
    let mut maximum = [i32::MIN; 3];
    for (center, radius) in [
        (observer, contact_radius),
        (samples[0], HEADLESS_VISION_RADIUS),
        (samples[1], HEADLESS_VISION_RADIUS),
    ] {
        if !radius.is_finite() || radius < HEADLESS_CONTACT_RADIUS {
            return None;
        }
        let radius = f64::from(radius) * (1.0 + 8.0 * f64::from(f32::EPSILON));
        for (axis, coordinate) in [center.x, center.y, center.z].into_iter().enumerate() {
            if !coordinate.is_finite() {
                return None;
            }
            let coordinate = f64::from(coordinate);
            let scale = f64::from(HEADLESS_VISION_RADIUS);
            minimum[axis] = minimum[axis].min(((coordinate - radius) / scale).floor() as i32);
            maximum[axis] = maximum[axis].max(((coordinate + radius) / scale).floor() as i32);
        }
    }
    let mut cell_count = 1_u64;
    for axis in 0..3 {
        let width = (i64::from(maximum[axis]) - i64::from(minimum[axis]) + 1) as u64;
        cell_count = cell_count.checked_mul(width)?;
    }
    Some(NonvisualCellBounds {
        minimum: (minimum[0], minimum[1], minimum[2]),
        maximum: (maximum[0], maximum[1], maximum[2]),
        cell_count,
    })
}

fn subtract(a: Vec3f, b: Vec3f) -> Vec3f {
    Vec3f::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

fn proximity_salience(distance: f32, radius: f32) -> f32 {
    if radius <= 0.0 {
        return 0.0;
    }
    (1.0 - distance / radius).clamp(0.0, 1.0)
}

fn scale_sensory_group<const N: usize>(values: &mut [f32; N], gain: f32) {
    for value in values {
        *value = (*value * gain).clamp(0.0, 1.0);
    }
}

fn signed_turn(from: f32, to: f32) -> f32 {
    let delta = to - from;
    let angle = delta.sin().atan2(delta.cos());
    // Resolve the antipode identically for +PI, -PI and signed zero.
    if std::f32::consts::PI - angle.abs() <= 4. * f32::EPSILON {
        std::f32::consts::PI
    } else {
        angle
    }
}

fn step_toward(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let delta = subtract(target, start);
    let length = distance(start, target);
    if length <= step || length == 0.0 {
        target
    } else {
        Vec3f::new(
            start.x + delta.x / length * step,
            start.y + delta.y / length * step,
            start.z + delta.z / length * step,
        )
    }
}

fn step_away(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let delta = subtract(start, target);
    let length = distance(start, target);
    if length == 0.0 {
        Vec3f::new(start.x + step, start.y, start.z)
    } else {
        Vec3f::new(
            start.x + delta.x / length * step,
            start.y + delta.y / length * step,
            start.z + delta.z / length * step,
        )
    }
}

#[cfg(test)]
mod contact_chemistry_tests;

#[cfg(test)]
mod population_validation_tests;

#[cfg(test)]
mod task_6_factorized_motor_tests {
    use super::*;

    const ORGANISM_ID: OrganismId = OrganismId(7);

    fn record(world_entity_id: WorldEntityId) -> WorldOrganismRecord {
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_3601,
            alife_core::FoundationGeneticIdentity::new(
                10,
                1,
                7,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        WorldOrganismRecord::new(
            ORGANISM_ID,
            world_entity_id,
            genome,
            phenotype,
            biochemistry,
            Tick::ZERO,
        )
        .unwrap()
    }

    fn prepared_world() -> (
        HeadlessWorld,
        WorldEntityId,
        WorldEntityId,
        MotorCommandBundle,
    ) {
        let mut world = HeadlessScenarioBuilder::new(36_001)
            .agent("agent", ORGANISM_ID, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let agent = world.entity_id("agent").unwrap();
        let food = world.entity_id("food").unwrap();
        world.register_organism_record(record(agent)).unwrap();

        let manipulation = ChannelCommand::new(
            MotorChannel::Manipulation,
            HeadlessActionIds::EAT,
            Some(alife_core::ActionTarget::new(Some(food), None)),
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap();
        let locomotion = ChannelCommand::new(
            MotorChannel::Locomotion,
            HeadlessActionIds::APPROACH,
            Some(alife_core::ActionTarget::new(Some(food), None)),
            Vec3f::new(1.0, 0.0, 0.0),
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap();
        let bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            Tick::ZERO,
            vec![manipulation, locomotion],
        )
        .unwrap();
        (world, agent, food, bundle)
    }

    fn withdrawal_world(hazard: Vec3f, pain: f32) -> (HeadlessWorld, WorldEntityId) {
        let mut world = HeadlessScenarioBuilder::new(36_002)
            .agent("agent", ORGANISM_ID, Vec3f::ZERO)
            .hazard("hazard", hazard, pain)
            .build()
            .unwrap();
        let agent = world.entity_id("agent").unwrap();
        world.register_organism_record(record(agent)).unwrap();
        (world, agent)
    }

    #[test]
    fn body_only_candidate_late_failure_rolls_back_motion_and_biology() {
        let (mut world, _) = withdrawal_world(Vec3f::new(0.2, 0.0, 0.0), 0.4);
        world.injected_tick_late_failure_after_first_organism = true;
        let before = world.save_state();
        let events = BTreeMap::from([(
            ORGANISM_ID.raw(),
            BodyEventDelta {
                sleep_recovery: 1.0,
                ..BodyEventDelta::zero()
            },
        )]);
        assert!(world
            .try_advance_tick_with_body_contact_candidate(&events)
            .is_err());
        assert_eq!(world.save_state(), before);
    }

    // Establish actual possession before the biology transaction being tested.
    fn hold_food_for_meal(world: &mut HeadlessWorld, food: WorldEntityId) {
        let grab = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(food),
            None,
        )
        .unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM_ID));
        assert!(!world.entity(food).unwrap().consumed);
    }

    #[test]
    fn n019_rejects_remote_or_unowned_grab_and_remote_inspect_contact() {
        let mut world = HeadlessScenarioBuilder::new(36_002)
            .agent("agent", ORGANISM_ID, Vec3f::ZERO)
            .food("near-food", Vec3f::new(0.5, 0.0, 0.0), 0.6)
            .hazard("far-hazard", Vec3f::new(3.0, 0.0, 0.0), 0.8)
            .obstacle("fixed-obstacle", Vec3f::new(0.5, 1.0, 0.0), 0.5)
            .build()
            .unwrap();
        let agent = world.entity_id("agent").unwrap();
        let near_food = world.entity_id("near-food").unwrap();
        let far_hazard = world.entity_id("far-hazard").unwrap();
        let fixed_obstacle = world.entity_id("fixed-obstacle").unwrap();

        let remote_grab = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(far_hazard),
            None,
        )
        .unwrap();
        let remote_grab_result = world.apply_command(&remote_grab).unwrap();
        assert!(!remote_grab_result.execution.succeeded);
        assert_eq!(
            remote_grab_result.execution.physical.contact,
            PhysicalContactKind::None
        );
        assert!(remote_grab_result.touched_entities.is_empty());
        assert!(world.last_touched_entities.is_empty());
        assert_eq!(world.entity(far_hazard).unwrap().carried_by, None);

        let remote_inspect = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            ActionKind::Inspect.canonical_id(),
            ActionKind::Inspect,
            Some(far_hazard),
            None,
        )
        .unwrap();
        let remote_inspect_result = world.apply_command(&remote_inspect).unwrap();
        assert!(remote_inspect_result.execution.succeeded);
        assert_eq!(
            remote_inspect_result.execution.physical.contact,
            PhysicalContactKind::None
        );
        assert_eq!(remote_inspect_result.observation.pain_delta.raw(), 0.0);
        assert_eq!(remote_inspect_result.body_event.damage, 0.0);
        assert!(world.last_touched_entities.is_empty());

        {
            let consumed_hazard = world.objects.get_mut(&far_hazard.raw()).unwrap();
            consumed_hazard.position = Vec3f::new(0.5, 0.0, 0.0);
            consumed_hazard.consumed = true;
        }
        let consumed_inspect = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            ActionKind::Inspect.canonical_id(),
            ActionKind::Inspect,
            Some(far_hazard),
            None,
        )
        .unwrap();
        let consumed_inspect_result = world.apply_command(&consumed_inspect).unwrap();
        assert!(!consumed_inspect_result.execution.succeeded);
        assert_eq!(
            consumed_inspect_result.execution.physical.contact,
            PhysicalContactKind::None
        );
        assert_eq!(consumed_inspect_result.observation.pain_delta.raw(), 0.0);
        assert_eq!(consumed_inspect_result.body_event.damage, 0.0);
        assert!(consumed_inspect_result.touched_entities.is_empty());
        assert!(world.last_touched_entities.is_empty());

        let nearby_grab = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(near_food),
            None,
        )
        .unwrap();
        let nearby_grab_result = world.apply_command(&nearby_grab).unwrap();
        assert!(nearby_grab_result.execution.succeeded);
        assert_eq!(
            world.entity(near_food).unwrap().carried_by,
            Some(ORGANISM_ID)
        );

        let initial_position = world.agent_for(ORGANISM_ID).unwrap().position;
        let neutral_locomotion = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::NO_LOCOMOTION,
            ActionKind::Move,
            None,
            None,
        )
        .unwrap();
        let still_result = world.apply_command(&neutral_locomotion).unwrap();
        assert!(still_result.execution.succeeded);
        assert_eq!(
            world.agent_for(ORGANISM_ID).unwrap().position,
            initial_position
        );
        let neutral_posture = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::NO_POSTURE,
            ActionKind::Hold,
            None,
            None,
        )
        .unwrap();
        let posture_result = world.apply_command(&neutral_posture).unwrap();
        assert!(posture_result.execution.succeeded);
        assert_eq!(
            posture_result.execution.physical.contact,
            PhysicalContactKind::None
        );

        let neutral_manipulation = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::NO_MANIPULATION,
            ActionKind::Interact,
            None,
            None,
        )
        .unwrap();
        let neutral_result = world.apply_command(&neutral_manipulation).unwrap();
        assert!(neutral_result.execution.succeeded);
        assert_eq!(
            neutral_result.execution.physical.contact,
            PhysicalContactKind::None
        );
        assert_eq!(
            world.entity(near_food).unwrap().carried_by,
            Some(ORGANISM_ID)
        );

        let release_result = world.apply_command(&nearby_grab).unwrap();
        assert!(release_result.execution.succeeded);
        assert_eq!(world.entity(near_food).unwrap().carried_by, None);
        assert!(
            world
                .apply_command(&nearby_grab)
                .unwrap()
                .execution
                .succeeded
        );
        assert_eq!(
            world.entity(near_food).unwrap().carried_by,
            Some(ORGANISM_ID)
        );

        world.objects.get_mut(&near_food.raw()).unwrap().carried_by = Some(OrganismId(99));
        let ownership_result = world.apply_command(&nearby_grab).unwrap();
        assert!(!ownership_result.execution.succeeded);
        assert_eq!(
            world.entity(near_food).unwrap().carried_by,
            Some(OrganismId(99))
        );

        let fixed_grab = HeadlessWorldCommand::structured(
            ORGANISM_ID,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(fixed_obstacle),
            None,
        )
        .unwrap();
        let fixed_grab_result = world.apply_command(&fixed_grab).unwrap();
        assert!(!fixed_grab_result.execution.succeeded);
        assert_eq!(world.entity(fixed_obstacle).unwrap().carried_by, None);
        assert_eq!(world.entity(agent).unwrap().organism_id, Some(ORGANISM_ID));
    }

    fn posture_bundle(primitive: ActionId, target: Option<WorldEntityId>) -> MotorCommandBundle {
        let command = ChannelCommand::new(
            MotorChannel::Posture,
            primitive,
            target.map(|entity| alife_core::ActionTarget::new(Some(entity), None)),
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap();
        MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            Tick::ZERO,
            vec![command],
        )
        .unwrap()
    }

    #[test]
    fn factorized_vocal_preserves_gpu_payload_for_primary_and_auxiliary_channels() {
        for primary_kind in [ActionKind::Move, ActionKind::Interact, ActionKind::Vocalize] {
            let (mut world, agent, food, _) = prepared_world();
            let vocal = HeadlessWorldCommand::vocalize(ORGANISM_ID).unwrap();
            let primary = match primary_kind {
                ActionKind::Move => HeadlessWorldCommand::approach(ORGANISM_ID, food).unwrap(),
                ActionKind::Interact => HeadlessWorldCommand::eat(ORGANISM_ID, food).unwrap(),
                _ => vocal,
            };
            let payload = SpeechMotorPayload::try_new(
                alife_core::SpeechActKind::Declare,
                vec![
                    alife_core::LanguageTokenId::new(9).unwrap(),
                    alife_core::LanguageTokenId::new(33).unwrap(),
                ],
                Confidence::new(0.9).unwrap(),
            )
            .unwrap();
            let bundle = alife_core::arbitrate_gpu_selected_command_into_factorized_bundle(
                ORGANISM_ID,
                alife_core::ExperienceSequenceId(1),
                Tick::ZERO,
                vec![alife_core::channel_command_for_action(MotorChannel::Vocal, &vocal).unwrap()],
                &primary,
                Some(&payload),
                false,
            )
            .unwrap();
            world.apply_registered_motor_bundle(&bundle, agent).unwrap();
            let speech = world.audible_utterances();
            assert_eq!(speech.len(), 1, "{primary_kind:?}");
            assert_eq!(speech[0].tokens, payload.tokens, "{primary_kind:?}");
            assert!(world.entity_id("voice-token-7").is_none());
        }
    }

    #[test]
    fn factorized_held_food_eat_and_rest_share_one_biology_advance() {
        let (mut world, agent, food, prepared) = prepared_world();
        // Let ordinary development express recovery chemistry before comparing
        // fatigue; a newborn's zero regulatory expression masks that response.
        for _ in 0..600 {
            world.try_advance_tick().unwrap();
        }
        hold_food_for_meal(&mut world, food);
        let before = world.organism_registry().get(ORGANISM_ID).unwrap().clone();
        let outcome_tick = Tick::new(world.tick().raw() + 1);
        let eat = prepared
            .channels
            .into_iter()
            .find(|command| command.channel == MotorChannel::Manipulation)
            .unwrap();
        let rest = posture_bundle(ActionKind::Rest.canonical_id(), None)
            .channels
            .remove(0);
        let bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            world.tick(),
            vec![rest, eat],
        )
        .unwrap();
        let event = BodyEventDelta {
            energy: 0.3,
            nutrition: 0.6,
            sleep_recovery: 1.0,
            ..BodyEventDelta::zero()
        };
        let expected = before
            .biochemistry()
            .advance(outcome_tick, event, before.phenotype())
            .unwrap();
        let meal_without_rest = before
            .biochemistry()
            .advance(
                outcome_tick,
                BodyEventDelta {
                    sleep_recovery: 0.0,
                    ..event
                },
                before.phenotype(),
            )
            .unwrap();
        let rest_without_meal = before
            .biochemistry()
            .advance(
                outcome_tick,
                BodyEventDelta {
                    sleep_recovery: 1.0,
                    ..BodyEventDelta::zero()
                },
                before.phenotype(),
            )
            .unwrap();

        let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();

        assert!(receipt.succeeded);
        assert_eq!(receipt.outcome_tick, outcome_tick);
        assert_eq!(receipt.channel_receipts.len(), 2);
        assert_eq!(receipt.joint.channel_outcomes.len(), 2);
        let meal = &receipt.channel_receipts[0];
        assert_eq!(meal.command.channel, MotorChannel::Manipulation);
        assert_eq!(meal.command.primitive, HeadlessActionIds::EAT);
        assert_eq!(meal.physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(meal.physical.target_entity, Some(food));
        let rest = &receipt.channel_receipts[1];
        assert_eq!(rest.command.channel, MotorChannel::Posture);
        assert_eq!(rest.command.primitive, ActionKind::Rest.canonical_id());
        assert_eq!(rest.physical.contact, PhysicalContactKind::None);
        assert!(world.entity(food).unwrap().is_consumed());
        assert_eq!(receipt.body_event, event);
        assert_eq!(receipt.biology_before, *before.biochemistry());
        assert_eq!(receipt.biology_after, expected);
        assert!(receipt.biology_after.body.sleeping);
        assert!(
            receipt.biology_after.homeostasis.drives.fatigue
                < meal_without_rest.homeostasis.drives.fatigue
        );
        assert!(
            receipt
                .biology_after
                .body
                .organ(alife_core::OrganKind::Digestive)
                .energy
                > rest_without_meal
                    .body
                    .organ(alife_core::OrganKind::Digestive)
                    .energy
        );

        // The enclosing world tick must not apply either channel a second time.
        assert_eq!(
            world
                .try_advance_tick_with_body_events(&BTreeMap::new())
                .unwrap(),
            outcome_tick
        );
        assert_eq!(
            *world
                .organism_registry()
                .get(ORGANISM_ID)
                .unwrap()
                .biochemistry(),
            expected
        );
    }

    fn rest_motion_fixture(
        carry: bool,
        blocked: bool,
    ) -> (HeadlessWorld, WorldEntityId, MotorCommandBundle) {
        let (mut world, agent, food, _) = prepared_world();
        if carry {
            hold_food_for_meal(&mut world, food);
        }
        if blocked {
            world
                .editor_spawn_object(WorldEditorSpawnSpec {
                    label: "rest-motion-blocker".to_string(),
                    kind: WorldObjectKind::Obstacle,
                    organism_id: None,
                    // Leave 1 cm of clearance, inside the newborn's walk step.
                    position: Vec3f::new(0.76, 0.0, 0.0),
                    nutrition: 0.0,
                    hazard_pain: 0.0,
                    radius: 0.55,
                    token_id: None,
                })
                .unwrap();
        }
        let mut bundle = posture_bundle(ActionKind::Rest.canonical_id(), None);
        bundle.channels.push(
            ChannelCommand::new(
                MotorChannel::Locomotion,
                HeadlessActionIds::STEP_FORWARD,
                None,
                Vec3f::new(1.0, 0.0, 0.0),
                Intensity::new(1.0).unwrap(),
                alife_core::DurationTicks::new(1),
                0.0,
                Confidence::new(0.9).unwrap(),
                0,
            )
            .unwrap(),
        );
        (world, agent, bundle)
    }

    #[test]
    fn rest_motion_normalization_preserves_doses_and_detects_cancelled_paths() {
        let event = BodyEventDelta {
            energy: -0.12,
            damage: 0.02,
            temperature_stress: 0.03,
            nutrition: 0.04,
            ingested_repair_v1: 0.0,
            social_contact: 0.05,
            player_reward: 0.06,
            social_disapproval_v1: 0.0,
            play_stimulation: 0.07,
            perceived_novelty: 0.08,
            investigation: 0.09,
            sleep_recovery: 1.0,
            mating_opportunity: 0.11,
            mate_scent: 0.12,
        };
        assert_eq!(normalize_sleep_recovery_for_motion(event, []), event);
        assert_eq!(
            normalize_sleep_recovery_for_motion(event, [Vec3f::ZERO]),
            event
        );
        let expected = BodyEventDelta {
            sleep_recovery: 0.0,
            ..event
        };
        let outward = Vec3f::new(0.1, 0.0, 0.0);
        let return_path = Vec3f::new(-0.1, 0.0, 0.0);
        assert_eq!(
            normalize_sleep_recovery_for_motion(event, [outward]),
            expected
        );
        assert_eq!(
            normalize_sleep_recovery_for_motion(event, [outward, return_path]),
            expected
        );
        assert_eq!(
            normalize_sleep_recovery_for_motion(expected, [return_path]),
            expected
        );
    }

    #[test]
    fn rest_motion_actual_movement_cannot_count_as_sleep() {
        for carry in [false, true] {
            let (mut world, agent, bundle) = rest_motion_fixture(carry, false);
            let mut movement_only = world.clone();
            let mut movement_bundle = bundle.clone();
            movement_bundle
                .channels
                .retain(|c| c.channel != MotorChannel::Posture);
            let moving = movement_only
                .apply_registered_motor_bundle(&movement_bundle, agent)
                .unwrap();
            let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();
            assert_ne!(receipt.joint.execution.displacement, Vec3f::ZERO);
            assert_eq!(receipt.body_event.sleep_recovery, 0.0, "carry={carry}");
            assert!(!receipt.biology_after.body.sleeping);
            assert_eq!(receipt.body_event.energy, moving.body_event.energy);
            assert_eq!(
                receipt.joint.execution.energy_cost,
                moving.joint.execution.energy_cost
            );
            assert!(receipt.body_event.energy < 0.0);
            assert_eq!(
                receipt.biology_after,
                receipt
                    .biology_before
                    .advance(
                        receipt.outcome_tick,
                        receipt.body_event,
                        world
                            .organism_registry()
                            .get(ORGANISM_ID)
                            .unwrap()
                            .phenotype(),
                    )
                    .unwrap()
            );
            assert_eq!(receipt.biology_after.tick, Tick(1));
        }
    }

    #[test]
    fn rest_motion_stationary_and_blocked_rest_keep_recovery() {
        for blocked in [false, true] {
            let (mut world, agent, mut bundle) = rest_motion_fixture(false, blocked);
            if !blocked {
                bundle
                    .channels
                    .retain(|c| c.channel == MotorChannel::Posture);
            }
            let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();
            assert_eq!(receipt.joint.execution.displacement, Vec3f::ZERO);
            assert_eq!(receipt.body_event.sleep_recovery, 1.0);
            assert!(receipt.biology_after.body.sleeping);
            if blocked {
                assert!(!receipt.succeeded);
            }
            assert!(receipt.biology_after.body.energy <= receipt.biology_before.body.energy);
        }
    }

    #[test]
    fn rest_motion_failure_rolls_back_state_and_receipts() {
        let (mut world, agent, bundle) = rest_motion_fixture(true, false);
        let before = world.canonical_signature_digest().unwrap();
        let objects = world.object_snapshots();
        let organism = world.organism_registry().get(ORGANISM_ID).unwrap().clone();
        world.inject_post_action_failure();
        assert!(world.apply_registered_motor_bundle(&bundle, agent).is_err());
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        assert_eq!(world.object_snapshots(), objects);
        assert_eq!(world.organism_registry().get(ORGANISM_ID), Some(&organism));
    }

    #[test]
    fn factorized_bundle_executes_as_one_joint_transaction_and_rolls_back() {
        let (mut world, agent, food, bundle) = prepared_world();
        hold_food_for_meal(&mut world, food);
        let biology_before = *world
            .organism_registry()
            .get(ORGANISM_ID)
            .unwrap()
            .biochemistry();

        let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();

        assert_eq!(receipt.bundle, bundle);
        assert_eq!(receipt.outcome_tick, Tick::new(1));
        assert!(receipt.succeeded);
        assert_eq!(receipt.joint.channel_observations.len(), 1);
        assert_eq!(receipt.channel_receipts.len(), 2);
        assert_eq!(
            receipt.channel_receipts[0].command.channel,
            MotorChannel::Locomotion
        );
        assert_eq!(receipt.biology_after.tick, Tick::new(1));
        assert_eq!(
            receipt.biology_after,
            biology_before
                .advance(
                    Tick::new(1),
                    receipt.body_event,
                    world
                        .organism_registry()
                        .get(ORGANISM_ID)
                        .unwrap()
                        .phenotype(),
                )
                .unwrap()
        );
        assert!(world.entity(food).unwrap().is_consumed());

        let mut conflicting = world.clone();
        let conflicting_biology = *conflicting
            .organism_registry()
            .get(ORGANISM_ID)
            .unwrap()
            .biochemistry();
        let conflicting_events = BTreeMap::from([(
            ORGANISM_ID.raw(),
            BodyEventDelta {
                sleep_recovery: 1.0,
                ..BodyEventDelta::zero()
            },
        )]);
        assert_eq!(
            conflicting.try_advance_tick_with_body_events(&conflicting_events),
            Err(ScaffoldContractError::NonMonotonicTick)
        );
        assert_eq!(conflicting.tick(), Tick::ZERO);
        assert_eq!(
            *conflicting
                .organism_registry()
                .get(ORGANISM_ID)
                .unwrap()
                .biochemistry(),
            conflicting_biology
        );

        assert_eq!(
            world
                .try_advance_tick_with_body_events(&BTreeMap::new())
                .unwrap(),
            Tick::new(1)
        );
        assert_eq!(
            *world
                .organism_registry()
                .get(ORGANISM_ID)
                .unwrap()
                .biochemistry(),
            receipt.biology_after
        );

        let (mut unsupported_world, unsupported_agent, _, _) = prepared_world();
        let unsupported_command = |channel| {
            ChannelCommand::new(
                channel,
                HeadlessActionIds::EAT,
                None,
                Vec3f::ZERO,
                Intensity::new(1.0).unwrap(),
                alife_core::DurationTicks::new(1),
                0.0,
                Confidence::new(0.9).unwrap(),
                0,
            )
            .unwrap()
        };
        let unsupported_bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(2).unwrap(),
            Tick::ZERO,
            vec![unsupported_command(MotorChannel::Orientation)],
        )
        .unwrap();
        let unsupported_signature = unsupported_world.canonical_signature_digest().unwrap();
        let unsupported_objects = unsupported_world.object_snapshots();
        assert_eq!(
            unsupported_world.apply_registered_motor_bundle(&unsupported_bundle, unsupported_agent),
            Err(HeadlessMotorTransactionError::UnsupportedChannel(
                MotorChannel::Orientation,
            ))
        );
        assert_eq!(
            unsupported_world.canonical_signature_digest().unwrap(),
            unsupported_signature
        );
        assert_eq!(unsupported_world.object_snapshots(), unsupported_objects);
        assert_eq!(unsupported_world.tick(), Tick::ZERO);

        let species_bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(3).unwrap(),
            Tick::ZERO,
            vec![unsupported_command(MotorChannel::SpeciesSpecific(9))],
        )
        .unwrap();
        assert_eq!(
            unsupported_world.apply_registered_motor_bundle(&species_bundle, unsupported_agent),
            Err(HeadlessMotorTransactionError::UnsupportedChannel(
                MotorChannel::SpeciesSpecific(9),
            ))
        );
        assert_eq!(
            unsupported_world.canonical_signature_digest().unwrap(),
            unsupported_signature
        );
        assert_eq!(unsupported_world.object_snapshots(), unsupported_objects);

        let (mut domain_world, domain_agent, domain_food, _) = prepared_world();
        let locomotion_with_eat_primitive = ChannelCommand::new(
            MotorChannel::Locomotion,
            HeadlessActionIds::EAT,
            Some(alife_core::ActionTarget::new(Some(domain_food), None)),
            Vec3f::new(1.0, 0.0, 0.0),
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap();
        let domain_bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(4).unwrap(),
            Tick::ZERO,
            vec![locomotion_with_eat_primitive],
        )
        .unwrap();
        let domain_receipt = domain_world
            .apply_registered_motor_bundle(&domain_bundle, domain_agent)
            .unwrap();
        assert_eq!(domain_receipt.bundle, domain_bundle);
        assert_eq!(domain_receipt.channel_receipts.len(), 1);
        assert_eq!(
            domain_receipt.channel_receipts[0].command.channel,
            MotorChannel::Locomotion
        );
        assert!(!domain_world.entity(domain_food).unwrap().is_consumed());

        let (mut failing_world, failing_agent, failing_food, failing_bundle) = prepared_world();
        hold_food_for_meal(&mut failing_world, failing_food);
        let before_signature = failing_world.canonical_signature_digest().unwrap();
        let before_objects = failing_world.object_snapshots();
        let before_record = failing_world
            .organism_registry()
            .get(ORGANISM_ID)
            .unwrap()
            .clone();
        failing_world.inject_post_action_failure();

        assert_eq!(
            failing_world.apply_registered_motor_bundle(&failing_bundle, failing_agent),
            Err(HeadlessMotorTransactionError::Contract(
                ScaffoldContractError::InvalidDecisionEvidence,
            ))
        );
        assert_eq!(
            failing_world.canonical_signature_digest().unwrap(),
            before_signature
        );
        assert_eq!(failing_world.object_snapshots(), before_objects);
        assert_eq!(
            failing_world.organism_registry().get(ORGANISM_ID),
            Some(&before_record)
        );
        assert_eq!(failing_world.tick(), Tick::ZERO);
    }

    #[test]
    fn factorized_bundle_causally_couples_neural_emission_into_organism_chemistry() {
        let (mut world, agent, _, bundle) = prepared_world();
        let before = *world
            .organism_registry()
            .get(ORGANISM_ID)
            .unwrap()
            .biochemistry();
        let neural = alife_core::NeuralEmissionFrame::new(
            Tick::ZERO,
            1,
            vec![alife_core::NeuralEmission::new(
                alife_core::NeuralEmissionClass::ExecutiveSustain,
                0.9,
                0.9,
            )
            .unwrap()],
        )
        .unwrap();

        let receipt = world
            .apply_registered_motor_bundle_with_neural_emission(&bundle, agent, &neural)
            .unwrap();

        assert_ne!(receipt.biology_after.graph_state(), before.graph_state());
        assert_eq!(
            receipt
                .biology_after
                .biochemical_work()
                .neural_emitter_evaluations,
            world
                .organism_registry()
                .get(ORGANISM_ID)
                .unwrap()
                .phenotype()
                .chemistry
                .biochemical
                .neuroemitters()
                .len() as u32
        );
        // A newborn's biochemical-expression gate is closed. The neural
        // emitter is evaluated and receipted, but cannot yet alter chemistry.
        assert_eq!(
            receipt.biology_after.homeostasis.hormones.acetylcholine,
            before.homeostasis.hormones.acetylcholine
        );
    }
}

#[cfg(test)]
mod task_3_2a_tests {
    use super::*;

    const ORGANISM_ID: OrganismId = OrganismId(7);

    fn record(world_entity_id: WorldEntityId) -> WorldOrganismRecord {
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_32A1,
            alife_core::FoundationGeneticIdentity::new(
                10,
                1,
                7,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        WorldOrganismRecord::new(
            ORGANISM_ID,
            world_entity_id,
            genome,
            phenotype,
            biochemistry,
            Tick::ZERO,
        )
        .unwrap()
    }

    #[test]
    fn registered_transaction_rolls_back_late_failure_completely() {
        let mut world = HeadlessScenarioBuilder::new(32_005)
            .agent("agent", ORGANISM_ID, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let agent = world.entity_id("agent").unwrap();
        let food = world.entity_id("food").unwrap();
        world.register_organism_record(record(agent)).unwrap();
        world
            .apply_command(&HeadlessWorldCommand::idle(ORGANISM_ID).unwrap())
            .unwrap();
        world
            .emit_player_tokens(
                None,
                Vec3f::ZERO,
                vec![alife_core::LanguageTokenId::new(7).unwrap()],
            )
            .unwrap();

        let before_signature = world.canonical_signature_digest().unwrap();
        let before_objects = world.object_snapshots();
        let before_touched = world.last_touched_entities.clone();
        let before_last_action = world.last_action_result.clone();
        let before_speech = world.speech.snapshot();
        let before_record = world.organism_registry().get(ORGANISM_ID).unwrap().clone();
        world.inject_post_action_failure();

        let result = world.apply_registered_command(
            &HeadlessWorldCommand::eat(ORGANISM_ID, food).unwrap(),
            agent,
            Tick(1),
        );

        assert_eq!(result, Err(ScaffoldContractError::InvalidDecisionEvidence));
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            before_signature
        );
        assert_eq!(world.object_snapshots(), before_objects);
        assert_eq!(world.last_touched_entities, before_touched);
        assert_eq!(world.last_action_result, before_last_action);
        assert_eq!(world.speech.snapshot(), before_speech);
        assert_eq!(
            world.organism_registry().get(ORGANISM_ID),
            Some(&before_record)
        );
    }

    const TASK_4_1_LOW_ORGANISM: OrganismId = OrganismId(7);
    const TASK_4_1_HIGH_ORGANISM: OrganismId = OrganismId(19);

    fn task_4_1_record(
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
    ) -> WorldOrganismRecord {
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_4100 + organism_id.raw(),
            alife_core::FoundationGeneticIdentity::new(
                10,
                1,
                7,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        WorldOrganismRecord::new(
            organism_id,
            world_entity_id,
            genome,
            phenotype,
            biochemistry,
            Tick::ZERO,
        )
        .unwrap()
    }

    fn task_4_1_world_with_registration_order(order: &[OrganismId]) -> HeadlessWorld {
        let mut world = HeadlessScenarioBuilder::new(41_001)
            .agent("agent-low", TASK_4_1_LOW_ORGANISM, Vec3f::ZERO)
            .agent(
                "agent-high",
                TASK_4_1_HIGH_ORGANISM,
                Vec3f::new(0.5, 0.0, 0.0),
            )
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .terrain_zone(
                1,
                "meadow",
                TerrainZoneKind::Meadow,
                Vec3f::ZERO,
                3.0,
                0.8,
                0.0,
            )
            .track_resource("food", 1, 1, 4)
            .build()
            .unwrap();

        let low_entity = world.entity_id("agent-low").unwrap();
        let high_entity = world.entity_id("agent-high").unwrap();
        for organism_id in order {
            let world_entity_id = match *organism_id {
                TASK_4_1_LOW_ORGANISM => low_entity,
                TASK_4_1_HIGH_ORGANISM => high_entity,
                _ => unreachable!("fixture only registers the two named organisms"),
            };
            world
                .register_organism_record(task_4_1_record(*organism_id, world_entity_id))
                .unwrap();
        }
        world
    }

    fn task_4_1_consume_and_prepare_resource(world: &mut HeadlessWorld) -> WorldEntityId {
        let food = world.entity_id("food").unwrap();
        let grab = HeadlessWorldCommand::structured(
            TASK_4_1_LOW_ORGANISM,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(food),
            None,
        )
        .unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        assert_eq!(
            world.entity(food).unwrap().carried_by,
            Some(TASK_4_1_LOW_ORGANISM)
        );
        let result = world
            .apply_command(&HeadlessWorldCommand::eat(TASK_4_1_LOW_ORGANISM, food).unwrap())
            .unwrap();
        assert!(result.execution.succeeded);
        assert_eq!(result.body_event.nutrition, 0.6);
        assert!(world.entity(food).unwrap().is_consumed());

        world
            .emit_player_tokens(
                None,
                Vec3f::new(-1.0, 0.0, 0.0),
                vec![alife_core::LanguageTokenId::new(42).unwrap()],
            )
            .unwrap();
        food
    }

    fn task_4_1_record_state(
        world: &HeadlessWorld,
        organism_id: OrganismId,
    ) -> WorldOrganismRecord {
        world.organism_registry().get(organism_id).unwrap().clone()
    }

    #[test]
    fn try_advance_tick_updates_all_registered_biology_and_resource_lifecycle_in_stable_order_and_rolls_back_late_failure(
    ) {
        let mut forward = task_4_1_world_with_registration_order(&[
            TASK_4_1_LOW_ORGANISM,
            TASK_4_1_HIGH_ORGANISM,
        ]);
        let mut reverse = task_4_1_world_with_registration_order(&[
            TASK_4_1_HIGH_ORGANISM,
            TASK_4_1_LOW_ORGANISM,
        ]);
        let forward_food = task_4_1_consume_and_prepare_resource(&mut forward);
        let reverse_food = task_4_1_consume_and_prepare_resource(&mut reverse);

        let before_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let before_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let expected_low = before_low
            .biochemistry()
            .advance(
                Tick::new(1),
                alife_core::BodyEventDelta::zero(),
                before_low.phenotype(),
            )
            .unwrap();
        let expected_high = before_high
            .biochemistry()
            .advance(
                Tick::new(1),
                alife_core::BodyEventDelta::zero(),
                before_high.phenotype(),
            )
            .unwrap();

        let mut late_failure = forward.clone();
        let before_failure_tick = late_failure.tick();
        let before_failure_low = task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM);
        let before_failure_high = task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM);
        let before_failure_objects = late_failure.object_snapshots();
        let before_failure_ecology = late_failure.ecology().clone();
        let before_failure_metrics = late_failure.ecology_metrics();
        let before_failure_speech = late_failure.audible_utterances();
        let before_failure_touched = late_failure.last_touched_entities.clone();
        let before_failure_last_action = late_failure.last_action_result.clone();
        let before_failure_signature = late_failure.canonical_signature_digest().unwrap();
        late_failure.inject_tick_late_failure_after_first_organism_for_test();

        assert_eq!(
            late_failure.try_advance_tick(),
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        );
        assert_eq!(late_failure.tick(), before_failure_tick);
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM),
            before_failure_low
        );
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM),
            before_failure_high
        );
        assert_eq!(late_failure.object_snapshots(), before_failure_objects);
        assert_eq!(late_failure.ecology(), &before_failure_ecology);
        assert_eq!(late_failure.ecology_metrics(), before_failure_metrics);
        assert_eq!(late_failure.audible_utterances(), before_failure_speech);
        assert_eq!(late_failure.last_touched_entities, before_failure_touched);
        assert_eq!(late_failure.last_action_result, before_failure_last_action);
        assert_eq!(
            late_failure.canonical_signature_digest().unwrap(),
            before_failure_signature
        );

        assert_eq!(forward.try_advance_tick().unwrap(), Tick::new(1));
        assert_eq!(reverse.try_advance_tick().unwrap(), Tick::new(1));
        assert_eq!(
            forward
                .organism_registry()
                .get(TASK_4_1_LOW_ORGANISM)
                .unwrap()
                .biochemistry(),
            &expected_low
        );
        assert_eq!(
            forward
                .organism_registry()
                .get(TASK_4_1_HIGH_ORGANISM)
                .unwrap()
                .biochemistry(),
            &expected_high
        );
        assert_ne!(
            expected_low.homeostasis,
            before_low.biochemistry().homeostasis
        );
        assert_ne!(
            expected_high.homeostasis,
            before_high.biochemistry().homeostasis
        );

        for (world, food) in [(&forward, forward_food), (&reverse, reverse_food)] {
            assert!(!world.entity(food).unwrap().is_consumed());
            assert_eq!(world.entity(food).unwrap().nutrition, 0.6);
            assert_eq!(world.ecology_metrics().resources_regrown, 1);
            let resource = world
                .ecology()
                .resources
                .iter()
                .find(|resource| resource.object_id == food)
                .unwrap();
            assert_eq!(resource.consumed_at_tick, None);
            assert_eq!(resource.last_regrown_tick, Some(Tick::new(1)));
            assert!(!resource.low_salience_marker);
        }

        assert_eq!(
            forward.canonical_signature_digest().unwrap(),
            reverse.canonical_signature_digest().unwrap()
        );
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            assert_eq!(
                task_4_1_record_state(&forward, organism_id),
                task_4_1_record_state(&reverse, organism_id)
            );
        }
    }

    #[test]
    fn try_advance_tick_advances_development_age_health_and_death_in_stable_order_and_rolls_back_late_failure(
    ) {
        let mut forward = task_4_1_world_with_registration_order(&[
            TASK_4_1_LOW_ORGANISM,
            TASK_4_1_HIGH_ORGANISM,
        ]);
        let mut reverse = task_4_1_world_with_registration_order(&[
            TASK_4_1_HIGH_ORGANISM,
            TASK_4_1_LOW_ORGANISM,
        ]);
        let hazard_spec = WorldEditorSpawnSpec {
            label: "terminal-hazard".to_owned(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            // One walking interval contacts only the low organism.
            position: Vec3f::new(0.05, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: 1.0,
            radius: 0.075,
            token_id: None,
        };
        let forward_hazard = forward.editor_spawn_object(hazard_spec.clone()).unwrap();
        let reverse_hazard = reverse.editor_spawn_object(hazard_spec).unwrap();

        for world in [&mut forward, &mut reverse] {
            for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
                world
                    .organism_registry
                    .with_biology_mut(organism_id, |biology| {
                        biology.cadence.metabolism_ticks = 1;
                        biology.cadence.development_ticks = 1;
                        if organism_id == TASK_4_1_LOW_ORGANISM {
                            biology.body.set_health(0.01)?;
                        }
                        Ok(())
                    })
                    .unwrap();
            }
        }

        let before_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let before_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let next_tick = Tick::new(1);
        let expected_low_development = before_low
            .phenotype()
            .development_state_at(next_tick)
            .unwrap();
        let expected_high_biology = before_high
            .biochemistry()
            .advance(
                next_tick,
                alife_core::BodyEventDelta::zero(),
                before_high.phenotype(),
            )
            .unwrap();
        let forward_low_entity = forward.entity_id("agent-low").unwrap();
        let reverse_low_entity = reverse.entity_id("agent-low").unwrap();
        let forward_action = forward
            .apply_registered_command(
                &HeadlessWorldCommand::structured(
                    TASK_4_1_LOW_ORGANISM,
                    HeadlessActionIds::APPROACH,
                    ActionKind::Move,
                    Some(forward_hazard),
                    Some(forward.entity(forward_hazard).unwrap().position),
                )
                .unwrap(),
                forward_low_entity,
                next_tick,
            )
            .unwrap();
        let reverse_action = reverse
            .apply_registered_command(
                &HeadlessWorldCommand::structured(
                    TASK_4_1_LOW_ORGANISM,
                    HeadlessActionIds::APPROACH,
                    ActionKind::Move,
                    Some(reverse_hazard),
                    Some(reverse.entity(reverse_hazard).unwrap().position),
                )
                .unwrap(),
                reverse_low_entity,
                next_tick,
            )
            .unwrap();
        for action in [&forward_action, &reverse_action] {
            assert!(action.action_result.execution.succeeded);
            assert_eq!(action.action_result.body_event.damage, 1.0);
            assert_eq!(action.biology_after.body.health, 0.0);
            assert!(action.biology_after.body.energy < before_low.biochemistry().body.energy);
        }

        let mut late_failure = forward.clone();
        let before_failure_tick = late_failure.tick();
        let before_failure_low = task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM);
        let before_failure_high = task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM);
        let before_failure_objects = late_failure.object_snapshots();
        let before_failure_ecology = late_failure.ecology().clone();
        let before_failure_metrics = late_failure.ecology_metrics();
        let before_failure_speech = late_failure.audible_utterances();
        let before_failure_touched = late_failure.last_touched_entities.clone();
        let before_failure_last_action = late_failure.last_action_result.clone();
        let before_failure_signature = late_failure.canonical_signature_digest().unwrap();
        late_failure.inject_tick_late_failure_after_first_organism_for_test();

        assert_eq!(
            late_failure.try_advance_tick(),
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        );
        assert_eq!(late_failure.tick(), before_failure_tick);
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM),
            before_failure_low
        );
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM),
            before_failure_high
        );
        assert_eq!(late_failure.object_snapshots(), before_failure_objects);
        assert_eq!(late_failure.ecology(), &before_failure_ecology);
        assert_eq!(late_failure.ecology_metrics(), before_failure_metrics);
        assert_eq!(late_failure.audible_utterances(), before_failure_speech);
        assert_eq!(late_failure.last_touched_entities, before_failure_touched);
        assert_eq!(late_failure.last_action_result, before_failure_last_action);
        assert_eq!(
            late_failure.canonical_signature_digest().unwrap(),
            before_failure_signature
        );

        assert_eq!(forward.try_advance_tick().unwrap(), next_tick);
        assert_eq!(reverse.try_advance_tick().unwrap(), next_tick);
        let forward_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let forward_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        assert_eq!(forward_low.age_at(next_tick).unwrap(), next_tick);
        assert_eq!(forward_high.age_at(next_tick).unwrap(), next_tick);
        assert_eq!(forward_low.biochemistry().development.age_ticks, next_tick);
        assert_eq!(
            forward_low.biochemistry().development.maturation,
            expected_low_development.maturation.raw()
        );
        assert_ne!(
            forward_low.biochemistry().development.maturation,
            before_low.biochemistry().development.maturation
        );
        assert_eq!(forward_low.biochemistry().body.health, 0.0);
        assert_eq!(
            forward_low.biochemistry().body.energy,
            forward_action.biology_after.body.energy
        );
        assert_eq!(forward_low.lifecycle().death_tick(), Some(next_tick));
        assert!(!forward_low.lifecycle().is_alive());
        assert!(forward_high.lifecycle().is_alive());
        assert_eq!(forward_high.biochemistry().development.age_ticks, next_tick);
        assert_eq!(
            forward_high.biochemistry().body.health,
            before_high.biochemistry().body.health
        );
        assert_eq!(
            forward_high.biochemistry().body.energy,
            expected_high_biology.body.energy
        );
        for (before, after) in [(&before_low, &forward_low), (&before_high, &forward_high)] {
            assert_eq!(after.archive(), before.archive());
            assert_eq!(after.world_entity_id(), before.world_entity_id());
        }
        assert_eq!(
            forward.canonical_signature_digest().unwrap(),
            reverse.canonical_signature_digest().unwrap()
        );
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            assert_eq!(
                task_4_1_record_state(&forward, organism_id),
                task_4_1_record_state(&reverse, organism_id)
            );
        }
    }

    #[test]
    fn try_advance_tick_applies_organ_aging_in_stable_order_and_rolls_back() {
        let mut forward = task_4_1_world_with_registration_order(&[
            TASK_4_1_LOW_ORGANISM,
            TASK_4_1_HIGH_ORGANISM,
        ]);
        let mut reverse = task_4_1_world_with_registration_order(&[
            TASK_4_1_HIGH_ORGANISM,
            TASK_4_1_LOW_ORGANISM,
        ]);
        let _forward_food = task_4_1_consume_and_prepare_resource(&mut forward);
        let _reverse_food = task_4_1_consume_and_prepare_resource(&mut reverse);

        let before_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let before_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let low_maximum =
            alife_core::PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(before_low.phenotype());
        let high_maximum =
            alife_core::PassiveBodyUpkeepPolicy::maximum_lifespan_ticks(before_high.phenotype());
        // Founder seed variation no longer changes the shared v2 body
        // foundation's inherited aging reference.
        assert_eq!(low_maximum, high_maximum);
        assert!(low_maximum > 0);
        let next_tick = Tick::new(low_maximum);
        let current_tick = Tick::new(next_tick.raw().saturating_sub(1));

        for world in [&mut forward, &mut reverse] {
            // Isolate organ wear from physical peer contact.
            let peer = world.entity_id("agent-high").unwrap();
            world
                .editor_move_object(peer, Vec3f::new(2.0, 0.0, 0.0))
                .unwrap();
            world.tick = current_tick;
            for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
                let phenotype = world
                    .organism_registry
                    .get(organism_id)
                    .unwrap()
                    .phenotype()
                    .clone();
                let biology = alife_core::BiochemistryState::new(&phenotype, current_tick).unwrap();
                world
                    .organism_registry
                    .with_biology_mut(organism_id, |current| {
                        *current = biology;
                        Ok(())
                    })
                    .unwrap();
            }
        }

        let expected_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let expected_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let expected_low_biology = if expected_low.biochemistry().tick == next_tick {
            *expected_low.biochemistry()
        } else {
            expected_low
                .biochemistry()
                .advance(
                    next_tick,
                    alife_core::BodyEventDelta::zero(),
                    expected_low.phenotype(),
                )
                .unwrap()
        };
        let expected_high_biology = if expected_high.biochemistry().tick == next_tick {
            *expected_high.biochemistry()
        } else {
            expected_high
                .biochemistry()
                .advance(
                    next_tick,
                    alife_core::BodyEventDelta::zero(),
                    expected_high.phenotype(),
                )
                .unwrap()
        };

        let mut age_disabled = forward.clone();
        age_disabled.disable_age_death = true;
        assert_ne!(
            age_disabled.canonical_signature_digest().unwrap(),
            forward.canonical_signature_digest().unwrap()
        );
        age_disabled.try_advance_tick().unwrap();
        for (organism_id, expected_biology) in [
            (TASK_4_1_LOW_ORGANISM, expected_low_biology),
            (TASK_4_1_HIGH_ORGANISM, expected_high_biology),
        ] {
            let record = task_4_1_record_state(&age_disabled, organism_id);
            assert!(record.lifecycle().is_alive());
            assert_eq!(record.age_at(next_tick).unwrap(), next_tick);
            assert!(record.biochemistry().body.health > expected_biology.body.health);
        }
        // Already-sealed biology at the next tick still retires on depleted
        // reserves or failed organs while further age-related wear is disabled.
        let terminal_tick = Tick::new(next_tick.raw() + 1);
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            let record = task_4_1_record_state(&age_disabled, organism_id);
            let mut biology = alife_core::BiochemistryState::new_with_age(
                record.phenotype(),
                terminal_tick,
                record.age_at(terminal_tick).unwrap(),
            )
            .unwrap();
            if organism_id == TASK_4_1_LOW_ORGANISM {
                biology.body.set_energy(0.0).unwrap();
                assert!(biology.body.health > 0.0);
            } else {
                biology.body.set_health(0.0).unwrap();
                assert!(biology.body.energy > 0.0);
            }
            age_disabled
                .organism_registry
                .with_biology_mut(organism_id, |current| {
                    *current = biology;
                    Ok(())
                })
                .unwrap();
        }
        age_disabled.try_advance_tick().unwrap();
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            assert_eq!(
                task_4_1_record_state(&age_disabled, organism_id)
                    .lifecycle()
                    .death_tick(),
                Some(terminal_tick)
            );
        }

        let mut late_failure = forward.clone();
        let before_failure_tick = late_failure.tick();
        let before_failure_low = task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM);
        let before_failure_high = task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM);
        let before_failure_objects = late_failure.object_snapshots();
        let before_failure_ecology = late_failure.ecology().clone();
        let before_failure_metrics = late_failure.ecology_metrics();
        let before_failure_speech = late_failure.audible_utterances();
        let before_failure_touched = late_failure.last_touched_entities.clone();
        let before_failure_last_action = late_failure.last_action_result.clone();
        let before_failure_signature = late_failure.canonical_signature_digest().unwrap();
        late_failure.inject_tick_late_failure_after_first_organism_for_test();

        assert_eq!(
            late_failure.try_advance_tick(),
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        );
        assert_eq!(late_failure.tick(), before_failure_tick);
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM),
            before_failure_low
        );
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM),
            before_failure_high
        );
        assert_eq!(late_failure.object_snapshots(), before_failure_objects);
        assert_eq!(late_failure.ecology(), &before_failure_ecology);
        assert_eq!(late_failure.ecology_metrics(), before_failure_metrics);
        assert_eq!(late_failure.audible_utterances(), before_failure_speech);
        assert_eq!(late_failure.last_touched_entities, before_failure_touched);
        assert_eq!(late_failure.last_action_result, before_failure_last_action);
        assert_eq!(
            late_failure.canonical_signature_digest().unwrap(),
            before_failure_signature
        );

        assert_eq!(forward.try_advance_tick().unwrap(), next_tick);
        assert_eq!(reverse.try_advance_tick().unwrap(), next_tick);
        let forward_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let forward_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        assert_eq!(forward_low.biochemistry(), &expected_low_biology);
        assert_eq!(forward_high.biochemistry(), &expected_high_biology);
        for record in [&forward_low, &forward_high] {
            assert_eq!(record.age_at(next_tick).unwrap(), next_tick);
            assert!(record.biochemistry().body.health > 0.0);
            assert!(record.biochemistry().body.energy > 0.0);
            assert_eq!(record.archive(), {
                if record.organism_id() == TASK_4_1_LOW_ORGANISM {
                    before_low.archive()
                } else {
                    before_high.archive()
                }
            });
            assert_eq!(record.world_entity_id(), {
                if record.organism_id() == TASK_4_1_LOW_ORGANISM {
                    before_low.world_entity_id()
                } else {
                    before_high.world_entity_id()
                }
            });
        }
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            let record = task_4_1_record_state(&forward, organism_id);
            assert!(record.lifecycle().is_alive());
            assert!(record.biochemistry().body.health < 1.0);
        }
        assert_eq!(
            forward.canonical_signature_digest().unwrap(),
            reverse.canonical_signature_digest().unwrap()
        );
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            assert_eq!(
                task_4_1_record_state(&forward, organism_id),
                task_4_1_record_state(&reverse, organism_id)
            );
        }
    }

    #[test]
    fn try_advance_tick_applies_passive_upkeep_in_stable_order_and_rolls_back() {
        let mut forward = task_4_1_world_with_registration_order(&[
            TASK_4_1_LOW_ORGANISM,
            TASK_4_1_HIGH_ORGANISM,
        ]);
        let mut reverse = task_4_1_world_with_registration_order(&[
            TASK_4_1_HIGH_ORGANISM,
            TASK_4_1_LOW_ORGANISM,
        ]);
        let _forward_food = task_4_1_consume_and_prepare_resource(&mut forward);
        let _reverse_food = task_4_1_consume_and_prepare_resource(&mut reverse);

        let baseline = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let mut one_tick_cadence = baseline.biochemistry().cadence;
        one_tick_cadence.metabolism_ticks = 1;
        one_tick_cadence.development_ticks = 1;
        let expected_upkeep = alife_core::PassiveBodyUpkeepPolicy::upkeep_event(
            baseline.phenotype(),
            one_tick_cadence,
            1,
        );
        let expected_upkeep_cost = -expected_upkeep.energy;
        assert!(expected_upkeep_cost > 0.0);
        // Every organ receives a positive share of upkeep. Start above zero
        // but below even the smallest share so the passive cost is causal to
        // the terminal transition.
        let low_energy = expected_upkeep_cost * 0.05;

        for world in [&mut forward, &mut reverse] {
            for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
                world
                    .organism_registry
                    .with_biology_mut(organism_id, |biology| {
                        biology.cadence = one_tick_cadence;
                        if organism_id == TASK_4_1_LOW_ORGANISM {
                            biology.body.set_energy(low_energy)?;
                        }
                        Ok(())
                    })
                    .unwrap();
            }
        }

        let before_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let before_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        let next_tick = Tick::new(1);
        let expected_high_biology = before_high
            .biochemistry()
            .advance(
                next_tick,
                // The touching low-energy peer is alive during this interval,
                // even though upkeep retires it at the boundary.
                alife_core::BodyEventDelta {
                    social_contact: PEER_TOUCH_PER_INTERVAL,
                    ..alife_core::BodyEventDelta::zero()
                },
                before_high.phenotype(),
            )
            .unwrap();
        let expected_development = before_high
            .phenotype()
            .development_state_at(next_tick)
            .unwrap();

        let mut late_failure = forward.clone();
        let before_failure_tick = late_failure.tick();
        let before_failure_low = task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM);
        let before_failure_high = task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM);
        let before_failure_objects = late_failure.object_snapshots();
        let before_failure_ecology = late_failure.ecology().clone();
        let before_failure_metrics = late_failure.ecology_metrics();
        let before_failure_speech = late_failure.audible_utterances();
        let before_failure_touched = late_failure.last_touched_entities.clone();
        let before_failure_last_action = late_failure.last_action_result.clone();
        let before_failure_signature = late_failure.canonical_signature_digest().unwrap();
        late_failure.inject_tick_late_failure_after_first_organism_for_test();

        assert_eq!(
            late_failure.try_advance_tick(),
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        );
        assert_eq!(late_failure.tick(), before_failure_tick);
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_LOW_ORGANISM),
            before_failure_low
        );
        assert_eq!(
            task_4_1_record_state(&late_failure, TASK_4_1_HIGH_ORGANISM),
            before_failure_high
        );
        assert_eq!(late_failure.object_snapshots(), before_failure_objects);
        assert_eq!(late_failure.ecology(), &before_failure_ecology);
        assert_eq!(late_failure.ecology_metrics(), before_failure_metrics);
        assert_eq!(late_failure.audible_utterances(), before_failure_speech);
        assert_eq!(late_failure.last_touched_entities, before_failure_touched);
        assert_eq!(late_failure.last_action_result, before_failure_last_action);
        assert_eq!(
            late_failure.canonical_signature_digest().unwrap(),
            before_failure_signature
        );

        assert_eq!(forward.try_advance_tick().unwrap(), next_tick);
        assert_eq!(reverse.try_advance_tick().unwrap(), next_tick);
        let forward_low = task_4_1_record_state(&forward, TASK_4_1_LOW_ORGANISM);
        let forward_high = task_4_1_record_state(&forward, TASK_4_1_HIGH_ORGANISM);
        assert_eq!(forward_high.biochemistry(), &expected_high_biology);
        assert!(forward_high.biochemistry().body.energy > 0.0);
        assert_eq!(forward_low.biochemistry().body.energy, 0.0);
        assert_eq!(forward_low.lifecycle().death_tick(), Some(next_tick));
        assert!(!forward_low.lifecycle().is_alive());
        assert!(forward_high.lifecycle().is_alive());
        for record in [&forward_low, &forward_high] {
            assert_eq!(record.age_at(next_tick).unwrap(), next_tick);
            assert_eq!(record.biochemistry().development.age_ticks, next_tick);
            assert_eq!(
                record.biochemistry().development.maturation,
                expected_development.maturation.raw()
            );
        }
        for (before, after) in [(&before_low, &forward_low), (&before_high, &forward_high)] {
            assert_eq!(after.archive(), before.archive());
            assert_eq!(after.world_entity_id(), before.world_entity_id());
        }
        assert_eq!(
            forward.canonical_signature_digest().unwrap(),
            reverse.canonical_signature_digest().unwrap()
        );
        for organism_id in [TASK_4_1_LOW_ORGANISM, TASK_4_1_HIGH_ORGANISM] {
            assert_eq!(
                task_4_1_record_state(&forward, organism_id),
                task_4_1_record_state(&reverse, organism_id)
            );
        }
    }
}

#[cfg(test)]
mod task_4_3a2_tests {
    use super::*;

    mod mating_reach;

    const MATERNAL_ID: OrganismId = OrganismId(7);
    const PATERNAL_ID: OrganismId = OrganismId(19);
    const FOUNDATION_ID: u64 = 10;
    const COMPATIBILITY_FAMILY_ID: u64 = 7;

    fn founder(seed: u64, compatibility_family_id: u64) -> alife_core::CreatureGenome {
        let mut genome = alife_core::CreatureGenome::early_mammal_founder(
            seed,
            alife_core::FoundationGeneticIdentity::new(
                FOUNDATION_ID,
                1,
                compatibility_family_id,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        genome.reproduction.fertility = alife_core::ContinuousLocus::mean(1.0, 1.0).unwrap();
        genome
    }

    fn prepared_world(
        paternal_position: Vec3f,
        paternal_compatibility_family_id: u64,
    ) -> (HeadlessWorld, Tick) {
        prepared_world_with_birth_ticks(
            paternal_position,
            paternal_compatibility_family_id,
            Tick::ZERO,
            Tick::ZERO,
        )
    }

    fn prepared_world_with_birth_ticks(
        paternal_position: Vec3f,
        paternal_compatibility_family_id: u64,
        maternal_birth_tick: Tick,
        paternal_birth_tick: Tick,
    ) -> (HeadlessWorld, Tick) {
        prepared_world_with_genes(
            paternal_position,
            paternal_compatibility_family_id,
            maternal_birth_tick,
            paternal_birth_tick,
            |_| {},
        )
    }

    fn prepared_world_with_genes(
        paternal_position: Vec3f,
        paternal_compatibility_family_id: u64,
        maternal_birth_tick: Tick,
        paternal_birth_tick: Tick,
        mut edit: impl FnMut(&mut alife_core::CreatureGenome),
    ) -> (HeadlessWorld, Tick) {
        let mut maternal_genome = founder(0xE10_43A1, COMPATIBILITY_FAMILY_ID);
        let mut paternal_genome = founder(0xE10_43B3, paternal_compatibility_family_id);
        edit(&mut maternal_genome);
        edit(&mut paternal_genome);
        let maternal_phenotype = maternal_genome.express().unwrap();
        let paternal_phenotype = paternal_genome.express().unwrap();
        let reproduction_period =
            u64::from(alife_core::BiochemistryCadence::early_mammal().reproduction_ticks);
        let first_post_puberty_boundary =
            ((maternal_phenotype.development.puberty_tick.raw() / reproduction_period) + 1)
                * reproduction_period;
        let current_tick = Tick(first_post_puberty_boundary - 1);
        let next_tick = Tick(first_post_puberty_boundary);
        let maternal_biology = alife_core::BiochemistryState::new_with_age(
            &maternal_phenotype,
            current_tick,
            Tick(current_tick.raw() - maternal_birth_tick.raw()),
        )
        .unwrap();
        let paternal_biology = alife_core::BiochemistryState::new_with_age(
            &paternal_phenotype,
            current_tick,
            Tick(current_tick.raw() - paternal_birth_tick.raw()),
        )
        .unwrap();
        let mut world = HeadlessScenarioBuilder::new(43_002)
            .agent("parent-maternal", MATERNAL_ID, Vec3f::ZERO)
            .agent("parent-paternal", PATERNAL_ID, paternal_position)
            .build()
            .unwrap();
        let maternal_entity = world.entity_id("parent-maternal").unwrap();
        let paternal_entity = world.entity_id("parent-paternal").unwrap();
        world.tick = current_tick;
        world
            .register_organism_record(
                WorldOrganismRecord::new(
                    MATERNAL_ID,
                    maternal_entity,
                    maternal_genome,
                    maternal_phenotype,
                    maternal_biology,
                    maternal_birth_tick,
                )
                .unwrap(),
            )
            .unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(
                    PATERNAL_ID,
                    paternal_entity,
                    paternal_genome,
                    paternal_phenotype,
                    paternal_biology,
                    paternal_birth_tick,
                )
                .unwrap(),
            )
            .unwrap();
        for organism_id in [MATERNAL_ID, PATERNAL_ID] {
            world
                .organism_registry
                .with_biology_mut(organism_id, |biology| {
                    biology.homeostasis.drives.reproductive_drive = 1.0;
                    biology.homeostasis.hormones.developmental_hormone = 1.0;
                    Ok(())
                })
                .unwrap();
        }
        let mut habitats = world.habitat_authority().clone();
        for organism_id in [MATERNAL_ID, PATERNAL_ID] {
            habitats
                .register_creature(
                    organism_id,
                    crate::habitat::HabitatId::DEFAULT_WILD,
                    Tick::ZERO,
                )
                .unwrap();
        }
        world.replace_habitat_authority(habitats).unwrap();
        (world, next_tick)
    }

    fn records(world: &HeadlessWorld) -> Vec<WorldOrganismRecord> {
        let mut records = world
            .organism_registry()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        records.sort_unstable_by_key(|record| record.organism_id().raw());
        records
    }

    #[test]
    fn juveniles_do_not_trigger_a_mating_response_in_either_direction() {
        let (world, next_tick) = prepared_world_with_birth_ticks(
            Vec3f::new(0.5, 0.0, 0.0),
            COMPATIBILITY_FAMILY_ID,
            Tick::ZERO,
            Tick(600),
        );
        assert!(
            !world
                .organism_registry()
                .get(PATERNAL_ID)
                .unwrap()
                .biochemistry()
                .development
                .puberty_reached
        );
        for id in [MATERNAL_ID, PATERNAL_ID] {
            assert_eq!(world.mating_response(id, next_tick).unwrap(), 0.0);
        }
    }

    fn push_partner(world: &mut HeadlessWorld) {
        let target = world.agent_entity_id(PATERNAL_ID).unwrap();
        let command = HeadlessWorldCommand::push(MATERNAL_ID, target).unwrap();
        assert!(world.apply_command(&command).unwrap().execution.succeeded);
    }

    #[test]
    fn proximity_alone_never_conceives_and_a_push_works_between_boundaries() {
        let (mut world, _) = prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        world.try_advance_tick().unwrap();
        assert_eq!(world.organism_registry().len(), 2);
        push_partner(&mut world);
        let mut replay = HeadlessWorld::from_save_state(&world.save_state()).unwrap();
        for w in [&mut world, &mut replay] {
            w.try_advance_tick().unwrap();
            assert_eq!(w.organism_registry().len(), 3);
        }
    }

    #[test]
    fn nearby_ready_compatible_parents_create_one_deterministic_newborn() {
        let (mut forward, next_tick) =
            prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        let (mut replay, replay_next_tick) =
            prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        for (own_id, other_id) in [(MATERNAL_ID, PATERNAL_ID), (PATERNAL_ID, MATERNAL_ID)] {
            let own = forward.organism_registry().get(own_id).unwrap();
            let other = forward.organism_registry().get(other_id).unwrap();
            let expected = own.phenotype().reproduction.mate_response(
                own.phenotype(),
                other.phenotype(),
                other.biochemistry().body.health,
            );
            assert_eq!(
                forward.mating_response(own_id, next_tick).unwrap(),
                expected
            );
        }
        let expected_child_id = OrganismId(forward.next_organism_id);
        let maternal_genome_id = forward
            .organism_registry()
            .get(MATERNAL_ID)
            .unwrap()
            .genome()
            .id;
        let paternal_genome_id = forward
            .organism_registry()
            .get(PATERNAL_ID)
            .unwrap()
            .genome()
            .id;

        for world in [&mut forward, &mut replay] {
            push_partner(world);
        }
        assert_eq!(forward.try_advance_tick().unwrap(), next_tick);
        assert_eq!(replay.try_advance_tick().unwrap(), replay_next_tick);
        assert_eq!(forward.object_count(), 3);
        assert_eq!(forward.organism_registry().iter().count(), 3);
        let child = forward.organism_registry().get(expected_child_id).unwrap();
        let child_object = forward.entity(child.world_entity_id()).unwrap();
        assert_eq!(child_object.kind, WorldObjectKind::Agent);
        assert_eq!(child_object.organism_id, Some(expected_child_id));
        assert_eq!(
            child_object.label,
            format!("organism-{}", expected_child_id.raw())
        );
        assert_eq!(child_object.position, Vec3f::new(0.25, 0.0, 0.0));
        assert_eq!(
            child.genome().parent_genome_ids,
            vec![maternal_genome_id, paternal_genome_id]
        );
        assert_eq!(child.phenotype(), &child.genome().express().unwrap());
        let parents_before =
            records(&prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID).0);
        let spent: f32 = parents_before
            .iter()
            .map(|parent| {
                parent.biochemistry().body.energy
                    - forward
                        .organism_registry()
                        .get(parent.organism_id())
                        .unwrap()
                        .biochemistry()
                        .body
                        .energy
            })
            .sum();
        assert!(spent > 0.0 && spent < 0.11);
        assert_eq!(child.biochemistry().body.energy, 1.0);
        assert_eq!(child.biochemistry().development.age_ticks, Tick::ZERO);
        assert_eq!(child.birth_tick(), next_tick);
        assert!(child.lifecycle().is_alive());
        let maternal_habitat = forward
            .habitat_authority()
            .membership(MATERNAL_ID)
            .unwrap()
            .habitat_id;
        let child_membership = forward
            .habitat_authority()
            .membership(expected_child_id)
            .expect("canonical birth must atomically install habitat membership");
        assert_eq!(child_membership.habitat_id, maternal_habitat);
        assert_eq!(child_membership.entered_tick, next_tick);
        assert_eq!(
            replay
                .habitat_authority()
                .membership(expected_child_id)
                .unwrap(),
            child_membership
        );
        assert_eq!(child.archive(), &Default::default());
        assert_ne!(child.genome().conception_seed, 0);
        assert_eq!(child.phenotype().lineage_id, child.genome().lineage_id);
        assert_eq!(records(&forward), records(&replay));
        assert_eq!(
            forward.canonical_signature_digest().unwrap(),
            replay.canonical_signature_digest().unwrap()
        );
    }

    #[test]
    fn derived_living_capacity_blocks_ready_conception() {
        let (mut world, next_tick) =
            prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        let mut ecology = world.ecology().clone();
        ecology.config = EcologyConfig {
            max_world_objects: 4,
            max_resource_records: 2,
            ..ecology.config
        };
        world.configure_ecology(ecology).unwrap();
        let before_next_organism_id = world.next_organism_id;
        push_partner(&mut world);
        let before_agent_ids = world.organism_entity_ids();

        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert_eq!(world.tick(), next_tick);
        assert_eq!(world.next_organism_id, before_next_organism_id);
        assert_eq!(world.organism_entity_ids(), before_agent_ids);
        assert_eq!(world.organism_registry().iter().count(), 2);
        for organism_id in [MATERNAL_ID, PATERNAL_ID] {
            assert_eq!(
                world
                    .organism_registry()
                    .get(organism_id)
                    .unwrap()
                    .biochemistry()
                    .tick,
                next_tick
            );
        }
    }

    #[test]
    fn distant_or_genetically_incompatible_parents_receive_no_conception() {
        for (position, compatibility_family_id) in [
            (Vec3f::new(10.0, 0.0, 0.0), COMPATIBILITY_FAMILY_ID),
            (Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID + 1),
        ] {
            let (mut world, next_tick) = prepared_world(position, compatibility_family_id);
            assert_eq!(world.try_advance_tick().unwrap(), next_tick);
            assert_eq!(world.object_count(), 2);
            assert_eq!(world.organism_registry().iter().count(), 2);
            for organism_id in [MATERNAL_ID, PATERNAL_ID] {
                let record = world.organism_registry().get(organism_id).unwrap();
                assert_eq!(record.biochemistry().reproduction.mating_opportunity, 0.0);
                assert!(!record.biochemistry().reproduction.ready);
            }
        }

        let (mut dead_parent_world, next_tick) =
            prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        dead_parent_world
            .organism_registry
            .mark_dead(PATERNAL_ID, dead_parent_world.tick())
            .unwrap();
        assert_eq!(dead_parent_world.try_advance_tick().unwrap(), next_tick);
        assert_eq!(dead_parent_world.object_count(), 2);
        assert_eq!(
            dead_parent_world
                .organism_registry()
                .get(MATERNAL_ID)
                .unwrap()
                .biochemistry()
                .reproduction
                .mating_opportunity,
            0.0
        );
        assert_eq!(
            dead_parent_world
                .organism_registry()
                .get(PATERNAL_ID)
                .unwrap()
                .biochemistry()
                .reproduction
                .mating_opportunity,
            0.0
        );
    }

    #[test]
    fn late_child_spawn_failure_preserves_tick_objects_registry_and_allocators() {
        let (mut world, next_tick) =
            prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        let expected_child_id = OrganismId(world.next_organism_id);
        world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: format!("organism-{}", expected_child_id.raw()),
                kind: WorldObjectKind::Food,
                organism_id: None,
                position: Vec3f::new(2.0, 0.0, 0.0),
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 0.5,
                token_id: None,
            })
            .unwrap();
        push_partner(&mut world);
        let before_signature = world.canonical_signature_digest().unwrap();
        let before_tick = world.tick();
        let before_objects = world.object_snapshots();
        let before_records = records(&world);
        let before_next_entity_id = world.next_entity_id;
        let before_next_organism_id = world.next_organism_id;
        let before_next_spawn_sequence = world.next_spawn_sequence;

        assert_eq!(
            world.try_advance_tick(),
            Err(ScaffoldContractError::InvalidId)
        );
        assert_eq!(world.tick(), before_tick);
        assert_eq!(world.object_snapshots(), before_objects);
        assert_eq!(records(&world), before_records);
        assert_eq!(world.next_entity_id, before_next_entity_id);
        assert_eq!(world.next_organism_id, before_next_organism_id);
        assert_eq!(world.next_spawn_sequence, before_next_spawn_sequence);
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            before_signature
        );
        assert_eq!(next_tick, Tick(before_tick.raw() + 1));
    }
}

#[cfg(test)]
mod eat_possession_tests {
    use super::*;
    use crate::{ActionLegality, ActionLegalityChecker};

    const ORGANISM: OrganismId = OrganismId(1);

    fn world() -> (HeadlessWorld, WorldEntityId) {
        let world = HeadlessScenarioBuilder::new(70_007)
            .agent("learner", ORGANISM, Vec3f::ZERO)
            .food("food", Vec3f::new(0.0, 0.0, 0.6), 0.6)
            .build()
            .unwrap();
        let food = world.entity_id("food").unwrap();
        (world, food)
    }

    fn assert_rejected(world: &mut HeadlessWorld, food: WorldEntityId) {
        let command = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        assert_eq!(
            world.check_action(&command),
            ActionLegality::BlockedByWorldState
        );
        let result = world.apply_command(&command).unwrap();
        assert!(!result.execution.succeeded);
        assert_eq!(
            result.execution.failure,
            Some(ReferenceActionFailure::MissingAffordance)
        );
        assert_eq!(result.body_event.nutrition, 0.0);
        assert!(!world.entity(food).unwrap().consumed);
        assert!(!world.ingestion_observations.contains_key(&ORGANISM.raw()));
    }

    #[test]
    fn reachable_loose_food_eat_acquires_only_then_later_eat_consumes_same_target() {
        let (mut world, food) = world();
        let command = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        let position_before = world.entity(food).unwrap().position;
        let ecology_before = world.ecology.clone();
        assert_eq!(world.check_action(&command), ActionLegality::Legal);
        let pickup = world.apply_command(&command).unwrap();
        assert_eq!(pickup.command, command);
        assert!(pickup.execution.succeeded);
        assert_eq!(
            pickup.execution.physical.contact,
            PhysicalContactKind::Touch
        );
        assert_eq!(pickup.execution.physical.target_entity, Some(food));
        assert_eq!(pickup.execution.physical.displacement, Vec3f::ZERO);
        assert_eq!(pickup.touched_entities, vec![food]);
        assert_eq!(pickup.body_event.nutrition, 0.0);
        assert_eq!(pickup.observation.homeostatic_delta.drives.hunger, 0.0);
        assert_eq!(pickup.observation.frustration_delta.raw(), 0.0);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM));
        assert!(!world.entity(food).unwrap().consumed);
        assert_eq!(world.entity(food).unwrap().nutrition, 0.6);
        let grip = HeadlessWorld::carry_grip(Vec3f::ZERO, 0.0);
        assert_eq!(world.entity(food).unwrap().position, grip);
        assert_eq!(
            world.entity(food).unwrap().grounded_physical.velocity,
            subtract(grip, position_before)
        );
        assert_eq!(world.ecology, ecology_before);
        assert!(!world.ingestion_observations.contains_key(&ORGANISM.raw()));

        world.advance_tick();
        let meal = world.apply_command(&command).unwrap();
        assert_eq!(meal.command, command);
        assert!(meal.execution.succeeded);
        assert_eq!(
            meal.execution.physical.contact,
            PhysicalContactKind::Consumed
        );
        assert_eq!(meal.execution.physical.target_entity, Some(food));
        assert_eq!(meal.body_event.nutrition, 0.6);
        assert!(world.entity(food).unwrap().consumed);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert!(world.ingestion_observations.contains_key(&ORGANISM.raw()));
        let stale = world.apply_command(&command).unwrap();
        assert!(!stale.execution.succeeded);
        assert_eq!(stale.body_event.nutrition, 0.0);
    }

    #[test]
    fn eat_pickup_rejects_blocked_grip_even_with_clear_body_to_food_contact() {
        let (mut world, food) = world();
        // Food is lateral and reachable, but the forward carry grip intersects
        // the solid wall. Acquisition must not teleport through it.
        world.terrain = Some(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 3,
                    depth: 3,
                    origin_x: -1.0,
                    origin_z: -1.0,
                    spacing: 1.0,
                    heights: vec![0.0; 9],
                    obstacles: vec![[0.4, -0.1, 0.6, 0.1, 0.0, 2.0]],
                    water_level: None,
                },
                crate::LocomotionLimits::default(),
            )
            .unwrap(),
        );
        assert!(world.physical_contact_reachable(Vec3f::ZERO, world.entity(food).unwrap().position));
        assert_rejected(&mut world, food);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        // Harm never bypasses this physical constraint either.
        world.objects.get_mut(&food.raw()).unwrap().hazard_pain = 0.3;
        assert_rejected(&mut world, food);
        // A genuine body turn to the unobstructed lateral target resolves the
        // grip path. Contact alone is not evidence of hand clearance.
        let turn = HeadlessWorldCommand::structured(
            ORGANISM,
            HeadlessActionIds::TURN_LEFT,
            ActionKind::Look,
            None,
            None,
        )
        .unwrap();
        for _ in 0..2 {
            assert!(world.apply_command(&turn).unwrap().execution.succeeded);
            world.advance_tick();
        }
        let pickup = world
            .apply_command(&HeadlessWorldCommand::eat(ORGANISM, food).unwrap())
            .unwrap();
        assert!(pickup.execution.succeeded);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM));
    }
}

#[cfg(test)]
mod nonvisual_perception_tests;

fn sphere_distance_squared(point: Vec3f, center: Vec3f) -> f64 {
    (f64::from(point.x) - f64::from(center.x)).powi(2)
        + (f64::from(point.y) - f64::from(center.y)).powi(2)
        + (f64::from(point.z) - f64::from(center.z)).powi(2)
}

/// None means outside. Overlapping motion may only separate monotonically:
/// squared distance has derivative 2*(radial_dot + t*|delta|²). Strictly
/// interior orthogonal motion separates; at the boundary require outward motion.
/// Shared by authoritative movement and bounded steering, not static placement.
fn sphere_start_escape(start: Vec3f, delta: [f64; 3], center: Vec3f, radius: f32) -> Option<bool> {
    let separation = sphere_distance_squared(start, center);
    let radius_squared = f64::from(radius).powi(2);
    if separation > radius_squared {
        return None;
    }
    let radial_dot = (f64::from(start.x) - f64::from(center.x)) * delta[0]
        + (f64::from(start.y) - f64::from(center.y)) * delta[1]
        + (f64::from(start.z) - f64::from(center.z)) * delta[2];
    let nonzero = delta.iter().any(|component| *component != 0.0);
    Some(nonzero && (radial_dot > 0.0 || (separation < radius_squared && radial_dot == 0.0)))
}

/// Closed swept sphere for body motion only. The center remains the authored
/// object position, including elevation. One expanded radius governs admission,
/// overlap, tangency and ranking; existing overlap can only escape monotonically.
/// f64 avoids f32 discriminant cancellation.
fn motion_sphere_entry(start: Vec3f, end: Vec3f, center: Vec3f, radius: f32) -> Option<f64> {
    let delta = [
        f64::from(end.x) - f64::from(start.x),
        f64::from(end.y) - f64::from(start.y),
        f64::from(end.z) - f64::from(start.z),
    ];
    let offset = [
        f64::from(center.x) - f64::from(start.x),
        f64::from(center.y) - f64::from(start.y),
        f64::from(center.z) - f64::from(start.z),
    ];
    let radius_squared = f64::from(radius).powi(2);
    if let Some(escaping) = sphere_start_escape(start, delta, center, radius) {
        return (!escaping).then_some(0.0);
    }
    let length_squared = delta.iter().map(|v| v * v).sum::<f64>();
    if length_squared == 0.0 {
        return None;
    }
    let middle = offset.iter().zip(delta).map(|(o, d)| o * d).sum::<f64>() / length_squared;
    let squared_distance = |t: f64| {
        offset
            .iter()
            .zip(delta)
            .map(|(o, d)| (o - t * d).powi(2))
            .sum::<f64>()
    };
    if squared_distance(middle.clamp(0.0, 1.0)) > radius_squared {
        return None;
    }
    let half_span = ((radius_squared - squared_distance(middle)).max(0.0) / length_squared).sqrt();
    Some((middle - half_span).clamp(0.0, 1.0))
}

#[cfg(test)]
mod body_clearance_tests;

mod translation_budget;

#[cfg(test)]
mod player_interaction_v1_tests;

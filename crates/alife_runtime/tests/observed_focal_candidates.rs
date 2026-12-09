use alife_core::*;
use alife_runtime::canonical_preparation::{
    route_focal_candidates, route_observed_focal_candidates,
};
use alife_world::*;

const OWN: OrganismId = OrganismId(1);
const PROFILE: SensorProfile = SensorProfile::GroundedTerrainVisionV1;

fn crowded_world() -> (HeadlessWorld, WorldEntityId) {
    let mut world = HeadlessScenarioBuilder::new(60_041)
        .agent("observer", OWN, Vec3f::ZERO)
        .build()
        .unwrap();
    let mut far = None;
    for i in 0..16 {
        let label = format!("object-{i}");
        world
            .spawn_toy(&label, Vec3f::new(1.0 + i as f32 * 0.3, 0.0, 0.2), true)
            .unwrap();
        let id = world.entity_id(&label).unwrap();
        world.editor_set_optical_opacity(id, 0.0).unwrap();
        far = Some(id);
    }
    (world, far.unwrap())
}

fn draft(world: &mut HeadlessWorld) -> (PerceptionFrameDraft, Option<GroundedCandidateBinding>) {
    world
        .perception_frame_draft_with_bindings(
            OWN,
            world.tick(),
            PROFILE,
            HomeostaticSnapshot::baseline(world.tick()),
        )
        .unwrap()
}

fn focus(draft: &PerceptionFrameDraft, identity: StableFocusIdentity) -> AttentionFrame {
    let summary = PeripheralSummary {
        identity,
        salience: SalienceComponents::default(),
        confidence: Confidence::new(1.0).unwrap(),
    };
    select_focal_targets(
        OWN,
        ExperienceSequenceId(1),
        draft.tick(),
        &[summary],
        HysteresisState::default(),
        AttentionSelectionPolicy::default(),
    )
    .unwrap()
}

#[test]
fn observed_far_focus_has_all_six_executable_opportunities() {
    let (mut world, far) = crowded_world();
    let (draft, binding) = draft(&mut world);
    assert_eq!(draft.grounded_object_slots().len(), 16);
    assert_eq!(draft.candidates().len(), 31);
    assert!(!draft
        .candidates()
        .iter()
        .any(|c| c.target.entity == Some(far)));
    let attention = focus(
        &draft,
        StableFocusIdentity::TrackedObject(draft.grounded_object_slots()[15].tracked_object_id),
    );
    let old = route_focal_candidates(&draft, &attention).unwrap();
    assert!(!old
        .candidates()
        .iter()
        .any(|c| c.target.entity == Some(far)));
    let routed = route_observed_focal_candidates(&draft, &attention, binding.as_ref()).unwrap();
    assert_eq!(routed.candidates().len(), 31);
    assert_eq!(
        routed.grounded_object_slots(),
        draft.grounded_object_slots()
    );
    assert_eq!(routed.body(), draft.body());
    assert_eq!(routed.sensory(), draft.sensory());
    assert_eq!(routed.profile_provenance(), draft.profile_provenance());
    assert_eq!(
        routed,
        route_observed_focal_candidates(&draft, &attention, binding.as_ref()).unwrap()
    );
    let actions = routed
        .candidates()
        .iter()
        .filter(|c| c.target.entity == Some(far))
        .collect::<Vec<_>>();
    assert_eq!(
        actions.len(),
        6,
        "an observed focal object lost all action access"
    );
    assert_eq!(
        actions.iter().map(|c| c.action_id).collect::<Vec<_>>(),
        vec![
            ActionKind::Inspect.canonical_id(),
            HeadlessActionIds::APPROACH,
            HeadlessActionIds::FLEE,
            HeadlessActionIds::EAT,
            HeadlessActionIds::GRAB,
            HeadlessActionIds::PLAY,
        ]
    );
    for (i, c) in actions.iter().enumerate() {
        assert_eq!(c.candidate_index, i as u16);
        assert_eq!(c.observation, CandidateObservationRef::ObjectSlot(15));
        assert_eq!(
            c.features,
            draft.grounded_object_slots()[15]
                .candidate_features()
                .unwrap()
        );
    }
    // All intrinsic/body/gaze/channel no-op descriptors keep their exact bits.
    let intrinsic = |d: &PerceptionFrameDraft| {
        d.candidates()
            .iter()
            .filter(|c| c.target == ActionTarget::NONE)
            .map(|c| {
                let mut c = *c;
                c.candidate_index = 0;
                c
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(intrinsic(&draft), intrinsic(&routed));
    assert_eq!(intrinsic(&routed).len(), 13);
    let approach = actions
        .iter()
        .find(|c| c.action_id == HeadlessActionIds::APPROACH)
        .unwrap();
    let start = world
        .entity(world.entity_id("observer").unwrap())
        .unwrap()
        .position;
    let outcome = world
        .apply_command(
            &approach
                .to_command(OWN, Confidence::new(1.0).unwrap())
                .unwrap(),
        )
        .unwrap();
    assert!(outcome.execution.succeeded);
    assert_ne!(
        world
            .entity(world.entity_id("observer").unwrap())
            .unwrap()
            .position,
        start
    );
    assert!(
        (0..16).all(|i| world.entity_id(&format!("object-{i}")).is_some()),
        "closer distractors must remain"
    );
}

#[test]
fn disappeared_out_of_range_behind_gaze_and_occluded_focus_never_reenters() {
    let (mut source, far) = crowded_world();
    let (seen, _) = draft(&mut source);
    let id = seen.grounded_object_slots()[15].tracked_object_id;
    for mode in 0..4 {
        let mut world = source.clone();
        match mode {
            0 => {
                world.editor_remove_object(far).unwrap();
            }
            1 => world
                .editor_move_object(far, Vec3f::new(9.0, 0.0, 0.2))
                .unwrap(),
            2 => world
                .editor_move_object(far, Vec3f::new(-5.5, 0.0, 0.2))
                .unwrap(),
            _ => {
                world
                    .editor_spawn_object(WorldEditorSpawnSpec {
                        label: "occluder".into(),
                        kind: WorldObjectKind::Obstacle,
                        organism_id: None,
                        position: Vec3f::new(3.5, 0.0, 0.2),
                        nutrition: 0.0,
                        hazard_pain: 0.0,
                        radius: 0.7,
                        token_id: None,
                    })
                    .unwrap();
            }
        }
        let (draft, binding) = draft(&mut world);
        assert!(
            !draft
                .grounded_object_slots()
                .iter()
                .any(|s| s.tracked_object_id == id),
            "mode {mode}"
        );
        let attention = focus(&draft, StableFocusIdentity::TrackedObject(id));
        let routed = route_observed_focal_candidates(&draft, &attention, binding.as_ref()).unwrap();
        assert_eq!(routed, draft);
        assert!(!routed
            .candidates()
            .iter()
            .any(|c| c.target.entity == Some(far)));
    }
}

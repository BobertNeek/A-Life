use alife_core::{
    ActionCommand, ActionKind, ActionTarget, BrainCapacityClass, Confidence, CreatureGenome,
    DurationTicks, FoundationGeneticIdentity, Intensity, OrganismId, PhysicalContactKind, Tick,
    Vec3f, WorldEntityId,
};
use alife_world::{
    HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, WorldEditorSpawnSpec,
    WorldObjectKind, WorldOrganismRecord,
};

fn step(intensity: f32) -> ActionCommand {
    ActionCommand::structured(
        OrganismId(1),
        HeadlessActionIds::STEP_FORWARD,
        ActionKind::Move,
        ActionTarget::new(None, None),
        Intensity::new(intensity).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

fn overlapping(reverse: bool, near_pain: f32, far_pain: f32) -> HeadlessWorld {
    let mut builder =
        HeadlessScenarioBuilder::new(4248).agent("creature", OrganismId(1), Vec3f::ZERO);
    let mut hazards = [("far", 0.7, far_pain), ("near", 0.15, near_pain)];
    if reverse {
        hazards.reverse();
    }
    for (label, x, pain) in hazards {
        builder = builder.hazard(label, Vec3f::new(x, 0.0, 0.0), pain);
    }
    builder.build().unwrap()
}

fn register(world: &mut HeadlessWorld) -> WorldEntityId {
    let agent = world.entity_id("creature").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        4248,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::newborn(OrganismId(1), agent, genome, phenotype, Tick::ZERO)
                .unwrap(),
        )
        .unwrap();
    agent
}

#[test]
fn movement_hazard_feedback_and_injury_are_independent_of_spawn_order() {
    let mut lower_pain_max_injury_delta = 0.0_f32;
    let mut higher_pain_min_injury_delta = f32::INFINITY;
    for (near_pain, far_pain) in [(0.8, 0.1), (0.1, 0.8)] {
        for intensity in [0.0, 1.0] {
            for registered in [false, true] {
                let mut previous_injury = None;
                for reverse in [false, true] {
                    let mut world = overlapping(reverse, near_pain, far_pain);
                    let agent = world.entity_id("creature").unwrap();
                    let near = world.entity_id("near").unwrap();
                    let hazards = ["far", "near"].map(|label| {
                        world
                            .entity(world.entity_id(label).unwrap())
                            .unwrap()
                            .clone()
                    });
                    if registered {
                        register(&mut world);
                    }
                    let initial_injury = registered.then(|| {
                        world
                            .organism_registry()
                            .get(OrganismId(1))
                            .unwrap()
                            .biochemistry()
                            .body
                            .injury
                    });
                    let result = if registered {
                        world
                            .apply_registered_neural_command(
                                &step(intensity),
                                agent,
                                Tick::new(1),
                                None,
                                false,
                            )
                            .unwrap()
                            .action_result
                    } else {
                        world.apply_command(&step(intensity)).unwrap()
                    };
                    assert!(result.execution.succeeded);
                    assert_eq!(
                        result.execution.physical.contact,
                        PhysicalContactKind::Collision
                    );
                    assert_eq!(result.execution.physical.target_entity, Some(near));
                    assert_eq!(result.observation.pain_delta.raw(), near_pain);
                    assert_eq!(result.body_event.damage, near_pain);
                    assert_eq!(
                        result.execution.physical.displacement,
                        Vec3f::new(0.1 * intensity, 0.0, 0.0)
                    );
                    assert_eq!(
                        world.entity(agent).unwrap().position,
                        result.execution.physical.displacement
                    );
                    let mut expected = hazards.iter().map(|object| object.id).collect::<Vec<_>>();
                    expected.sort_by_key(|id| id.raw());
                    assert_eq!(result.touched_entities, expected);
                    for object in hazards {
                        assert_eq!(world.entity(object.id), Some(&object));
                    }
                    if registered {
                        let injury = world
                            .organism_registry()
                            .get(OrganismId(1))
                            .unwrap()
                            .biochemistry()
                            .body
                            .injury;
                        if let Some(previous) = previous_injury {
                            assert_eq!(injury, previous);
                        }
                        previous_injury = Some(injury);
                        let injury_delta = injury - initial_injury.unwrap();
                        assert!(
                            injury_delta > 0.0,
                            "selected hazard must cause biological injury"
                        );
                        if near_pain == 0.1 {
                            lower_pain_max_injury_delta =
                                lower_pain_max_injury_delta.max(injury_delta);
                        } else {
                            higher_pain_min_injury_delta =
                                higher_pain_min_injury_delta.min(injury_delta);
                        }
                    } else {
                        assert_eq!(
                            world
                                .sensory_report(OrganismId(1), world.tick())
                                .unwrap()
                                .touched_entities,
                            result.touched_entities
                        );
                    }
                }
            }
        }
    }
    assert!(lower_pain_max_injury_delta > 0.0 && higher_pain_min_injury_delta.is_finite());
    assert!(
        higher_pain_min_injury_delta > lower_pain_max_injury_delta,
        "higher selected pain must produce greater injury in these fresh identical bodies"
    );
}

#[test]
fn a_swept_only_hazard_still_causes_contact_after_the_body_leaves_it() {
    let mut world = HeadlessScenarioBuilder::new(4248)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    let target = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "swept".into(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position: Vec3f::new(0.05, 0.0, 0.099),
            radius: 0.1,
            hazard_pain: 0.6,
            nutrition: 0.0,
            token_id: None,
        })
        .unwrap();
    assert!(0.05_f32.hypot(0.099) > world.entity(target).unwrap().radius);
    let result = world.apply_command(&step(1.0)).unwrap();
    assert_eq!(
        result.execution.physical.contact,
        PhysicalContactKind::Collision
    );
    assert_eq!(result.execution.physical.target_entity, Some(target));
    assert_eq!(result.body_event.damage, 0.6);
    assert_eq!(result.touched_entities, vec![target]);
}

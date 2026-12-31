use alife_core::{ActionKind, ActionTarget, BodyEventDelta, OrganismId, PhysicalContactKind, Tick, Vec3f};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorldCommand, WorldEditorSpawnSpec, WorldObjectKind};

use crate::fx;

const ORGANISM_ID: OrganismId = OrganismId(7);

fn zero_only_event(event: BodyEventDelta, energy: f32) {
    assert_eq!(
        (
            event.energy,
            event.damage,
            event.temperature_stress,
            event.nutrition,
            event.social_contact,
            event.sleep_recovery,
            event.mating_opportunity
        ),
        (energy, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    );
}

#[test]
fn registered_move_transaction_advances_authoritative_biology_once() {
    let mut world = HeadlessScenarioBuilder::new(32_001).agent("agent", ORGANISM_ID, Vec3f::ZERO).build().unwrap();
    let agent = fx::register_founder(&mut world, 0xE10_32A0, ORGANISM_ID, "agent");
    let before = *world.organism_registry().get(ORGANISM_ID).unwrap().biochemistry();
    let mv = fx::cmd(
        ORGANISM_ID,
        ActionKind::Move.canonical_id(),
        ActionKind::Move,
        ActionTarget::new(None, Some(Vec3f::new(0.5, 0.0, 0.0))),
        1.0,
    );
    let receipt = world.apply_registered_command(&mv, agent, Tick(1)).unwrap();
    assert!(receipt.action_result.execution.succeeded);
    assert_eq!((receipt.outcome_tick, receipt.biology_before, receipt.biology_after.tick), (Tick(1), before, Tick(1)));
    assert_eq!(
        receipt.biology_after,
        before
            .advance(
                Tick(1),
                receipt.action_result.body_event,
                world.organism_registry().get(ORGANISM_ID).unwrap().phenotype()
            )
            .unwrap()
    );
    assert_eq!(world.organism_registry().get(ORGANISM_ID).unwrap().biochemistry(), &receipt.biology_after);
    assert_eq!(world.entity(agent).unwrap().position, Vec3f::new(0.1, 0.0, 0.0));
    zero_only_event(receipt.action_result.body_event, -0.04);
}

#[test]
fn registered_food_transaction_reports_actual_nutrition() {
    let mut world = HeadlessScenarioBuilder::new(32_002)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
        .build()
        .unwrap();
    let agent = fx::register_founder(&mut world, 0xE10_32A0, ORGANISM_ID, "agent");
    let food = world.entity_id("food").unwrap();
    let grab = fx::cmd(
        ORGANISM_ID,
        ActionKind::Hold.canonical_id(),
        ActionKind::Hold,
        ActionTarget::new(Some(food), None),
        1.0,
    );
    assert!(world.apply_registered_command(&grab, agent, Tick(1)).unwrap().action_result.execution.succeeded);
    world.advance_tick();
    let receipt = world
        .apply_registered_command(
            &HeadlessWorldCommand::eat(ORGANISM_ID, food).unwrap(),
            agent,
            Tick(world.tick().raw() + 1),
        )
        .unwrap();
    let ev = receipt.action_result.body_event;
    assert!(receipt.action_result.execution.succeeded && world.entity(food).unwrap().is_consumed());
    assert_eq!(
        (
            ev.nutrition,
            ev.damage,
            ev.energy,
            receipt.action_result.observation.reward_valence.raw(),
            ev.temperature_stress,
            ev.social_contact,
            ev.sleep_recovery,
            ev.mating_opportunity,
            receipt.biology_after.tick
        ),
        (0.6, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, Tick(2))
    );
}

#[test]
fn movement_sweeps_hazards_only_along_the_executed_segment() {
    for blocked in [false, true] {
        let mut scenario = HeadlessScenarioBuilder::new(32_032).agent("agent", ORGANISM_ID, Vec3f::ZERO);
        if blocked {
            scenario = scenario.obstacle("wall", Vec3f::new(0.05, 0.0, 0.749), 0.75);
        }
        let mut world = scenario.build().unwrap();
        let agent = fx::register_founder(&mut world, 0xE10_32A0, ORGANISM_ID, "agent");
        let hazard = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                hazard_pain: 0.2,
                ..WorldEditorSpawnSpec::simple(
                    "grazed-hazard",
                    WorldObjectKind::Hazard,
                    Vec3f::new(0.05, 0.0, 0.095),
                    0.1,
                )
            })
            .unwrap();
        let h_obj = world.entity(hazard).unwrap();
        let target = Vec3f::new(0.1, 0.0, 0.0);
        for ep in [Vec3f::ZERO, target] {
            let (dx, dy, dz) = (ep.x - h_obj.position.x, ep.y - h_obj.position.y, ep.z - h_obj.position.z);
            assert!((dx * dx + dy * dy + dz * dz).sqrt() > h_obj.radius);
        }
        let mv = fx::cmd(
            ORGANISM_ID,
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            ActionTarget::new(None, Some(target)),
            1.0,
        );
        let receipt = world.apply_registered_command(&mv, agent, Tick(1)).unwrap();
        assert_eq!(receipt.biology_after.tick, Tick(1));
        if blocked {
            assert!(
                !receipt.action_result.execution.succeeded && !receipt.action_result.touched_entities.contains(&hazard)
            );
            assert_eq!(
                (
                    receipt.action_result.execution.physical.contact,
                    world.entity(agent).unwrap().position,
                    receipt.action_result.body_event.damage
                ),
                (PhysicalContactKind::Blocked, Vec3f::ZERO, 0.0)
            );
        } else {
            assert!(receipt.action_result.execution.succeeded);
            assert_eq!(
                (
                    receipt.action_result.execution.physical.contact,
                    world.entity(agent).unwrap().position,
                    receipt.action_result.execution.physical.target_entity,
                    &receipt.action_result.touched_entities,
                    receipt.action_result.body_event.damage,
                    receipt.action_result.body_event.energy
                ),
                (PhysicalContactKind::Collision, target, Some(hazard), &vec![hazard], 0.2, -0.08)
            );
        }
    }
}

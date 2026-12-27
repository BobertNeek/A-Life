//! CPU-only world checks. No learner decisions, checkpoints or GPU device.
use alife_core::{
    channel_command_for_action, ActionCandidate, BrainCapacityClass, Confidence, CreatureGenome, ExperienceSequenceId,
    FoundationGeneticIdentity, MotorChannel, MotorCommandBundle, SpeechActKind, SpeechMotorPayload, UtteranceId,
};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorldCommand, TerrainData, WorldOrganismRecord, WorldTerrain};

use super::*;

pub(super) fn world() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(921).agent("learner", LEARNER, Vec3f::ZERO).build().unwrap();
    let terrain = TerrainData {
        width: 25,
        depth: 25,
        origin_x: -12.0,
        origin_z: -12.0,
        spacing: 1.0,
        heights: vec![0.0; 25 * 25],
        obstacles: Vec::new(),
        water_level: None,
    };
    world.attach_terrain_in_place(WorldTerrain::new(terrain, Default::default()).unwrap()).unwrap();
    let actor = world.entity_id("learner").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        921,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    world
        .register_organism_record(WorldOrganismRecord::newborn(LEARNER, actor, genome, phenotype, Tick::ZERO).unwrap())
        .unwrap();
    world
}

fn meals(world: &HeadlessWorld) -> Vec<ActionCandidate> {
    let body = world.organism_registry().get(LEARNER).unwrap().biochemistry();
    let index = world.build_perception_batch_index().unwrap();
    world
        .clone()
        .perception_frame_draft_indexed(
            LEARNER,
            world.tick(),
            SensorProfile::GroundedTerrainVisionV1,
            body.homeostasis,
            &index,
        )
        .unwrap()
        .candidates()
        .iter()
        .filter(|c| c.action_id == HeadlessActionIds::EAT)
        .copied()
        .collect()
}

fn cues(world: &HeadlessWorld, id: WorldEntityId, variety: FoodVariety) -> ActionCandidate {
    let c = meals(world).into_iter().find(|c| c.target.entity == Some(id)).unwrap();
    let offer = OfferedPhysical::read(world, id, variety);
    offer.verify_features(&c, world.organism_registry().get(LEARNER).unwrap().embodiment());
    assert!(c.features.0[18] > 0.0, "fixture must actually sense contact");
    assert_eq!(c.features.0[21..], [0.0, 0.5, 0.5]);
    c
}

#[test]
fn both_training_orders_and_test_berries_share_the_same_nonspatial_cues_across_spawns() {
    let mut w = world();
    let mut probe = w.clone();
    let [red, _] = ProbeLayout::new(0).place(&mut probe);
    let reference = cues(&probe, red, FoodVariety::Sunberry).features.0;
    for start_red in [false, true] {
        for trial in 0..16 {
            let (red, angle) = lesson_offer(trial, start_red);
            let pos = position(&w, angle, 0.48);
            let id = offer(&mut w, pos, FoodVariety::Sunberry, red, 0.0);
            let f = cues(&w, id, FoodVariety::Sunberry).features.0;
            assert_eq!(f[6] > f[8], red);
            assert_eq!(f[9..], reference[9..]);
            w.editor_remove_object(id).unwrap();
        }
    }
    let fig = ProbeLayout::new(4).place(&mut w)[0];
    let other = cues(&w, fig, FoodVariety::SunFig).features.0;
    assert_ne!(other[12..15], reference[12..15]);
    assert_ne!(other[15..18], reference[15..18]);
}

#[test]
fn mirrors_keep_ids_positions_spawn_order_and_all_21_non_rgb_feature_lanes_per_side() {
    let base = world();
    let mut counts = [[[0_u8; 2]; 2]; 2];
    for i in (0..8).step_by(2) {
        let [original, mirrored] = [i, i ^ 1].map(|context| {
            let mut w = base.clone();
            let layout = ProbeLayout::new(context);
            let ids = layout.place(&mut w);
            let red_first = ids[0].raw() < ids[1].raw();
            counts[context / 4][layout.red_positive as usize][red_first as usize] += 1;
            let items = ids.map(|id| {
                let c = cues(&w, id, layout.variety);
                let item = json!(OfferedPhysical::read(&w, id, layout.variety));
                assert_eq!(item["id"], id.raw());
                assert_eq!(item["position"], json!(w.entity(id).unwrap().position));
                assert_eq!(item["shape"], json!(c.features.0[12..15]));
                (item, c)
            });
            let red = items[0].1.features.0;
            let blue = items[1].1.features.0;
            assert_eq!(red[0] > 0.0, layout.red_positive);
            assert_eq!(red[0], -blue[0]);
            assert_eq!(red[1..6], blue[1..6]);
            assert_eq!(red[9..], blue[9..]);
            assert!(red[6] > red[8] && blue[8] > blue[6]);
            items
        });
        for ((mut first, a), (mut second, b)) in original.into_iter().zip(mirrored.into_iter().rev()) {
            assert_ne!(first["color"], second["color"]);
            first["color"] = Value::Null;
            second["color"] = Value::Null;
            assert_eq!(first, second);
            assert_eq!(a.target, b.target);
            assert_eq!(a.candidate_index, b.candidate_index);
            assert_eq!(a.features.0[..6], b.features.0[..6]);
            assert_eq!(a.features.0[9..], b.features.0[9..]);
        }
    }
    assert_eq!(counts, [[[1; 2]; 2]; 2]);
}

fn stationary() -> MotorCommandBundle {
    MotorCommandBundle::new(LEARNER, ExperienceSequenceId(1), Tick::ZERO, vec![]).unwrap()
}

#[test]
fn edible_includes_bitter_but_excludes_player_held_unobserved_and_nonfood_without_mutation() {
    let mut w = world();
    let ids = ProbeLayout::new(0).place(&mut w);
    let before = meals(&w);
    w.editor_set_food_consequences(&[
        FoodConsequence { object: ids[0], nutrition: 0.7, ingestion_pain: 0.0 },
        FoodConsequence { object: ids[1], nutrition: 0.15, ingestion_pain: 0.08 },
    ])
    .unwrap();
    assert_eq!(before, meals(&w));
    let digest = w.canonical_signature_digest().unwrap();
    let check = |w: &HeadlessWorld, candidates: &[ActionCandidate]| {
        opportunity::executable_targets(w, ids, candidates, &stationary(), &[])
    };
    assert_eq!(check(&w, &before), ids.map(|id| id.raw()));
    assert!(check(&w, &[]).is_empty());
    let unregistered = HeadlessScenarioBuilder::new(921).agent("learner", LEARNER, Vec3f::ZERO).build().unwrap();
    assert!(check(&unregistered, &before).is_empty());
    assert_eq!(w.canonical_signature_digest().unwrap(), digest);
    w.begin_player_hold(ids[0]).unwrap();
    let observed = meals(&w);
    assert!(observed.iter().any(|c| c.target.entity == Some(ids[0])));
    assert_eq!(check(&w, &observed), [ids[1].raw()]);

    let mut other = world();
    let ball = other.spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
    let observed = meals(&other);
    assert!(observed.iter().any(|c| c.target.entity == Some(ball)));
    assert!(opportunity::executable_targets(&other, [ball, ids[1]], &observed, &stationary(), &[]).is_empty());
}

#[test]
fn contact_alone_cannot_bypass_a_blocked_grip_and_a_legal_swap_stays_on_the_copy() {
    let mut w = world();
    let food = offer(&mut w, Vec3f::new(0.0, 0.0, 0.6), FoodVariety::Sunberry, true, 0.0);
    let block = w
        .editor_spawn_object(alife_world::WorldEditorSpawnSpec {
            label: "grip-block".into(),
            kind: alife_world::WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(0.5, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.1,
            token_id: None,
        })
        .unwrap();
    let check = |w: &HeadlessWorld| {
        let candidate = cues(w, food, FoodVariety::Sunberry);
        opportunity::executable_targets(w, [food, WorldEntityId(99)], &[candidate], &stationary(), &[])
    };
    assert!(check(&w).is_empty());
    w.editor_remove_object(block).unwrap();
    let ball = w.spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
    let play = HeadlessWorldCommand::push(LEARNER, ball).unwrap();
    assert!(w.apply_command(&play).unwrap().execution.succeeded);
    assert_eq!(w.entity(ball).unwrap().carried_by, Some(LEARNER));
    let digest = w.canonical_signature_digest().unwrap();
    assert_eq!(check(&w), [food.raw()]);
    assert_eq!(w.canonical_signature_digest().unwrap(), digest);
    assert_eq!(w.entity(ball).unwrap().carried_by, Some(LEARNER));
}

fn approach_availability<const N: usize>(w: &HeadlessWorld, ids: [WorldEntityId; N]) -> Value {
    let candidates = meals(w);
    assert!(ids.iter().all(|id| candidates.iter().any(|c| c.target.entity == Some(*id))));
    let digest = w.canonical_signature_digest().unwrap();
    let mut moving = stationary();
    let approach = HeadlessWorldCommand::approach(LEARNER, ids[0]).unwrap();
    moving.channels.push(channel_command_for_action(MotorChannel::Locomotion, &approach).unwrap());
    let actor = w.entity_id("learner").unwrap();
    let actual = w.clone().apply_registered_motor_bundle(&moving, actor).unwrap();
    let mut step = json!({"tick": w.tick().raw(), "consumed": null});
    opportunity::FoodAvailability::measure(w, ids, &candidates, &moving, &actual.channel_receipts).record(&mut step);
    assert_eq!(w.canonical_signature_digest().unwrap(), digest);
    assert_eq!(w.entity(actor).unwrap().position, Vec3f::ZERO);
    assert!(ids.iter().all(|&id| !w.entity(id).unwrap().consumed));
    step
}

#[test]
fn opportunity_includes_actual_motion_before_the_reach_check() {
    let mut w = world();
    let far = offer(&mut w, Vec3f::new(1.251, 0.0, 0.0), FoodVariety::Sunberry, true, 0.0);
    let near = offer(&mut w, Vec3f::new(0.0, 0.0, 0.6), FoodVariety::Sunberry, false, 0.0);
    // A one-offer audit must ignore every other candidate, even the nearer meal.
    let single = approach_availability(&w, [far]);
    assert_eq!(single["stationary_food_ids"], json!([]));
    assert_eq!(single["available_food_ids"], json!([far.raw()]));
    // The approach brings a second target into reach.
    assert_eq!(
        approach_availability(&w, [far, near]),
        json!({
            "tick": 0, "consumed": null, "stationary_food_ids": [near.raw()], "available_food_ids": [far.raw(), near.raw()]
        })
    );
}

#[test]
fn moving_out_of_reach_preserves_the_initial_two_food_opportunity() {
    let mut w = world();
    let front = offer(&mut w, Vec3f::new(1.1, 0.0, 0.0), FoodVariety::Sunberry, true, 0.0);
    // At the lateral reach limit, a forward step takes this fruit out of reach.
    let side = offer(&mut w, Vec3f::new(0.0, 0.0, 1.25), FoodVariety::Sunberry, false, 0.0);
    let step = approach_availability(&w, [front, side]);
    assert_eq!(step["stationary_food_ids"], json!([front.raw(), side.raw()]));
    assert_eq!(step["available_food_ids"], json!([front.raw()]));
}

#[test]
fn probe_steps_always_have_both_id_arrays_in_offer_order() {
    let mut unsealed = json!({"seq": null});
    opportunity::FoodAvailability::default().record(&mut unsealed);
    assert_eq!(unsealed, json!({"seq": null, "stationary_food_ids": [], "available_food_ids": []}));

    let base = world();
    for context in 0..8 {
        let mut w = base.clone();
        let ids = ProbeLayout::new(context).place(&mut w);
        let mut step = json!({});
        opportunity::FoodAvailability::measure(&w, ids, &meals(&w), &stationary(), &[]).record(&mut step);
        let expected = ids.map(|id| id.raw());
        assert_eq!(step, json!({"stationary_food_ids": expected, "available_food_ids": expected}));
    }
}

#[test]
fn emission_counts_calls_once_and_excludes_player_speech() {
    let mut w = world();
    let words = vec![LanguageTokenId::new(8).unwrap(), LanguageTokenId::new(1).unwrap()];
    w.emit_player_tokens(Some(LEARNER), Vec3f::ZERO, words.clone()).unwrap();
    assert_eq!(creature_utterances(&w, Tick::ZERO), 0);
    let payload = SpeechMotorPayload::try_new(SpeechActKind::Declare, words, Confidence::new(0.9).unwrap()).unwrap();
    w.emit_creature_utterance(UtteranceId::new(2).unwrap(), LEARNER, None, payload).unwrap();
    w.try_advance_tick().unwrap();
    assert_eq!(creature_utterances(&w, Tick::ZERO), 1);
    assert_eq!(creature_utterances(&w, w.tick()), 0);
}

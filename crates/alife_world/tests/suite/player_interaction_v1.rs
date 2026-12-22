use alife_core::*;
use alife_world::*;

fn game() -> CanonicalNewGame {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(&CanonicalNewGameConfig::phase3(2116, 1).unwrap(), &foundation).unwrap()
}

#[test]
fn all_four_are_distinct_capped_once_only_body_experiences() {
    let game = game();
    let base = game.world;
    let (id, entity) = base.organism_entity_ids()[0];
    let position = base.entity(entity).unwrap().position;
    let command = HeadlessWorldCommand::idle(id).unwrap();
    let mut control = base.clone();
    let none = control.apply_registered_command(&command, entity, Tick(1)).unwrap();
    for kind in
        [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold, PlayerInteractionV1::Pet, PlayerInteractionV1::Slap]
    {
        let mut world = base.clone();
        for _ in 0..100 {
            world.queue_player_interaction_v1(id, position, kind).unwrap();
        }
        let applied = world.apply_registered_command(&command, entity, Tick(1)).unwrap();
        let event = applied.action_result.body_event;
        assert_eq!(event.nutrition, 0.0);
        match kind {
            PlayerInteractionV1::Praise => {
                assert_eq!(event.player_reward, 1.0);
                assert!(
                    applied.biology_after.homeostasis.hormones.extension[0]
                        > none.biology_after.homeostasis.hormones.extension[0]
                );
            }
            PlayerInteractionV1::Scold => {
                assert_eq!(event.social_disapproval_v1, 1.0);
                assert_eq!(event.damage, 0.0);
                assert_eq!(applied.biology_after.body, none.biology_after.body);
                assert!(applied.biology_after.homeostasis.drives.fear > none.biology_after.homeostasis.drives.fear);
            }
            PlayerInteractionV1::Pet => {
                assert_eq!(event.social_contact, 0.25);
                assert_eq!(event.damage, 0.0);
            }
            PlayerInteractionV1::Slap => {
                assert_eq!(event.damage, 0.02);
                assert!(applied.biology_after.body.injury > none.biology_after.body.injury);
                assert!(applied.biology_after.homeostasis.drives.pain > none.biology_after.homeostasis.drives.pain);
            }
        }
        world.try_advance_tick().unwrap();
        let next = world.apply_registered_command(&command, entity, Tick(2)).unwrap();
        let cleared = next.action_result.body_event;
        assert_eq!(
            (cleared.player_reward, cleared.social_contact, cleared.social_disapproval_v1, cleared.damage),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}

#[test]
fn rejection_and_pending_save_are_transactional_for_all_four() {
    let game = game();
    let mut world = game.world;
    let (id, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    for kind in
        [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold, PlayerInteractionV1::Pet, PlayerInteractionV1::Slap]
    {
        let before = world.canonical_signature_digest().unwrap();
        assert!(world.queue_player_interaction_v1(id, Vec3f::new(100., 0., 0.), kind).is_err());
        assert!(world.queue_player_interaction_v1(OrganismId::new(99999).unwrap(), position, kind).is_err());
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        world.queue_player_interaction_v1(id, position, kind).unwrap();
    }
    let save = PortableSaveFile::from_headless_world(
        "four",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        game.creatures,
    )
    .unwrap();
    // A new-format pending slap is bounded; serialized input is not a way to
    // smuggle arbitrary damage into the player event queue.
    let mut invalid = serde_json::to_value(&save).unwrap();
    fn corrupt_pending(value: &mut serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                if let Some(pending) = map.get_mut("pending_player_care").and_then(serde_json::Value::as_object_mut) {
                    if let Some(event) = pending.values_mut().next() {
                        event["damage"] = serde_json::json!(0.5);
                        return true;
                    }
                }
                map.values_mut().any(corrupt_pending)
            }
            serde_json::Value::Array(values) => values.iter_mut().any(corrupt_pending),
            _ => false,
        }
    }
    assert!(corrupt_pending(&mut invalid));
    assert!(PortableSaveFile::from_json_str(&invalid.to_string())
        .and_then(|save| save.restore_headless_world())
        .is_err());
    let mut restored = PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(world.canonical_signature_digest().unwrap(), restored.canonical_signature_digest().unwrap());
    world.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(world.canonical_signature_digest().unwrap(), restored.canonical_signature_digest().unwrap());
    let before = world.canonical_signature_digest().unwrap();
    assert!(world.apply_registered_command(&HeadlessWorldCommand::idle(id).unwrap(), entity, Tick(0)).is_err());
    assert_eq!(world.canonical_signature_digest().unwrap(), before);
}

#[test]
fn praise_and_scold_share_spatial_hearing_and_touch_gates() {
    let mut world = game().world;
    let (id, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;

    // Obstacle between vocal source and listener does not block spatial hearing within 6m,
    // while both Praise and Scold attenuate identically with distance.
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "wall".into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(pos.x + 1.5, pos.y, pos.z),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.5,
            token_id: None,
        })
        .unwrap();
    let far_valid = Vec3f::new(pos.x + 3.0, pos.y, pos.z); // distance 3.0 -> gain 0.5
    let out_of_hearing = Vec3f::new(pos.x + 6.5, pos.y, pos.z);
    for kind in [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold] {
        assert!(world.queue_player_interaction_v1(id, out_of_hearing, kind).is_err());
        let mut w = world.clone();
        assert_eq!(
            w.queue_player_interaction_v1(id, far_valid, kind).unwrap(),
            PlayerInteractionQueueOutcomeV1::Queued
        );
        let cmd = HeadlessWorldCommand::idle(id).unwrap();
        let receipt = w.apply_registered_command(&cmd, entity, Tick(1)).unwrap();
        let dose = match kind {
            PlayerInteractionV1::Praise => receipt.action_result.body_event.player_reward,
            PlayerInteractionV1::Scold => receipt.action_result.body_event.social_disapproval_v1,
            _ => unreachable!(),
        };
        assert!((dose - 0.5).abs() < 1e-5, "{kind:?} dose={dose}");
    }

    // Zero hearing yields NoReceivedDose for BOTH Praise and Scold, never psychic reward/stress.
    let mut deaf = world.clone();
    let mut record = deaf.organism_registry().get(id).unwrap().clone();
    let mut emb = record.embodiment().clone();
    emb.bind_simulated_adapter_without_sensor(emb.adapter_id() + 1, Tick::ZERO, SensorCapability::Hearing).unwrap();
    record.replace_embodiment_state(emb).unwrap();
    deaf.replace_organism_record_exact(record).unwrap();
    let digest = deaf.canonical_signature_digest().unwrap();
    for kind in [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold] {
        assert_eq!(
            deaf.queue_player_interaction_v1(id, pos, kind).unwrap(),
            PlayerInteractionQueueOutcomeV1::NoReceivedDose
        );
    }
    assert_eq!(deaf.canonical_signature_digest().unwrap(), digest);

    // Zero touch yields NoReceivedDose for Pet, while Slap still delivers real damage.
    let mut numb = world.clone();
    let mut record = numb.organism_registry().get(id).unwrap().clone();
    let mut emb = record.embodiment().clone();
    emb.bind_simulated_adapter_without_sensor(emb.adapter_id() + 1, Tick::ZERO, SensorCapability::Touch).unwrap();
    record.replace_embodiment_state(emb).unwrap();
    numb.replace_organism_record_exact(record).unwrap();
    assert_eq!(
        numb.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Pet).unwrap(),
        PlayerInteractionQueueOutcomeV1::NoReceivedDose
    );
    assert_eq!(
        numb.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Slap).unwrap(),
        PlayerInteractionQueueOutcomeV1::Queued
    );
}

#[test]
fn sleeping_and_unreceptive_creatures_ignore_non_damaging_care_but_feel_slap() {
    use std::collections::{BTreeMap, BTreeSet};

    // Case 1: Already sleeping creature refuses non-damaging care at queue time,
    // while Slap still queues and applies real damage.
    let mut world = game().world;
    let (id, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;
    let sleep_ev = BTreeMap::from([(id.raw(), BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })]);
    world.try_advance_tick_with_body_events(&sleep_ev).unwrap();
    assert!(world.organism_registry().get(id).unwrap().biochemistry().body.sleeping);
    let before = world.canonical_signature_digest().unwrap();
    for kind in [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold, PlayerInteractionV1::Pet] {
        assert_eq!(
            world.queue_player_interaction_v1(id, pos, kind).unwrap(),
            PlayerInteractionQueueOutcomeV1::NoReceivedDose
        );
    }
    assert_eq!(world.canonical_signature_digest().unwrap(), before);
    assert_eq!(
        world.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Slap).unwrap(),
        PlayerInteractionQueueOutcomeV1::Queued
    );
    let injury_before = world.organism_registry().get(id).unwrap().biochemistry().body.injury;
    let contact = world.try_advance_tick_with_body_contact_candidate(&sleep_ev).unwrap();
    assert_eq!(contact.responses.len(), 1);
    assert!(contact.responses[0].sleep_recovery_interrupted);
    let after = world.organism_registry().get(id).unwrap().biochemistry();
    assert!(after.body.injury > injury_before);
    assert!(!after.body.sleeping);
    assert_eq!(world.last_player_care(id).unwrap().kinds, PlayerCareKindSet::single(PlayerCareKind::Slap));

    // Case 2: Care queued while awake, then organism enters scheduled sleeping /
    // body-only interval: non-damaging care is discarded without receipt or stale
    // leftover on wake, whereas Slap damage still arrives and interrupts sleep.
    let mut world = game().world;
    let (id, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;
    world.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Praise).unwrap();
    world.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Pet).unwrap();
    let selected = BTreeSet::from([id.raw()]);
    world.advance_selected_body_contacts(&sleep_ev, &selected, None).unwrap();
    assert_eq!(world.last_player_care(id), None);
    assert_eq!(world.last_player_familiarity(id), None);
    // Waking on a subsequent awake command must not receive stale discarded care.
    let awake_cmd = HeadlessWorldCommand::idle(id).unwrap();
    let wake_receipt = world.apply_registered_command(&awake_cmd, entity, Tick(2)).unwrap();
    assert_eq!(wake_receipt.action_result.body_event.player_reward, 0.0);
    assert_eq!(wake_receipt.action_result.body_event.social_contact, 0.0);
    assert_eq!(world.last_player_care(id), None);

    // Mixed Praise + Slap queued before entering sleep: Praise discarded, Slap applied.
    let mut mixed = game().world;
    let (id, entity) = mixed.organism_entity_ids()[0];
    let pos = mixed.entity(entity).unwrap().position;
    mixed.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Praise).unwrap();
    mixed.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Slap).unwrap();
    let selected = BTreeSet::from([id.raw()]);
    let receipt = mixed.advance_selected_body_contacts(&sleep_ev, &selected, None).unwrap();
    assert_eq!(receipt.responses.len(), 1);
    assert!(receipt.responses[0].sleep_recovery_interrupted);
    assert_eq!(mixed.last_player_care(id).unwrap().kinds, PlayerCareKindSet::single(PlayerCareKind::Slap));
}

#[test]
fn offer_player_play_uses_bounded_pool_without_stealing_from_other_creatures() {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let mut world =
        create_canonical_new_game(&CanonicalNewGameConfig::phase3(2116, 5).unwrap(), &foundation).unwrap().world;
    let organisms: Vec<(OrganismId, WorldEntityId)> = world.organism_entity_ids();
    assert_eq!(organisms.len(), 5);
    // Spread the 5 creatures far apart so proximity claims are distinct.
    for (idx, &(_, entity)) in organisms.iter().enumerate() {
        world.editor_move_object(entity, Vec3f::new(idx as f32 * 10.0, 0.0, 0.0)).unwrap();
    }

    // Creature 0 gets slot 0; re-offering to creature 0 reuses slot 0.
    let toy0 = world.offer_player_play(organisms[0].0).unwrap();
    assert_eq!(world.entity(toy0).unwrap().label, "player-plaything");
    assert_eq!(world.offer_player_play(organisms[0].0).unwrap(), toy0);
    let toy0_pos = world.entity(toy0).unwrap().position;

    // Creature 1 gets a distinct persistent toy without stealing creature 0's nearby toy.
    let toy1 = world.offer_player_play(organisms[1].0).unwrap();
    assert_ne!(toy1, toy0);
    assert_eq!(world.entity(toy0).unwrap().position, toy0_pos);
    assert!(is_player_plaything_label(&world.entity(toy1).unwrap().label));

    // Even when creature 0 physically carries its toy, creature 2 and 3 still get toys up to cap=4.
    world.editor_move_object(toy0, world.entity(organisms[0].1).unwrap().position).unwrap();
    let grab = ActionCommand::structured(
        organisms[0].0,
        HeadlessActionIds::GRAB,
        ActionKind::Interact,
        ActionTarget::new(Some(toy0), None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    world.apply_registered_command(&grab, organisms[0].1, Tick(1)).unwrap();
    assert_eq!(world.entity(toy0).unwrap().carried_by, Some(organisms[0].0));

    let toy2 = world.offer_player_play(organisms[2].0).unwrap();
    let toy3 = world.offer_player_play(organisms[3].0).unwrap();
    assert_eq!(
        [toy0, toy1, toy2, toy3].into_iter().map(WorldEntityId::raw).collect::<std::collections::BTreeSet<_>>().len(),
        4
    );

    // All 4 bounded pool toys are now claimed/carried: creature 4 cannot steal any.
    assert!(!world.can_offer_player_play(Some(organisms[4].0)));
    assert!(world.offer_player_play(organisms[4].0).is_err());

    // Once creature 1 walks away from toy1, toy1 becomes unclaimed and reusable for creature 4.
    world.editor_move_object(organisms[1].1, Vec3f::new(10.0, 0.0, 20.0)).unwrap();
    assert!(world.can_offer_player_play(Some(organisms[4].0)));
    assert_eq!(world.offer_player_play(organisms[4].0).unwrap(), toy1);

    // A toy held in the player's God Hand is also never stolen.
    world.begin_player_hold(toy1).unwrap();
    world.editor_move_object(organisms[2].1, Vec3f::new(20.0, 0.0, 20.0)).unwrap();
    let offered = world.offer_player_play(organisms[4].0).unwrap();
    assert_eq!(offered, toy2);
    assert_eq!(world.player_held_object(), Some(toy1));
}

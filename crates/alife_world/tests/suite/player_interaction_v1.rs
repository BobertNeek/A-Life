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


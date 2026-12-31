use std::collections::{BTreeMap, BTreeSet};

use alife_core::*;
use alife_world::*;

use crate::fx;

#[test]
fn all_four_are_distinct_capped_once_only_body_experiences() {
    let base = fx::phase3_game(2116, 1).world;
    let (id, entity) = base.organism_entity_ids()[0];
    let pos = base.entity(entity).unwrap().position;
    let cmd = HeadlessWorldCommand::idle(id).unwrap();
    let none = base.clone().apply_registered_command(&cmd, entity, Tick(1)).unwrap();
    for kind in
        [PlayerInteractionV1::Praise, PlayerInteractionV1::Scold, PlayerInteractionV1::Pet, PlayerInteractionV1::Slap]
    {
        let mut world = base.clone();
        for _ in 0..100 {
            world.queue_player_interaction_v1(id, pos, kind).unwrap();
        }
        let applied = world.apply_registered_command(&cmd, entity, Tick(1)).unwrap();
        let ev = applied.action_result.body_event;
        assert_eq!(ev.nutrition, 0.0);
        match kind {
            PlayerInteractionV1::Praise => {
                assert_eq!(ev.player_reward, 1.0);
                assert!(
                    applied.biology_after.homeostasis.hormones.extension[0]
                        > none.biology_after.homeostasis.hormones.extension[0]
                );
            }
            PlayerInteractionV1::Scold => {
                assert_eq!(
                    (ev.social_disapproval_v1, ev.damage, applied.biology_after.body),
                    (1.0, 0.0, none.biology_after.body)
                );
                assert!(applied.biology_after.homeostasis.drives.fear > none.biology_after.homeostasis.drives.fear);
            }
            PlayerInteractionV1::Pet => assert_eq!((ev.social_contact, ev.damage), (0.25, 0.0)),
            PlayerInteractionV1::Slap => {
                assert_eq!(ev.damage, 0.02);
                assert!(applied.biology_after.body.injury > none.biology_after.body.injury);
                assert!(applied.biology_after.homeostasis.drives.pain > none.biology_after.homeostasis.drives.pain);
            }
        }
        world.try_advance_tick().unwrap();
        let cleared = world.apply_registered_command(&cmd, entity, Tick(2)).unwrap().action_result.body_event;
        assert_eq!(
            (cleared.player_reward, cleared.social_contact, cleared.social_disapproval_v1, cleared.damage),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}

#[test]
fn sleeping_and_unreceptive_creatures_ignore_non_damaging_care_but_feel_slap() {
    let mut world = fx::phase3_game(2116, 1).world;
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
    assert_eq!((contact.responses.len(), contact.responses[0].sleep_recovery_interrupted), (1, true));
    let after = world.organism_registry().get(id).unwrap().biochemistry();
    assert!(after.body.injury > injury_before && !after.body.sleeping);
    assert_eq!(world.last_player_care(id).unwrap().kinds, PlayerCareKindSet::single(PlayerCareKind::Slap));

    let mut world = fx::phase3_game(2116, 1).world;
    world.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Praise).unwrap();
    world.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Pet).unwrap();
    let selected = BTreeSet::from([id.raw()]);
    world.advance_selected_body_contacts(&sleep_ev, &selected, None).unwrap();
    assert_eq!((world.last_player_care(id), world.last_player_familiarity(id)), (None, None));
    let wake = world.apply_registered_command(&HeadlessWorldCommand::idle(id).unwrap(), entity, Tick(2)).unwrap();
    assert_eq!(
        (
            wake.action_result.body_event.player_reward,
            wake.action_result.body_event.social_contact,
            world.last_player_care(id)
        ),
        (0.0, 0.0, None)
    );

    let mut mixed = fx::phase3_game(2116, 1).world;
    mixed.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Praise).unwrap();
    mixed.queue_player_interaction_v1(id, pos, PlayerInteractionV1::Slap).unwrap();
    let receipt = mixed.advance_selected_body_contacts(&sleep_ev, &selected, None).unwrap();
    assert_eq!((receipt.responses.len(), receipt.responses[0].sleep_recovery_interrupted), (1, true));
    assert_eq!(mixed.last_player_care(id).unwrap().kinds, PlayerCareKindSet::single(PlayerCareKind::Slap));
}

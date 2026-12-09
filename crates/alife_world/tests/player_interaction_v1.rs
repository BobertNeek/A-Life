use alife_core::*;
use alife_world::*;

fn game() -> CanonicalNewGame {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(
        &CanonicalNewGameConfig::phase3(2116, 1).unwrap(),
        &foundation,
    )
    .unwrap()
}

#[test]
fn all_four_are_distinct_capped_once_only_body_experiences() {
    let game = game();
    let base = game.world;
    let (id, entity) = base.organism_entity_ids()[0];
    let position = base.entity(entity).unwrap().position;
    let command = HeadlessWorldCommand::idle(id).unwrap();
    let mut control = base.clone();
    let none = control
        .apply_registered_command(&command, entity, Tick(1))
        .unwrap();
    for kind in [
        PlayerInteractionV1::Praise,
        PlayerInteractionV1::Scold,
        PlayerInteractionV1::Pet,
        PlayerInteractionV1::Slap,
    ] {
        let mut world = base.clone();
        for _ in 0..100 {
            world
                .queue_player_interaction_v1(id, position, kind)
                .unwrap();
        }
        let applied = world
            .apply_registered_command(&command, entity, Tick(1))
            .unwrap();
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
                assert!(
                    applied.biology_after.homeostasis.drives.fear
                        > none.biology_after.homeostasis.drives.fear
                );
            }
            PlayerInteractionV1::Pet => {
                assert_eq!(event.social_contact, 0.25);
                assert_eq!(event.damage, 0.0);
            }
            PlayerInteractionV1::Slap => {
                assert_eq!(event.damage, 0.02);
                assert!(applied.biology_after.body.injury > none.biology_after.body.injury);
                assert!(
                    applied.biology_after.homeostasis.drives.pain
                        > none.biology_after.homeostasis.drives.pain
                );
            }
        }
        world.try_advance_tick().unwrap();
        let next = world
            .apply_registered_command(&command, entity, Tick(2))
            .unwrap();
        let cleared = next.action_result.body_event;
        assert_eq!(
            (
                cleared.player_reward,
                cleared.social_contact,
                cleared.social_disapproval_v1,
                cleared.damage
            ),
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
    for kind in [
        PlayerInteractionV1::Praise,
        PlayerInteractionV1::Scold,
        PlayerInteractionV1::Pet,
        PlayerInteractionV1::Slap,
    ] {
        let before = world.canonical_signature_digest().unwrap();
        assert!(world
            .queue_player_interaction_v1(id, Vec3f::new(100., 0., 0.), kind)
            .is_err());
        assert!(world
            .queue_player_interaction_v1(OrganismId::new(99999).unwrap(), position, kind)
            .is_err());
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        world
            .queue_player_interaction_v1(id, position, kind)
            .unwrap();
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
                if let Some(pending) = map
                    .get_mut("pending_player_care")
                    .and_then(serde_json::Value::as_object_mut)
                {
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
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        restored.canonical_signature_digest().unwrap()
    );
    world.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        restored.canonical_signature_digest().unwrap()
    );
    let before = world.canonical_signature_digest().unwrap();
    assert!(world
        .apply_registered_command(&HeadlessWorldCommand::idle(id).unwrap(), entity, Tick(0))
        .is_err());
    assert_eq!(world.canonical_signature_digest().unwrap(), before);
}

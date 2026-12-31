use super::*;
use alife_core::{ActionCommand, ActionKind, ActionTarget, BrainScaleTier, Confidence, DurationTicks, Intensity};
use alife_world::{
    create_canonical_new_game,
    orchard::{OrchardGesture, OrchardReceipt},
    AssetManifest, CanonicalNewGameConfig, FoodVariety, HeadlessActionIds, HeadlessWorld, HeadlessWorldCommand,
    RuntimeConfig,
};

fn island_fixture(seed: u64) -> (HeadlessWorld, Vec<CreatureSaveState>) {
    let config = CanonicalNewGameConfig::phase3(seed, 1).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut game = create_canonical_new_game(&config, &foundation).unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();
    (game.world, game.creatures)
}

fn save_portable_json(world: &HeadlessWorld, base_creatures: &[CreatureSaveState]) -> String {
    let mut creatures = base_creatures.to_vec();
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = PortableSaveFile::from_headless_world(
        "fieldglass-gift-reopen",
        world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    save.validate_in_memory_contract().unwrap();
    save.to_json_string_pretty().unwrap()
}

fn reopen_portable(world: &HeadlessWorld, base_creatures: &[CreatureSaveState]) -> HeadlessWorld {
    let json = save_portable_json(world, base_creatures);
    let loaded = PortableSaveFile::from_json_str(&json).unwrap();
    loaded.validate_in_memory_contract().unwrap();
    let restored = loaded.restore_headless_world().unwrap();
    assert_eq!(restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
    restored
}

fn harvest_starter_pear(world: &mut HeadlessWorld) -> (VoxelTileCoord, WorldEntityId) {
    let tile = VoxelTileCoord::new(101, 187);
    for _ in 0..500 {
        if world.orchard_gesture(tile) == Some(OrchardGesture::Pick) {
            break;
        }
        world.try_advance_tick().unwrap();
    }
    let OrchardReceipt::Picked(pear) = world.tend_orchard(tile).unwrap() else {
        panic!("starter orchard bed should yield a ripe pear");
    };
    (tile, pear)
}

#[test]
fn cold_reload_reports_truthful_held_satchel_carried_eaten_missing_and_explicit_reload_states() {
    let resident = OrganismId(1);
    let (mut world, creatures) = island_fixture(2026122802);
    let agent = world.organism_registry().get(resident).unwrap().world_entity_id();

    // Seed an older harvested pear in orchard_beds to guard against wrong-target fallback.
    let (_bed, older_pear) = harvest_starter_pear(&mut world);
    let ball = world.offer_player_play(resident).unwrap();

    // Held by player across cold reload.
    world.begin_player_hold(ball).unwrap();
    let mut world = reopen_portable(&world, &creatures);
    let mut dock = care_dock::State::default();
    let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: None };
    assert_eq!(sighting(&world, None).err(), Some("You’re already holding your gift."));
    look(&world, None, &mut dock, &mut follow);
    assert!(follow.enabled && dock.hand_focus.is_none());

    // Stored in satchel across cold reload.
    world.store_held_item(ball).unwrap();
    let mut world = reopen_portable(&world, &creatures);
    assert_eq!(sighting(&world, None).err(), Some("Your gift is in the satchel."));
    look(&world, None, &mut dock, &mut follow);
    assert!(follow.enabled && dock.hand_focus.is_none());

    // Retrieved and carried by resident across cold reload.
    world.take_stored_item(ball, None).unwrap();
    world.release_player_hold().unwrap();
    let mut carried_ball_world = world.clone();
    let agent_pos = carried_ball_world.entity(agent).unwrap().position;
    carried_ball_world.editor_move_object(ball, agent_pos).unwrap();
    let grab = ActionCommand::structured(
        resident,
        HeadlessActionIds::GRAB,
        ActionKind::Hold,
        ActionTarget::new(Some(ball), None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(carried_ball_world.apply_command(&grab).unwrap().execution.succeeded);
    let carried_ball_world = reopen_portable(&carried_ball_world, &creatures);
    let carried_ball = sighting(&carried_ball_world, None).unwrap();
    let name = carried_ball_world.entity(agent).unwrap().label.clone();
    assert_eq!(carried_ball.gift, ball);
    assert_eq!(carried_ball.condition, Condition::Carried(agent));
    assert_eq!(carried_ball.note(&carried_ball_world), format!("{name} is carrying your gift."));

    // Place melon, save checkpoint, then add unsaved food and explicitly reset dock as on reload.
    let at = world.entity(agent).unwrap().position;
    let melon = world.spawn_player_food(at, FoodVariety::HoneyMelon).unwrap();
    let checkpoint_json = save_portable_json(&world, &creatures);
    let unsaved_fig = world.spawn_player_food(at, FoodVariety::SunFig).unwrap();
    dock.record(care_dock::Action::Food, care_dock::Evidence::Placed(unsaved_fig));
    dock.watch_food(unsaved_fig, &world);
    dock.hand_focus = Some(care_dock::HandFocus { guard: None, gift: Some(unsaved_fig), point: Vec2::ZERO });
    assert_eq!(dock.last_gift, Some(unsaved_fig));

    // Explicit reload clears unsaved dock state; subsequent look uses the saved checkpoint's gift.
    dock.reset();
    assert_eq!(dock.last_gift, None);
    assert!(dock.hand_focus.is_none() && dock.framing.is_none());
    let mut world = PortableSaveFile::from_json_str(&checkpoint_json).unwrap().restore_headless_world().unwrap();
    follow.enabled = true;
    look(&world, None, &mut dock, &mut follow);
    assert!(!follow.enabled);
    assert_eq!(dock.last_gift, Some(melon));
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(melon));

    // Eaten food across cold reload reports its exact last spot.
    let eat = HeadlessWorldCommand::eat(resident, melon).unwrap();
    for _ in 0..3 {
        world.apply_command(&eat).unwrap();
    }
    let mut world = reopen_portable(&world, &creatures);
    let eaten = sighting(&world, None).unwrap();
    assert_eq!(eaten.gift, melon);
    assert_eq!(eaten.condition, Condition::Consumed);
    assert_eq!(eaten.note(&world), "Food eaten. This was its last spot.");

    // Missing gift across cold reload must never retarget to the older still-present pear.
    assert!(world.entity(older_pear).is_some());
    world.editor_remove_object(melon).unwrap();
    let mut world = reopen_portable(&world, &creatures);
    let mut dock = care_dock::State::default();
    follow.enabled = true;
    assert_eq!(sighting(&world, None).err(), Some("Can’t find your last gift."));
    look(&world, None, &mut dock, &mut follow);
    assert!(follow.enabled && dock.hand_focus.is_none() && dock.last_gift.is_none());

    // Spoiled food survives cold reload and reports spoilage truthfully.
    let spoiled = world.spawn_player_food(at, FoodVariety::SpoiledFood).unwrap();
    let world = reopen_portable(&world, &creatures);
    let seen_spoiled = sighting(&world, None).unwrap();
    assert_eq!(seen_spoiled.gift, spoiled);
    assert_eq!(seen_spoiled.note(&world), "The food has spoiled.");

    // Retired/consumed ball remains a valid save and reports missing without falling back to older_pear.
    let mut retired_world = world.clone();
    assert_eq!(retired_world.offer_player_play(resident).unwrap(), ball);
    let mut retired_json: serde_json::Value =
        serde_json::from_str(&save_portable_json(&retired_world, &creatures)).unwrap();
    retired_json["world"]["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["id"].as_u64() == Some(ball.raw()))
        .unwrap()["consumed"] = serde_json::Value::Bool(true);
    let retired_save = PortableSaveFile::from_json_str(&serde_json::to_string(&retired_json).unwrap()).unwrap();
    retired_save.validate_in_memory_contract().unwrap();
    let retired_restored = retired_save.restore_headless_world().unwrap();
    assert_eq!(retired_restored.last_player_gift(), Some(ball));
    assert_eq!(sighting(&retired_restored, None).err(), Some("Can’t find your last gift."));
}


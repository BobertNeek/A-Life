use super::*;
use alife_core::{ActionCommand, ActionKind, ActionTarget, BrainScaleTier, Confidence, DurationTicks, Intensity};
use alife_world::{
    create_canonical_new_game,
    orchard::{OrchardGesture, OrchardReceipt},
    AssetManifest, CanonicalNewGameConfig, FoodVariety, HeadlessActionIds, HeadlessWorld, HeadlessWorldCommand,
    RuntimeConfig,
};

#[test]
fn missing_gift_keeps_follow_and_never_retargets_a_harvest() {
    let mut world = HeadlessWorld::new(43);
    assert_eq!(sighting(&world, None).err(), Some("No gift yet. Place food or offer a toy."));
    let tile = VoxelTileCoord::new(14, -4);
    world.tend_orchard(tile).unwrap();
    for _ in 0..440 {
        world.try_advance_tick().unwrap();
    }
    world.tend_orchard(tile).unwrap();
    let harvest = sighting(&world, None).unwrap();
    assert_eq!(harvest.condition, Condition::Food);
    let mut dock = care_dock::State::default();
    let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: None };
    look(&world, None, &mut dock, &mut follow);
    assert_eq!(dock.last_gift, Some(harvest.gift));
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(harvest.gift));

    let toy = world.spawn_toy("gift", Vec3f::ZERO, true).unwrap();
    dock.last_gift = Some(toy);
    follow.enabled = true;
    let seen = sighting(&world, Some(toy)).unwrap();
    assert_eq!(seen.note(&world), "Your toy is here.");
    look(&world, None, &mut dock, &mut follow);
    assert!(!follow.enabled);
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(toy));

    world.editor_remove_object(toy).unwrap();
    follow.enabled = true;
    look(&world, None, &mut dock, &mut follow);
    assert!(follow.enabled && dock.hand_focus.is_none());
    assert_eq!(sighting(&world, Some(toy)).err(), Some("Can’t find your last gift."));
}

#[test]
fn fieldglass_tracks_custody_and_requires_the_last_bite_for_eaten() {
    let resident = OrganismId(1);
    let config = CanonicalNewGameConfig::phase3(2026120804, 1).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut world = create_canonical_new_game(&config, &foundation).unwrap().world;
    world.enable_island_v2_for_new_game().unwrap();
    let agent = world.organism_registry().get(resident).unwrap().world_entity_id();
    let at = world.entity(agent).unwrap().position;
    let melon = world.spawn_player_food(at, FoodVariety::HoneyMelon).unwrap();
    let watch = Some(melon);
    assert_eq!(sighting(&world, watch).unwrap().note(&world), "Honey melon · Fresh · 3 bites left");
    let eat = HeadlessWorldCommand::eat(resident, melon).unwrap();
    world.apply_command(&eat).unwrap();
    let carried = sighting(&world, watch).unwrap();
    let name = world.entity(agent).unwrap().label.clone();
    assert_eq!(carried.note(&world), format!("{name} has the honey melon · Fresh · 2 bites left"));
    assert_eq!(carried.point, Vec2::new(at.x, at.z));
    world.apply_command(&eat).unwrap();
    assert_eq!(
        sighting(&world, watch).unwrap().note(&world),
        format!("{name} has the honey melon · Fresh · 1 bite left")
    );
    world.apply_command(&eat).unwrap();
    assert_eq!(sighting(&world, watch).unwrap().note(&world), "Food eaten. This was its last spot.");

    let fruit = world.spawn_player_food(at, FoodVariety::SpoiledFood).unwrap();
    let spoiled = sighting(&world, Some(fruit)).unwrap();
    assert_eq!(spoiled.note(&world), "The food has spoiled.");
    // Model the afterimage with the uneaten portion left by composting.
    let afterimage = Sighting { condition: Condition::Consumed, ..spoiled };
    assert_eq!(afterimage.note(&world), "Food gone. This was its last spot.");
    world.begin_player_hold(fruit).unwrap();
    assert_eq!(sighting(&world, Some(fruit)).err(), Some("You’re already holding your gift."));
    world.store_held_item(fruit).unwrap();
    assert_eq!(sighting(&world, Some(fruit)).err(), Some("Your gift is in the satchel."));
}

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
fn cold_reload_remembers_food_toy_and_harvest_offer_without_retargeting_older_pear() {
    let resident = OrganismId(1);
    let (mut world, creatures) = island_fixture(2026122801);
    let agent = world.organism_registry().get(resident).unwrap().world_entity_id();

    // Fresh island wild food must never masquerade as a player gift.
    assert_eq!(world.last_player_gift(), None);
    assert_eq!(sighting(&world, None).err(), Some("No gift yet. Place food or offer a toy."));

    // 1. Harvest a pear from the starter orchard bed, then cold-reopen.
    let (bed, pear) = harvest_starter_pear(&mut world);
    let mut world = reopen_portable(&world, &creatures);
    let mut dock = care_dock::State::default();
    let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: None };
    look(&world, None, &mut dock, &mut follow);
    assert!(!follow.enabled);
    assert_eq!(dock.last_gift, Some(pear));
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(pear));

    // 2. Place newer basket food; failed placement preserves exact provenance across cold reopen.
    let at = world.entity(agent).unwrap().position;
    let melon = world.spawn_player_food(at, FoodVariety::HoneyMelon).unwrap();
    let before_failed_food = world.canonical_signature_digest().unwrap();
    assert!(world.spawn_player_food(Vec3f::new(f32::NAN, 0., 0.), FoodVariety::LanternPear).is_err());
    assert_eq!(world.last_player_gift(), Some(melon));
    assert_eq!(world.canonical_signature_digest().unwrap(), before_failed_food);

    let mut world = reopen_portable(&world, &creatures);
    let mut dock = care_dock::State::default();
    follow.enabled = true;
    let seen_melon = sighting(&world, None).unwrap();
    assert_eq!(seen_melon.gift, melon);
    assert_eq!(seen_melon.note(&world), "Honey melon · Fresh · 3 bites left");
    look(&world, None, &mut dock, &mut follow);
    assert!(!follow.enabled);
    assert_eq!(dock.last_gift, Some(melon));
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(melon));

    // 3. Offer a physical toy after the pear and melon; cold reopen must locate the ball,
    // never the older pear or the accompanying activity-toy chime station.
    world.editor_move_object(agent, Vec3f::new(bed.x as f32 + 0.5, 0., bed.z as f32 + 0.5)).unwrap();
    let ball = world.offer_player_play(resident).unwrap();
    let station = world.entity_id("player-activity-toy").unwrap();
    assert_ne!(ball, station);
    let before_failed_toy = world.canonical_signature_digest().unwrap();
    assert!(world.offer_player_play(OrganismId(999)).is_err());
    assert_eq!(world.last_player_gift(), Some(ball));
    assert_eq!(world.canonical_signature_digest().unwrap(), before_failed_toy);

    let mut world = reopen_portable(&world, &creatures);
    let mut dock = care_dock::State::default();
    follow.enabled = true;
    let seen_ball = sighting(&world, None).unwrap();
    assert_eq!(seen_ball.gift, ball);
    assert_eq!(seen_ball.condition, Condition::Toy);
    assert_eq!(seen_ball.note(&world), "Your toy is here.");
    look(&world, None, &mut dock, &mut follow);
    assert!(!follow.enabled);
    assert_eq!(dock.hand_focus.take().unwrap().gift, Some(ball));

    // 4. Offer the earlier harvested pear; cold reopen must now track that offered pear.
    let offer_tile = VoxelTileCoord::new(bed.x + 1, bed.z);
    assert_eq!(world.offer_orchard_fruit(agent, offer_tile).unwrap(), pear);
    let before_failed_offer = world.canonical_signature_digest().unwrap();
    assert!(world.offer_orchard_fruit(agent, offer_tile).is_err());
    assert!(world.tend_orchard(VoxelTileCoord::new(999, 999)).is_err());
    assert_eq!(world.last_player_gift(), Some(pear));
    assert_eq!(world.canonical_signature_digest().unwrap(), before_failed_offer);

    let mut world = reopen_portable(&world, &creatures);
    assert_eq!(sighting(&world, None).unwrap().gift, pear);
    assert_eq!(world.orchard_offering(agent), None);
    let tip = food_caption(&world, pear, true).unwrap();
    assert_eq!(
        tip,
        "Lantern pear · Fresh · 1 bite left · Resume to watch\nRight-click to pick up. Click ground to place or the satchel to store."
    );
    let mut held = world.clone();
    held.begin_player_hold(pear).unwrap();
    assert!(food_caption(&held, pear, true).is_none());
    assert!(held.can_store_held_item(pear));
    held.store_held_item(pear).unwrap();
    assert!(food_caption(&held, pear, false).is_none());

    // 5. Re-offering the existing pooled ball (same older ID) updates last gift back to the ball.
    assert_eq!(world.offer_player_play(resident).unwrap(), ball);
    let world = reopen_portable(&world, &creatures);
    let reused = sighting(&world, None).unwrap();
    assert_eq!(reused.gift, ball);
    assert_eq!(reused.note(&world), "Your toy is here.");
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

#[test]
fn care_dock_j_nudge_persists_last_gift_without_attributing_physical_throws_or_wild_food_rolls() {
    let resident = OrganismId(1);
    let (mut world, creatures) = island_fixture(2026122804);
    let agent = world.organism_registry().get(resident).unwrap().world_entity_id();
    let at = world.entity(agent).unwrap().position;

    let ball = world.offer_player_play(resident).unwrap();
    let melon = world.spawn_player_food(at, FoodVariety::HoneyMelon).unwrap();
    let wild_food = world
        .object_snapshot_map()
        .values()
        .find(|o| o.id != melon && o.kind == WorldObjectKind::Food && world.can_roll_toy(o.id))
        .expect("island should have a loose wild food")
        .id;

    // Physically throwing/rolling a ball or wild food via `roll_player_toy` must never
    // steal `last_player_gift` from the actual last gift.
    world.roll_player_toy(ball, [1.2, 0.0]).unwrap();
    world.roll_player_toy(wild_food, [1.0, 0.0]).unwrap();
    assert_eq!(world.last_player_gift(), Some(melon));
    let mut world = reopen_portable(&world, &creatures);
    assert_eq!(sighting(&world, None).unwrap().gift, melon);

    // Failed Care Dock J nudge (non-ball target or sub-threshold shove) preserves provenance and digest.
    let before_failed_nudge = world.canonical_signature_digest().unwrap();
    assert!(world.nudge_player_ball(wild_food, [1.0, 0.0]).is_err());
    assert!(world.nudge_player_ball(ball, [0.001, 0.0]).is_err());
    assert_eq!(world.last_player_gift(), Some(melon));
    assert_eq!(world.canonical_signature_digest().unwrap(), before_failed_nudge);

    // Explicit Care Dock J ball nudge updates last gift while rolling and survives cold reopen.
    world.nudge_player_ball(ball, [1.2, 0.0]).unwrap();
    assert_eq!(world.last_player_gift(), Some(ball));
    let world = reopen_portable(&world, &creatures);
    let seen = sighting(&world, None).unwrap();
    assert_eq!(seen.gift, ball);
    assert_eq!(seen.condition, Condition::Toy);
    assert_eq!(seen.note(&world), "Your toy is here.");
}

#[test]
fn prior_saves_without_last_player_gift_preserve_harvest_and_never_infer_other_objects() {
    let resident = OrganismId(1);
    let (mut world, creatures) = island_fixture(2026122803);
    let agent = world.organism_registry().get(resident).unwrap().world_entity_id();
    let at = world.entity(agent).unwrap().position;

    // Prior save with placed food and offered ball but no orchard harvest and no last_player_gift
    // must not guess from labels, IDs, or positions.
    let _food = world.spawn_player_food(at, FoodVariety::HoneyMelon).unwrap();
    let _ball = world.offer_player_play(resident).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&save_portable_json(&world, &creatures)).unwrap();
    assert!(value["world"].as_object_mut().unwrap().remove("last_player_gift").is_some());
    let prior = PortableSaveFile::from_json_str(&serde_json::to_string(&value).unwrap()).unwrap();
    prior.validate_in_memory_contract().unwrap();
    let restored = prior.restore_headless_world().unwrap();
    assert_eq!(restored.last_player_gift(), None);
    assert_eq!(sighting(&restored, None).err(), Some("No gift yet. Place food or offer a toy."));

    // Prior save with a saved orchard harvest still resolves that harvest loose and in satchel.
    let (_bed, pear) = harvest_starter_pear(&mut world);
    let mut loose_prior: serde_json::Value = serde_json::from_str(&save_portable_json(&world, &creatures)).unwrap();
    assert!(loose_prior["world"].as_object_mut().unwrap().remove("last_player_gift").is_some());
    let restored_loose = PortableSaveFile::from_json_str(&serde_json::to_string(&loose_prior).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored_loose.last_player_gift(), None);
    assert_eq!(sighting(&restored_loose, None).unwrap().gift, pear);

    world.begin_player_hold(pear).unwrap();
    world.store_held_item(pear).unwrap();
    let mut satchel_prior: serde_json::Value = serde_json::from_str(&save_portable_json(&world, &creatures)).unwrap();
    assert!(satchel_prior["world"].as_object_mut().unwrap().remove("last_player_gift").is_some());
    let restored_satchel = PortableSaveFile::from_json_str(&serde_json::to_string(&satchel_prior).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored_satchel.last_player_gift(), None);
    assert_eq!(sighting(&restored_satchel, None).err(), Some("Your gift is in the satchel."));
}

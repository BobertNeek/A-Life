use super::*;
use alife_world::{
    create_canonical_new_game, CanonicalNewGameConfig, FoodVariety, HeadlessWorld, HeadlessWorldCommand,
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
    assert_eq!(sighting(&world, watch).unwrap().note(&world), "Food · Fresh · 3 bites left");
    let eat = HeadlessWorldCommand::eat(resident, melon).unwrap();
    world.apply_command(&eat).unwrap();
    let carried = sighting(&world, watch).unwrap();
    let name = world.entity(agent).unwrap().label.clone();
    assert_eq!(carried.note(&world), format!("{name} has it · Fresh · 2 bites left"));
    assert_eq!(carried.point, Vec2::new(at.x, at.z));
    world.apply_command(&eat).unwrap();
    assert_eq!(sighting(&world, watch).unwrap().note(&world), format!("{name} has it · Fresh · 1 bite left"));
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

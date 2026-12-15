//! Physical food stock and world-facing comfort on the sanctuary island.
use super::*;
use crate::sanctuary;
use crate::{DayPhase, FoodVariety, IslandWater, IslandWeather, ISLAND_DAY_TICKS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoodStage {
    Fresh,
    Aging,
    Spoiled,
    Composted,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn via_json(world: &HeadlessWorld) -> HeadlessWorld {
        let state = world.save_state();
        let restored = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(state, restored);
        let restored = HeadlessWorld::from_save_state(&restored).unwrap();
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            restored.canonical_signature_digest().unwrap()
        );
        restored
    }

    #[test]
    fn fourteen_foods_and_every_spoilage_stage_restore_and_regrow() {
        // Island Life is hashed as JSON by the exact-world signature.
        let pre_dressing = r#"{"foods":{},"bodies":{}}"#;
        let legacy: IslandLife = serde_json::from_str(pre_dressing).unwrap();
        assert_eq!(serde_json::to_string(&legacy).unwrap(), pre_dressing);
        let mut world = HeadlessWorld::new(715);
        world.enable_island_v2_for_new_game().unwrap();
        let native = world
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .values()
            .filter(|record| record.source.is_some())
            .count();
        assert_eq!(native, FoodVariety::ISLAND.len());
        for variety in FoodVariety::ISLAND {
            assert!(world
                .island_life
                .as_ref()
                .unwrap()
                .foods
                .values()
                .any(|record| record.variety == variety));
        }
        let id = WorldEntityId(
            *world
                .island_life
                .as_ref()
                .unwrap()
                .foods
                .iter()
                .find(|(_, food)| food.variety == FoodVariety::LanternPear)
                .unwrap()
                .0,
        );
        let fresh_ticks = FoodVariety::LanternPear.recipe().fresh_ticks;
        for (tick, stage) in [
            (0, FoodStage::Fresh),
            (fresh_ticks * 3 / 4, FoodStage::Aging),
            (fresh_ticks, FoodStage::Spoiled),
            (fresh_ticks + ISLAND_DAY_TICKS / 2, FoodStage::Composted),
        ] {
            world.tick = Tick::new(tick);
            world.advance_island_climate();
            world.advance_island_food().unwrap();
            assert_eq!(world.island_food(id).unwrap().stage, stage);
            world = via_json(&world);
        }
        world.tick = Tick::new(fresh_ticks + ISLAND_DAY_TICKS);
        world.advance_island_climate();
        world.advance_island_food().unwrap();
        assert!(world.entity(id).is_none());
        assert!(world
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .values()
            .any(|food| food.source == Some(0) && food.stage == FoodStage::Fresh));
        via_json(&world);
    }

    fn nursery() -> HeadlessWorld {
        nursery_with_founders(1)
    }

    fn nursery_with_founders(founders: u16) -> HeadlessWorld {
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let config = crate::CanonicalNewGameConfig::phase3(2026120804, founders).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation)
            .unwrap()
            .world;
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    #[test]
    fn nursery_fruit_is_accessible_and_regrows_at_its_site_after_reload() {
        let mut world = nursery_with_founders(4);
        let grove: Vec<_> = world
            .objects
            .values()
            .filter(|o| {
                world
                    .island_food(o.id)
                    .is_some_and(|f| f.nursery_site.is_some())
            })
            .collect();
        assert_eq!(grove.len(), 216);
        assert_eq!(
            grove
                .iter()
                .filter(|o| world.island_food(o.id).unwrap().variety == FoodVariety::LanternPear)
                .count(),
            36
        );
        for fruit in &grove {
            let at = fruit.position;
            assert!(fruit.nutrition > 0. && fruit.hazard_pain == 0. && !fruit.consumed);
            assert!(world.terrain().unwrap().walkable(at.x, at.z));
            assert!(sanctuary::within(at, sanctuary::PAVILION_XZ, 40.));
        }
        for founder in world
            .objects
            .values()
            .filter(|o| o.kind == WorldObjectKind::Agent)
        {
            let at = founder.position;
            assert!(grove.iter().any(|fruit| {
                sanctuary::within(fruit.position, [at.x, at.z], 8.)
                    && world.route_segment_is_clear(at, fruit.position)
            }));
        }
        let id = grove[0].id;
        let position = grove[0].position;
        let label = grove[0].label.clone();
        let fruit = world.objects.get_mut(&id.raw()).unwrap();
        fruit.position.x += 1.;
        fruit.consumed = true;
        world.advance_island_food().unwrap();
        let mut world = via_json(&world);
        world.tick = Tick::new(ISLAND_DAY_TICKS / 2 - 1);
        world.advance_island_food().unwrap();
        assert!(world.entity(id).unwrap().consumed);
        world.tick = Tick::new(ISLAND_DAY_TICKS / 2);
        world.advance_island_food().unwrap();
        let replacement = world.entity_id(&label).unwrap();
        assert_eq!(world.entity(replacement).unwrap().position, position);
        assert_eq!(
            world.island_food(replacement).unwrap().stage,
            FoodStage::Fresh
        );
        assert_eq!(world.ecology_metrics().resources_regrown, 1);
    }

    #[test]
    fn adult_start_preserves_food_age_and_leaves_extension1_untouched() {
        let mut world = nursery();
        world.start_with_adult_founders().unwrap();
        let world = via_json(&world);
        let founder = OrganismId(1);
        let bio = world
            .organism_registry()
            .get(founder)
            .unwrap()
            .biochemistry();
        assert_eq!(bio.homeostasis.drives.extension[1], 0.0);
        let foods = &world.island_life.as_ref().unwrap().foods;
        assert!(!foods.is_empty());
        assert!(foods
            .values()
            .all(|food| food.born == world.tick() && food.changed == world.tick()));
    }

    #[test]
    fn shelter_rain_and_wading_keep_distinct_saved_body_readings() {
        let world = nursery();
        let founder = OrganismId(1);
        let events = BodyEventDelta::zero();
        let at = |world: &HeadlessWorld, [x, z]: [f32; 2]| {
            Vec3f::new(
                x,
                world
                    .terrain
                    .as_ref()
                    .unwrap()
                    .surface()
                    .height(x, z)
                    .unwrap(),
                z,
            )
        };
        let mut world = via_json(&world);
        let pavilion = at(&world, sanctuary::PAVILION_XZ);
        world.island_body_interval(founder, pavilion, events);
        let covered = world.island_vitals(founder).unwrap();
        assert_eq!(covered.shelter, Some(IslandShelter::Pavilion));
        let clearing = at(&world, [101., 188.]);
        world.island_body_interval(founder, clearing, events);
        let exposed = world.island_vitals(founder).unwrap();
        assert!(exposed.wetness > covered.wetness);
        let den = at(&world, sanctuary::MOTHER_TREE_XZ);
        world.island_body_interval(founder, den, events);
        assert_eq!(
            world.island_vitals(founder).unwrap().shelter,
            Some(IslandShelter::TreeDen)
        );
        for xz in [[0., -40.], [0., 449.]] {
            let position = at(&world, xz);
            let before = world.island_vitals(founder).unwrap().wetness;
            world.island_body_interval(founder, position, events);
            let after = world.island_vitals(founder).unwrap();
            assert!(after.wetness > before);
        }
        let again = via_json(&world);
        assert_eq!(again.island_vitals(founder), world.island_vitals(founder));
        let mut legacy = again.save_state();
        legacy.island_life = None;
        let legacy = HeadlessWorld::from_save_state(&legacy).unwrap();
        assert_eq!(
            legacy.presentation_snapshot().organisms[0].island_vitals,
            None
        );
    }

    #[test]
    fn melon_keeps_grip_between_three_real_bites_and_preserves_the_remaining_portion() {
        let mut world = nursery();
        let founder = OrganismId(1);
        let position = world.agent_for(founder).unwrap().position;
        let fruit = world
            .spawn_player_food(position, FoodVariety::HoneyMelon)
            .unwrap();
        let eat = HeadlessWorldCommand::eat(founder, fruit).unwrap();
        assert!(world.apply_command(&eat).unwrap().execution.succeeded);
        assert_eq!(world.island_food(fruit).unwrap().bites_left, 3);
        for left in [2, 1, 0] {
            let result = world.apply_command(&eat).unwrap();
            assert!(result.execution.succeeded);
            assert_eq!(world.island_food(fruit).unwrap().bites_left, left);
            let object = world.entity(fruit).unwrap();
            assert_eq!(object.carried_by, (left > 0).then_some(founder));
            assert_eq!(object.consumed, left == 0);
            world = via_json(&world);
        }
    }

    #[test]
    fn river_crossing_uses_the_deck_and_preserves_the_water_below() {
        let terrain = crate::island_v2_terrain();
        assert_eq!(terrain.binding().digest, crate::island::ISLAND_V2_DIGEST);
        let surface = terrain.surface();
        let [x, z] = sanctuary::BRIDGE_XZ;
        assert!(surface.height(x, z).unwrap() > surface.bed_height(x, z).unwrap() + 0.4);
        let left = Vec3f::new(x - 10.9, surface.height(x - 10.9, z).unwrap(), z);
        let right = Vec3f::new(x + 10.9, surface.height(x + 10.9, z).unwrap(), z);
        assert_eq!(terrain.resolve_move(left, right), Some(right));
        assert_eq!(
            crate::island_climate::water_at(&terrain, x, z),
            Some(IslandWater::Fresh)
        );
    }

    fn terrain_pos(world: &HeadlessWorld, x: f32, z: f32) -> Vec3f {
        let y = world
            .terrain
            .as_ref()
            .unwrap()
            .surface()
            .height(x, z)
            .unwrap();
        Vec3f::new(x, y, z)
    }

    fn perceive_island_pair(world: &HeadlessWorld, organism: OrganismId) -> PerceptionFrameDraft {
        let bio = *world
            .organism_registry()
            .get(organism)
            .unwrap()
            .biochemistry();
        let index = world.build_perception_batch_index().unwrap();
        let mut canonical_world = world.clone();
        let canonical = canonical_world
            .perception_frame_draft(
                organism,
                bio.tick,
                SensorProfile::GroundedTerrainVisionV1,
                bio.homeostasis,
            )
            .unwrap();
        let mut indexed_world = world.clone();
        let indexed = indexed_world
            .perception_frame_draft_indexed(
                organism,
                bio.tick,
                SensorProfile::GroundedTerrainVisionV1,
                bio.homeostasis,
                &index,
            )
            .unwrap();
        assert_eq!(
            canonical
                .sensory()
                .channels
                .as_flat_array()
                .map(f32::to_bits),
            indexed.sensory().channels.as_flat_array().map(f32::to_bits),
            "canonical and indexed Island perception channels must match bit-for-bit"
        );
        indexed
    }

    #[test]
    fn legacy_island_vitals_deserialize_cleanly_and_extension1_stays_untouched() {
        let mut world = nursery();
        let founder = OrganismId(1);
        let entity = world
            .organism_registry()
            .get(founder)
            .unwrap()
            .world_entity_id();

        // 1. Legacy IslandVitals JSON carrying retired hydration/drinking/salt fields
        //    must deserialize cleanly both standalone and inside a full world save.
        let legacy_json = serde_json::json!({
            "hydration": 0.64,
            "warmth": 0.85,
            "mood": 0.74,
            "wetness": 0.12,
            "shelter": "Pavilion",
            "drinking": "Fresh",
            "salt_recoil": true,
            "salt_tasted_at": 42,
            "bramble_touch": false,
            "last_position": { "x": 100.0, "y": 10.0, "z": 185.0 },
            "warmth_bonus": 0.02,
            "recovery_until": 0,
            "play": 0.15
        });
        let parsed: IslandVitals =
            serde_json::from_value(legacy_json).expect("legacy IslandVitals must deserialize");
        assert!((parsed.warmth - 0.85).abs() < 1e-6);
        assert!((parsed.mood - 0.74).abs() < 1e-6);
        assert!((parsed.wetness - 0.12).abs() < 1e-6);
        assert_eq!(parsed.shelter, Some(IslandShelter::Pavilion));

        let mut save_value = serde_json::to_value(world.save_state()).unwrap();
        let founder_key = founder.raw().to_string();
        let body_obj = save_value["island_life"]["bodies"][&founder_key]
            .as_object_mut()
            .expect("founder IslandVitals map");
        body_obj.insert("hydration".into(), serde_json::json!(0.42));
        body_obj.insert("drinking".into(), serde_json::json!("Salt"));
        body_obj.insert("salt_recoil".into(), serde_json::json!(true));
        body_obj.insert("salt_tasted_at".into(), serde_json::json!(0));
        let legacy_save: crate::WorldSaveState =
            serde_json::from_value(save_value).expect("legacy save state must deserialize");
        let restored = HeadlessWorld::from_save_state(&legacy_save)
            .expect("HeadlessWorld::from_save_state must accept legacy IslandVitals");
        assert_eq!(
            restored.island_vitals(founder),
            world.island_vitals(founder)
        );

        // 2. DriveChannel::Extension1 stays untouched across Island startup, ticks,
        //    freshwater/saltwater wading, standing near a DewBowl, and eating HoneyMelon.
        let initial_ext1 = world
            .organism_registry()
            .get(founder)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .extension[1];
        assert_eq!(initial_ext1, 0.0);

        for _ in 0..8 {
            world.try_advance_tick().unwrap();
        }
        assert_eq!(
            world
                .organism_registry()
                .get(founder)
                .unwrap()
                .biochemistry()
                .homeostasis
                .drives
                .extension[1],
            initial_ext1
        );

        let lake = terrain_pos(&world, 0.0, -40.0);
        world.editor_move_object(entity, lake).unwrap();
        for _ in 0..4 {
            world.try_advance_tick().unwrap();
        }
        assert_eq!(
            world
                .organism_registry()
                .get(founder)
                .unwrap()
                .biochemistry()
                .homeostasis
                .drives
                .extension[1],
            initial_ext1
        );

        let terrain = world.terrain.as_ref().unwrap();
        let ocean = [-180.0_f32, 0.0, 90.0]
            .into_iter()
            .find_map(|x| {
                (500..=900).find_map(|z_half| {
                    let z = z_half as f32 * 0.5;
                    let candidate = Vec3f::new(x, terrain.surface().height(x, z)?, z);
                    (terrain.walkable(x, z)
                        && world.island_water_at(x, z) == Some(IslandWater::Salt))
                    .then_some(candidate)
                })
            })
            .expect("walkable saltwater wading spot");
        world.editor_move_object(entity, ocean).unwrap();
        for _ in 0..4 {
            world.try_advance_tick().unwrap();
        }
        let ocean_frame = perceive_island_pair(&world, founder);
        assert_eq!(ocean_frame.sensory().channels.tactile_contact[6], 0.0);
        assert_eq!(
            world
                .organism_registry()
                .get(founder)
                .unwrap()
                .biochemistry()
                .homeostasis
                .drives
                .extension[1],
            initial_ext1
        );

        let bowl_id = WorldEntityId(
            *world
                .island_dressing_state()
                .unwrap()
                .care
                .iter()
                .find(|(_, care)| care.kind == crate::island_dressing::IslandCareKind::DewBowl)
                .unwrap()
                .0,
        );
        let bowl_pos = world.entity(bowl_id).unwrap().position;
        world.editor_move_object(entity, bowl_pos).unwrap();
        for _ in 0..4 {
            world.try_advance_tick().unwrap();
        }
        assert_eq!(
            world
                .organism_registry()
                .get(founder)
                .unwrap()
                .biochemistry()
                .homeostasis
                .drives
                .extension[1],
            initial_ext1
        );

        let melon = world
            .spawn_player_food(bowl_pos, FoodVariety::HoneyMelon)
            .unwrap();
        let eat = HeadlessWorldCommand::eat(founder, melon).unwrap();
        let grab_tick = Tick::new(world.tick().raw() + 1);
        world
            .apply_registered_command(&eat, entity, grab_tick)
            .unwrap();
        world.try_advance_tick().unwrap();
        let bite_tick = Tick::new(world.tick().raw() + 1);
        let receipt = world
            .apply_registered_command(&eat, entity, bite_tick)
            .unwrap();
        assert_eq!(
            receipt.biology_after.homeostasis.drives.extension[1],
            initial_ext1
        );
    }

    #[test]
    fn grounded_island_cues_expose_hearths_emberstones_without_food_collision() {
        // 1. Verify ZERO collision with all 18 FoodVariety recipes in care_objects.rs:
        //    every food uses chemical[1] > 0 (Band 2).
        let base = GroundedPhysicalProperties::deterministic_default(1);
        for variety in [
            FoodVariety::Root,
            FoodVariety::Fruit,
            FoodVariety::Seed,
            FoodVariety::LanternPear,
            FoodVariety::Sunberry,
            FoodVariety::SunFig,
            FoodVariety::GoldenPeach,
            FoodVariety::HoneyMelon,
            FoodVariety::SweetRoot,
            FoodVariety::LotusBulb,
            FoodVariety::MeadowSeed,
            FoodVariety::HearthAcorn,
            FoodVariety::PineNut,
            FoodVariety::GoldenChantrelle,
            FoodVariety::SalveMoss,
            FoodVariety::AlpineStarBerry,
            FoodVariety::VenomPuffShroom,
            FoodVariety::SpoiledFood,
        ] {
            let phys = variety.physical(base);
            assert!(
                phys.chemical[1] > 0.0,
                "food {variety:?} must remain strictly positive on chemical[1] (got {})",
                phys.chemical[1]
            );
        }

        let mut world = nursery();
        let founder = OrganismId(1);
        let entity = world
            .organism_registry()
            .get(founder)
            .unwrap()
            .world_entity_id();

        // Verify DewBowl stays spawned as a neutral decorative stone prop and no
        // Island landmark or care prop leaks Band 2/3 scent.
        let dew_bowl_id = WorldEntityId(
            *world
                .island_dressing_state()
                .unwrap()
                .care
                .iter()
                .find(|(_, care)| care.kind == crate::island_dressing::IslandCareKind::DewBowl)
                .unwrap()
                .0,
        );
        for object in world.objects.values() {
            if object.id == dew_bowl_id {
                assert_eq!(object.grounded_physical.chemical[1], 0.0);
                assert_eq!(object.grounded_physical.chemical[2], 0.0);
                assert_eq!(object.grounded_physical.surface_temperature, 0.0);
            } else if object.label.starts_with("island-landmark-")
                || world.island_care(object.id).is_some()
            {
                assert!(
                    object.grounded_physical.chemical[1] >= 0.0,
                    "island object {} leaked negative chemical[1]: {}",
                    object.label,
                    object.grounded_physical.chemical[1]
                );
            }
        }

        // 2. Neutralized DewBowl and freshwater shoreline emit zero Band 3 scent.
        let bowl_pos = world.entity(dew_bowl_id).unwrap().position;
        let beside_bowl = terrain_pos(&world, bowl_pos.x, bowl_pos.z - 2.5);
        world.editor_move_object(entity, beside_bowl).unwrap();
        world.objects.get_mut(&entity.raw()).unwrap().body_yaw = 0.0;
        world.objects.get_mut(&entity.raw()).unwrap().head_yaw = 0.0;
        let bowl_frame = perceive_island_pair(&world, founder);
        assert_eq!(bowl_frame.sensory().channels.smell_chemistry[6], 0.0);
        assert_eq!(bowl_frame.sensory().channels.smell_chemistry[7], 0.0);

        let shore_x = (45..=70)
            .map(|x| x as f32)
            .find(|&x| {
                world.island_water_at(x, -40.0).is_none()
                    && world.island_water_at(x - 3.0, -40.0) == Some(IslandWater::Fresh)
            })
            .expect("Emerald Lake east shoreline");
        let bank = terrain_pos(&world, shore_x, -40.0);
        world.editor_move_object(entity, bank).unwrap();
        let lake_frame = perceive_island_pair(&world, founder);
        assert_eq!(lake_frame.sensory().channels.smell_chemistry[6], 0.0);
        assert_eq!(lake_frame.sensory().channels.smell_chemistry[7], 0.0);

        // 3. Radiant Pavilion Hearth: visible slot + smooth non-contact warmth on tactile_contact[3].
        let hearth_id = world
            .entity_id("island-landmark-pavilion_hearth")
            .expect("pavilion hearth landmark");
        let hearth_pos = world.entity(hearth_id).unwrap().position;
        let hearth_near = terrain_pos(&world, hearth_pos.x, hearth_pos.z + 2.0);
        let hearth_mid = terrain_pos(&world, hearth_pos.x, hearth_pos.z + 4.2);
        world.editor_move_object(entity, hearth_near).unwrap();
        world.objects.get_mut(&entity.raw()).unwrap().body_yaw = -std::f32::consts::FRAC_PI_2;
        let near_hearth_frame = perceive_island_pair(&world, founder);
        assert!(
            near_hearth_frame
                .grounded_object_slots()
                .iter()
                .any(|slot| slot.color == ISLAND_HEARTH_COLOR),
            "Pavilion hearth must be visible in grounded slots"
        );
        world.editor_move_object(entity, hearth_mid).unwrap();
        let mid_hearth_frame = perceive_island_pair(&world, founder);
        assert!(
            near_hearth_frame.sensory().channels.tactile_contact[3]
                > mid_hearth_frame.sensory().channels.tactile_contact[3]
                && mid_hearth_frame.sensory().channels.tactile_contact[3] > 0.05,
            "Pavilion hearth must radiate monotonic warmth gradient on tactile_contact[3]: near={}, mid={}",
            near_hearth_frame.sensory().channels.tactile_contact[3],
            mid_hearth_frame.sensory().channels.tactile_contact[3]
        );

        // 5. Volcanic emberstone radiates strong heat on tactile_contact[3] with mineral Band 1 scent
        //    and zero chemical[1] collision with food or freshwater.
        let ember_id = world
            .entity_id("island-landmark-volcanic_emberstone-spring")
            .expect("spring emberstone");
        let ember_obj = world.entity(ember_id).unwrap();
        assert_eq!(
            ember_obj.grounded_physical.chemical,
            ISLAND_EMBERSTONE_CHEMICAL
        );
        assert_eq!(ember_obj.grounded_physical.chemical[1], 0.0);
        assert_eq!(ember_obj.grounded_physical.color, ISLAND_EMBERSTONE_COLOR);
        let ember_pos = ember_obj.position;
        let near_ember = terrain_pos(&world, ember_pos.x + 2.0, ember_pos.z);
        world.editor_move_object(entity, near_ember).unwrap();
        let ember_frame = perceive_island_pair(&world, founder);
        assert!(
            ember_frame.sensory().channels.tactile_contact[3] > 0.35,
            "Volcanic emberstone must radiate heat on tactile_contact[3]: {}",
            ember_frame.sensory().channels.tactile_contact[3]
        );
        assert!(
            ember_frame.sensory().channels.smell_chemistry[2] > 0.0
                && ember_frame.sensory().channels.smell_chemistry[3] > 0.0,
            "Volcanic emberstone must emit mineral Band 1 scent on smell_chemistry[2..4]"
        );
        assert_eq!(ember_frame.sensory().channels.smell_chemistry[6], 0.0);
        assert_eq!(ember_frame.sensory().channels.smell_chemistry[7], 0.0);
    }

    #[test]
    fn island_thermal_discomfort_feeds_temperature_stress_respects_tolerance_and_recovers_by_hearth(
    ) {
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let seed = 2026120804;
        let config = crate::CanonicalNewGameConfig::phase3(seed, 2).unwrap();
        let mut base_world = crate::create_canonical_new_game(&config, &foundation)
            .unwrap()
            .world;
        base_world.enable_island_v2_for_new_game().unwrap();

        // Stage two mature adults differing only in genetic `temperature_tolerance` at Night.
        let mut snapshot = base_world.save_state();
        let adult_tick = Tick::new(
            u64::from(
                snapshot.organism_records.as_ref().unwrap()[0]
                    .phenotype()
                    .development
                    .maturation_duration_ticks,
            ) + 1,
        );
        for (record, tolerance) in snapshot
            .organism_records
            .as_mut()
            .unwrap()
            .iter_mut()
            .zip([0.15_f32, 0.85_f32])
        {
            let mut genome = record.genome().clone();
            genome.body.temperature_tolerance =
                alife_core::ContinuousLocus::mean(tolerance, tolerance).unwrap();
            let phenotype = genome.express().unwrap();
            let biology =
                alife_core::BiochemistryState::new_with_age(&phenotype, adult_tick, adult_tick)
                    .unwrap();
            *record = WorldOrganismRecord::new(
                record.organism_id(),
                record.world_entity_id(),
                genome,
                phenotype,
                biology,
                Tick::ZERO,
            )
            .unwrap();
        }
        snapshot.tick = adult_tick;
        let night_offset = ((ISLAND_DAY_TICKS - (adult_tick.raw() % ISLAND_DAY_TICKS)
            + ISLAND_DAY_TICKS / 2)
            % ISLAND_DAY_TICKS) as u32;
        snapshot.island_climate = Some(crate::IslandClimate::at(seed, adult_tick, night_offset));
        let mut world = HeadlessWorld::from_save_state(&snapshot).unwrap();
        assert_eq!(world.island_climate().unwrap().phase(), DayPhase::Night);

        let sensitive = OrganismId(1);
        let hardy = OrganismId(2);
        let sensitive_entity = world
            .organism_registry()
            .get(sensitive)
            .unwrap()
            .world_entity_id();
        let hardy_entity = world
            .organism_registry()
            .get(hardy)
            .unwrap()
            .world_entity_id();

        // 1. Cold exposure at Night on Eagle Crest Summit drives ambient cold tactile[4] and
        //    temperature_stress, modulated strongly by genetic temperature_tolerance.
        let summit_a = terrain_pos(&world, 20.0, -290.0);
        let summit_b = terrain_pos(&world, 22.0, -290.0);
        world
            .editor_move_object(sensitive_entity, summit_a)
            .unwrap();
        world.editor_move_object(hardy_entity, summit_b).unwrap();
        let cold_frame = perceive_island_pair(&world, sensitive);
        assert!(
            cold_frame.sensory().channels.tactile_contact[4] > 0.35,
            "Eagle Crest Summit at Night must register strong ambient cold on tactile_contact[4]: {}",
            cold_frame.sensory().channels.tactile_contact[4]
        );
        for _ in 0..80 {
            world.try_advance_tick().unwrap();
        }
        let sensitive_cold = world
            .organism_registry()
            .get(sensitive)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .temperature_stress;
        let hardy_cold = world
            .organism_registry()
            .get(hardy)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .temperature_stress;
        assert!(
            sensitive_cold > 0.55,
            "cold exposure on Eagle Crest Summit at Night must drive active/emergency temperature_stress: {sensitive_cold}"
        );
        assert!(
            sensitive_cold > hardy_cold + 0.15,
            "genetic temperature_tolerance must dampen Island cold stress: sensitive={sensitive_cold}, hardy={hardy_cold}"
        );

        // 2. Returning to the Pavilion Hearth at Night registers radiant warmth tactile[3],
        //    clears ambient cold tactile[4], and passively relieves awake temperature_stress to calm.
        let pavilion = [
            [PAVILION_HEARTH_XZ[0], PAVILION_HEARTH_XZ[1] + 1.3],
            [PAVILION_HEARTH_XZ[0], PAVILION_HEARTH_XZ[1] - 1.3],
            [PAVILION_HEARTH_XZ[0] - 1.5, PAVILION_HEARTH_XZ[1] + 1.3],
            [PAVILION_HEARTH_XZ[0] + 1.5, PAVILION_HEARTH_XZ[1] + 1.3],
            sanctuary::PAVILION_XZ,
        ]
        .into_iter()
        .map(|[x, z]| terrain_pos(&world, x, z))
        .find(|&pos| {
            world.terrain.as_ref().unwrap().walkable(pos.x, pos.z)
                && world.objects.values().all(|o| {
                    o.id == sensitive_entity
                        || o.consumed
                        || distance(pos, o.position) > o.radius.max(HEADLESS_CONTACT_RADIUS) + 0.1
                })
        })
        .expect("hearth test needs a clear spot away from other surface temperatures");
        world
            .editor_move_object(sensitive_entity, pavilion)
            .unwrap();
        let hearth_frame = perceive_island_pair(&world, sensitive);
        assert!(
            hearth_frame.sensory().channels.tactile_contact[3] > 0.25,
            "Pavilion hearth at Night must register radiant warmth on tactile_contact[3]: {}",
            hearth_frame.sensory().channels.tactile_contact[3]
        );
        assert_eq!(hearth_frame.sensory().channels.tactile_contact[4], 0.0);
        for _ in 0..120 {
            world.try_advance_tick().unwrap();
        }
        let recovered_stress = world
            .organism_registry()
            .get(sensitive)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .temperature_stress;
        assert!(
            recovered_stress < 0.25,
            "Pavilion hearth comfort at Night must relieve awake temperature_stress to calm: {recovered_stress}"
        );

        // 3. Staying right beside the Pavilion Hearth at hot Midday (air ~1.15 > 1.03) causes
        //    overheating stress on `temperature_stress` (showing both cold and heat discomfort work).
        let day_offset = ((ISLAND_DAY_TICKS - (world.tick().raw() % ISLAND_DAY_TICKS))
            % ISLAND_DAY_TICKS) as u32;
        world.island_climate = Some(crate::IslandClimate::at(seed, world.tick(), day_offset));
        assert_eq!(world.island_climate().unwrap().phase(), DayPhase::Day);
        let stress_before_heat = world
            .organism_registry()
            .get(sensitive)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .temperature_stress;
        for _ in 0..80 {
            world.try_advance_tick().unwrap();
        }
        let heat_stress = world
            .organism_registry()
            .get(sensitive)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .temperature_stress;
        assert!(
            heat_stress > stress_before_heat + 0.15,
            "midday overheating beside Pavilion hearth must elevate temperature_stress: before={stress_before_heat}, after={heat_stress}"
        );
        via_json(&world);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IslandFood {
    pub variety: FoodVariety,
    pub stage: FoodStage,
    pub bites_left: u8,
    born: Tick,
    changed: Tick,
    source: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    placement_source: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    nursery_site: Option<u16>,
}

impl IslandFood {
    pub fn visible_variety(self) -> FoodVariety {
        if self.stage == FoodStage::Spoiled {
            FoodVariety::SpoiledFood
        } else {
            self.variety
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IslandShelter {
    Pavilion,
    TreeDen,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IslandVitals {
    pub warmth: f32,
    pub mood: f32,
    pub wetness: f32,
    pub shelter: Option<IslandShelter>,
    bramble_touch: bool,
    last_position: Vec3f,
    pub(super) warmth_bonus: f32,
    recovery_until: Tick,
    play: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IslandLife {
    pub foods: BTreeMap<u64, IslandFood>,
    pub bodies: BTreeMap<u64, IslandVitals>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dressing: Option<super::island_dressing::IslandDressingState>,
}

impl IslandLife {
    // Adult trials skip childhood without simulating any food aging or regrowth.
    pub(super) fn rebase_starting_food(&mut self, now: Tick) {
        for food in self.foods.values_mut() {
            food.born = now;
            food.changed = now;
        }
    }
}

const SOURCES: [[f32; 2]; 14] = [
    [84., 166.],
    [78., 182.],
    [165., -46.],
    [200., -27.],
    [-100., 69.],
    [-169., 161.],
    [267., 82.],
    [-117., 56.],
    [-184., 173.],
    [-176., -103.],
    [-189., 149.],
    [-146., 99.],
    [24., -266.],
    [-137., 92.],
];

pub(super) const NURSERY_FRUIT_COUNT: usize = 216;
const NURSERY_SITES: u16 = 320;

// Fixed grove just west of the pavilion. A golden-angle spiral leaves room to
// walk between fruit. The site stays put even when someone carries fruit away.
fn nursery_site_xz(site: u16) -> [f32; 2] {
    let radius = 2.22 * f32::from(site).sqrt();
    let angle = 2.399_963_1 * f32::from(site);
    [
        92.75 + radius * angle.cos(),
        186.810_66 + radius * angle.sin(),
    ]
}

pub(super) const ISLAND_COMFORT_AIR_MIN: f32 = 0.62;
pub(super) const ISLAND_COMFORT_AIR_MAX: f32 = 1.03;
pub(super) const PAVILION_HEARTH_XZ: [f32; 2] =
    [sanctuary::PAVILION_XZ[0], sanctuary::PAVILION_XZ[1] - 2.01];
pub(super) const PAVILION_HEARTH_WARMTH_RADIUS: f32 = 5.5;
pub(super) const EMBERSTONE_WARMTH_RADIUS: f32 = 4.0;
pub(super) const LANTERN_WARMTH_RADIUS: f32 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct IslandIntervalOutcome {
    pub body_event: BodyEventDelta,
    pub thermal_passive_relief: f32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct IslandThermalSite {
    pub shelter: Option<IslandShelter>,
    pub outside: bool,
    pub rainy: bool,
    pub grounded: bool,
    pub water: Option<IslandWater>,
    pub hot_spring: bool,
    pub near_hearth: bool,
    pub near_ember: bool,
    pub cozy_nest: bool,
    pub lantern: bool,
    pub shade: bool,
    pub phase_warmth: f32,
    pub zone_warmth: f32,
    pub wind: f32,
}

impl IslandThermalSite {
    pub(super) fn ambient_air(self, elevation_y: f32, wetness: f32, warmth_bonus: f32) -> f32 {
        0.78 + self.phase_warmth + self.zone_warmth
            - elevation_y.max(0.) * 0.00135
            - self.wind
            - wetness * 0.14
            - if self.shade { 0.045 } else { 0. }
            + if self.near_hearth { 0.22 } else { 0. }
            + if self.hot_spring {
                0.28
            } else if self.water.is_some() {
                -0.08
            } else {
                0.
            }
            + if self.near_ember { 0.23 } else { 0. }
            + if self.cozy_nest { 0.09 } else { 0. }
            + if self.lantern { 0.13 } else { 0. }
            + warmth_bonus
    }
}

fn within_rectangle(position: Vec3f, [x, z]: [f32; 2], half: [f32; 2]) -> bool {
    (position.x - x).abs() < half[0] && (position.z - z).abs() < half[1]
}

pub fn island_shelter_at(position: Vec3f) -> Option<IslandShelter> {
    if within_rectangle(position, sanctuary::PAVILION_XZ, [3.8, 3.1]) {
        Some(IslandShelter::Pavilion)
    } else if within_rectangle(position, sanctuary::MOTHER_TREE_XZ, [2.5, 2.6]) {
        Some(IslandShelter::TreeDen)
    } else {
        None
    }
}

impl HeadlessWorld {
    pub fn island_food(&self, id: WorldEntityId) -> Option<IslandFood> {
        self.island_life.as_ref()?.foods.get(&id.raw()).copied()
    }

    pub fn island_vitals(&self, organism: OrganismId) -> Option<IslandVitals> {
        self.island_life
            .as_ref()?
            .bodies
            .get(&organism.raw())
            .copied()
    }

    pub(super) fn validate_island_life(&self) -> Result<(), ScaffoldContractError> {
        let Some(life) = &self.island_life else {
            return Ok(());
        };
        let valid_food = life.foods.iter().all(|(&id, food)| {
            food.born.raw() <= food.changed.raw()
                && food.changed.raw() <= self.tick.raw()
                && food.bites_left <= food.visible_variety().recipe().bites
                && food.source.is_none_or(|source| {
                    FoodVariety::ISLAND.get(source as usize) == Some(&food.variety)
                })
                && food.placement_source.is_none_or(|source| {
                    crate::island_dressing::island_dressing()
                        .get(usize::from(source))
                        .is_some_and(|row| {
                            row.food().or_else(|| row.growing_food()) == Some(food.variety)
                        })
                })
                && food.nursery_site.is_none_or(|site| {
                    (1..=NURSERY_SITES).contains(&site)
                        && matches!(
                            food.variety,
                            FoodVariety::Sunberry | FoodVariety::LanternPear
                        )
                        && food.source.is_none()
                        && food.placement_source.is_none()
                })
                && self.objects.get(&id).is_some_and(|object| {
                    object.kind == WorldObjectKind::Food
                        && (food.stage != FoodStage::Composted || object.consumed)
                        && (food.bites_left > 0 || object.consumed)
                })
        });
        let valid_bodies = life.bodies.iter().all(|(&id, body)| {
            self.organism_registry.get(OrganismId(id)).is_some()
                && [body.warmth, body.mood, body.wetness, body.play]
                    .iter()
                    .all(|v| (0. ..=1.).contains(v))
                && (-0.18..=0.24).contains(&body.warmth_bonus)
                && body.last_position.validate().is_ok()
                && body.recovery_until.raw() <= self.tick.raw().saturating_add(400)
        });
        if self.island_climate.is_some()
            && valid_food
            && valid_bodies
            && self.validate_island_dressing()
        {
            Ok(())
        } else {
            Err(ScaffoldContractError::InvalidId)
        }
    }

    pub(super) fn start_island_life(&mut self) -> Result<(), ScaffoldContractError> {
        let terrain = self
            .terrain
            .clone()
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.island_life = Some(IslandLife::default());
        let starting_food: Vec<_> = self
            .objects
            .values()
            .filter(|object| {
                object.kind == WorldObjectKind::Food
                    && !object.consumed
                    && object.carried_by.is_none()
            })
            .map(|object| object.id)
            .collect();
        for id in starting_food {
            self.set_food_variety(id, FoodVariety::LanternPear)?;
        }
        self.start_island_dressing()?;
        // The den shell leaves a clear opening toward its south-facing entrance.
        let [x, z] = sanctuary::MOTHER_TREE_XZ;
        for (index, [dx, dz]) in [[-2.4, -0.45], [2.4, -0.45], [-1.2, -2.45], [1.2, -2.45]]
            .into_iter()
            .enumerate()
        {
            let [x, z] = [x + dx, z + dz];
            let id = self.editor_spawn_object(WorldEditorSpawnSpec {
                label: format!("island-landmark-den-{index}"),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: Vec3f::new(x, terrain.surface().height(x, z).unwrap_or(0.), z),
                nutrition: 0.,
                hazard_pain: 0.,
                radius: 1.0,
                token_id: None,
            })?;
            self.neutralize_island_landmark_sensory(id)?;
        }
        for (index, _) in SOURCES.iter().enumerate() {
            self.grow_food_at_source(index as u8)?;
        }
        let mut planted = 0;
        for site in 1..=NURSERY_SITES {
            let [x, z] = nursery_site_xz(site);
            if !terrain.walkable(x, z)
                || self
                    .objects
                    .values()
                    .any(|o| !o.consumed && sanctuary::within(o.position, [x, z], o.radius + 0.85))
            {
                continue;
            }
            let variety = if planted % 6 == 5 {
                FoodVariety::LanternPear
            } else {
                FoodVariety::Sunberry
            };
            self.grow_nursery_fruit(site, variety)?;
            planted += 1;
            if planted == NURSERY_FRUIT_COUNT {
                break;
            }
        }
        let bodies = self
            .organism_registry
            .iter()
            .filter(|record| record.lifecycle().is_alive())
            .filter_map(|record| {
                Some((
                    record.organism_id(),
                    self.entity(record.world_entity_id())?.position,
                ))
            })
            .collect::<Vec<_>>();
        for (organism_id, position) in bodies {
            self.init_island_organism_vitals(organism_id, position);
        }
        Ok(())
    }

    pub(super) fn init_island_organism_vitals(&mut self, organism_id: OrganismId, position: Vec3f) {
        let vitals = self.initial_island_vitals(position);
        if let Some(life) = &mut self.island_life {
            life.bodies.insert(organism_id.raw(), vitals);
        }
    }

    pub(crate) fn record_island_food(&mut self, id: WorldEntityId, variety: FoodVariety) {
        if let Some(life) = &mut self.island_life {
            let stage = if variety == FoodVariety::SpoiledFood {
                FoodStage::Spoiled
            } else {
                FoodStage::Fresh
            };
            life.foods.insert(
                id.raw(),
                IslandFood {
                    variety,
                    stage,
                    bites_left: variety.recipe().bites,
                    born: self.tick,
                    changed: self.tick,
                    source: None,
                    placement_source: None,
                    nursery_site: None,
                },
            );
            if let Some(food) = self.objects.get_mut(&id.raw()) {
                food.hazard_pain = variety.recipe().discomfort;
            }
        }
    }

    fn grow_food_at_source(&mut self, source: u8) -> Result<WorldEntityId, ScaffoldContractError> {
        let [x, z] = SOURCES[source as usize];
        let terrain = self
            .terrain
            .as_ref()
            .ok_or(ScaffoldContractError::InvalidId)?;
        let position = [
            [0., 0.],
            [1.7, 0.6],
            [-1.4, 1.1],
            [0., 2.8],
            [-2.1, -1.8],
            [3.5, 0.],
        ]
        .into_iter()
        .find_map(|[dx, dz]| {
            let [x, z] = [x + dx, z + dz];
            let position = Vec3f::new(x, terrain.surface().height(x, z)?, z);
            (terrain.walkable(x, z)
                && self.objects.values().all(|object| {
                    object.kind != WorldObjectKind::Obstacle
                        || !sanctuary::within(
                            position,
                            [object.position.x, object.position.z],
                            object.radius + 0.4,
                        )
                }))
            .then_some(position)
        })
        .unwrap_or(Vec3f::new(
            x,
            terrain.surface().height(x, z).unwrap_or(0.),
            z,
        ));
        let id = self.spawn_player_food(position, FoodVariety::ISLAND[source as usize])?;
        self.island_life
            .as_mut()
            .unwrap()
            .foods
            .get_mut(&id.raw())
            .unwrap()
            .source = Some(source);
        Ok(id)
    }

    fn grow_nursery_fruit(
        &mut self,
        site: u16,
        variety: FoodVariety,
    ) -> Result<(), ScaffoldContractError> {
        let [x, z] = nursery_site_xz(site);
        let y = self
            .terrain
            .as_ref()
            .and_then(|t| t.surface().height(x, z))
            .ok_or(ScaffoldContractError::InvalidId)?;
        let radius = if variety == FoodVariety::LanternPear {
            0.5
        } else {
            0.2
        };
        let fruit = self.grow_fruit(
            format!("nursery-{site}-food"),
            Vec3f::new(x, y, z),
            radius,
            variety,
        )?;
        fruit.nursery_site = Some(site);
        Ok(())
    }

    pub(super) fn grow_dressed_food(&mut self, index: u16) -> Result<(), ScaffoldContractError> {
        let row = &crate::island_dressing::island_dressing()[usize::from(index)];
        let food = row
            .food()
            .or_else(|| row.growing_food())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let mut position = row.at();
        if row.growing_food().is_some() {
            position.x += 0.6 * row.yaw.cos();
            position.z += 0.6 * row.yaw.sin();
        }
        let fruit = self.grow_fruit(format!("{}-food", row.id), position, 0.20, food)?;
        fruit.placement_source = Some(index);
        Ok(())
    }

    fn grow_fruit(
        &mut self,
        label: String,
        position: Vec3f,
        radius: f32,
        food: FoodVariety,
    ) -> Result<&mut IslandFood, ScaffoldContractError> {
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            radius,
            nutrition: food.nutrition(),
            hazard_pain: 0.,
            token_id: None,
        })?;
        self.set_food_variety(id, food)?;
        self.island_life
            .as_mut()
            .and_then(|life| life.foods.get_mut(&id.raw()))
            .ok_or(ScaffoldContractError::InvalidId)
    }

    pub(super) fn advance_island_food(&mut self) -> Result<(), ScaffoldContractError> {
        let Some(life) = &self.island_life else {
            return Ok(());
        };
        let current = self.tick;
        let transitions: Vec<_> = life
            .foods
            .iter()
            .filter_map(|(&raw, food)| {
                let id = WorldEntityId(raw);
                let object = self.objects.get(&raw)?;
                let age = current.raw().saturating_sub(food.born.raw());
                let since = current.raw().saturating_sub(food.changed.raw());
                let freshness = food.variety.recipe().fresh_ticks;
                let regrowth = match food.variety {
                    FoodVariety::GoldenChantrelle
                        if self.island_climate?.weather == IslandWeather::Rain =>
                    {
                        1200
                    }
                    FoodVariety::AlpineStarBerry => ISLAND_DAY_TICKS * 3,
                    _ => ISLAND_DAY_TICKS / 2,
                };
                let next = if food.stage == FoodStage::Composted {
                    (since >= regrowth).then_some(None)?
                } else if object.consumed
                    || (food.stage == FoodStage::Spoiled
                        && since >= ISLAND_DAY_TICKS / 2
                        && object.carried_by.is_none()
                        && self.player_held_object() != Some(id))
                {
                    Some(FoodStage::Composted)
                } else if food.stage == FoodStage::Aging && age >= freshness {
                    Some(FoodStage::Spoiled)
                } else if food.stage == FoodStage::Fresh && age >= freshness * 3 / 4 {
                    Some(FoodStage::Aging)
                } else {
                    return None;
                };
                Some((id, next, *food))
            })
            .collect();
        for (id, next, food) in transitions {
            if let Some(stage) = next {
                let entry = self
                    .island_life
                    .as_mut()
                    .unwrap()
                    .foods
                    .get_mut(&id.raw())
                    .unwrap();
                entry.stage = stage;
                entry.changed = current;
                let object = self.objects.get_mut(&id.raw()).unwrap();
                match stage {
                    FoodStage::Aging => {
                        object.grounded_physical.color =
                            object.grounded_physical.color.map(|value| value * 0.82);
                    }
                    FoodStage::Spoiled => {
                        let spoiled = FoodVariety::SpoiledFood;
                        object.grounded_physical = spoiled.physical(object.grounded_physical);
                        object.nutrition = spoiled.nutrition();
                        object.hazard_pain = spoiled.recipe().discomfort;
                        entry.bites_left = 1;
                    }
                    FoodStage::Composted => {
                        object.consumed = true;
                        self.ecology.record_consumed(id, current);
                    }
                    FoodStage::Fresh => unreachable!(),
                }
            } else {
                self.island_life.as_mut().unwrap().foods.remove(&id.raw());
                if let Some(resource) = self.ecology.resource_by_object_mut(id) {
                    resource.consumed_at_tick = None;
                    resource.low_salience_marker = false;
                    resource.last_regrown_tick = Some(current);
                    self.objects.get_mut(&id.raw()).unwrap().consumed = false;
                    self.set_food_variety(id, food.variety)?;
                } else {
                    self.editor_remove_object(id)?;
                    if let Some(source) = food.source {
                        self.grow_food_at_source(source)?;
                    } else if let Some(placement) = food.placement_source {
                        self.grow_dressed_food(placement)?;
                    } else if let Some(site) = food.nursery_site {
                        self.grow_nursery_fruit(site, food.variety)?;
                    } else {
                        continue;
                    }
                }
                self.ecology.metrics.resources_regrown =
                    self.ecology.metrics.resources_regrown.saturating_add(1);
            }
        }
        Ok(())
    }

    pub(super) fn island_bite(
        &mut self,
        organism: OrganismId,
        target: WorldEntityId,
    ) -> Option<(f32, bool)> {
        let life = self.island_life.as_mut()?;
        let food = life.foods.get_mut(&target.raw())?;
        let recipe = food.visible_variety().recipe();
        let fraction = 1.0 / f32::from(recipe.bites);
        food.bites_left = food.bites_left.saturating_sub(1);
        if let Some(body) = life.bodies.get_mut(&organism.raw()) {
            body.warmth_bonus = (body.warmth_bonus + recipe.warmth * fraction).clamp(-0.18, 0.24);
            if recipe.recovery > 0. {
                body.recovery_until = Tick::new(self.tick.raw().saturating_add(400));
            }
        }
        Some((fraction, food.bites_left == 0))
    }

    pub(super) fn initial_island_vitals(&self, position: Vec3f) -> IslandVitals {
        IslandVitals {
            warmth: 0.88,
            mood: 0.72,
            wetness: 0.,
            shelter: island_shelter_at(position),
            bramble_touch: false,
            last_position: position,
            warmth_bonus: 0.,
            recovery_until: Tick::new(0),
            play: 0.,
        }
    }

    pub(super) fn island_thermal_site(&self, position: Vec3f) -> Option<IslandThermalSite> {
        let (Some(climate), Some(terrain)) = (self.island_climate, &self.terrain) else {
            return None;
        };
        use crate::island_dressing::IslandCareKind;
        let x = position.x;
        let z = position.z;
        let shelter = island_shelter_at(position);
        let outside = shelter.is_none();
        let rainy = climate.weather == IslandWeather::Rain;
        let zone = self.island_microclimate_at(x, z);
        let phase_warmth = match climate.phase() {
            DayPhase::Dawn => -0.04,
            DayPhase::Day => 0.1,
            DayPhase::Dusk => -0.015,
            DayPhase::Night => -0.145,
        };
        let zone_warmth = zone.map_or(0., |zone| zone.warmth_offset_c * 0.025);
        let wind =
            if outside && matches!(climate.weather, IslandWeather::Breeze | IslandWeather::Rain) {
                zone.map_or(0.42, |zone| zone.wind_exposure) * 0.12
            } else {
                0.
            };
        let roof_height = terrain.surface().height(x, z).unwrap_or(position.y);
        let grounded = (position.y - roof_height).abs() < 0.52;
        let under_bridge =
            (roof_height - terrain.surface().bed_height(x, z).unwrap_or(roof_height)) > 0.30;
        let water = (grounded && !under_bridge && outside)
            .then(|| self.island_water_at(x, z))
            .flatten();
        let hot_spring = water == Some(IslandWater::Fresh)
            && (96. ..=193.).contains(&x)
            && (-249. ..=-163.).contains(&z);
        let near_hearth =
            sanctuary::within(position, PAVILION_HEARTH_XZ, PAVILION_HEARTH_WARMTH_RADIUS);
        let near_ember =
            self.objects.values().any(|object| {
                object
                    .label
                    .starts_with("island-landmark-volcanic_emberstone-")
                    && distance(position, object.position) < EMBERSTONE_WARMTH_RADIUS
            }) || sanctuary::within(position, sanctuary::EMBERSTONE_XZ, EMBERSTONE_WARMTH_RADIUS);
        let cozy_nest = self
            .island_care_at(position, IslandCareKind::Nest, 0.95)
            .is_some();
        let lantern = self
            .island_care_at(position, IslandCareKind::Lantern, LANTERN_WARMTH_RADIUS)
            .is_some()
            && matches!(climate.phase(), DayPhase::Dusk | DayPhase::Night);
        let shade = outside
            && self.objects.values().any(|object| {
                object.kind == WorldObjectKind::Obstacle
                    && object.radius <= 0.44
                    && sanctuary::within(position, [object.position.x, object.position.z], 3.1)
            });
        Some(IslandThermalSite {
            shelter,
            outside,
            rainy,
            grounded,
            water,
            hot_spring,
            near_hearth,
            near_ember,
            cozy_nest,
            lantern,
            shade,
            phase_warmth,
            zone_warmth,
            wind,
        })
    }

    #[cfg(test)]
    pub(super) fn island_body_interval(
        &mut self,
        organism: OrganismId,
        position: Vec3f,
        event: BodyEventDelta,
    ) -> BodyEventDelta {
        self.island_body_interval_with_sync(organism, position, event)
            .body_event
    }

    pub(super) fn island_body_interval_with_sync(
        &mut self,
        organism: OrganismId,
        position: Vec3f,
        mut event: BodyEventDelta,
    ) -> IslandIntervalOutcome {
        let (Some(life), Some(site)) = (
            self.island_life.as_ref(),
            self.island_thermal_site(position),
        ) else {
            return IslandIntervalOutcome {
                body_event: event,
                thermal_passive_relief: 0.0,
            };
        };
        let mut body = life
            .bodies
            .get(&organism.raw())
            .copied()
            .unwrap_or_else(|| self.initial_island_vitals(position));
        let speed = (body.last_position.x - position.x).hypot(body.last_position.z - position.z);
        body.last_position = position;
        event.damage = (event.damage + self.wildlife_contact(organism)).min(1.);
        body.shelter = site.shelter;
        let brambles = site.grounded
            && self.objects.values().any(|object| {
                object.label.starts_with("island-landmark-bramble_thicket-")
                    && sanctuary::within(
                        position,
                        [object.position.x, object.position.z],
                        object.radius + 0.6,
                    )
            });
        if brambles && !body.bramble_touch {
            event.damage = (event.damage + 0.028).min(1.);
        }
        body.bramble_touch = brambles;
        body.wetness = (body.wetness
            + if site.water.is_some() || (site.rainy && site.outside) {
                0.003
            } else if site.near_hearth {
                -0.005
            } else {
                -0.0012
            })
        .clamp(0., 1.);
        let air = site.ambient_air(position.y, body.wetness, body.warmth_bonus);
        body.warmth +=
            ((air.clamp(0., 1.18) - 0.98).max(0.) * -1.35 + air.min(0.98) - body.warmth) * 0.018;
        body.warmth = body.warmth.clamp(0., 1.);
        body.warmth_bonus *= 0.996;
        body.play = (body.play * 0.996 + event.play_stimulation * 0.12).clamp(0., 1.);
        let mood = 0.58
            + 0.21 * body.warmth
            + 0.22 * body.play
            + 0.16 * event.social_contact
            + 0.14 * event.player_reward
            - 0.28 * event.damage
            - 0.24 * event.social_disapproval_v1;
        body.mood = (body.mood + (mood.clamp(0., 1.) - body.mood) * 0.035).clamp(0., 1.);
        let cold = (ISLAND_COMFORT_AIR_MIN - air).max(0.);
        let heat = (air - ISLAND_COMFORT_AIR_MAX).max(0.);
        event.temperature_stress = (event.temperature_stress + 0.017 * (cold + heat)).min(1.);
        // Comfortable Island microclimates and radiant warmth sources relieve prior
        // awake temperature stress so seeking shelter/hearths restores calm cleanly.
        let thermal_passive_relief = if cold == 0.0 && heat == 0.0 {
            if site.near_hearth || site.hot_spring || site.near_ember || site.cozy_nest {
                0.008
            } else {
                0.003
            }
        } else {
            0.0
        };
        if site.hot_spring
            || site.cozy_nest && speed < 0.03
            || self.tick.raw() < body.recovery_until.raw()
        {
            event.sleep_recovery = (event.sleep_recovery + 0.025).min(1.);
        }
        self.island_life
            .as_mut()
            .unwrap()
            .bodies
            .insert(organism.raw(), body);
        IslandIntervalOutcome {
            body_event: event,
            thermal_passive_relief,
        }
    }
}

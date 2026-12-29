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
        assert_eq!(world.canonical_signature_digest().unwrap(), restored.canonical_signature_digest().unwrap());
        restored
    }

    #[test]
    fn player_lift_and_release_refresh_cover_without_advancing_biology() {
        let mut world = nursery();
        let org = OrganismId(1);
        let id = world.agent_for(org).unwrap().id;
        let initial = world.entity(id).unwrap().position;
        let before = world.island_vitals(org).unwrap();
        let bio = *world.organism_registry().get(org).unwrap().biochemistry();
        let tick = world.tick();
        assert_eq!(before.shelter, Some(IslandShelter::Pavilion));
        let check = |w: &HeadlessWorld, expected_at: Vec3f, cover: Option<IslandShelter>| {
            assert_eq!(w.entity(id).unwrap().position, expected_at);
            assert_eq!(w.village_shelter(expected_at), cover);
            assert_eq!(
                w.island_vitals(org),
                Some(IslandVitals { last_position: expected_at, shelter: cover, ..before })
            );
            assert_eq!(w.organism_registry().get(org).unwrap().biochemistry(), &bio);
            assert_eq!(w.tick(), tick);
        };
        let meadow = terrain_pos(&world, -48.0, 180.0);
        let lifted = world.begin_player_hold(id).unwrap();
        check(&world, lifted, None);
        let carried = world.move_player_hold(meadow).unwrap();
        check(&world, carried, None);
        let mut restored = via_json(&world);
        assert_eq!(restored.release_player_hold().unwrap(), Some(id));
        check(&restored, meadow, None);
        restored.begin_player_hold(id).unwrap();
        restored.move_player_hold(initial).unwrap();
        assert_eq!(restored.release_player_hold().unwrap(), Some(id));
        check(&restored, initial, Some(IslandShelter::Pavilion));
        check(&via_json(&restored), initial, Some(IslandShelter::Pavilion));
    }

    #[test]
    fn fourteen_foods_and_every_spoilage_stage_restore_and_regrow() {
        // Island Life is hashed as JSON by the exact-world signature.
        let pre_dressing = r#"{"foods":{},"bodies":{}}"#;
        let legacy: IslandLife = serde_json::from_str(pre_dressing).unwrap();
        assert_eq!(serde_json::to_string(&legacy).unwrap(), pre_dressing);
        let mut world = HeadlessWorld::new(715);
        world.enable_island_v2_for_new_game().unwrap();
        assert_eq!(world.last_player_gift(), None);
        let native =
            world.island_life.as_ref().unwrap().foods.values().filter(|record| record.source.is_some()).count();
        assert_eq!(native, FoodVariety::ISLAND.len());
        for variety in FoodVariety::ISLAND {
            assert!(world.island_life.as_ref().unwrap().foods.values().any(|record| record.variety == variety));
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
        let mut with_gift = world.clone();
        let gift_born = with_gift.tick.raw();
        let gift = with_gift.spawn_player_food(crate::NURSERY_CENTER, FoodVariety::HoneyMelon).unwrap();
        let gift_fresh = FoodVariety::HoneyMelon.recipe().fresh_ticks;
        with_gift.tick = Tick::new(fresh_ticks + ISLAND_DAY_TICKS);
        with_gift.advance_island_climate();
        with_gift.advance_island_food().unwrap();
        assert!(with_gift.entity(id).is_none());
        assert!(with_gift
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .values()
            .any(|food| food.source == Some(0) && food.stage == FoodStage::Fresh));
        assert_eq!(with_gift.last_player_gift(), Some(gift));
        with_gift = via_json(&with_gift);
        // Player food transitioning through spoilage, composting, and post-compost removal
        // must remain valid across save/load without losing provenance to wild regrowth.
        for (tick, stage) in [
            (gift_born + gift_fresh * 3 / 4, FoodStage::Aging),
            (gift_born + gift_fresh, FoodStage::Spoiled),
            (gift_born + gift_fresh + ISLAND_DAY_TICKS / 2, FoodStage::Composted),
        ] {
            with_gift.tick = Tick::new(tick);
            with_gift.advance_island_climate();
            with_gift.advance_island_food().unwrap();
            assert_eq!(with_gift.island_food(gift).unwrap().stage, stage);
            assert_eq!(with_gift.last_player_gift(), Some(gift));
            with_gift = via_json(&with_gift);
        }
        with_gift.tick = Tick::new(gift_born + gift_fresh + ISLAND_DAY_TICKS);
        with_gift.advance_island_climate();
        with_gift.advance_island_food().unwrap();
        assert!(with_gift.entity(gift).is_none());
        assert_eq!(with_gift.last_player_gift(), Some(gift));
        via_json(&with_gift);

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
        assert_eq!(world.last_player_gift(), None);
        via_json(&world);
    }
    fn nursery() -> HeadlessWorld {
        nursery_with_founders(1)
    }
    fn nursery_with_founders(founders: u16) -> HeadlessWorld {
        let foundation =
            alife_core::FoundationWeightAsset::builtin_nano512_v1(alife_core::SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let config = crate::CanonicalNewGameConfig::phase3(2026120804, founders).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    #[test]
    fn melon_keeps_grip_between_three_real_bites_and_preserves_the_remaining_portion() {
        let mut world = nursery();
        let founder = OrganismId(1);
        let position = world.agent_for(founder).unwrap().position;
        let fruit = world.spawn_player_food(position, FoodVariety::HoneyMelon).unwrap();
        let eat = HeadlessWorldCommand::eat(founder, fruit).unwrap();
        for (index, left) in [2, 1, 0].into_iter().enumerate() {
            let result = world.apply_command(&eat).unwrap();
            assert!(result.execution.succeeded);
            assert_eq!(result.phase, ActionPhase::Completed);
            assert_eq!(result.execution.physical.contact, PhysicalContactKind::Consumed);
            assert_eq!(result.execution.physical.energy_cost.raw(), if index == 0 { 0.06 } else { 0.03 });
            assert!((result.body_event.nutrition - FoodVariety::HoneyMelon.nutrition() / 3.0).abs() < 1e-6);
            assert_eq!(world.island_food(fruit).unwrap().bites_left, left);
            let object = world.entity(fruit).unwrap();
            assert_eq!(object.carried_by, (left > 0).then_some(founder));
            assert_eq!(object.consumed, left == 0);
            if index == 0 {
                assert_eq!(result.grip_transfers.len(), 1);
                assert_eq!(result.grip_transfers[0].kind, GripTransferKind::Acquired);
                assert!(object.activity_hold);
            } else if left == 0 {
                assert_eq!(result.grip_transfers.len(), 1);
                assert_eq!(result.grip_transfers[0].kind, GripTransferKind::Consumed);
                assert!(!object.activity_hold);
            } else {
                assert!(result.grip_transfers.is_empty());
            }
            world = via_json(&world);
        }
        let stale = world.apply_command(&eat).unwrap();
        assert!(!stale.execution.succeeded);
        assert_eq!(stale.body_event.nutrition, 0.0);
        // Explicit Grab on a fresh loose HoneyMelon still carries without biting.
        let second = world.spawn_player_food(position, FoodVariety::HoneyMelon).unwrap();
        let grab =
            HeadlessWorldCommand::structured(founder, HeadlessActionIds::GRAB, ActionKind::Hold, Some(second), None)
                .unwrap();
        let grabbed = world.apply_command(&grab).unwrap();
        assert!(grabbed.execution.succeeded);
        assert_eq!(grabbed.execution.physical.contact, PhysicalContactKind::Touch);
        assert_eq!(grabbed.body_event.nutrition, 0.0);
        assert_eq!(world.island_food(second).unwrap().bites_left, 3);
        assert_eq!(world.entity(second).unwrap().carried_by, Some(founder));
        assert!(!world.entity(second).unwrap().activity_hold);
    }
    fn terrain_pos(world: &HeadlessWorld, x: f32, z: f32) -> Vec3f {
        let y = world.terrain.as_ref().unwrap().surface().height(x, z).unwrap();
        Vec3f::new(x, y, z)
    }
    fn perceive_island_pair(world: &HeadlessWorld, organism: OrganismId) -> PerceptionFrameDraft {
        let bio = *world.organism_registry().get(organism).unwrap().biochemistry();
        let index = world.build_perception_batch_index().unwrap();
        let mut canonical_world = world.clone();
        let canonical = canonical_world
            .perception_frame_draft(organism, bio.tick, SensorProfile::GroundedTerrainVisionV1, bio.homeostasis)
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
            canonical.sensory().channels.as_flat_array().map(f32::to_bits),
            indexed.sensory().channels.as_flat_array().map(f32::to_bits),
            "canonical and indexed Island perception channels must match bit-for-bit"
        );
        indexed
    }

    #[test]
    fn instrument_pressure_requires_an_unobstructed_contact() {
        use crate::island_dressing::IslandCareKind;
        let mut w = nursery();
        let org = OrganismId(1);
        let at = w.agent_for(org).unwrap().position;
        let position = Vec3f::new(at.x + 0.72, at.y, at.z);
        let stone =
            w.spawn_island_care("test-plate".into(), IslandCareKind::SingingStone, position, 0., 1., 2).unwrap();
        let wall = w
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "test-divider".into(),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: Vec3f::new(at.x + 0.36, at.y, at.z),
                nutrition: 0.,
                hazard_pain: 0.,
                radius: 0.1,
                token_id: None,
            })
            .unwrap();
        let position = w.entity(stone).unwrap().position;
        assert!(!w.solid_segment_clear(at, position));
        // The nursery ball starts on the plate side of the divider. It can
        // sound the stone while the resident cannot press through the wall.
        let ball = w.entity_id("meadow-ball").unwrap();
        let near = w.entity(ball).unwrap().position;
        assert!(distance(near, position) < 0.85 && w.solid_segment_clear(near, position));
        let mut rolling = w.clone();
        rolling.advance_island_dressing().unwrap();
        let sounded = rolling.island_care(stone).unwrap();
        assert!(sounded.pressed && sounded.struck_at == Some(rolling.tick()));
        w.editor_remove_object(ball).unwrap();
        w.advance_island_dressing().unwrap();
        let blocked = w.island_care(stone).unwrap();
        assert!(!blocked.pressed && blocked.struck_at.is_none());
        assert_eq!(perceive_island_pair(&w, org).sensory().channels.auditory_acoustic[0], 0.);
        w.editor_remove_object(wall).unwrap();
        assert!(w.solid_segment_clear(at, position));
        w.advance_island_dressing().unwrap();
        let clear = w.island_care(stone).unwrap();
        assert!(clear.pressed && clear.struck_at == Some(w.tick()));
        assert!(perceive_island_pair(&w, org).sensory().channels.auditory_acoustic[0] > 0.);
    }

    #[test]
    fn shaper_instrument_strikes_are_local_transient_and_nonverbal() {
        use crate::island_dressing::IslandCareKind;
        let mut w = nursery();
        let org = OrganismId(1);
        let at = w.agent_for(org).unwrap().position;
        let stone = w.spawn_island_care("test-plate".into(), IslandCareKind::SingingStone, at, 0., 1., 2).unwrap();
        let plate = w.entity(stone).unwrap().grounded_physical;
        assert_eq!(plate.shape, [1., 0.13, 0.89]);
        assert_eq!(plate.chemical, [0.; 3]);
        assert_eq!(plate.surface_temperature, 0.);
        let hear = |world: &HeadlessWorld| {
            let frame = perceive_island_pair(world, org);
            let sensory = frame.sensory();
            assert!(sensory.language_context.heard_tokens.iter().all(Option::is_none));
            assert_eq!(&sensory.channels.auditory_acoustic[1..], &[0.; 7]);
            sensory.channels.auditory_acoustic[0]
        };
        assert_eq!(hear(&w), 0.);
        w.advance_island_dressing().unwrap();
        let struck = w.island_care(stone).unwrap();
        assert!(struck.pressed);
        assert_eq!(struck.struck_at, Some(w.tick()));
        let peak = hear(&w);
        assert!(peak > 0.);
        let mut restored = via_json(&w);
        assert_eq!(hear(&restored), peak);
        // At age two even the largest permitted hearing gain is below saturation.
        restored.advance_tick();
        restored.advance_tick();
        let fading = hear(&restored);
        assert!(fading > 0. && fading < peak);
        for _ in 0..3 {
            restored.advance_tick();
        }
        assert_eq!(restored.island_care(stone).unwrap().struck_at, struck.struck_at);
        assert_eq!(hear(&restored), 0.);
        // Moving and removing a ringing prop cannot replay it at a new site.
        w.editor_move_object(stone, Vec3f::new(at.x + 1., at.y, at.z)).unwrap();
        assert!(!w.island_care(stone).unwrap().pressed);
        assert_eq!(hear(&w), 0.);
        w.editor_move_object(stone, at).unwrap();
        let played = w.apply_command(&HeadlessWorldCommand::push(org, stone).unwrap()).unwrap();
        assert!(played.execution.succeeded && played.body_event.play_stimulation > 0.);
        assert_eq!(played.body_event.player_reward, 0.);
        assert_eq!(hear(&w), peak);
        w.editor_remove_object(stone).unwrap();
        assert_eq!(w.last_chime_strike(), None);
        assert_eq!(hear(&w), 0.);
    }

    #[test]
    fn shaper_rain_and_heat_follow_the_occupied_floor_and_finished_roof() {
        let mut w = nursery();
        w.island_climate.as_mut().unwrap().weather = IslandWeather::Rain;
        let org = OrganismId(1);
        let [x, z] = w.pavilion_xz();
        let inside = terrain_pos(&w, x, z);
        let above = Vec3f::new(x, inside.y + 9., z);
        let roof = w.island_thermal_site(inside).unwrap();
        assert_eq!(roof.shelter, Some(IslandShelter::Pavilion));
        assert!(roof.near_hearth && roof.grounded && roof.rainy && !roof.outside);
        assert_eq!(roof.wind, 0.);
        let air = w.island_thermal_site(above).unwrap();
        assert!(air.outside && !air.grounded && !air.near_hearth && !air.cozy_nest);
        assert_eq!(w.initial_island_vitals(above).shelter, None);
        w.island_body_interval_with_sync(org, inside, BodyEventDelta::zero(), true);
        assert_eq!(w.island_vitals(org).unwrap().wetness, 0.);
        let id = w
            .village_snapshot()
            .pieces
            .iter()
            .find_map(|(&id, p)| (p.kind == "hearth_pavilion").then_some(id))
            .unwrap();
        let before = w.shape_island(Shape::Remove(id)).unwrap();
        let exposed = w.island_thermal_site(inside).unwrap();
        assert!(exposed.outside && !exposed.near_hearth && exposed.wind > 0.);
        w.island_body_interval_with_sync(org, inside, BodyEventDelta::zero(), true);
        assert!(w.island_vitals(org).unwrap().wetness > 0.);
        w.restore_village(before).unwrap();
        w.island_body_interval_with_sync(org, inside, BodyEventDelta::zero(), true);
        assert_eq!(w.island_vitals(org).unwrap().wetness, 0.);
    }

    #[test]
    fn shaper_nest_only_supports_a_grounded_resting_body() {
        use crate::island_dressing::IslandCareKind;
        let w = nursery();
        let nest =
            w.island_dressing_state().unwrap().care.iter().find(|(_, c)| c.kind == IslandCareKind::Nest).unwrap().0;
        let at = w.objects[nest].position;
        assert!(w.island_thermal_site(at).unwrap().cozy_nest);
        let lifted = Vec3f::new(at.x, at.y + 0.75, at.z);
        assert!(!w.island_thermal_site(lifted).unwrap().cozy_nest);
    }

    #[test]
    fn island_thermal_discomfort_feeds_temperature_stress_respects_tolerance_and_recovers_by_hearth() {
        let foundation =
            alife_core::FoundationWeightAsset::builtin_nano512_v1(alife_core::SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let seed = 2026120804;
        let config = crate::CanonicalNewGameConfig::phase3(seed, 2).unwrap();
        let mut base_world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        base_world.enable_island_v2_for_new_game().unwrap();
        // Stage two mature adults differing only in genetic `temperature_tolerance` at Night.
        let mut snapshot = base_world.save_state();
        let adult_tick = Tick::new(
            u64::from(snapshot.organism_records.as_ref().unwrap()[0].phenotype().development.maturation_duration_ticks)
                + 1,
        );
        for (record, tolerance) in snapshot.organism_records.as_mut().unwrap().iter_mut().zip([0.15_f32, 0.85_f32]) {
            let mut genome = record.genome().clone();
            genome.body.temperature_tolerance = alife_core::ContinuousLocus::mean(tolerance, tolerance).unwrap();
            let phenotype = genome.express().unwrap();
            let biology = alife_core::BiochemistryState::new_with_age(&phenotype, adult_tick, adult_tick).unwrap();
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
        let night_offset = ((ISLAND_DAY_TICKS - (adult_tick.raw() % ISLAND_DAY_TICKS) + ISLAND_DAY_TICKS / 2)
            % ISLAND_DAY_TICKS) as u32;
        snapshot.island_climate = Some(crate::IslandClimate::at(seed, adult_tick, night_offset));
        let mut world = HeadlessWorld::from_save_state(&snapshot).unwrap();
        assert_eq!(world.island_climate().unwrap().phase(), DayPhase::Night);
        let sensitive = OrganismId(1);
        let hardy = OrganismId(2);
        let sensitive_entity = world.organism_registry().get(sensitive).unwrap().world_entity_id();
        let hardy_entity = world.organism_registry().get(hardy).unwrap().world_entity_id();
        // 1. Cold exposure at Night on Eagle Crest Summit drives ambient cold tactile[4] and
        //    temperature_stress, modulated strongly by genetic temperature_tolerance.
        let summit_a = terrain_pos(&world, 20.0, -290.0);
        let summit_b = terrain_pos(&world, 22.0, -290.0);
        world.editor_move_object(sensitive_entity, summit_a).unwrap();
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
        let sensitive_cold =
            world.organism_registry().get(sensitive).unwrap().biochemistry().homeostasis.drives.temperature_stress;
        let hardy_cold =
            world.organism_registry().get(hardy).unwrap().biochemistry().homeostasis.drives.temperature_stress;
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
        world.editor_move_object(sensitive_entity, pavilion).unwrap();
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
        let recovered_stress =
            world.organism_registry().get(sensitive).unwrap().biochemistry().homeostasis.drives.temperature_stress;
        assert!(
            recovered_stress < 0.25,
            "Pavilion hearth comfort at Night must relieve awake temperature_stress to calm: {recovered_stress}"
        );
        // 3. Staying right beside the Pavilion Hearth at hot Midday (air ~1.15 > 1.03) causes
        //    overheating stress on `temperature_stress` (showing both cold and heat discomfort work).
        let day_offset = ((ISLAND_DAY_TICKS - (world.tick().raw() % ISLAND_DAY_TICKS)) % ISLAND_DAY_TICKS) as u32;
        world.island_climate = Some(crate::IslandClimate::at(seed, world.tick(), day_offset));
        assert_eq!(world.island_climate().unwrap().phase(), DayPhase::Day);
        let stress_before_heat =
            world.organism_registry().get(sensitive).unwrap().biochemistry().homeostasis.drives.temperature_stress;
        for _ in 0..80 {
            world.try_advance_tick().unwrap();
        }
        let heat_stress =
            world.organism_registry().get(sensitive).unwrap().biochemistry().homeostasis.drives.temperature_stress;
        assert!(
            heat_stress > stress_before_heat + 0.15,
            "midday overheating beside Pavilion hearth must elevate temperature_stress: before={stress_before_heat}, after={heat_stress}"
        );
        via_json(&world);
    }

    fn channel_cmd(
        channel: MotorChannel,
        primitive: ActionId,
        target: Option<WorldEntityId>,
        direction: Vec3f,
    ) -> ChannelCommand {
        ChannelCommand::new(
            channel,
            primitive,
            target.map(|entity| alife_core::ActionTarget::new(Some(entity), None)),
            direction,
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap()
    }

    fn injure_organism(world: &mut HeadlessWorld, organism: OrganismId, health: f32, energy: f32) {
        let existing = world.organism_registry().get(organism).unwrap().clone();
        let mut bio = *existing.biochemistry();
        bio.body.set_health(health).unwrap();
        bio.body.set_energy(energy).unwrap();
        let updated = WorldOrganismRecord::new(
            existing.organism_id(),
            existing.world_entity_id(),
            existing.genome().clone(),
            existing.phenotype().clone(),
            bio,
            existing.birth_tick(),
        )
        .unwrap();
        world.replace_organism_record_exact(updated).unwrap();
    }

    #[test]
    fn salve_moss_wires_ingested_repair_without_manufacturing_sleep_or_double_dosing() {
        let mut world = nursery();
        let founder = OrganismId(1);
        let agent = world.organism_registry().get(founder).unwrap().world_entity_id();
        // Every native SalveMoss source starts wired with its recipe recovery dose.
        let native_moss = *world
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .iter()
            .find(|(_, food)| food.variety == FoodVariety::SalveMoss)
            .expect("island spawns SalveMoss")
            .0;
        assert!((world.entity(WorldEntityId(native_moss)).unwrap().ingested_repair_v1 - 0.12).abs() < 1e-6);

        // Spoiling SalveMoss clears its repair substrate so spoiled food cannot heal.
        let mut spoil_world = world.clone();
        let fresh_ticks = FoodVariety::SalveMoss.recipe().fresh_ticks;
        spoil_world.tick = Tick::new(fresh_ticks * 3 / 4);
        spoil_world.advance_island_food().unwrap();
        assert_eq!(spoil_world.island_food(WorldEntityId(native_moss)).unwrap().stage, FoodStage::Aging);
        assert!((spoil_world.entity(WorldEntityId(native_moss)).unwrap().ingested_repair_v1 - 0.12).abs() < 1e-6);
        spoil_world.tick = Tick::new(fresh_ticks);
        spoil_world.advance_island_food().unwrap();
        assert_eq!(spoil_world.island_food(WorldEntityId(native_moss)).unwrap().stage, FoodStage::Spoiled);
        assert_eq!(spoil_world.entity(WorldEntityId(native_moss)).unwrap().ingested_repair_v1, 0.0);

        // Eating fresh SalveMoss repairs injured organs via ingested_repair_v1,
        // paid from organ reserve, without setting body.sleeping or a 400-tick sleep timer.
        let pos = world.entity(agent).unwrap().position;
        let moss = world.spawn_player_food(pos, FoodVariety::SalveMoss).unwrap();
        assert!((world.entity(moss).unwrap().ingested_repair_v1 - 0.12).abs() < 1e-6);
        let grab =
            HeadlessWorldCommand::structured(founder, HeadlessActionIds::GRAB, ActionKind::Hold, Some(moss), None)
                .unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        injure_organism(&mut world, founder, 0.5, 0.7);
        let mut zero_energy_world = world.clone();
        injure_organism(&mut zero_energy_world, founder, 0.5, 0.0);

        // Joint path eat.
        let eat_bundle = MotorCommandBundle::new(
            founder,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            world.tick(),
            vec![channel_cmd(MotorChannel::Manipulation, HeadlessActionIds::EAT, Some(moss), Vec3f::ZERO)],
        )
        .unwrap();
        let receipt = world.apply_registered_motor_bundle(&eat_bundle, agent).unwrap();
        assert!(receipt.succeeded);
        assert!((receipt.body_event.ingested_repair_v1 - 0.12).abs() < 1e-6);
        assert_eq!(receipt.body_event.sleep_recovery, 0.0);
        assert!(!receipt.biology_after.body.sleeping);
        assert!(
            receipt.biology_after.body.health > receipt.biology_before.body.health + 0.05,
            "SalveMoss must repair injured organs: before={} after={}",
            receipt.biology_before.body.health,
            receipt.biology_after.body.health
        );
        // Reserve-paid check: compare against identical meal with zero repair dose.
        let mut no_repair_world = nursery();
        let nr_pos = no_repair_world.entity(agent).unwrap().position;
        let nr_moss = no_repair_world.spawn_player_food(nr_pos, FoodVariety::SalveMoss).unwrap();
        no_repair_world.editor_set_food_repair(nr_moss, 0.0).unwrap();
        let nr_grab =
            HeadlessWorldCommand::structured(founder, HeadlessActionIds::GRAB, ActionKind::Hold, Some(nr_moss), None)
                .unwrap();
        assert!(no_repair_world.apply_command(&nr_grab).unwrap().execution.succeeded);
        injure_organism(&mut no_repair_world, founder, 0.5, 0.7);
        let nr_bundle = MotorCommandBundle::new(
            founder,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            no_repair_world.tick(),
            vec![channel_cmd(MotorChannel::Manipulation, HeadlessActionIds::EAT, Some(nr_moss), Vec3f::ZERO)],
        )
        .unwrap();
        let nr_receipt = no_repair_world.apply_registered_motor_bundle(&nr_bundle, agent).unwrap();
        assert_eq!(nr_receipt.body_event.ingested_repair_v1, 0.0);
        assert!(receipt.biology_after.body.health > nr_receipt.biology_after.body.health + 0.05);
        assert!(
            receipt.biology_after.body.energy < nr_receipt.biology_after.body.energy,
            "SalveMoss organ repair must debit organ energy reserves rather than grant free energy"
        );
        // Zero-energy organism cannot get free organ repair beyond meal energy gained.
        let zero_receipt = zero_energy_world.apply_registered_motor_bundle(&eat_bundle, agent).unwrap();
        assert!(!zero_receipt.biology_after.body.sleeping);
        assert!(zero_receipt.biology_after.body.health < receipt.biology_after.body.health);

        // Walking on subsequent ticks after eating SalveMoss must NOT manufacture sleep.
        world.try_advance_tick().unwrap();
        let walk_bundle = MotorCommandBundle::new(
            founder,
            alife_core::ExperienceSequenceId::new(2).unwrap(),
            world.tick(),
            vec![channel_cmd(
                MotorChannel::Locomotion,
                HeadlessActionIds::STEP_FORWARD,
                None,
                Vec3f::new(1.0, 0.0, 0.0),
            )],
        )
        .unwrap();
        let walk = world.apply_registered_motor_bundle(&walk_bundle, agent).unwrap();
        assert_eq!(walk.body_event.sleep_recovery, 0.0);
        assert!(!walk.biology_after.body.sleeping);
        assert_eq!(world.island_vitals(founder).unwrap().recovery_until, Tick::new(0));

        // Legacy snapshot compatibility: loading an older IslandVitals with pending recovery_until
        // succeeds and still never manufactures sleep_recovery while walking.
        let mut legacy_state = world.save_state();
        legacy_state.island_life.as_mut().unwrap().bodies.get_mut(&founder.raw()).unwrap().recovery_until =
            Tick::new(world.tick().raw() + 200);
        let legacy_json = serde_json::to_vec(&legacy_state).unwrap();
        let restored_state = serde_json::from_slice(&legacy_json).unwrap();
        let mut legacy_world = HeadlessWorld::from_save_state(&restored_state).unwrap();
        legacy_world.try_advance_tick().unwrap();
        let legacy_walk = MotorCommandBundle::new(
            founder,
            alife_core::ExperienceSequenceId::new(3).unwrap(),
            legacy_world.tick(),
            vec![channel_cmd(
                MotorChannel::Locomotion,
                HeadlessActionIds::STEP_FORWARD,
                None,
                Vec3f::new(1.0, 0.0, 0.0),
            )],
        )
        .unwrap();
        let legacy_receipt = legacy_world.apply_registered_motor_bundle(&legacy_walk, agent).unwrap();
        assert_eq!(legacy_receipt.body_event.sleep_recovery, 0.0);
        assert!(!legacy_receipt.biology_after.body.sleeping);

        // Legacy single-command path also delivers SalveMoss ingested_repair_v1 cleanly.
        let mut legacy_eat_world = nursery();
        let lpos = legacy_eat_world.entity(agent).unwrap().position;
        let lmoss = legacy_eat_world.spawn_player_food(lpos, FoodVariety::SalveMoss).unwrap();
        let lgrab =
            HeadlessWorldCommand::structured(founder, HeadlessActionIds::GRAB, ActionKind::Hold, Some(lmoss), None)
                .unwrap();
        assert!(legacy_eat_world.apply_command(&lgrab).unwrap().execution.succeeded);
        injure_organism(&mut legacy_eat_world, founder, 0.5, 0.7);
        let lreceipt = legacy_eat_world
            .apply_registered_command(&HeadlessWorldCommand::eat(founder, lmoss).unwrap(), agent, Tick(1))
            .unwrap();
        assert!(lreceipt.action_result.execution.succeeded);
        assert!((lreceipt.action_result.body_event.ingested_repair_v1 - 0.12).abs() < 1e-6);
        assert_eq!(lreceipt.action_result.body_event.sleep_recovery, 0.0);
        assert!(!lreceipt.biology_after.body.sleeping);
        assert!(lreceipt.biology_after.body.health > lreceipt.biology_before.body.health + 0.05);
        via_json(&world);
    }

    #[test]
    fn hot_spring_and_cozy_nest_aid_stationary_reserve_paid_healing_without_sleep_and_never_sleep_while_moving() {
        let mut base = nursery();
        let founder = OrganismId(1);
        let agent = base.organism_registry().get(founder).unwrap().world_entity_id();
        // Set comfortable Dawn/Dusk climate so hot spring (+0.28) stays inside comfort band (<= 1.03)
        // and ordinary ground / cozy nest are also comfortably warm.
        let night_offset = ((ISLAND_DAY_TICKS - (base.tick().raw() % ISLAND_DAY_TICKS) + ISLAND_DAY_TICKS / 2)
            % ISLAND_DAY_TICKS) as u32;
        base.island_climate = Some(crate::IslandClimate::at(base.seed(), base.tick(), night_offset));

        // Find a walkable hot-spring tile where air is inside the comfort band.
        let spring_pos = (100..=190)
            .step_by(2)
            .flat_map(|x| (-245..=-165).step_by(2).map(move |z| (x as f32, z as f32)))
            .filter_map(|(x, z)| {
                let y = base.terrain.as_ref()?.surface().height(x, z)?;
                let pos = Vec3f::new(x, y, z);
                let site = base.island_thermal_site(pos)?;
                let air = site.ambient_air(y, 0.0, 0.0);
                (base.terrain.as_ref()?.walkable(x, z)
                    && site.hot_spring
                    && (ISLAND_COMFORT_AIR_MIN..=ISLAND_COMFORT_AIR_MAX).contains(&air)
                    && base
                        .objects
                        .values()
                        .all(|o| o.id == agent || o.consumed || distance(pos, o.position) > o.radius + 1.0))
                .then_some(pos)
            })
            .next()
            .expect("island must have a walkable comfortable hot spring spot");

        // Find an existing cozy nest spot (or walkable spot right next to a nest).
        let nest_pos = base
            .island_dressing_state()
            .expect("island dressing active")
            .care
            .iter()
            .find(|(_, prop)| prop.kind == crate::island_dressing::IslandCareKind::Nest)
            .map(|(&id, _)| {
                let pos = base.objects[&id].position;
                terrain_pos(&base, pos.x, pos.z)
            })
            .expect("island must have a cozy nest");
        assert!(base.island_thermal_site(nest_pos).unwrap().cozy_nest);

        // Also pick a comfortable ordinary ground spot (near pavilion, not nest/spring).
        let plain_pos = terrain_pos(&base, sanctuary::PAVILION_XZ[0], sanctuary::PAVILION_XZ[1] + 2.0);
        let plain_site = base.island_thermal_site(plain_pos).unwrap();
        assert!(!plain_site.hot_spring && !plain_site.cozy_nest);

        let setup_at = |pos: Vec3f, health: f32, energy: f32| {
            let mut w = base.clone();
            w.editor_move_object(agent, pos).unwrap();
            if let Some(vitals) = w.island_life.as_mut().unwrap().bodies.get_mut(&founder.raw()) {
                vitals.last_position = pos;
                vitals.wetness = 0.0;
            }
            injure_organism(&mut w, founder, health, energy);
            w
        };

        // 1. Stationary awake Idle in hot spring & cozy nest repairs faster than ordinary ground,
        //    spends organ reserve, and NEVER manufactures sleep_recovery or body.sleeping.
        let run_idle = |pos: Vec3f, health: f32, energy: f32| {
            let mut w = setup_at(pos, health, energy);
            let bundle = MotorCommandBundle::new(
                founder,
                alife_core::ExperienceSequenceId::new(1).unwrap(),
                w.tick(),
                vec![channel_cmd(MotorChannel::Posture, ActionKind::Idle.canonical_id(), None, Vec3f::ZERO)],
            )
            .unwrap();
            let r = w.apply_registered_motor_bundle(&bundle, agent).unwrap();
            assert!(r.succeeded);
            assert_eq!(r.body_event.sleep_recovery, 0.0);
            assert!(!r.biology_after.body.sleeping);
            r
        };

        let plain_idle = run_idle(plain_pos, 0.6, 0.7);
        let spring_idle = run_idle(spring_pos, 0.6, 0.7);
        let nest_idle = run_idle(nest_pos, 0.6, 0.7);
        assert!(spring_idle.biology_after.body.health > plain_idle.biology_after.body.health);
        assert!(nest_idle.biology_after.body.health > plain_idle.biology_after.body.health);
        assert!(spring_idle.biology_after.body.energy < plain_idle.biology_after.body.energy);
        assert!(nest_idle.biology_after.body.energy < plain_idle.biology_after.body.energy);

        // Zero energy reserve cannot heal for free in a hot spring.
        let broke_spring = run_idle(spring_pos, 0.6, 0.0);
        assert_eq!(broke_spring.biology_after.body.health, broke_spring.biology_before.body.health);
        assert!(!broke_spring.biology_after.body.sleeping);

        // 2. Walking in hot spring or cozy nest NEVER manufactures sleep or stationary passive repair.
        for pos in [spring_pos, nest_pos] {
            let mut w = setup_at(pos, 0.6, 0.7);
            let walk = MotorCommandBundle::new(
                founder,
                alife_core::ExperienceSequenceId::new(1).unwrap(),
                w.tick(),
                vec![channel_cmd(
                    MotorChannel::Locomotion,
                    HeadlessActionIds::STEP_FORWARD,
                    None,
                    Vec3f::new(1.0, 0.0, 0.0),
                )],
            )
            .unwrap();
            let r = w.apply_registered_motor_bundle(&walk, agent).unwrap();
            assert_eq!(r.body_event.sleep_recovery, 0.0);
            assert!(!r.biology_after.body.sleeping);
            // Walking does not receive stationary passive repair boost.
            assert_eq!(r.biology_after.body.health, plain_idle.biology_after.body.health);
        }

        // 3. Genuine stationary undamaged Rest in hot spring preserves legitimate sleep.
        let mut rest_world = setup_at(spring_pos, 0.6, 0.7);
        let rest = MotorCommandBundle::new(
            founder,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            rest_world.tick(),
            vec![channel_cmd(MotorChannel::Posture, ActionKind::Rest.canonical_id(), None, Vec3f::ZERO)],
        )
        .unwrap();
        let rest_receipt = rest_world.apply_registered_motor_bundle(&rest, agent).unwrap();
        assert!(rest_receipt.succeeded);
        assert_eq!(rest_receipt.body_event.sleep_recovery, 1.0);
        assert!(rest_receipt.biology_after.body.sleeping);

        // 4. Fresh hazard damage in hot spring blocks BOTH sleep_recovery and passive soothing repair.
        let mut damaged_spring = setup_at(spring_pos, 0.6, 0.7);
        damaged_spring
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "spring-hazard".into(),
                kind: WorldObjectKind::Hazard,
                organism_id: None,
                position: spring_pos,
                nutrition: 0.0,
                hazard_pain: 0.2,
                radius: 0.6,
                token_id: None,
            })
            .unwrap();
        let dmg_receipt = damaged_spring.apply_registered_motor_bundle(&rest, agent).unwrap();
        assert!(!dmg_receipt.succeeded);
        assert_eq!(dmg_receipt.body_event.sleep_recovery, 0.0);
        assert!(!dmg_receipt.biology_after.body.sleeping);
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
    pub(super) fn valid_at(&self, now: Tick) -> bool {
        self.born <= self.changed
            && self.changed <= now
            && self.bites_left <= self.visible_variety().recipe().bites
            && self.source.is_none_or(|source| FoodVariety::ISLAND.get(source as usize) == Some(&self.variety))
            && self.placement_source.is_none_or(|source| {
                crate::island_dressing::island_dressing()
                    .get(usize::from(source))
                    .is_some_and(|row| row.food().or_else(|| row.growing_food()) == Some(self.variety))
            })
            && self.nursery_site.is_none_or(|site| {
                (1..=NURSERY_SITES).contains(&site)
                    && matches!(self.variety, FoodVariety::Sunberry | FoodVariety::LanternPear)
                    && self.source.is_none()
                    && self.placement_source.is_none()
            })
    }

    pub(super) fn resume_after_storage(&mut self, elapsed: u64, detached: bool) {
        self.born = Tick::new(self.born.raw().saturating_add(elapsed));
        self.changed = Tick::new(self.changed.raw().saturating_add(elapsed));
        if detached {
            self.source = None;
            self.placement_source = None;
            self.nursery_site = None;
        }
    }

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
    pub(super) last_position: Vec3f,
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
    [92.75 + radius * angle.cos(), 186.810_66 + radius * angle.sin()]
}

pub(super) const ISLAND_COMFORT_AIR_MIN: f32 = 0.62;
pub(super) const ISLAND_COMFORT_AIR_MAX: f32 = 1.03;
pub(super) const PAVILION_HEARTH_XZ: [f32; 2] = [sanctuary::PAVILION_XZ[0], sanctuary::PAVILION_XZ[1] - 2.01];
pub(super) const PAVILION_HEARTH_WARMTH_RADIUS: f32 = 5.5;
pub(super) const EMBERSTONE_WARMTH_RADIUS: f32 = 4.0;
pub(super) const LANTERN_WARMTH_RADIUS: f32 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct IslandIntervalOutcome {
    pub body_event: BodyEventDelta,
    pub thermal_passive_relief: f32,
    pub passive_organ_repair: f32,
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
    shelter_at(position, sanctuary::PAVILION_XZ)
}

pub(super) fn shelter_at(position: Vec3f, pavilion: [f32; 2]) -> Option<IslandShelter> {
    if within_rectangle(position, pavilion, [3.8, 3.1]) {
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
        self.island_life.as_ref()?.bodies.get(&organism.raw()).copied()
    }
    pub(super) fn island_vitals_valid(body: &IslandVitals, tick: Tick) -> bool {
        [body.warmth, body.mood, body.wetness, body.play].iter().all(|v| (0. ..=1.).contains(v))
            && (-0.18..=0.24).contains(&body.warmth_bonus)
            && body.last_position.validate().is_ok()
            && body.recovery_until.raw() <= tick.raw().saturating_add(400)
    }
    pub(super) fn retire_island_organism(&mut self, organism_id: OrganismId) {
        let pending_paternal_inheritance =
            self.organism_registry.iter().any(|other| other.pregnancy().is_some_and(|p| p.father == organism_id));
        if let Some(life) = &mut self.island_life {
            life.bodies.remove(&organism_id.raw());
            if let Some(dressing) = &mut life.dressing {
                for animal in &mut dressing.wildlife {
                    if animal.victim == Some(organism_id) {
                        animal.victim = None;
                    }
                }
                if !pending_paternal_inheritance {
                    dressing.clay_forms.remove(&organism_id.raw());
                }
            }
        }
    }
    pub(super) fn clear_dead_island_wildlife_victim(&mut self, organism_id: OrganismId) {
        if let Some(dressing) = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()) {
            for animal in &mut dressing.wildlife {
                if animal.victim == Some(organism_id) {
                    animal.victim = None;
                }
            }
        }
    }
    pub(super) fn prune_retired_island_orphans(&mut self) {
        let Some(life) = &mut self.island_life else {
            return;
        };
        let tick = self.tick;
        let next_organism_id = self.next_organism_id;
        let registry = &self.organism_registry;
        let objects = &self.objects;
        // Prune only proven pre-existing retired-organism body vitals; leave
        // invalid IDs, external actors, and out-of-range vitals to fail validation.
        life.bodies.retain(|&id, body| {
            let is_proven_retired_orphan = id > 0
                && id < next_organism_id
                && registry.get(OrganismId(id)).is_none()
                && !objects.values().any(|o| o.kind == WorldObjectKind::Agent && o.organism_id == Some(OrganismId(id)))
                && Self::island_vitals_valid(body, tick);
            !is_proven_retired_orphan
        });
        if let Some(dressing) = &mut life.dressing {
            for animal in &mut dressing.wildlife {
                if animal.victim.is_some_and(|id| registry.get(id).is_none_or(|r| !r.lifecycle().is_alive())) {
                    animal.victim = None;
                }
            }
        }
    }
    pub(super) fn validate_island_life(&self) -> Result<(), ScaffoldContractError> {
        let Some(life) = &self.island_life else {
            return Ok(());
        };
        let valid_food = life.foods.iter().all(|(&id, food)| {
            food.valid_at(self.tick)
                && self.objects.get(&id).is_some_and(|object| {
                    object.kind == WorldObjectKind::Food
                        && (food.stage != FoodStage::Composted || object.consumed)
                        && (food.bites_left > 0 || object.consumed)
                })
        });
        let valid_bodies = life.bodies.iter().all(|(&id, body)| {
            self.organism_registry.get(OrganismId(id)).is_some() && Self::island_vitals_valid(body, self.tick)
        });
        if self.island_climate.is_some() && valid_food && valid_bodies && self.validate_island_dressing() {
            Ok(())
        } else {
            Err(ScaffoldContractError::InvalidId)
        }
    }
    pub(super) fn start_island_life(&mut self) -> Result<(), ScaffoldContractError> {
        let terrain = self.terrain.clone().ok_or(ScaffoldContractError::InvalidId)?;
        self.island_life = Some(IslandLife::default());
        let starting_food: Vec<_> = self
            .objects
            .values()
            .filter(|object| object.kind == WorldObjectKind::Food && !object.consumed && object.carried_by.is_none())
            .map(|object| object.id)
            .collect();
        for id in starting_food {
            self.set_food_variety(id, FoodVariety::LanternPear)?;
        }
        self.start_island_dressing()?;
        // The den shell leaves a clear opening toward its south-facing entrance.
        let [x, z] = sanctuary::MOTHER_TREE_XZ;
        for (index, [dx, dz]) in [[-2.4, -0.45], [2.4, -0.45], [-1.2, -2.45], [1.2, -2.45]].into_iter().enumerate() {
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
                || self.objects.values().any(|o| !o.consumed && sanctuary::within(o.position, [x, z], o.radius + 0.85))
            {
                continue;
            }
            let variety = if planted % 6 == 5 { FoodVariety::LanternPear } else { FoodVariety::Sunberry };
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
            .filter_map(|record| Some((record.organism_id(), self.entity(record.world_entity_id())?.position)))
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
            let stage = if variety == FoodVariety::SpoiledFood { FoodStage::Spoiled } else { FoodStage::Fresh };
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
        let terrain = self.terrain.as_ref().ok_or(ScaffoldContractError::InvalidId)?;
        let position = [[0., 0.], [1.7, 0.6], [-1.4, 1.1], [0., 2.8], [-2.1, -1.8], [3.5, 0.]]
            .into_iter()
            .find_map(|[dx, dz]| {
                let [x, z] = [x + dx, z + dz];
                let position = Vec3f::new(x, terrain.surface().height(x, z)?, z);
                (terrain.walkable(x, z)
                    && self.objects.values().all(|object| {
                        object.kind != WorldObjectKind::Obstacle
                            || !sanctuary::within(position, [object.position.x, object.position.z], object.radius + 0.4)
                    }))
                .then_some(position)
            })
            .unwrap_or(Vec3f::new(x, terrain.surface().height(x, z).unwrap_or(0.), z));
        let id = self.spawn_food_variety(position, FoodVariety::ISLAND[source as usize])?;
        self.island_life.as_mut().unwrap().foods.get_mut(&id.raw()).unwrap().source = Some(source);
        Ok(id)
    }
    fn grow_nursery_fruit(&mut self, site: u16, variety: FoodVariety) -> Result<(), ScaffoldContractError> {
        let [x, z] = nursery_site_xz(site);
        let y = self.terrain.as_ref().and_then(|t| t.surface().height(x, z)).ok_or(ScaffoldContractError::InvalidId)?;
        let radius = if variety == FoodVariety::LanternPear { 0.5 } else { 0.2 };
        let fruit = self.grow_fruit(format!("nursery-{site}-food"), Vec3f::new(x, y, z), radius, variety)?;
        fruit.nursery_site = Some(site);
        Ok(())
    }
    pub(super) fn grow_dressed_food(&mut self, index: u16) -> Result<(), ScaffoldContractError> {
        let row = &crate::island_dressing::island_dressing()[usize::from(index)];
        let food = row.food().or_else(|| row.growing_food()).ok_or(ScaffoldContractError::InvalidId)?;
        let mut position = row.at();
        if row.growing_food().is_some() {
            position.x += 0.6 * row.yaw.cos();
            position.z += 0.6 * row.yaw.sin();
        }
        let fruit = self.grow_fruit(format!("{}-food", row.id), position, 0.20, food)?;
        fruit.placement_source = Some(index);
        Ok(())
    }
    pub(super) fn grow_fruit(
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
        self.island_life.as_mut().and_then(|life| life.foods.get_mut(&id.raw())).ok_or(ScaffoldContractError::InvalidId)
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
                    FoodVariety::GoldenChantrelle if self.island_climate?.weather == IslandWeather::Rain => 1200,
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
                let entry = self.island_life.as_mut().unwrap().foods.get_mut(&id.raw()).unwrap();
                entry.stage = stage;
                entry.changed = current;
                let object = self.objects.get_mut(&id.raw()).unwrap();
                match stage {
                    FoodStage::Aging => {
                        object.grounded_physical.color = object.grounded_physical.color.map(|value| value * 0.82);
                    }
                    FoodStage::Spoiled => {
                        let spoiled = FoodVariety::SpoiledFood;
                        object.grounded_physical = spoiled.physical(object.grounded_physical);
                        object.nutrition = spoiled.nutrition();
                        object.hazard_pain = spoiled.recipe().discomfort;
                        object.ingested_repair_v1 = spoiled.recipe().recovery;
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
                        if !self
                            .island_dressing_state()
                            .and_then(|s| s.village.as_ref())
                            .is_some_and(|v| v.cleared.contains(&(placement as usize)))
                        {
                            self.grow_dressed_food(placement)?;
                        }
                    } else if let Some(site) = food.nursery_site {
                        self.grow_nursery_fruit(site, food.variety)?;
                    } else {
                        continue;
                    }
                }
                self.ecology.metrics.resources_regrown = self.ecology.metrics.resources_regrown.saturating_add(1);
            }
        }
        Ok(())
    }
    pub(super) fn island_bite_preview(&self, target: WorldEntityId) -> Option<(f32, bool)> {
        let life = self.island_life.as_ref()?;
        let food = life.foods.get(&target.raw())?;
        let recipe = food.visible_variety().recipe();
        let fraction = 1.0 / f32::from(recipe.bites);
        let bites_left = food.bites_left.saturating_sub(1);
        Some((fraction, bites_left == 0))
    }
    pub(super) fn island_bite(&mut self, organism: OrganismId, target: WorldEntityId) -> Option<(f32, bool)> {
        let life = self.island_life.as_mut()?;
        let food = life.foods.get_mut(&target.raw())?;
        let recipe = food.visible_variety().recipe();
        let fraction = 1.0 / f32::from(recipe.bites);
        food.bites_left = food.bites_left.saturating_sub(1);
        if let Some(body) = life.bodies.get_mut(&organism.raw()) {
            body.warmth_bonus = (body.warmth_bonus + recipe.warmth * fraction).clamp(-0.18, 0.24);
        }
        Some((fraction, food.bites_left == 0))
    }
    pub(super) fn initial_island_vitals(&self, position: Vec3f) -> IslandVitals {
        IslandVitals {
            warmth: 0.88,
            mood: 0.72,
            wetness: 0.,
            shelter: self.village_shelter(position),
            bramble_touch: false,
            last_position: position,
            warmth_bonus: 0.,
            recovery_until: Tick::new(0),
            play: 0.,
        }
    }
    #[cfg(test)]
    pub(super) fn island_thermal_site(&self, position: Vec3f) -> Option<IslandThermalSite> {
        self.island_thermal_site_cached(position, None)
    }
    pub(super) fn island_floor_contact(&self, position: Vec3f) -> Option<f32> {
        self.terrain
            .as_ref()?
            .surface()
            .height(position.x, position.z)
            .filter(|floor| (position.y - floor).abs() < 0.52)
    }
    pub(super) fn near_ground_source(&self, position: Vec3f, [x, z]: [f32; 2], radius: f32) -> bool {
        sanctuary::within(position, [x, z], radius)
            && self
                .terrain
                .as_ref()
                .and_then(|t| t.surface().height(x, z))
                .is_some_and(|y| distance(position, Vec3f::new(x, y, z)) < radius)
    }
    pub(super) fn island_thermal_site_cached(
        &self,
        position: Vec3f,
        thermal_index: Option<&IslandThermalIndex>,
    ) -> Option<IslandThermalSite> {
        let (Some(climate), Some(terrain)) = (self.island_climate, &self.terrain) else {
            return None;
        };
        use crate::island_dressing::IslandCareKind;
        let x = position.x;
        let z = position.z;
        let floor = self.island_floor_contact(position);
        let grounded = floor.is_some();
        let shelter = floor.and_then(|_| self.village_cover(position));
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
        let wind = if outside && matches!(climate.weather, IslandWeather::Breeze | IslandWeather::Rain) {
            zone.map_or(0.42, |zone| zone.wind_exposure) * 0.12
        } else {
            0.
        };
        // A roof intercepts precipitation, not flooding. A dry deck
        // separates the occupant from water regardless of its arch height.
        let water = floor.and_then(|height| match crate::island_climate::water_column(terrain, x, z) {
            Some((kind, level)) => (level > height).then_some(kind),
            None => (outside
                && rainy
                && sanctuary::rain_puddle(x, z)
                && terrain.surface().bed_height(x, z).is_some_and(|bed| height <= bed))
            .then_some(IslandWater::Fresh),
        });
        let hot_spring =
            water == Some(IslandWater::Fresh) && (96. ..=193.).contains(&x) && (-249. ..=-163.).contains(&z);
        let near_hearth = self.village_warmth(position, PAVILION_HEARTH_WARMTH_RADIUS);
        let near_ember = match thermal_index {
            Some(index) => index.emberstones.iter().any(|&pos| distance(position, pos) < EMBERSTONE_WARMTH_RADIUS),
            None => self.objects.values().any(|object| {
                object.label.starts_with("island-landmark-volcanic_emberstone-")
                    && distance(position, object.position) < EMBERSTONE_WARMTH_RADIUS
            }),
        } || self.near_ground_source(position, sanctuary::EMBERSTONE_XZ, EMBERSTONE_WARMTH_RADIUS);
        let cozy_nest = grounded && self.island_care_at(position, IslandCareKind::Nest, 0.95).is_some();
        let lantern = self.island_care_at(position, IslandCareKind::Lantern, LANTERN_WARMTH_RADIUS).is_some()
            && matches!(climate.phase(), DayPhase::Dusk | DayPhase::Night);
        let shade = grounded
            && outside
            && match thermal_index {
                Some(index) => index.shade_obstacles.iter().any(|&xz| sanctuary::within(position, xz, 3.1)),
                None => self.objects.values().any(|object| {
                    object.kind == WorldObjectKind::Obstacle
                        && object.radius <= 0.44
                        && sanctuary::within(position, [object.position.x, object.position.z], 3.1)
                }),
            };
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
    pub(super) fn island_body_interval_with_sync(
        &mut self,
        organism: OrganismId,
        position: Vec3f,
        event: BodyEventDelta,
        stationary_and_quiet: bool,
    ) -> IslandIntervalOutcome {
        self.island_body_interval_with_sync_cached(organism, position, event, stationary_and_quiet, None)
    }
    pub(super) fn island_body_interval_with_sync_cached(
        &mut self,
        organism: OrganismId,
        position: Vec3f,
        mut event: BodyEventDelta,
        stationary_and_quiet: bool,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> IslandIntervalOutcome {
        let thermal_index = motor_cache.map(|cache| &cache.thermal_index);
        let (Some(life), Some(site)) =
            (self.island_life.as_ref(), self.island_thermal_site_cached(position, thermal_index))
        else {
            return IslandIntervalOutcome { body_event: event, thermal_passive_relief: 0.0, passive_organ_repair: 0.0 };
        };
        let mut body =
            life.bodies.get(&organism.raw()).copied().unwrap_or_else(|| self.initial_island_vitals(position));
        body.last_position = position;
        // Boar/hive warning bumps and direct hazard contact represent the same
        // wildlife hazard; take the maximum rather than double-charging on contact.
        event.damage = event.damage.max(self.wildlife_contact(organism)).min(1.);
        body.shelter = site.shelter;
        let brambles = site.grounded
            && match thermal_index {
                Some(index) => index.brambles.iter().any(|&(xz, reach)| sanctuary::within(position, xz, reach)),
                None => self.objects.values().any(|object| {
                    object.label.starts_with("island-landmark-bramble_thicket-")
                        && sanctuary::within(position, [object.position.x, object.position.z], object.radius + 0.6)
                }),
            };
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
        body.warmth += ((air.clamp(0., 1.18) - 0.98).max(0.) * -1.35 + air.min(0.98) - body.warmth) * 0.018;
        body.warmth = body.warmth.clamp(0., 1.);
        body.warmth_bonus *= 0.996;
        body.play = (body.play * 0.996 + event.play_stimulation * 0.12).clamp(0., 1.);
        let mood =
            0.58 + 0.21 * body.warmth + 0.22 * body.play + 0.16 * event.social_contact + 0.14 * event.player_reward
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
        // Soothing warmth/shelter assists reserve-paid organ repair only while
        // stationary, quiet, thermally comfortable, and undamaged. It never
        // manufactures sleep_recovery, sleep metabolism, or free energy.
        let passive_organ_repair = if stationary_and_quiet && event.damage == 0.0 && cold == 0.0 && heat == 0.0 {
            if site.hot_spring {
                0.015
            } else if site.cozy_nest {
                0.01
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.island_life.as_mut().unwrap().bodies.insert(organism.raw(), body);
        IslandIntervalOutcome { body_event: event, thermal_passive_relief, passive_organ_repair }
    }
}

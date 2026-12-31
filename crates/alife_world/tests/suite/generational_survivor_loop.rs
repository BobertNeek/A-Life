//! Multi-creature Generational Survivor Loop integration tests (Gen 1 -> Gen 2 -> Gen 3).
use std::collections::{BTreeMap, BTreeSet};

use alife_core::*;
use alife_world::persistence::{CreatureSaveState, PortableSaveFile};
use alife_world::*;

use crate::fx;

#[derive(Debug, Default)]
struct CohortStats {
    meals_eaten: u64,
    rest_ticks: u64,
    eggs_seen: BTreeSet<u64>,
    eggs_hatched: u64,
    blocked: BTreeMap<u64, WorldEntityId>,
}

fn hdist(a: Vec3f, b: Vec3f, has_terrain: bool) -> f32 {
    if has_terrain {
        (a.x - b.x).hypot(a.z - b.z)
    } else {
        (a.x - b.x).hypot(a.y - b.y)
    }
}

fn is_edible_fresh_food(world: &HeadlessWorld, o: &WorldObject) -> bool {
    o.kind == WorldObjectKind::Food
        && !o.consumed
        && o.carried_by.is_none()
        && o.hazard_pain <= 0.0
        && o.nutrition > 0.0
        && world.island_food(o.id).is_none_or(|f| {
            !matches!(f.stage, FoodStage::Spoiled | FoodStage::Composted)
                && !matches!(f.variety, FoodVariety::SpoiledFood | FoodVariety::VenomPuffShroom)
        })
}

fn rest_bundle(id: OrganismId, tick: Tick) -> MotorCommandBundle {
    fx::bundle(id, tick, MotorChannel::Posture, ActionKind::Rest.canonical_id(), None)
}

fn generation_of_genome(world: &HeadlessWorld, gid: GenomeId, cache: &mut BTreeMap<u64, u32>) -> u32 {
    if let Some(&gen) = cache.get(&gid.0) {
        return gen;
    }
    let Some(record) = world.organism_registry().iter().find(|r| r.genome().id == gid) else { return 1 };
    let gen = record
        .genome()
        .parent_genome_ids
        .iter()
        .map(|p| generation_of_genome(world, *p, cache))
        .max()
        .map_or(1, |m| m + 1);
    cache.insert(gid.0, gen);
    gen
}

fn generation_of(world: &HeadlessWorld, id: OrganismId) -> u32 {
    generation_of_genome(world, world.organism_registry().get(id).unwrap().genome().id, &mut BTreeMap::new())
}

fn generation_ids(world: &HeadlessWorld, gen: u32) -> Vec<OrganismId> {
    let mut ids: Vec<_> = world
        .organism_registry()
        .iter()
        .filter(|r| generation_of(world, r.organism_id()) == gen)
        .map(|r| r.organism_id())
        .collect();
    ids.sort_unstable_by_key(|id| id.raw());
    ids
}

fn sync_appearances(world: &HeadlessWorld, appearances: &mut BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>) {
    let mut records: Vec<_> = world.organism_registry().iter().collect();
    records.sort_unstable_by_key(|r| r.organism_id().raw());
    for record in records {
        let raw = record.organism_id().raw();
        if appearances.contains_key(&raw) {
            continue;
        }
        let g = record.genome();
        let p_app =
            |gid: Option<&GenomeId>| gid.and_then(|id| appearances.values().find(|(s, _)| s == id).map(|(_, a)| *a));
        let appearance = match (p_app(g.parent_genome_ids.first()), p_app(g.parent_genome_ids.get(1))) {
            (Some(a), Some(b)) => {
                let child = CreatureAppearanceGenome::offspring_from_parents(a, b, g.conception_seed);
                assert!(child.inherited_from(a, b));
                let expected = child.with_body_phenotype(&record.phenotype().body);
                assert_eq!(record.birth_appearance(), Some(expected));
                expected
            }
            _ => CreatureAppearanceGenome::founder_for_species((raw.saturating_sub(1) % 8) as u8, g.conception_seed)
                .with_body_phenotype(&record.phenotype().body),
        };
        appearances.insert(raw, (g.id, appearance));
    }
}

fn assert_save_load_roundtrip(
    world: &HeadlessWorld,
    appearances: &BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>,
    brain_class: BrainScaleTier,
    save_id: &str,
) -> HeadlessWorld {
    let mut records: Vec<_> = world.organism_registry().iter().collect();
    records.sort_unstable_by_key(|r| r.organism_id().raw());
    let creatures: Vec<_> = records
        .into_iter()
        .map(|r| {
            let appearance = appearances.get(&r.organism_id().raw()).map(|(_, a)| *a).unwrap_or_default();
            CreatureSaveState::from_record(r, brain_class, appearance)
        })
        .collect();
    let save = fx::save_world(save_id, world, brain_class, creatures.clone());
    let reopened = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap()).unwrap();
    assert_eq!(reopened.creatures, creatures);
    let restored = reopened.restore_headless_world().unwrap();
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap(),
        "{save_id}"
    );
    assert_eq!(
        (restored.organism_registry().len(), restored.object_count()),
        (world.organism_registry().len(), world.object_count())
    );
    assert_eq!(restored.island_dressing_state(), world.island_dressing_state());
    restored.validate_organism_bindings().unwrap();
    restored
}

fn move_toward_entity(
    world: &mut HeadlessWorld,
    org_id: OrganismId,
    entity_id: WorldEntityId,
    body_obj: &WorldObject,
    target_id: WorldEntityId,
    target_pos: Vec3f,
    stats: &mut CohortStats,
) -> bool {
    let tick = world.tick();
    let desired = (target_pos.z - body_obj.position.z).atan2(target_pos.x - body_obj.position.x);
    let delta =
        (desired - body_obj.body_yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    if delta.abs() > 0.55 {
        let turn_id = if delta > 0.0 { HeadlessActionIds::TURN_LEFT } else { HeadlessActionIds::TURN_RIGHT };
        return world
            .apply_registered_motor_bundle(
                &fx::bundle(org_id, tick, MotorChannel::Orientation, turn_id, None),
                entity_id,
            )
            .is_ok();
    }
    let dist = hdist(body_obj.position, target_pos, world.terrain().is_some());
    let blocked = stats.blocked.remove(&org_id.raw()) == Some(target_id);
    let (action, target) = if blocked || dist > HEADLESS_VISION_RADIUS {
        (HeadlessActionIds::STEP_FORWARD, None)
    } else {
        (HeadlessActionIds::APPROACH, Some(target_id))
    };
    let Ok(receipt) = world
        .apply_registered_motor_bundle(&fx::bundle(org_id, tick, MotorChannel::Locomotion, action, target), entity_id)
    else {
        return false;
    };
    if target.is_some() && !receipt.succeeded {
        stats.blocked.insert(org_id.raw(), target_id);
    }
    true
}

fn step_generational_tick(
    world: &mut HeadlessWorld,
    courting_pairs: &[(OrganismId, OrganismId)],
    stats: &mut CohortStats,
) {
    let (has_terrain, tick) = (world.terrain().is_some(), world.tick());
    let eggs_before: BTreeSet<u64> =
        world.island_dressing_state().map(|d| d.eggs.keys().copied().collect()).unwrap_or_default();
    let organisms_before = world.organism_registry().len();
    let mut alive: Vec<_> = world
        .organism_registry()
        .iter()
        .filter(|r| r.lifecycle().is_alive())
        .map(|r| (r.organism_id(), r.world_entity_id()))
        .collect();
    alive.sort_unstable_by_key(|(id, _)| id.raw());
    let objects = world.object_snapshots();
    let mut claimed_food = BTreeSet::new();

    for (org_id, entity_id) in alive {
        let (Some(record), Some(body_obj)) =
            (world.organism_registry().get(org_id).cloned(), world.entity(entity_id).cloned())
        else {
            continue;
        };
        let bio = *record.biochemistry();
        if let Some(carried) =
            objects.iter().find(|o| o.kind == WorldObjectKind::Food && !o.consumed && o.carried_by == Some(org_id))
        {
            let b = fx::bundle(org_id, tick, MotorChannel::Manipulation, HeadlessActionIds::EAT, Some(carried.id));
            if world.apply_registered_motor_bundle(&b, entity_id).is_ok_and(|r| r.succeeded) {
                stats.meals_eaten += 1;
            }
            continue;
        }
        if bio.body.energy < 0.78 {
            if let Some(food) = objects
                .iter()
                .filter(|o| !claimed_food.contains(&o.id.raw()) && is_edible_fresh_food(world, o))
                .min_by(|a, b| {
                    hdist(body_obj.position, a.position, has_terrain).total_cmp(&hdist(
                        body_obj.position,
                        b.position,
                        has_terrain,
                    ))
                })
            {
                let dist = hdist(body_obj.position, food.position, has_terrain);
                if world.safe_food_eat_is_available(org_id, food.id) || dist <= 0.75 + food.radius {
                    claimed_food.insert(food.id.raw());
                    let _ = world.apply_registered_motor_bundle(
                        &fx::bundle(org_id, tick, MotorChannel::Manipulation, HeadlessActionIds::GRAB, Some(food.id)),
                        entity_id,
                    );
                    continue;
                } else if move_toward_entity(world, org_id, entity_id, &body_obj, food.id, food.position, stats) {
                    continue;
                }
            }
        }
        if (bio.homeostasis.drives.fatigue > 0.40 || bio.homeostasis.drives.brain_atp < 0.45 || bio.body.health < 0.80)
            && world.apply_registered_motor_bundle(&rest_bundle(org_id, tick), entity_id).is_ok()
        {
            stats.rest_ticks += 1;
            continue;
        }
        if bio.development.puberty_reached {
            if let Some(mate_id) = courting_pairs
                .iter()
                .find_map(|&(a, b)| (a == org_id).then_some(b).or_else(|| (b == org_id).then_some(a)))
            {
                if let Some(mate_rec) = world
                    .organism_registry()
                    .get(mate_id)
                    .filter(|r| r.lifecycle().is_alive() && r.biochemistry().development.puberty_reached)
                {
                    let mate_entity = mate_rec.world_entity_id();
                    if let Some(mate_obj) = world.entity(mate_entity).cloned() {
                        if hdist(body_obj.position, mate_obj.position, has_terrain) <= 0.65 {
                            if tick.raw().is_multiple_of(20) {
                                world
                                    .apply_registered_motor_bundle(
                                        &fx::bundle(
                                            org_id,
                                            tick,
                                            MotorChannel::Manipulation,
                                            HeadlessActionIds::PLAY,
                                            Some(mate_entity),
                                        ),
                                        entity_id,
                                    )
                                    .unwrap();
                            }
                            continue;
                        }
                        if move_toward_entity(
                            world,
                            org_id,
                            entity_id,
                            &body_obj,
                            mate_entity,
                            mate_obj.position,
                            stats,
                        ) {
                            continue;
                        }
                    }
                }
            } else if let Some(peer) = objects.iter().find(|o| {
                o.kind == WorldObjectKind::Agent
                    && o.organism_id.is_some_and(|other| other != org_id)
                    && hdist(body_obj.position, o.position, has_terrain) < 1.35
            }) {
                if world
                    .apply_registered_motor_bundle(
                        &fx::bundle(org_id, tick, MotorChannel::Locomotion, HeadlessActionIds::FLEE, Some(peer.id)),
                        entity_id,
                    )
                    .is_ok()
                {
                    continue;
                }
            }
        }
        if (bio.homeostasis.drives.brain_atp < 0.60
            || (tick.raw().is_multiple_of(25) && bio.homeostasis.drives.fatigue > 0.05))
            && world.apply_registered_motor_bundle(&rest_bundle(org_id, tick), entity_id).is_ok()
        {
            stats.rest_ticks += 1;
        }
    }
    world.try_advance_tick().unwrap();
    if let Some(d) = world.island_dressing_state() {
        stats.eggs_seen.extend(d.eggs.keys().copied());
        let hatched_now = eggs_before.iter().filter(|id| !d.eggs.contains_key(*id)).count() as u64;
        stats.eggs_hatched += hatched_now.min(world.organism_registry().len().saturating_sub(organisms_before) as u64);
    }
}

fn next_generation_pair(world: &HeadlessWorld, gen2: &[OrganismId]) -> [(OrganismId, OrganismId); 1] {
    let first = world.organism_registry().get(gen2[0]).unwrap();
    let sex = first.birth_appearance().unwrap().sex();
    let partner = world
        .organism_registry()
        .iter()
        .filter(|r| {
            r.lifecycle().is_alive()
                && r.birth_appearance().unwrap().sex() != sex
                && !first.genome().parent_genome_ids.contains(&r.genome().id)
        })
        .min_by_key(|r| (!gen2.contains(&r.organism_id()), r.organism_id().raw()))
        .expect("unrelated opposite-sex partner");
    [(first.organism_id(), partner.organism_id())]
}

fn assert_valid_offspring(world: &HeadlessWorld, child_id: OrganismId, expected_gen: u32, expected_parent_gen: u32) {
    let child = world.organism_registry().get(child_id).unwrap();
    assert!(
        child.lifecycle().is_alive()
            && child.genome().parent_genome_ids.len() == 2
            && child.genome().provenance.ordinary_birth
    );
    assert_eq!((child.genome().provenance.recombination.len(), generation_of(world, child_id)), (6, expected_gen));
    assert_ne!(child.genome().conception_seed, 0);
    assert_eq!(child.phenotype(), &child.genome().express().unwrap());
    assert!(world.habitat_authority().membership(child_id).is_some());
    let mut cache = BTreeMap::new();
    let parent_gens: Vec<u32> =
        child.genome().parent_genome_ids.iter().map(|g| generation_of_genome(world, *g, &mut cache)).collect();
    assert_eq!(parent_gens.iter().copied().max(), Some(expected_parent_gen));
    assert!(parent_gens.iter().all(|&g| (1..=expected_parent_gen).contains(&g)));
}

#[test]
fn island_v2_multi_generation_survivor_loop_eggs_hatching_maturation_and_save_load() {
    let game = fx::phase3_game(2_026_120_901, 4);
    let mut world = game.world;
    world.enable_island_v2_for_new_game().unwrap();
    world.validate_organism_bindings().unwrap();
    let mut appearances: BTreeMap<_, _> =
        game.creatures.iter().map(|c| (c.organism_id.raw(), (c.genome_id, c.appearance))).collect();
    let mut stats = CohortStats::default();
    assert!(world.object_snapshots().iter().filter(|o| is_edible_fresh_food(&world, o)).count() >= 14);

    let gen1_pairs = [(OrganismId(1), OrganismId(2)), (OrganismId(3), OrganismId(4))];
    let (mut first_pregnancy, mut saw_egg_roundtrip, mut gen2_ids) = (None, false, Vec::new());
    for _ in 0..4_500 {
        let pairs: &[_] = if stats.eggs_seen.len() < 2 { &gen1_pairs } else { &[] };
        step_generational_tick(&mut world, pairs, &mut stats);
        let pregnancy = world.organism_registry().iter().find_map(|r| Some((r, r.pregnancy()?)));
        if let (None, Some((mother, child))) = (first_pregnancy, pregnancy) {
            assert!(stats.eggs_seen.is_empty());
            first_pregnancy = Some((mother.world_entity_id(), mother.genome().id, child.due_at));
            assert_eq!(mother.birth_appearance().unwrap().sex(), AppearanceSex::Female);
            assert_eq!(
                world.organism_registry().get(child.father).unwrap().birth_appearance().unwrap().sex(),
                AppearanceSex::Male
            );
            assert_eq!(child.due_at.raw() - world.tick().raw(), GESTATION_TICKS);
            world = assert_save_load_roundtrip(&world, &appearances, BrainScaleTier::Nano512, "island-v2-pregnant");
        }
        if !saw_egg_roundtrip && world.island_dressing_state().is_some_and(|d| !d.eggs.is_empty()) {
            let (mother, genome, due) = first_pregnancy.unwrap();
            assert_eq!(world.tick(), due);
            let (&egg_id, egg) = world
                .island_dressing_state()
                .unwrap()
                .eggs
                .iter()
                .find(|(_, e)| e.genome.parent_genome_ids.first() == Some(&genome))
                .unwrap();
            assert_eq!(egg.hatch_at.raw(), due.raw() + 1_200);
            let (laid, carrier) =
                (world.entity(WorldEntityId(egg_id)).unwrap().position, world.entity(mother).unwrap().position);
            assert_eq!((laid.x, laid.z), (carrier.x, carrier.z));
            world = assert_save_load_roundtrip(
                &world,
                &appearances,
                BrainScaleTier::Nano512,
                "island-v2-gen2-egg-incubating",
            );
            saw_egg_roundtrip = true;
        }
        gen2_ids = generation_ids(&world, 2);
        if gen2_ids.len() >= 2 {
            break;
        }
    }
    assert!(
        first_pregnancy.is_some()
            && saw_egg_roundtrip
            && stats.eggs_hatched >= 2
            && gen2_ids.len() >= 2
            && stats.meals_eaten > 0
            && stats.rest_ticks > 0
    );
    sync_appearances(&world, &mut appearances);
    for &id in &gen2_ids {
        assert_valid_offspring(&world, id, 2, 1);
    }
    world = assert_save_load_roundtrip(&world, &appearances, BrainScaleTier::Nano512, "island-v2-post-gen2-hatch");

    let gen2_pair = next_generation_pair(&world, &gen2_ids);
    let (mut saw_juvenile, mut saw_adult, mut gen3_ids) = (false, false, Vec::new());
    for _ in 0..5_000 {
        let pairs: &[_] = if gen3_ids.is_empty() && world.island_dressing_state().is_none_or(|d| d.eggs.is_empty()) {
            &gen2_pair
        } else {
            &[]
        };
        step_generational_tick(&mut world, pairs, &mut stats);
        let snap = world.presentation_snapshot();
        for &g2 in &gen2_ids {
            if let Some(stage) =
                snap.organisms.iter().find(|r| r.organism_id == g2).and_then(|r| r.visible_life_stage(snap.tick))
            {
                saw_juvenile |= stage == DevelopmentStage::Juvenile;
                saw_adult |= matches!(stage, DevelopmentStage::Adult | DevelopmentStage::Elder);
            }
        }
        gen3_ids = generation_ids(&world, 3);
        if !gen3_ids.is_empty() {
            break;
        }
    }
    assert!(saw_juvenile && saw_adult && !gen3_ids.is_empty());
    sync_appearances(&world, &mut appearances);
    for &g3 in &gen3_ids {
        assert_valid_offspring(&world, g3, 3, 2);
    }
    assert!(world.object_snapshots().iter().filter(|o| is_edible_fresh_food(&world, o)).count() >= 10);
    let restored =
        assert_save_load_roundtrip(&world, &appearances, BrainScaleTier::Nano512, "island-v2-post-gen3-hatch");
    assert!(restored.organism_registry().iter().filter(|r| r.lifecycle().is_alive()).count() >= 7);
}

#[test]
fn n2048_diploid_reproduction_preserves_foundation_and_compiles_across_three_generations() {
    let (seed, sensor_profile, cap) =
        (2_026_120_903, SensorProfile::GroundedTerrainVisionV1, BrainCapacityClass::n2048());
    let proto_p =
        CreatureGenome::early_mammal_founder(seed, FoundationGeneticIdentity::new(10, 1, 7, cap.id()).unwrap())
            .unwrap()
            .express()
            .unwrap();
    let proto_dev =
        proto_p.development_state_at(Tick::new(u64::from(proto_p.development.maturation_duration_ticks))).unwrap();
    let compiled_n2048 = PhenotypeCompiler::compile(&proto_p.brain_genome, &cap, &proto_dev, sensor_profile).unwrap();
    let weights = compiled_n2048.synapses().iter().map(|s| s.genetic_weight()).collect();
    let foundation =
        FoundationWeightAsset::from_trained_weights(&compiled_n2048, weights, TrainingStageManifest::bootstrap())
            .unwrap();
    let mut config = CanonicalNewGameConfig::phase3(seed, 4).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = sensor_profile;
    let game = create_canonical_new_game_with_n2048_candidate(&config, &foundation).unwrap();

    let mut world = game.world;
    let mut appearances: BTreeMap<_, _> =
        game.creatures.iter().map(|c| (c.organism_id.raw(), (c.genome_id, c.appearance))).collect();
    let mut stats = CohortStats::default();
    let run_until = |world: &mut HeadlessWorld,
                     stats: &mut CohortStats,
                     pairs: &[(OrganismId, OrganismId)],
                     gen: u32,
                     want: usize| {
        for _ in 0..2_500 + GESTATION_TICKS {
            step_generational_tick(world, pairs, stats);
            let ids = generation_ids(world, gen);
            if ids.len() >= want {
                return ids;
            }
        }
        generation_ids(world, gen)
    };
    let gen2_ids =
        run_until(&mut world, &mut stats, &[(OrganismId(1), OrganismId(2)), (OrganismId(3), OrganismId(4))], 2, 2);
    assert!(gen2_ids.len() >= 2);
    let gen2_pair = next_generation_pair(&world, &gen2_ids);
    let gen3_ids = run_until(&mut world, &mut stats, &gen2_pair, 3, 1);
    assert!(!gen3_ids.is_empty());
    sync_appearances(&world, &mut appearances);

    let founder_genome = world.organism_registry().get(OrganismId(1)).unwrap().genome().clone();
    let mut total_mutations = 0;
    for (gen, ids) in [(2u32, &gen2_ids), (3u32, &gen3_ids)] {
        for &id in ids {
            assert_valid_offspring(&world, id, gen, gen - 1);
            let record = world.organism_registry().get(id).unwrap();
            let g = record.genome();
            assert!(g.compatible_n2048_foundation_assets(&founder_genome));
            let asset = g.n2048_foundation_candidate.as_ref().expect("inherited N2048 asset");
            total_mutations += g.provenance.mutations.len();
            let dev = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
            let (compiled, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
                record.phenotype().brain_genome.clone(),
                dev,
                asset.clone(),
            )
            .unwrap();
            assert_eq!((compiled.brain_class_id(), compiled.neuron_count()), (BrainCapacityClass::N2048_ID, 2048));
        }
    }
    assert!(total_mutations > 0);
    assert_save_load_roundtrip(&world, &appearances, BrainScaleTier::Standard2048, "n2048-three-generations");
}

//! Fast, deterministic multi-creature Generational Survivor Loop integration tests.
//!
//! Exercises the real `HeadlessWorld` lifecycle end-to-end across Gen 1 -> Gen 2 -> Gen 3:
//! foraging, multi-bite Island foods & regrowth, awake rest recovery, maturation/puberty,
//! creature-initiated courtship & conception, diploid crossover/mutation (`CreatureGenome`),
//! appearance inheritance (`CreatureAppearanceGenome`), Island egg incubation & hatching,
//! Gardens live birth, mortality accounting, N2048 foundation inheritance, and
//! `PortableSaveFile` save/load continuity across generation boundaries.

use std::collections::{BTreeMap, BTreeSet};

use alife_core::{
    ActionKind, ActionTarget, BrainCapacityClass, BrainScaleTier, ChannelCommand, Confidence,
    CreatureGenome, DevelopmentStage, DevelopmentState, DurationTicks, ExperienceSequenceId,
    FoundationGeneticIdentity, FoundationWeightAsset, GenomeId, Intensity, MotorChannel,
    MotorCommandBundle, NormalizedScalar, OrganismId, PhenotypeCompiler, SensorProfile, Tick,
    TrainingStageManifest, Vec3f, WorldEntityId,
};
use alife_world::{
    create_canonical_new_game, create_canonical_new_game_with_n2048_experimental_candidate,
    persistence::{
        AssetManifest, CreatureMindSaveSummary, CreatureSaveState, LearningTraceSaveSummary,
        PortableAssetDigest, PortableSaveFile, RuntimeConfig, WeightLayerSaveSummary,
    },
    CanonicalNewGameConfig, CreatureAppearanceGenome, FoodStage, FoodVariety, HeadlessActionIds,
    HeadlessWorld, OrganismLifecycle, WorldObject, WorldObjectKind, WorldOrganismRecord,
};

#[derive(Debug, Default)]
struct CohortStats {
    meals_eaten: u64,
    rest_ticks: u64,
    eggs_seen: BTreeSet<u64>,
    eggs_hatched: u64,
    blocked: BTreeMap<u64, WorldEntityId>,
}

fn horizontal_dist(a: Vec3f, b: Vec3f, has_terrain: bool) -> f32 {
    if has_terrain {
        (a.x - b.x).hypot(a.z - b.z)
    } else {
        (a.x - b.x).hypot(a.y - b.y)
    }
}

fn is_edible_fresh_food(world: &HeadlessWorld, object: &WorldObject) -> bool {
    if object.kind != WorldObjectKind::Food
        || object.consumed
        || object.carried_by.is_some()
        || object.hazard_pain > 0.0
        || object.nutrition <= 0.0
    {
        return false;
    }
    if let Some(food) = world.island_food(object.id) {
        if matches!(food.stage, FoodStage::Spoiled | FoodStage::Composted)
            || matches!(
                food.variety,
                FoodVariety::SpoiledFood | FoodVariety::VenomPuffShroom
            )
        {
            return false;
        }
    }
    true
}

fn action_bundle(
    organism_id: OrganismId,
    tick: Tick,
    channel: MotorChannel,
    primitive: alife_core::ActionId,
    target: Option<WorldEntityId>,
) -> MotorCommandBundle {
    MotorCommandBundle::new(
        organism_id,
        ExperienceSequenceId(tick.raw() + 1),
        tick,
        vec![ChannelCommand::new(
            channel,
            primitive,
            target.map(|entity| ActionTarget::new(Some(entity), None)),
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            0.0,
            Confidence::new(1.0).unwrap(),
            0,
        )
        .unwrap()],
    )
    .unwrap()
}

fn rest_bundle(organism_id: OrganismId, tick: Tick) -> MotorCommandBundle {
    action_bundle(
        organism_id,
        tick,
        MotorChannel::Posture,
        ActionKind::Rest.canonical_id(),
        None,
    )
}

fn generation_of_genome(
    world: &HeadlessWorld,
    genome_id: GenomeId,
    cache: &mut BTreeMap<u64, u32>,
) -> u32 {
    if let Some(&gen) = cache.get(&genome_id.0) {
        return gen;
    }
    let Some(record) = world
        .organism_registry()
        .iter()
        .find(|record| record.genome().id == genome_id)
    else {
        return 1;
    };
    let parents = &record.genome().parent_genome_ids;
    let gen = if parents.is_empty() {
        1
    } else {
        parents
            .iter()
            .map(|parent| generation_of_genome(world, *parent, cache))
            .max()
            .unwrap_or(1)
            + 1
    };
    cache.insert(genome_id.0, gen);
    gen
}

fn generation_of(world: &HeadlessWorld, organism_id: OrganismId) -> u32 {
    let record = world.organism_registry().get(organism_id).unwrap();
    let mut cache = BTreeMap::new();
    generation_of_genome(world, record.genome().id, &mut cache)
}

fn sync_appearances(
    world: &HeadlessWorld,
    appearances: &mut BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>,
) {
    let mut records: Vec<_> = world.organism_registry().iter().collect();
    records.sort_unstable_by_key(|record| record.organism_id().raw());
    for record in records {
        let raw = record.organism_id().raw();
        if appearances.contains_key(&raw) {
            continue;
        }
        let genome = record.genome();
        let parent_app = |parent_id: Option<&GenomeId>| {
            parent_id.and_then(|gid| {
                appearances
                    .values()
                    .find(|(stored_gid, _)| stored_gid == gid)
                    .map(|(_, app)| *app)
            })
        };
        let appearance = match (
            parent_app(genome.parent_genome_ids.first()),
            parent_app(genome.parent_genome_ids.get(1)),
        ) {
            (Some(a), Some(b)) => {
                let child_app =
                    CreatureAppearanceGenome::offspring_from_parents(a, b, genome.conception_seed);
                assert!(
                    child_app.inherited_from(a, b),
                    "offspring appearance must satisfy Mendelian inheritance invariant"
                );
                let expected = child_app.with_body_phenotype(&record.phenotype().body);
                assert_eq!(
                    record.birth_appearance(),
                    Some(expected),
                    "the world must carry the actual parents' blended traits through birth"
                );
                expected
            }
            _ => CreatureAppearanceGenome::founder_for_species(
                (raw.saturating_sub(1) % 8) as u8,
                genome.conception_seed,
            )
            .with_body_phenotype(&record.phenotype().body),
        };
        appearances.insert(raw, (genome.id, appearance));
    }
}

fn build_creature_saves(
    world: &HeadlessWorld,
    appearances: &BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>,
    brain_class: BrainScaleTier,
) -> Vec<CreatureSaveState> {
    let mut records: Vec<_> = world.organism_registry().iter().collect();
    records.sort_unstable_by_key(|record| record.organism_id().raw());
    records
        .into_iter()
        .map(|record| {
            let bio = record.biochemistry();
            let genome_bytes = serde_json::to_vec(record.genome()).unwrap();
            let appearance = appearances
                .get(&record.organism_id().raw())
                .map(|(_, app)| *app)
                .unwrap_or_default();
            CreatureSaveState {
                organism_id: record.organism_id(),
                genome_id: record.genome().id,
                brain_class,
                development_tick: bio.development.last_update_tick,
                appearance,
                mind: CreatureMindSaveSummary {
                    tick: bio.tick,
                    homeostasis: bio.homeostasis,
                    memory_record_count: 0,
                    memory_source_ids: Vec::new(),
                    concept_count: 0,
                    edge_count: 0,
                    simplex_count: 0,
                    unresolved_gap_count: 0,
                    sleep_state_label: "awake".to_string(),
                    diagnostics: vec!["generational survivor loop fixture".to_string()],
                },
                weights: WeightLayerSaveSummary {
                    generated_weight_asset_id: None,
                    genetic_fixed_digest: PortableAssetDigest::for_bytes(&genome_bytes).0,
                    genetic_layer_mutable: false,
                    lifetime_consolidated_entries: 0,
                    h_operational_entries: 0,
                    h_shadow_entries: 0,
                },
                learning: LearningTraceSaveSummary {
                    lifetime_learning_enabled: true,
                    lamarckian_mode_enabled: false,
                    last_consolidated_tick: None,
                },
                composite_genetics: None,
                lifetime_state_asset: None,
                gpu_brain: None,
            }
        })
        .collect()
}

fn assert_save_load_roundtrip(
    world: &HeadlessWorld,
    appearances: &BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>,
    brain_class: BrainScaleTier,
    save_id: &str,
) -> HeadlessWorld {
    let creatures = build_creature_saves(world, appearances, brain_class);
    let save = PortableSaveFile::from_headless_world(
        save_id,
        world,
        RuntimeConfig::deterministic_default(world.seed(), brain_class),
        AssetManifest::empty(),
        creatures.clone(),
    )
    .unwrap();
    let json = save.to_json_string_pretty().unwrap();
    let reopened = PortableSaveFile::from_json_str(&json).unwrap();
    assert_eq!(reopened.creatures, creatures);
    let restored = reopened.restore_headless_world().unwrap();
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap(),
        "save/load roundtrip ({save_id}) must preserve exact world canonical signature"
    );
    assert_eq!(
        restored.organism_registry().len(),
        world.organism_registry().len()
    );
    assert_eq!(restored.object_count(), world.object_count());
    assert_eq!(
        restored.island_dressing_state(),
        world.island_dressing_state()
    );
    restored.validate_organism_bindings().unwrap();
    restored
}

fn angle_to_target(from: Vec3f, to: Vec3f) -> f32 {
    (to.z - from.z).atan2(to.x - from.x)
}

fn wrap_angle(mut angle: f32) -> f32 {
    while angle > std::f32::consts::PI {
        angle -= std::f32::consts::TAU;
    }
    while angle < -std::f32::consts::PI {
        angle += std::f32::consts::TAU;
    }
    angle
}

/// Steers toward a world entity using only legal orientation + locomotion commands.
fn move_toward_entity(
    world: &mut HeadlessWorld,
    org_id: OrganismId,
    entity_id: WorldEntityId,
    body_obj: &WorldObject,
    target_id: WorldEntityId,
    target_pos: Vec3f,
    stats: &mut CohortStats,
) -> bool {
    let current_tick = world.tick();
    let desired_yaw = angle_to_target(body_obj.position, target_pos);
    let delta = wrap_angle(desired_yaw - body_obj.body_yaw);
    if delta.abs() > 0.55 {
        let turn_id = if delta > 0.0 {
            HeadlessActionIds::TURN_LEFT
        } else {
            HeadlessActionIds::TURN_RIGHT
        };
        let turn = action_bundle(
            org_id,
            current_tick,
            MotorChannel::Orientation,
            turn_id,
            None,
        );
        return world
            .apply_registered_motor_bundle(&turn, entity_id)
            .is_ok();
    }
    // APPROACH needs a visible target. Keep walking on the chosen heading
    // when out of range or when the last approach was blocked.
    let distance = horizontal_dist(body_obj.position, target_pos, world.terrain().is_some());
    let blocked = stats.blocked.remove(&org_id.raw()) == Some(target_id);
    let (action, target) = if blocked || distance > alife_world::HEADLESS_VISION_RADIUS {
        (HeadlessActionIds::STEP_FORWARD, None)
    } else {
        (HeadlessActionIds::APPROACH, Some(target_id))
    };
    let approach = action_bundle(
        org_id,
        current_tick,
        MotorChannel::Locomotion,
        action,
        target,
    );
    let Ok(receipt) = world.apply_registered_motor_bundle(&approach, entity_id) else {
        return false;
    };
    if target.is_some() && !receipt.succeeded {
        stats.blocked.insert(org_id.raw(), target_id);
    }
    true
}

/// Deterministic survival + foraging + rest + courtship driver using ONLY real
/// `HeadlessWorld` commands (no synthetic births, no energy cheats).
fn step_generational_tick(
    world: &mut HeadlessWorld,
    courting_pairs: &[(OrganismId, OrganismId)],
    stats: &mut CohortStats,
) {
    let has_terrain = world.terrain().is_some();
    let current_tick = world.tick();

    let eggs_before: BTreeSet<u64> = world
        .island_dressing_state()
        .map(|d| d.eggs.keys().copied().collect())
        .unwrap_or_default();
    let organisms_before = world.organism_registry().len();

    let mut alive: Vec<(OrganismId, WorldEntityId)> = world
        .organism_registry()
        .iter()
        .filter(|record| record.lifecycle().is_alive())
        .map(|record| (record.organism_id(), record.world_entity_id()))
        .collect();
    alive.sort_unstable_by_key(|(id, _)| id.raw());

    let objects = world.object_snapshots();
    let mut claimed_food: BTreeSet<u64> = BTreeSet::new();

    for (org_id, entity_id) in alive {
        let Some(record) = world.organism_registry().get(org_id).cloned() else {
            continue;
        };
        let Some(body_obj) = world.entity(entity_id).cloned() else {
            continue;
        };
        let bio = *record.biochemistry();
        let needs_food = bio.body.energy < 0.78;
        let needs_rest = bio.homeostasis.drives.fatigue > 0.40
            || bio.homeostasis.drives.brain_atp < 0.45
            || bio.body.health < 0.80;

        // 1. If already carrying edible food, finish eating it.
        if let Some(carried_food) = objects.iter().find(|obj| {
            obj.kind == WorldObjectKind::Food && !obj.consumed && obj.carried_by == Some(org_id)
        }) {
            let bundle = action_bundle(
                org_id,
                current_tick,
                MotorChannel::Manipulation,
                HeadlessActionIds::EAT,
                Some(carried_food.id),
            );
            if let Ok(receipt) = world.apply_registered_motor_bundle(&bundle, entity_id) {
                if receipt.succeeded {
                    stats.meals_eaten += 1;
                }
            }
            continue;
        }

        // 2. If hungry, forage for the nearest fresh edible food.
        if needs_food {
            if let Some(target_food) = objects
                .iter()
                .filter(|obj| {
                    !claimed_food.contains(&obj.id.raw()) && is_edible_fresh_food(world, obj)
                })
                .min_by(|a, b| {
                    horizontal_dist(body_obj.position, a.position, has_terrain)
                        .total_cmp(&horizontal_dist(body_obj.position, b.position, has_terrain))
                })
            {
                let dist = horizontal_dist(body_obj.position, target_food.position, has_terrain);
                if world.safe_food_eat_is_available(org_id, target_food.id)
                    || dist <= 0.75 + target_food.radius
                {
                    claimed_food.insert(target_food.id.raw());
                    let grab = action_bundle(
                        org_id,
                        current_tick,
                        MotorChannel::Manipulation,
                        HeadlessActionIds::GRAB,
                        Some(target_food.id),
                    );
                    let _ = world.apply_registered_motor_bundle(&grab, entity_id);
                    continue;
                } else if move_toward_entity(
                    world,
                    org_id,
                    entity_id,
                    &body_obj,
                    target_food.id,
                    target_food.position,
                    stats,
                ) {
                    continue;
                }
            }
        }

        // 3. If fatigued or low brain ATP, take a real stationary Rest tick.
        if needs_rest {
            let rest = rest_bundle(org_id, current_tick);
            if world
                .apply_registered_motor_bundle(&rest, entity_id)
                .is_ok()
            {
                stats.rest_ticks += 1;
                continue;
            }
        }

        // 4. Approach the chosen partner and repeat distinct activation gestures.
        //    Non-courting mature peers keep gentle personal space (> 1.4m) so completed
        //    generations do not endlessly spam extra offspring while testing Gen 2 -> Gen 3.
        if bio.development.puberty_reached {
            let mate = courting_pairs.iter().find_map(|&(a, b)| {
                if a == org_id {
                    Some(b)
                } else if b == org_id {
                    Some(a)
                } else {
                    None
                }
            });
            if let Some(mate_id) = mate {
                if let Some(mate_record) = world.organism_registry().get(mate_id) {
                    if mate_record.lifecycle().is_alive()
                        && mate_record.biochemistry().development.puberty_reached
                    {
                        let mate_entity = mate_record.world_entity_id();
                        if let Some(mate_obj) = world.entity(mate_entity).cloned() {
                            let dist =
                                horizontal_dist(body_obj.position, mate_obj.position, has_terrain);
                            if dist <= 0.65 {
                                // Holding a touch is one gesture. Release between attempts.
                                if !current_tick.raw().is_multiple_of(20) {
                                    continue;
                                }
                                let push = action_bundle(
                                    org_id,
                                    current_tick,
                                    MotorChannel::Manipulation,
                                    HeadlessActionIds::PLAY,
                                    Some(mate_entity),
                                );
                                world
                                    .apply_registered_motor_bundle(&push, entity_id)
                                    .unwrap();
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
                }
            } else if let Some(close_peer) = objects.iter().find(|obj| {
                obj.kind == WorldObjectKind::Agent
                    && obj.organism_id.is_some_and(|other| other != org_id)
                    && horizontal_dist(body_obj.position, obj.position, has_terrain) < 1.35
            }) {
                let flee = action_bundle(
                    org_id,
                    current_tick,
                    MotorChannel::Locomotion,
                    HeadlessActionIds::FLEE,
                    Some(close_peer.id),
                );
                if world
                    .apply_registered_motor_bundle(&flee, entity_id)
                    .is_ok()
                {
                    continue;
                }
            }
        }

        // 5. Default healthy upkeep: periodic rest to recover fatigue / ATP cleanly.
        if bio.homeostasis.drives.brain_atp < 0.60
            || (current_tick.raw().is_multiple_of(25) && bio.homeostasis.drives.fatigue > 0.05)
        {
            let rest = rest_bundle(org_id, current_tick);
            if world
                .apply_registered_motor_bundle(&rest, entity_id)
                .is_ok()
            {
                stats.rest_ticks += 1;
            }
        }
    }

    world.try_advance_tick().unwrap();

    if let Some(dressing) = world.island_dressing_state() {
        for &egg_id in dressing.eggs.keys() {
            stats.eggs_seen.insert(egg_id);
        }
        let hatched_now = eggs_before
            .iter()
            .filter(|id| !dressing.eggs.contains_key(*id))
            .count() as u64;
        let births = world
            .organism_registry()
            .len()
            .saturating_sub(organisms_before);
        stats.eggs_hatched += hatched_now.min(births as u64);
    }
}

fn next_generation_pair(
    world: &HeadlessWorld,
    gen2: &[OrganismId],
) -> [(OrganismId, OrganismId); 1] {
    let first = world.organism_registry().get(gen2[0]).unwrap();
    let sex = first.birth_appearance().unwrap().sex();
    // The first two hatchlings can be the same sex. Prefer a peer, then an
    // unrelated founder, without altering anyone's inherited traits.
    let partner = world
        .organism_registry()
        .iter()
        .filter(|r| {
            r.lifecycle().is_alive()
                && r.birth_appearance().unwrap().sex() != sex
                && !first.genome().parent_genome_ids.contains(&r.genome().id)
        })
        .min_by_key(|r| (!gen2.contains(&r.organism_id()), r.organism_id().raw()))
        .expect("an unrelated opposite-sex partner");
    [(first.organism_id(), partner.organism_id())]
}

fn assert_valid_offspring(
    world: &HeadlessWorld,
    child_id: OrganismId,
    expected_generation: u32,
    expected_parent_gen: u32,
) {
    let child = world.organism_registry().get(child_id).unwrap();
    assert!(child.lifecycle().is_alive());
    assert_eq!(child.genome().parent_genome_ids.len(), 2);
    assert!(child.genome().provenance.ordinary_birth);
    assert_eq!(child.genome().provenance.recombination.len(), 6);
    assert_ne!(child.genome().conception_seed, 0);
    assert_eq!(child.phenotype(), &child.genome().express().unwrap());
    assert!(world.habitat_authority().membership(child_id).is_some());
    assert_eq!(generation_of(world, child_id), expected_generation);

    let mut cache = BTreeMap::new();
    let parent_gens: Vec<u32> = child
        .genome()
        .parent_genome_ids
        .iter()
        .map(|parent_gid| generation_of_genome(world, *parent_gid, &mut cache))
        .collect();
    assert_eq!(
        parent_gens.iter().copied().max(),
        Some(expected_parent_gen),
        "offspring {child_id:?} max parent generation must be Gen {expected_parent_gen}, got {parent_gens:?}"
    );
    assert!(
        parent_gens
            .iter()
            .all(|&g| g >= 1 && g <= expected_parent_gen),
        "offspring {child_id:?} parent generations must be valid ancestors, got {parent_gens:?}"
    );
}

#[test]
fn island_v2_multi_generation_survivor_loop_eggs_hatching_maturation_and_save_load() {
    let seed = 2_026_120_901;
    let config = CanonicalNewGameConfig::phase3(seed, 4).unwrap();
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let game = create_canonical_new_game(&config, &foundation).unwrap();
    let mut world = game.world;
    world.enable_island_v2_for_new_game().unwrap();
    world.validate_organism_bindings().unwrap();

    // Seed founder appearances from canonical new game.
    let mut appearances: BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)> = game
        .creatures
        .iter()
        .map(|c| (c.organism_id.raw(), (c.genome_id, c.appearance)))
        .collect();
    let mut stats = CohortStats::default();

    // Verify all 14 native island food varieties start present.
    let initial_edible = world
        .object_snapshots()
        .iter()
        .filter(|obj| is_edible_fresh_food(&world, obj))
        .count();
    assert!(
        initial_edible >= 14,
        "Island v2 must start with rich native edible food stock, found {initial_edible}"
    );

    // Phase 1: Gen 1 founders forage, rest, mature past puberty, and lay at least 2 Gen 2 eggs.
    let gen1_pairs = [
        (OrganismId(1), OrganismId(2)),
        (OrganismId(3), OrganismId(4)),
    ];
    let mut first_pregnancy = None;
    let mut saw_egg_roundtrip = false;
    let mut gen2_ids: Vec<OrganismId> = Vec::new();

    for _ in 0..4_500 {
        let active_pairs: &[(OrganismId, OrganismId)] = if stats.eggs_seen.len() < 2 {
            &gen1_pairs
        } else {
            &[]
        };
        step_generational_tick(&mut world, active_pairs, &mut stats);

        let pregnancy = world
            .organism_registry()
            .iter()
            .find_map(|r| Some((r, r.pregnancy()?)));
        if let (None, Some((mother, child))) = (first_pregnancy, pregnancy) {
            assert!(stats.eggs_seen.is_empty());
            first_pregnancy = Some((mother.world_entity_id(), mother.genome().id, child.due_at));
            assert_eq!(
                mother.birth_appearance().unwrap().sex(),
                alife_world::AppearanceSex::Female
            );
            assert_eq!(
                world
                    .organism_registry()
                    .get(child.father)
                    .unwrap()
                    .birth_appearance()
                    .unwrap()
                    .sex(),
                alife_world::AppearanceSex::Male
            );
            assert_eq!(
                child.due_at.raw() - world.tick().raw(),
                alife_world::GESTATION_TICKS
            );
            world = assert_save_load_roundtrip(
                &world,
                &appearances,
                BrainScaleTier::Nano512,
                "island-v2-pregnant",
            );
        }

        if !saw_egg_roundtrip
            && world
                .island_dressing_state()
                .is_some_and(|d| !d.eggs.is_empty())
        {
            let (mother, genome, due) = first_pregnancy.unwrap();
            assert_eq!(world.tick(), due);
            let (&egg_id, egg) = world
                .island_dressing_state()
                .unwrap()
                .eggs
                .iter()
                .find(|(_, egg)| egg.genome.parent_genome_ids.first() == Some(&genome))
                .unwrap();
            assert_eq!(egg.hatch_at.raw(), due.raw() + 1_200);
            let laid = world.entity(WorldEntityId(egg_id)).unwrap().position;
            let carrier = world.entity(mother).unwrap().position;
            assert_eq!((laid.x, laid.z), (carrier.x, carrier.z));
            world = assert_save_load_roundtrip(
                &world,
                &appearances,
                BrainScaleTier::Nano512,
                "island-v2-gen2-egg-incubating",
            );
            saw_egg_roundtrip = true;
        }

        gen2_ids = world
            .organism_registry()
            .iter()
            .filter(|r| generation_of(&world, r.organism_id()) == 2)
            .map(|r| r.organism_id())
            .collect();
        gen2_ids.sort_unstable_by_key(|id| id.raw());
        if gen2_ids.len() >= 2 {
            break;
        }
    }

    assert!(first_pregnancy.is_some());
    assert!(
        saw_egg_roundtrip,
        "Gen 1 must lay real Island v2 eggs; tick={} meals={} rest={} state={:?}",
        world.tick().raw(),
        stats.meals_eaten,
        stats.rest_ticks,
        world
            .organism_registry()
            .iter()
            .map(|r| {
                let b = r.biochemistry();
                let p = world.entity(r.world_entity_id()).unwrap().position;
                let v = world.island_vitals(r.organism_id());
                (
                    r.organism_id().raw(),
                    p,
                    b.body.energy,
                    b.body.health,
                    b.homeostasis.drives.brain_atp,
                    b.homeostasis.drives.reproductive_drive,
                    b.development.puberty_reached,
                    b.reproduction.mating_opportunity,
                    b.reproduction.ready,
                    v.map(|x| x.warmth),
                )
            })
            .collect::<Vec<_>>()
    );
    assert!(
        stats.eggs_hatched >= 2,
        "at least two Gen 2 Island eggs must hatch naturally, got {}",
        stats.eggs_hatched
    );
    assert!(
        gen2_ids.len() >= 2,
        "expected >= 2 hatched Gen 2 organisms, got {:?}",
        gen2_ids
    );
    assert!(
        stats.meals_eaten > 0,
        "founders must actively eat real Island food"
    );
    assert!(stats.rest_ticks > 0, "founders must rest to sustain ATP");

    sync_appearances(&world, &mut appearances);
    for &child_id in &gen2_ids {
        assert_valid_offspring(&world, child_id, 2, 1);
    }

    // Verify save/load continuity across the Gen 1 -> Gen 2 boundary!
    world = assert_save_load_roundtrip(
        &world,
        &appearances,
        BrainScaleTier::Nano512,
        "island-v2-post-gen2-hatch",
    );

    // Phase 2: Gen 2 offspring survive, feed, mature through Hatchling -> Juvenile -> Adult,
    // and breed a real Gen 3 IslandEgg that hatches into Gen 3!
    let gen2_pair = next_generation_pair(&world, &gen2_ids);
    let mut gen2_saw_juvenile = false;
    let mut gen2_saw_adult = false;
    let mut gen3_ids: Vec<OrganismId> = Vec::new();

    for _ in 0..5_000 {
        // Only court the Gen 2 pair once we want Gen 3 (keep Gen 1 separate by not pairing them).
        let active_pairs: &[(OrganismId, OrganismId)] = if gen3_ids.is_empty()
            && world
                .island_dressing_state()
                .is_none_or(|d| d.eggs.is_empty())
        {
            &gen2_pair
        } else {
            &[]
        };
        step_generational_tick(&mut world, active_pairs, &mut stats);

        let snap = world.presentation_snapshot();
        for &g2 in &gen2_ids {
            if let Some(row) = snap.organisms.iter().find(|r| r.organism_id == g2) {
                if let Some(stage) = row.visible_life_stage(snap.tick) {
                    if stage == DevelopmentStage::Juvenile {
                        gen2_saw_juvenile = true;
                    }
                    if matches!(stage, DevelopmentStage::Adult | DevelopmentStage::Elder) {
                        gen2_saw_adult = true;
                    }
                }
            }
        }

        gen3_ids = world
            .organism_registry()
            .iter()
            .filter(|r| generation_of(&world, r.organism_id()) == 3)
            .map(|r| r.organism_id())
            .collect();
        gen3_ids.sort_unstable_by_key(|id| id.raw());
        if !gen3_ids.is_empty() {
            break;
        }
    }

    assert!(gen2_saw_juvenile, "Gen 2 must pass through Juvenile stage");
    assert!(gen2_saw_adult, "Gen 2 must mature into Adult stage");
    assert!(
        !gen3_ids.is_empty(),
        "Gen 2 must conceive and hatch at least one real Gen 3 organism"
    );

    sync_appearances(&world, &mut appearances);
    for &g3 in &gen3_ids {
        assert_valid_offspring(&world, g3, 3, 2);
    }

    // Verify ecology did not collapse over ~6000-8000 ticks of multi-generation living.
    let final_edible = world
        .object_snapshots()
        .iter()
        .filter(|obj| is_edible_fresh_food(&world, obj))
        .count();
    assert!(
        final_edible >= 10,
        "Island v2 food ecology must remain sustainable without collapse, found {final_edible}"
    );

    // Final multi-generation save/load roundtrip across Gen 1 + Gen 2 + Gen 3!
    let restored = assert_save_load_roundtrip(
        &world,
        &appearances,
        BrainScaleTier::Nano512,
        "island-v2-post-gen3-hatch",
    );
    assert!(
        restored
            .organism_registry()
            .iter()
            .filter(|r| r.lifecycle().is_alive())
            .count()
            >= 7
    );
}

#[test]
fn gardens_sanctuary_live_birth_three_generations_mortality_and_determinism() {
    fn run_gardens(
        seed: u64,
    ) -> (
        HeadlessWorld,
        BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)>,
        CohortStats,
    ) {
        let config = CanonicalNewGameConfig::phase3(seed, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = create_canonical_new_game(&config, &foundation).unwrap();
        let mut world = game.world;
        let mut appearances: BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)> = game
            .creatures
            .iter()
            .map(|c| (c.organism_id.raw(), (c.genome_id, c.appearance)))
            .collect();
        let mut stats = CohortStats::default();

        // Phase 1: Gen 1 live births -> 2 Gen 2 offspring.
        let gen1_pairs = [
            (OrganismId(1), OrganismId(2)),
            (OrganismId(3), OrganismId(4)),
        ];
        let mut gen2_ids = Vec::new();
        for _ in 0..2_500 + alife_world::GESTATION_TICKS {
            step_generational_tick(&mut world, &gen1_pairs, &mut stats);
            gen2_ids = world
                .organism_registry()
                .iter()
                .filter(|r| generation_of(&world, r.organism_id()) == 2)
                .map(|r| r.organism_id())
                .collect();
            gen2_ids.sort_unstable_by_key(|id| id.raw());
            if gen2_ids.len() >= 2 {
                break;
            }
        }
        assert!(
            gen2_ids.len() >= 2,
            "Gardens must produce >= 2 live-born Gen 2 offspring; tick={} meals={} rest={} state={:?}",
            world.tick().raw(),
            stats.meals_eaten,
            stats.rest_ticks,
            world
                .organism_registry()
                .iter()
                .map(|r| {
                    let b = r.biochemistry();
                    let p = world.entity(r.world_entity_id()).unwrap().position;
                    (
                        r.organism_id().raw(),
                        p,
                        b.body.energy,
                        b.body.health,
                        b.homeostasis.drives.brain_atp,
                        b.homeostasis.drives.reproductive_drive,
                        r.phenotype().chemistry.reproductive_threshold,
                        b.homeostasis.hormones.developmental_hormone,
                        b.development.puberty_reached,
                        b.reproduction.mating_opportunity,
                        b.reproduction.ready,
                        r.phenotype().reproduction.fertility,
                    )
                })
                .collect::<Vec<_>>()
        );

        // Phase 2: Gen 2 matures and produces live-born Gen 3.
        let gen2_pair = next_generation_pair(&world, &gen2_ids);
        let mut gen3_ids = Vec::new();
        for _ in 0..2_500 + alife_world::GESTATION_TICKS {
            step_generational_tick(&mut world, &gen2_pair, &mut stats);
            gen3_ids = world
                .organism_registry()
                .iter()
                .filter(|r| generation_of(&world, r.organism_id()) == 3)
                .map(|r| r.organism_id())
                .collect();
            gen3_ids.sort_unstable_by_key(|id| id.raw());
            if !gen3_ids.is_empty() {
                break;
            }
        }
        assert!(
            !gen3_ids.is_empty(),
            "Gardens Gen 2 must produce live-born Gen 3"
        );
        sync_appearances(&world, &mut appearances);
        (world, appearances, stats)
    }

    let seed = 2_026_120_902;
    let (mut world, appearances, stats) = run_gardens(seed);
    let (replay, _, _) = run_gardens(seed);

    // Determinism check across 3 full generations.
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        replay.canonical_signature_digest().unwrap(),
        "multi-generation Gardens loop must be bit-exact deterministic"
    );
    assert!(
        stats.meals_eaten > 0,
        "Gardens cohort must forage and eat food-01; tick={} meals={} regrown={} food={:?} orgs={:?}",
        world.tick().raw(),
        stats.meals_eaten,
        world.ecology_metrics().resources_regrown,
        world.entity_id("food-01").and_then(|id| world.entity(id)).map(|o| (o.position, o.consumed, o.carried_by)),
        world
            .organism_registry()
            .iter()
            .map(|r| (
                r.organism_id().raw(),
                r.biochemistry().body.energy,
                world.entity(r.world_entity_id()).unwrap().position,
                world.entity(r.world_entity_id()).unwrap().body_yaw
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        world.ecology_metrics().resources_regrown > 0,
        "Gardens food-01 must regrow cleanly without resource collapse"
    );

    // Verify save/load continuity across 3 generations before mortality.
    world = assert_save_load_roundtrip(
        &world,
        &appearances,
        BrainScaleTier::Nano512,
        "gardens-three-generations",
    );

    // Mortality & lineage preservation check: expose founder 1 to sustained lethal hazard contact.
    let doomed = OrganismId(1);
    let doomed_entity = world
        .organism_registry()
        .get(doomed)
        .unwrap()
        .world_entity_id();
    let hazard = world.entity_id("hazard-01").unwrap();
    let hazard_pos = world.entity(hazard).unwrap().position;
    world.editor_move_object(doomed_entity, hazard_pos).unwrap();

    for _ in 0..400 {
        if !world
            .organism_registry()
            .get(doomed)
            .unwrap()
            .lifecycle()
            .is_alive()
        {
            break;
        }
        // Keep standing in hazard contact so acute damage depletes health to terminal failure.
        let _ = world.editor_move_object(doomed_entity, hazard_pos);
        world.try_advance_tick().unwrap();
    }

    let doomed_record = world.organism_registry().get(doomed).unwrap();
    assert!(
        matches!(doomed_record.lifecycle(), OrganismLifecycle::Dead { .. }),
        "lethal hazard injury must transition founder to Dead lifecycle"
    );

    // Gen 2 and Gen 3 descendants remain alive and their ancestry still resolves cleanly!
    let living_gen3: Vec<_> = world
        .organism_registry()
        .iter()
        .filter(|r| r.lifecycle().is_alive() && generation_of(&world, r.organism_id()) == 3)
        .map(|r| r.organism_id())
        .collect();
    assert!(!living_gen3.is_empty());

    // Save/load preserves dead founder record + living Gen 2/Gen 3 descendants cleanly.
    let after_death = assert_save_load_roundtrip(
        &world,
        &appearances,
        BrainScaleTier::Nano512,
        "gardens-after-founder-mortality",
    );
    assert!(!after_death
        .organism_registry()
        .get(doomed)
        .unwrap()
        .lifecycle()
        .is_alive());
}

#[test]
fn n2048_diploid_reproduction_preserves_foundation_and_compiles_across_three_generations() {
    let seed = 2_026_120_903;
    let sensor_profile = SensorProfile::GroundedTerrainVisionV1;

    // Compile a real N2048 anchored-v2 foundation asset in-memory (no external files needed).
    let prototype_identity =
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap();
    let prototype_genome = CreatureGenome::early_mammal_founder(seed, prototype_identity).unwrap();
    let prototype_phenotype = prototype_genome.express().unwrap();
    let adult_age = Tick::new(u64::from(
        prototype_phenotype.development.maturation_duration_ticks,
    ));
    let prototype_dev = prototype_phenotype.development_state_at(adult_age).unwrap();
    let (compiled_n2048, _) = PhenotypeCompiler::compile_n2048_anchored_v2_graph(
        prototype_phenotype.brain_genome,
        prototype_dev,
        sensor_profile,
    )
    .unwrap();
    let trained_weights: Vec<f32> = compiled_n2048
        .synapses()
        .iter()
        .map(|s| s.genetic_weight())
        .collect();
    let foundation = FoundationWeightAsset::from_trained_weights(
        &compiled_n2048,
        trained_weights,
        TrainingStageManifest::bootstrap(),
    )
    .unwrap();

    let mut config = CanonicalNewGameConfig::phase3(seed, 4).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = sensor_profile;
    let game =
        create_canonical_new_game_with_n2048_experimental_candidate(&config, &foundation).unwrap();
    let mut world = game.world;
    let mut appearances: BTreeMap<u64, (GenomeId, CreatureAppearanceGenome)> = game
        .creatures
        .iter()
        .map(|c| (c.organism_id.raw(), (c.genome_id, c.appearance)))
        .collect();
    let mut stats = CohortStats::default();

    // Gen 1 -> Gen 2 (two offspring).
    let gen1_pairs = [
        (OrganismId(1), OrganismId(2)),
        (OrganismId(3), OrganismId(4)),
    ];
    let mut gen2_ids = Vec::new();
    for _ in 0..2_500 + alife_world::GESTATION_TICKS {
        step_generational_tick(&mut world, &gen1_pairs, &mut stats);
        gen2_ids = world
            .organism_registry()
            .iter()
            .filter(|r| generation_of(&world, r.organism_id()) == 2)
            .map(|r| r.organism_id())
            .collect();
        gen2_ids.sort_unstable_by_key(|id| id.raw());
        if gen2_ids.len() >= 2 {
            break;
        }
    }
    assert!(
        gen2_ids.len() >= 2,
        "N2048 Gen 1 must produce >= 2 Gen 2 offspring"
    );

    // Gen 2 -> Gen 3.
    let gen2_pair = next_generation_pair(&world, &gen2_ids);
    let mut gen3_ids = Vec::new();
    for _ in 0..2_500 + alife_world::GESTATION_TICKS {
        step_generational_tick(&mut world, &gen2_pair, &mut stats);
        gen3_ids = world
            .organism_registry()
            .iter()
            .filter(|r| generation_of(&world, r.organism_id()) == 3)
            .map(|r| r.organism_id())
            .collect();
        gen3_ids.sort_unstable_by_key(|id| id.raw());
        if !gen3_ids.is_empty() {
            break;
        }
    }
    assert!(
        !gen3_ids.is_empty(),
        "N2048 Gen 2 must produce Gen 3 offspring"
    );

    sync_appearances(&world, &mut appearances);

    let founder_genome = world
        .organism_registry()
        .get(OrganismId(1))
        .unwrap()
        .genome()
        .clone();
    let mut total_mutations = 0usize;

    for (gen, ids) in [(2u32, &gen2_ids), (3u32, &gen3_ids)] {
        for &id in ids {
            assert_valid_offspring(&world, id, gen, gen - 1);
            let record: &WorldOrganismRecord = world.organism_registry().get(id).unwrap();
            let genome = record.genome();
            assert!(
                genome.compatible_n2048_foundation_assets(&founder_genome),
                "Gen {gen} N2048 asset must remain genetically compatible with founder class"
            );
            let asset = genome
                .n2048_foundation_candidate
                .as_ref()
                .expect("Gen 2/3 N2048 offspring must inherit foundation candidate asset");
            total_mutations += genome.provenance.mutations.len();

            // Compile the inherited + mutated N2048 brain cleanly!
            let dev =
                DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
            let (compiled, _) = PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                record.phenotype().brain_genome.clone(),
                dev,
                asset.clone(),
            )
            .unwrap();
            assert_eq!(compiled.brain_class_id(), BrainCapacityClass::N2048_ID);
            assert_eq!(compiled.neuron_count(), 2048);
        }
    }

    assert!(
        total_mutations > 0,
        "diploid reproduction across N2048 generations must record real mutations"
    );

    // Full save/load roundtrip of multi-generation N2048 world.
    assert_save_load_roundtrip(
        &world,
        &appearances,
        BrainScaleTier::Standard2048,
        "n2048-three-generations",
    );
}

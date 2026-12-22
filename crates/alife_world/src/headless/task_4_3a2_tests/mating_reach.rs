use super::*;

fn terrain(obstacles: Vec<[f32; 6]>) -> crate::WorldTerrain {
    crate::WorldTerrain::new(
        crate::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 10.0,
            heights: vec![0.0; 4],
            obstacles,
            water_level: None,
        },
        crate::LocomotionLimits::default(),
    )
    .unwrap()
}

fn blocked_world(kind: u8) -> (HeadlessWorld, Tick) {
    let (mut world, next_tick) = prepared_world(Vec3f::new(0.9, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
    if kind < 2 {
        let rock = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "blocking-rock".into(),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: Vec3f::new(0.45, 0.0, 0.7),
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 0.75,
                token_id: None,
            })
            .unwrap();
        world.editor_set_optical_opacity(rock, f32::from(kind)).unwrap();
        for id in [MATERNAL_ID, PATERNAL_ID] {
            assert!(!world.objects[&rock.raw()].blocks_position(world.agent_for(id).unwrap().position));
        }
    } else if kind == 2 {
        world.terrain = Some(terrain(vec![[0.35, -0.2, 0.55, 0.2, 0.0, 2.0]]));
    } else {
        world.terrain = Some(terrain(vec![[4.0, 4.0, 6.0, 6.0, 0.0, 2.0]]));
        // Preserve #280's actual player-reachable solid-crossing fixture.
        for (id, position) in [(MATERNAL_ID, Vec3f::new(3.79, 0.0, 4.25)), (PATERNAL_ID, Vec3f::new(4.25, 0.0, 3.79))] {
            let entity = world.agent_entity_id(id).unwrap();
            world.begin_player_hold(entity).unwrap();
            world.move_player_hold(position).unwrap();
            assert_eq!(world.release_player_hold().unwrap(), Some(entity));
            assert_eq!(world.entity(entity).unwrap().position, position);
        }
    }
    let a = world.agent_for(MATERNAL_ID).unwrap().position;
    let b = world.agent_for(PATERNAL_ID).unwrap().position;
    assert!(distance(a, b) < HEADLESS_MATING_RADIUS);
    assert!(!world.solid_segment_clear(a, b));
    assert!(!world.solid_segment_clear(b, a));
    if let Some(terrain) = world.terrain() {
        assert!(terrain.walkable(a.x, a.z));
        assert!(terrain.walkable(b.x, b.z));
    }
    (world, next_tick)
}

#[test]
fn solid_barriers_defer_birth_without_stalling_or_debiting_parental_investment() {
    for kind in 0..4 {
        let (mut world, next_tick) = blocked_world(kind);
        let before_objects = world.object_snapshots();
        let before_identity = (world.next_entity_id, world.next_organism_id, world.next_spawn_sequence);
        let mut replay = world.clone();
        let mut separated = world.clone();
        let paternal = separated.agent_entity_id(PATERNAL_ID).unwrap();
        separated.editor_move_object(paternal, Vec3f::new(8.0, 0.0, 1.0)).unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert_eq!(replay.try_advance_tick().unwrap(), next_tick);
        assert_eq!(separated.try_advance_tick().unwrap(), next_tick);
        assert_eq!(world.organism_registry().iter().count(), 2);
        assert_eq!(world.object_snapshots(), before_objects);
        assert_eq!((world.next_entity_id, world.next_organism_id, world.next_spawn_sequence), before_identity);
        for id in [MATERNAL_ID, PATERNAL_ID] {
            let actual = world.organism_registry().get(id).unwrap();
            let control = separated.organism_registry().get(id).unwrap();
            assert_eq!(actual.biochemistry().tick, next_tick);
            assert_eq!(actual.biochemistry().reproduction.mating_opportunity, 0.0);
            assert!(!actual.biochemistry().reproduction.ready);
            // The distant control undergoes normal upkeep without birth.
            assert_eq!(actual.biochemistry().body.energy, control.biochemistry().body.energy);
            assert_eq!(actual.genome(), control.genome());
        }
        assert_eq!(world.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
        let serialized = serde_json::to_string(&world.save_state()).unwrap();
        let restored = HeadlessWorld::from_save_state(&serde_json::from_str(&serialized).unwrap()).unwrap();
        assert_eq!(restored.save_state(), world.save_state());
    }
}

pub(super) fn set_pair_sexes(world: &mut HeadlessWorld, first: crate::AppearanceSex, second: crate::AppearanceSex) {
    let mut pair = records(world);
    for (record, sex) in pair.iter_mut().zip([first, second]) {
        record.birth_appearance = (1..100)
            .map(|seed| crate::CreatureAppearanceGenome::founder_for_species(0, seed))
            .find(|look| look.sex() == sex);
    }
    world.replace_organism_registry_exact(pair).unwrap();
}

#[test]
fn managed_pairing_starts_one_pregnancy_and_does_not_require_the_father_at_delivery() {
    use crate::{Habitat, HabitatId, HabitatMode};
    let (mut world, _) = prepared_world(Vec3f::new(0.5, 0., 0.), COMPATIBILITY_FAMILY_ID);
    let id = HabitatId::new(2).unwrap();
    let mut habitats = HabitatAuthority::new(vec![
        Habitat::new(HabitatId::DEFAULT_WILD, "Wild", HabitatMode::Wild).unwrap(),
        Habitat::new(id, "Nursery", HabitatMode::Managed).unwrap(),
    ])
    .unwrap();
    for parent in [PATERNAL_ID, MATERNAL_ID] {
        habitats.register_creature(parent, id, Tick::ZERO).unwrap();
    }
    world.replace_habitat_authority(habitats).unwrap();
    let receipt = world
        .habitat_authority()
        .authorize_breeding(HabitatBreedingRequest {
            habitat_id: id,
            first_parent: PATERNAL_ID,
            second_parent: MATERNAL_ID,
            actor: HabitatActor::Player,
            kind: HabitatBreedingKind::Explicit,
            tick: world.tick(),
        })
        .unwrap();
    assert_eq!(world.begin_managed_pregnancy(receipt.clone()).unwrap(), MATERNAL_ID);
    assert!(world.begin_managed_pregnancy(receipt).is_err());
    assert_eq!(world.organism_registry().len(), 2);
    world.organism_registry.mark_dead(PATERNAL_ID, world.tick()).unwrap();
    for _ in 0..GESTATION_TICKS {
        world.try_advance_tick().unwrap();
    }
    assert_eq!(world.organism_registry().len(), 3);
    assert!(world.organism_registry.iter().all(|r| r.pregnancy().is_none()));
}

fn hold_gaze_bundle(organism: OrganismId, tick: Tick, seq: u64) -> MotorCommandBundle {
    let gaze = HeadlessWorldCommand::structured(organism, HeadlessActionIds::HOLD_GAZE, ActionKind::Look, None, None)
        .unwrap();
    MotorCommandBundle::new(
        organism,
        alife_core::ExperienceSequenceId::new(seq).unwrap(),
        tick,
        vec![alife_core::channel_command_for_action(MotorChannel::Orientation, &gaze).unwrap()],
    )
    .unwrap()
}

fn approach_and_push_bundle(
    organism: OrganismId,
    target: WorldEntityId,
    tick: Tick,
    seq: u64,
    push: bool,
) -> MotorCommandBundle {
    let approach = HeadlessWorldCommand::approach(organism, target).unwrap();
    let mut channels = vec![alife_core::channel_command_for_action(MotorChannel::Locomotion, &approach).unwrap()];
    if push {
        let play = HeadlessWorldCommand::push(organism, target).unwrap();
        channels.push(alife_core::channel_command_for_action(MotorChannel::Manipulation, &play).unwrap());
    }
    MotorCommandBundle::new(organism, alife_core::ExperienceSequenceId::new(seq).unwrap(), tick, channels).unwrap()
}

#[test]
fn mirrored_same_tick_approach_and_push_conceives_regardless_of_acting_order() {
    // Separation starts strictly outside HEADLESS_MATING_RADIUS (1.25) and
    // enters reach in one adult Approach step.
    let gap = Vec3f::new(HEADLESS_MATING_RADIUS + 0.015, 0.0, 0.0);
    for (swap_sexes, lower_id_approaches) in [(false, true), (false, false), (true, true), (true, false)] {
        let (mut world, next_tick) = prepared_world(gap, COMPATIBILITY_FAMILY_ID);
        let high_entity = world.agent_entity_id(PATERNAL_ID).unwrap();
        world.objects.get_mut(&high_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        if swap_sexes {
            set_pair_sexes(&mut world, Male, Female);
        }
        let mother_id = if swap_sexes { PATERNAL_ID } else { MATERNAL_ID };
        let father_id = if swap_sexes { MATERNAL_ID } else { PATERNAL_ID };
        let mut replay = world.clone();
        let mut no_push = world.clone();
        for (sim, push) in [(&mut world, true), (&mut replay, true), (&mut no_push, false)] {
            let tick = sim.tick();
            let low_entity = sim.agent_entity_id(MATERNAL_ID).unwrap();
            let high_entity = sim.agent_entity_id(PATERNAL_ID).unwrap();
            assert!(
                distance(sim.entity(low_entity).unwrap().position, sim.entity(high_entity).unwrap().position)
                    > HEADLESS_MATING_RADIUS
            );
            let (low_bundle, high_bundle) = if lower_id_approaches {
                (
                    approach_and_push_bundle(MATERNAL_ID, high_entity, tick, 1, push),
                    hold_gaze_bundle(PATERNAL_ID, tick, 2),
                )
            } else {
                (
                    hold_gaze_bundle(MATERNAL_ID, tick, 1),
                    approach_and_push_bundle(PATERNAL_ID, low_entity, tick, 2, push),
                )
            };
            // Always execute in canonical ascending OrganismId order, matching live/CPU ticks.
            let low_receipt = sim.apply_registered_motor_bundle(&low_bundle, low_entity).unwrap();
            let high_receipt = sim.apply_registered_motor_bundle(&high_bundle, high_entity).unwrap();
            assert!(low_receipt.succeeded);
            assert!(high_receipt.succeeded);
            if !lower_id_approaches {
                assert_eq!(low_receipt.biology_after.reproduction.mating_opportunity, 0.0);
                assert!(!low_receipt.biology_after.reproduction.ready);
            }
            assert!(
                distance(sim.entity(low_entity).unwrap().position, sim.entity(high_entity).unwrap().position)
                    <= HEADLESS_MATING_RADIUS
            );
            let low_before_advance = *sim.organism_registry().get(MATERNAL_ID).unwrap().biochemistry();
            assert_eq!(sim.try_advance_tick().unwrap(), next_tick);
            if !push {
                // Proximity alone must never conceive, and already-advanced biology must not step twice.
                assert!(sim.organism_registry().iter().all(|r| r.pregnancy().is_none()));
                let low_after = sim.organism_registry().get(MATERNAL_ID).unwrap().biochemistry();
                assert_eq!(low_after.tick, next_tick);
                assert_eq!(low_after.development, low_before_advance.development);
                assert_eq!(low_after.body, low_before_advance.body);
                assert_eq!(low_after.homeostasis, low_before_advance.homeostasis);
                assert_eq!(low_after.graph_state(), low_before_advance.graph_state());
                assert_eq!(low_after.biochemical_work(), low_before_advance.biochemical_work());
                assert_eq!(
                    low_after.reproduction.last_update_tick,
                    low_before_advance.reproduction.last_update_tick
                );
                assert!(low_after.reproduction.mating_opportunity >= 0.50);
                assert!(low_after.reproduction.ready);
            }
        }
        let pregnancy = world
            .organism_registry()
            .get(mother_id)
            .unwrap()
            .pregnancy()
            .unwrap_or_else(|| {
                panic!(
                    "expected conception for swap_sexes={swap_sexes} lower_id_approaches={lower_id_approaches}"
                )
            });
        assert_eq!(pregnancy.father, father_id);
        assert_eq!(pregnancy.conceived_at, next_tick);
        assert_eq!(pregnancy.due_at, Tick(next_tick.raw() + GESTATION_TICKS));
        assert!(world.organism_registry().get(father_id).unwrap().pregnancy().is_none());
        assert_eq!(world.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
    }
}

#[test]
fn same_tick_late_contact_preserves_barrier_puberty_energy_and_refractory_guards() {
    let gap = Vec3f::new(HEADLESS_MATING_RADIUS + 0.015, 0.0, 0.0);

    // 1. Solid barrier between partners blocks both contact and conception.
    {
        let (mut world, next_tick) = prepared_world(gap, COMPATIBILITY_FAMILY_ID);
        let high_entity = world.agent_entity_id(PATERNAL_ID).unwrap();
        world.objects.get_mut(&high_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        world.terrain = Some(terrain(vec![[0.55, -0.4, 0.75, 0.4, 0.0, 2.0]]));
        let tick = world.tick();
        let low_entity = world.agent_entity_id(MATERNAL_ID).unwrap();
        world.apply_registered_motor_bundle(&hold_gaze_bundle(MATERNAL_ID, tick, 1), low_entity).unwrap();
        world
            .apply_registered_motor_bundle(&approach_and_push_bundle(PATERNAL_ID, low_entity, tick, 2, true), high_entity)
            .unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert!(world.organism_registry().iter().all(|r| r.pregnancy().is_none()));
        assert_eq!(world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().reproduction.mating_opportunity, 0.0);
    }

    // 2. Puberty lock on lower-ID partner blocks opportunity and conception.
    {
        let (mut world, next_tick) = prepared_world_with_birth_ticks(gap, COMPATIBILITY_FAMILY_ID, Tick(0), Tick(0));
        let juvenile_tick = world.tick();
        // Make MATERNAL_ID a newborn at current tick (pre-puberty).
        let mut low = world.organism_registry().get(MATERNAL_ID).unwrap().clone();
        let entity = low.world_entity_id();
        let genome = low.genome().clone();
        let phenotype = low.phenotype().clone();
        let juvenile_bio = alife_core::BiochemistryState::new_with_age(&phenotype, juvenile_tick, Tick::ZERO).unwrap();
        low = WorldOrganismRecord::new(MATERNAL_ID, entity, genome, phenotype, juvenile_bio, juvenile_tick).unwrap();
        low.birth_appearance = world.organism_registry().get(MATERNAL_ID).unwrap().birth_appearance();
        world.replace_organism_record_exact(low).unwrap();
        assert!(!world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().development.puberty_reached);
        let high_entity = world.agent_entity_id(PATERNAL_ID).unwrap();
        world.objects.get_mut(&high_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        world.apply_registered_motor_bundle(&hold_gaze_bundle(MATERNAL_ID, juvenile_tick, 1), entity).unwrap();
        world
            .apply_registered_motor_bundle(
                &approach_and_push_bundle(PATERNAL_ID, entity, juvenile_tick, 2, true),
                high_entity,
            )
            .unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert!(world.organism_registry().iter().all(|r| r.pregnancy().is_none()));
        assert_eq!(world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().reproduction.mating_opportunity, 0.0);
        assert!(!world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().reproduction.ready);
    }

    // 3. Low energy on lower-ID partner prevents readiness and conception.
    {
        let (mut world, next_tick) = prepared_world(gap, COMPATIBILITY_FAMILY_ID);
        world
            .organism_registry
            .with_biology_mut(MATERNAL_ID, |bio| {
                bio.body.set_energy(0.20).map_err(crate::OrganismRegistryError::InvalidRecord)
            })
            .unwrap();
        let tick = world.tick();
        let low_entity = world.agent_entity_id(MATERNAL_ID).unwrap();
        let high_entity = world.agent_entity_id(PATERNAL_ID).unwrap();
        world.objects.get_mut(&high_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        world.apply_registered_motor_bundle(&hold_gaze_bundle(MATERNAL_ID, tick, 1), low_entity).unwrap();
        world
            .apply_registered_motor_bundle(&approach_and_push_bundle(PATERNAL_ID, low_entity, tick, 2, true), high_entity)
            .unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert!(world.organism_registry().iter().all(|r| r.pregnancy().is_none()));
        assert!(!world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().reproduction.ready);
    }

    // 4. Refractory / low reproductive_drive on lower-ID partner prevents conception.
    {
        let (mut world, next_tick) = prepared_world(gap, COMPATIBILITY_FAMILY_ID);
        let phenotype = world.organism_registry().get(MATERNAL_ID).unwrap().phenotype().clone();
        world
            .organism_registry
            .with_biology_mut(MATERNAL_ID, |bio| {
                bio.pay_egg_cost(&phenotype).map_err(crate::OrganismRegistryError::InvalidRecord)?;
                bio.apply_chemical_overrides(
                    &phenotype,
                    &alife_core::ChemicalOverrides { reproductive_drive: Some(0.0), ..Default::default() },
                )
                .map_err(crate::OrganismRegistryError::InvalidRecord)?;
                Ok(())
            })
            .unwrap();
        let tick = world.tick();
        let low_entity = world.agent_entity_id(MATERNAL_ID).unwrap();
        let high_entity = world.agent_entity_id(PATERNAL_ID).unwrap();
        world.objects.get_mut(&high_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        world.apply_registered_motor_bundle(&hold_gaze_bundle(MATERNAL_ID, tick, 1), low_entity).unwrap();
        world
            .apply_registered_motor_bundle(&approach_and_push_bundle(PATERNAL_ID, low_entity, tick, 2, true), high_entity)
            .unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert!(world.organism_registry().iter().all(|r| r.pregnancy().is_none()));
        assert!(!world.organism_registry().get(MATERNAL_ID).unwrap().biochemistry().reproduction.ready);
    }
}

fn two_pair_world(positions: [Vec3f; 4]) -> (HeadlessWorld, [OrganismId; 4], Tick) {
    let ids = [OrganismId(7), OrganismId(19), OrganismId(23), OrganismId(31)];
    let seeds = [0xE10_43A1_u64, 0xE10_43B3, 0xE10_43C5, 0xE10_43D7];
    let sexes = [Female, Male, Female, Male];
    let genomes: Vec<_> = seeds.into_iter().map(|s| founder(s, COMPATIBILITY_FAMILY_ID)).collect();
    let phenotypes: Vec<_> = genomes.iter().map(|g| g.express().unwrap()).collect();
    let reproduction_period = u64::from(alife_core::BiochemistryCadence::early_mammal().reproduction_ticks);
    let first_post_puberty_boundary =
        ((phenotypes[0].development.puberty_tick.raw() / reproduction_period) + 1) * reproduction_period;
    let current_tick = Tick(first_post_puberty_boundary - 1);
    let next_tick = Tick(first_post_puberty_boundary);
    let mut builder = HeadlessScenarioBuilder::new(43_009);
    for (idx, (id, pos)) in ids.into_iter().zip(positions).enumerate() {
        let label = format!("adult-{idx}");
        builder = builder.agent(&label, id, pos);
    }
    let mut world = builder.build().unwrap();
    world.tick = current_tick;
    let mut habitats = world.habitat_authority().clone();
    for (((idx, id), (genome, phenotype)), sex) in
        ids.into_iter().enumerate().zip(genomes.into_iter().zip(phenotypes)).zip(sexes)
    {
        let entity = world.entity_id(&format!("adult-{idx}")).unwrap();
        let mut bio = alife_core::BiochemistryState::new_with_age(&phenotype, current_tick, current_tick).unwrap();
        bio.homeostasis.drives.reproductive_drive = 1.0;
        bio.homeostasis.hormones.developmental_hormone = 1.0;
        let mut record = WorldOrganismRecord::new(id, entity, genome, phenotype, bio, Tick::ZERO).unwrap();
        record.birth_appearance = (1..100)
            .map(|seed| crate::CreatureAppearanceGenome::founder_for_species(0, seed))
            .find(|look| look.sex() == sex);
        world.register_organism_record(record).unwrap();
        habitats.register_creature(id, crate::habitat::HabitatId::DEFAULT_WILD, Tick::ZERO).unwrap();
    }
    world.replace_habitat_authority(habitats).unwrap();
    (world, ids, next_tick)
}

#[test]
fn two_independent_adult_pairs_conceive_in_same_tick_deterministically() {
    let positions = [
        Vec3f::new(0.0, 0.0, 0.0),
        Vec3f::new(0.5, 0.0, 0.0),
        Vec3f::new(10.0, 0.0, 0.0),
        Vec3f::new(10.5, 0.0, 0.0),
    ];
    let (mut world, [m1, p1, m2, p2], next_tick) = two_pair_world(positions);
    let mut replay = world.clone();
    for sim in [&mut world, &mut replay] {
        let p1_entity = sim.agent_entity_id(p1).unwrap();
        let p2_entity = sim.agent_entity_id(p2).unwrap();
        assert!(sim.apply_command(&HeadlessWorldCommand::push(m1, p1_entity).unwrap()).unwrap().execution.succeeded);
        assert!(sim.apply_command(&HeadlessWorldCommand::push(m2, p2_entity).unwrap()).unwrap().execution.succeeded);
        assert_eq!(sim.try_advance_tick().unwrap(), next_tick);
    }
    let preg1 = world.organism_registry().get(m1).unwrap().pregnancy().expect("pair 1 must conceive").clone();
    let preg2 = world.organism_registry().get(m2).unwrap().pregnancy().expect("pair 2 must conceive").clone();
    assert_eq!(preg1.father, p1);
    assert_eq!(preg2.father, p2);
    assert_eq!(preg1.conceived_at, next_tick);
    assert_eq!(preg2.conceived_at, next_tick);
    assert_eq!(preg1.due_at, Tick(next_tick.raw() + GESTATION_TICKS));
    assert_eq!(preg2.due_at, Tick(next_tick.raw() + GESTATION_TICKS));
    assert_ne!(preg1.genome.conception_seed, preg2.genome.conception_seed);
    assert_eq!(world.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
    for _ in 0..GESTATION_TICKS {
        world.try_advance_tick().unwrap();
        replay.try_advance_tick().unwrap();
    }
    assert_eq!(world.organism_registry().len(), 6);
    assert_eq!(world.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
}

#[test]
fn shared_parent_cannot_conceive_twice_in_same_tick() {
    // All four adults within contact reach; test shared mother and shared father non-overlap.
    let crowded = [
        Vec3f::new(0.0, 0.0, 0.0),
        Vec3f::new(0.4, 0.0, 0.0),
        Vec3f::new(0.0, 0.0, 0.4),
        Vec3f::new(0.4, 0.0, 0.4),
    ];

    // Shared mother: both P1 and P2 push M1 on the same tick.
    {
        let (mut world, [m1, p1, m2, p2], next_tick) = two_pair_world(crowded);
        let m1_entity = world.agent_entity_id(m1).unwrap();
        assert!(world.apply_command(&HeadlessWorldCommand::push(p1, m1_entity).unwrap()).unwrap().execution.succeeded);
        assert!(world.apply_command(&HeadlessWorldCommand::push(p2, m1_entity).unwrap()).unwrap().execution.succeeded);
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        let preg = world.organism_registry().get(m1).unwrap().pregnancy().expect("mother conceives once");
        assert_eq!(preg.father, p1);
        assert!(world.organism_registry().get(m2).unwrap().pregnancy().is_none());
    }

    // Shared father: both M1 and M2 push P1 on the same tick.
    {
        let (mut world, [m1, p1, m2, _p2], next_tick) = two_pair_world(crowded);
        let p1_entity = world.agent_entity_id(p1).unwrap();
        assert!(world.apply_command(&HeadlessWorldCommand::push(m1, p1_entity).unwrap()).unwrap().execution.succeeded);
        assert!(world.apply_command(&HeadlessWorldCommand::push(m2, p1_entity).unwrap()).unwrap().execution.succeeded);
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        let pregnancies: Vec<_> = world
            .organism_registry()
            .iter()
            .filter_map(|r| r.pregnancy().map(|p| (r.organism_id(), p.father)))
            .collect();
        assert_eq!(pregnancies, vec![(m1, p1)]);
    }
}

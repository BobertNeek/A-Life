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

fn hold_gaze_bundle(organism: OrganismId, tick: Tick, seq: u64) -> MotorCommandBundle {
    let gaze =
        HeadlessWorldCommand::structured(organism, HeadlessActionIds::HOLD_GAZE, ActionKind::Look, None, None).unwrap();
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
    let positions =
        [Vec3f::new(0.0, 0.0, 0.0), Vec3f::new(0.5, 0.0, 0.0), Vec3f::new(10.0, 0.0, 0.0), Vec3f::new(10.5, 0.0, 0.0)];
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


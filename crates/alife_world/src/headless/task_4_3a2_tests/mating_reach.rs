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
        world
            .editor_set_optical_opacity(rock, f32::from(kind))
            .unwrap();
        for id in [MATERNAL_ID, PATERNAL_ID] {
            assert!(
                !world.objects[&rock.raw()].blocks_position(world.agent_for(id).unwrap().position)
            );
        }
    } else if kind == 2 {
        world.terrain = Some(terrain(vec![[0.35, -0.2, 0.55, 0.2, 0.0, 2.0]]));
    } else {
        world.terrain = Some(terrain(vec![[4.0, 4.0, 6.0, 6.0, 0.0, 2.0]]));
        // Preserve #280's actual player-reachable solid-crossing fixture.
        for (id, position) in [
            (MATERNAL_ID, Vec3f::new(3.79, 0.0, 4.25)),
            (PATERNAL_ID, Vec3f::new(4.25, 0.0, 3.79)),
        ] {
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
        let before_identity = (
            world.next_entity_id,
            world.next_organism_id,
            world.next_spawn_sequence,
        );
        let mut replay = world.clone();
        let mut separated = world.clone();
        let paternal = separated.agent_entity_id(PATERNAL_ID).unwrap();
        separated
            .editor_move_object(paternal, Vec3f::new(8.0, 0.0, 1.0))
            .unwrap();
        assert_eq!(world.try_advance_tick().unwrap(), next_tick);
        assert_eq!(replay.try_advance_tick().unwrap(), next_tick);
        assert_eq!(separated.try_advance_tick().unwrap(), next_tick);
        assert_eq!(world.organism_registry().iter().count(), 2);
        assert_eq!(world.object_snapshots(), before_objects);
        assert_eq!(
            (
                world.next_entity_id,
                world.next_organism_id,
                world.next_spawn_sequence
            ),
            before_identity
        );
        for id in [MATERNAL_ID, PATERNAL_ID] {
            let actual = world.organism_registry().get(id).unwrap();
            let control = separated.organism_registry().get(id).unwrap();
            assert_eq!(actual.biochemistry().tick, next_tick);
            assert_eq!(actual.biochemistry().reproduction.mating_opportunity, 0.0);
            assert!(!actual.biochemistry().reproduction.ready);
            // The distant control undergoes normal upkeep without birth.
            assert_eq!(
                actual.biochemistry().body.energy,
                control.biochemistry().body.energy
            );
            assert_eq!(actual.genome(), control.genome());
        }
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            replay.canonical_signature_digest().unwrap()
        );
        let serialized = serde_json::to_string(&world.save_state()).unwrap();
        let restored =
            HeadlessWorld::from_save_state(&serde_json::from_str(&serialized).unwrap()).unwrap();
        assert_eq!(restored.save_state(), world.save_state());
    }
}

pub(super) fn set_pair_sexes(
    world: &mut HeadlessWorld,
    first: crate::AppearanceSex,
    second: crate::AppearanceSex,
) {
    let mut pair = records(world);
    for (record, sex) in pair.iter_mut().zip([first, second]) {
        record.birth_appearance = (1..100)
            .map(|seed| crate::CreatureAppearanceGenome::founder_for_species(0, seed))
            .find(|look| look.sex() == sex);
    }
    world.replace_organism_registry_exact(pair).unwrap();
}

#[test]
fn contact_requires_opposite_sexes_and_the_female_carries_regardless_of_push_direction() {
    for (first, second) in [(Female, Female), (Male, Male), (Male, Female)] {
        let (mut world, tick) = prepared_world(Vec3f::new(0.5, 0., 0.), COMPATIBILITY_FAMILY_ID);
        set_pair_sexes(&mut world, first, second);
        if first == second {
            for id in [MATERNAL_ID, PATERNAL_ID] {
                assert_eq!(world.mating_response(id, tick).unwrap(), 0.0);
            }
        }
        push_partner(&mut world);
        world.try_advance_tick().unwrap();
        assert!(world
            .organism_registry
            .get(MATERNAL_ID)
            .unwrap()
            .pregnancy()
            .is_none());
        let carrier = world.organism_registry.get(PATERNAL_ID).unwrap();
        if first == second {
            assert!(carrier.pregnancy().is_none());
        } else {
            let pregnancy = carrier.pregnancy().unwrap();
            assert_eq!(pregnancy.father, MATERNAL_ID);
            assert_eq!(pregnancy.genome.parent_genome_ids[0], carrier.genome().id);
            world
                .organism_registry
                .mark_dead(PATERNAL_ID, tick)
                .unwrap();
            assert!(world
                .organism_registry
                .get(PATERNAL_ID)
                .unwrap()
                .pregnancy()
                .is_none());
        }
    }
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
    assert_eq!(
        world.begin_managed_pregnancy(receipt.clone()).unwrap(),
        MATERNAL_ID
    );
    assert!(world.begin_managed_pregnancy(receipt).is_err());
    assert_eq!(world.organism_registry().len(), 2);
    world
        .organism_registry
        .mark_dead(PATERNAL_ID, world.tick())
        .unwrap();
    for _ in 0..GESTATION_TICKS {
        world.try_advance_tick().unwrap();
    }
    assert_eq!(world.organism_registry().len(), 3);
    assert!(world
        .organism_registry
        .iter()
        .all(|r| r.pregnancy().is_none()));
}

#[test]
fn nearby_adults_prime_each_others_drive_without_granting_contact() {
    let position = Vec3f::new(3.0, 0.0, 0.0);
    let (mut near, tick) = prepared_world_with_genes(
        position,
        COMPATIBILITY_FAMILY_ID,
        Tick::ZERO,
        Tick::ZERO,
        |genome| {
            // Use the Island's waking ATP recovery and reproductive half-life.
            for allele in [
                alife_core::AlleleSide::Maternal,
                alife_core::AlleleSide::Paternal,
            ] {
                genome.chemistry.graph = genome
                    .chemistry
                    .graph
                    .clone()
                    .with_waking_recovery(allele)
                    .unwrap();
            }
            genome.chemistry.graph.calibrate_founder_signals().unwrap();
        },
    );
    let mut same = near.clone();
    let (young, _) =
        prepared_world_with_birth_ticks(position, COMPATIBILITY_FAMILY_ID, Tick::ZERO, Tick(600));
    let mut blocked = near.clone();
    blocked.terrain = Some(terrain(vec![[1.0, -0.2, 1.5, 0.2, 0.0, 2.0]]));
    set_pair_sexes(&mut same, Female, Female);

    let drive = |w: &HeadlessWorld, id| {
        w.organism_registry
            .get(id)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .reproductive_drive
    };
    for id in [MATERNAL_ID, PATERNAL_ID] {
        for control in [&same, &young, &blocked] {
            assert_eq!(
                control
                    .mate_event_cached(id, tick, None)
                    .unwrap()
                    .mate_scent,
                0.0
            );
        }
        let event = near.mate_event_cached(id, tick, None).unwrap();
        assert!(event.mate_scent > 0.0);
        assert_eq!(event.mating_opportunity, 0.0);
    }
    for _ in 0..60 {
        near.try_advance_tick().unwrap();
        same.try_advance_tick().unwrap();
    }
    let mut separated = near.clone();
    separated
        .editor_move_object(
            separated.agent_entity_id(PATERNAL_ID).unwrap(),
            Vec3f::new(10.0, 0.0, 0.0),
        )
        .unwrap();
    for _ in 0..60 {
        separated.try_advance_tick().unwrap();
    }
    for id in [MATERNAL_ID, PATERNAL_ID] {
        assert!(
            near.organism_registry
                .get(id)
                .unwrap()
                .biochemistry()
                .homeostasis
                .drives
                .brain_atp
                >= 0.25
        );
        assert!(drive(&near, id) > drive(&same, id) + 0.1);
        assert!(drive(&separated, id) < drive(&near, id));
        let reproduction = near
            .organism_registry
            .get(id)
            .unwrap()
            .biochemistry()
            .reproduction;
        assert_eq!(reproduction.mating_opportunity, 0.0);
        assert!(!reproduction.ready);
    }
    assert_eq!(near.organism_registry.iter().count(), 2);
}

#[test]
fn adult_partner_odor_guides_beyond_sight_without_granting_contact() {
    fn sample(world: &mut HeadlessWorld) -> [f32; 2] {
        let tick = world.tick();
        let frame = world
            .perception_frame_draft(
                MATERNAL_ID,
                tick,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(tick),
            )
            .unwrap();
        let odor = frame.sensory().channels.smell_chemistry;
        [odor[6], odor[7]]
    }

    let left = Vec3f::new(0.0, 0.0, 12.0);
    let (mut world, next) = prepared_world(left, COMPATIBILITY_FAMILY_ID);
    let peer = world.agent_entity_id(PATERNAL_ID).unwrap();
    let event = world.mate_event_cached(MATERNAL_ID, next, None).unwrap();
    assert!(event.mate_scent > 0.0);
    assert_eq!(event.mating_opportunity, 0.0);
    let [near, far] = sample(&mut world);
    assert!(near > far && far > 0.0);
    world
        .editor_move_object(peer, Vec3f::new(0.0, 0.0, -12.0))
        .unwrap();
    assert_eq!(sample(&mut world), [far, near]);
    world
        .editor_move_object(peer, Vec3f::new(0.0, 0.0, MATE_SCENT_RADIUS + 1.0))
        .unwrap();
    assert_eq!(sample(&mut world), [0.0; 2]);

    for (a, b) in [(Tick::ZERO, Tick(600)), (Tick(600), Tick::ZERO)] {
        let (mut young, _) = prepared_world_with_birth_ticks(left, COMPATIBILITY_FAMILY_ID, a, b);
        assert_eq!(sample(&mut young), [0.0; 2]);
    }
}

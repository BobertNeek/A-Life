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

use super::*;
use crate::orchard::{OrchardGesture, OrchardReceipt};
use crate::persistence::{AssetManifest, CreatureSaveState, PortableSaveFile, RuntimeConfig};
use crate::{
    create_canonical_new_game, CanonicalNewGameConfig, FoodStage, PlayerInteractionV1, VoxelTileCoord, ISLAND_DAY_TICKS,
};
use alife_core::{Blake3Digest, BrainScaleTier, FoundationWeightAsset};
use ferracotta_core::CreatureBlueprint;
use std::sync::Arc;

mod studio_family;

fn island_game(seed: u64, founders: u16) -> crate::CanonicalNewGame {
    let config = CanonicalNewGameConfig::phase3(seed, founders).unwrap();
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut game = create_canonical_new_game(&config, &foundation).unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();
    game
}

#[test]
fn studio_rig_survives_firing_save_and_a_second_generation_without_genome_edits() {
    use crate::sanctuary::Building;
    use ferracotta_core::rig::{apply, Change, Primitive};

    let mut world = island_game(20261223, 4).world;
    let genome = world.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
    let habitat = world.habitats.membership(OrganismId(1)).unwrap().habitat_id;
    let mut at = world.building_position(Building::Kiln);
    at.x += 0.9;
    let mut form = CreatureBlueprint::preset_blank();
    for edit in [
        Change::New { shape: Primitive::Ball },
        Change::Add {
            name: "Fin".into(),
            parent: "Root".into(),
            position: [0.55, 0.78, 0.],
            grow: true,
            weld: true,
            radius: 0.1,
        },
        Change::Flex { bone: "Fin".into(), degrees: [0., 0., 30.] },
        Change::Finish {
            mask: ferracotta_core::rig::Mask::Bone("Fin".into()),
            vertex: None,
            radius: None,
            surface: Some(ferracotta_core::SurfaceTexture::Metal),
            rgb: Some([170, 105, 40]),
            strength: 1.,
        },
        Change::Key { name: "Sway".into(), time: 0.5 },
    ] {
        apply(&mut form, &edit).unwrap();
    }
    form.auto_generate_variants();
    let mut mate = form.clone();
    apply(&mut mate, &Change::Flex { bone: "Fin".into(), degrees: [0., 0., 80.] }).unwrap();
    mate.auto_generate_variants();
    world.dressing_mut().clay_forms.insert(2, Arc::new(mate));
    let ball = world.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
    assert!(world.reserve_clay_ball(Some(ball)));
    world.accept_clay_form(ball, form.clone()).unwrap();
    let child = OrganismId(world.next_organism_id);
    assert!(world.fire_clay_ball(ball).unwrap());
    assert_eq!(world.ready_island_egg_count(), 0);
    assert!(world.reserve_clay_ball(None));
    assert_eq!(world.ready_island_egg_count(), 1);
    world.hatch_island_eggs().unwrap();
    let bytes = serde_json::to_vec(&world.save_state()).unwrap();
    let mut world = HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(world.organism_registry.get(child).unwrap().genome(), &genome);
    assert_eq!(*world.dressing_mut().clay_forms[&child.raw()], form);
    let next = world.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
    world.inherit_clay_form(next, child, OrganismId(2));
    let ball = &world.dressing_mut().eggs[&next.raw()];
    assert_eq!(ball.genome, genome);
    let inherited = ball.form.as_deref().unwrap();
    inherited.validate().unwrap();
    for age in [inherited, &*inherited.variants.as_ref().unwrap().baby] {
        let rig = age.design.rig.as_deref().unwrap();
        assert_eq!(rig.bones[1].name, "Fin");
        assert!(rig.surfaces.contains(&Some(ferracotta_core::SurfaceTexture::Metal)));
        assert_eq!(rig.animations[0].name, "Sway");
        assert_eq!(rig.animations[0].keys[0].angles[1][2], 30.);
        assert_eq!(rig.bones[1].parent, Some(0));
        assert!(rig.bones[1].flex[2] > 30. && rig.bones[1].flex[2] < 80.);
        assert_eq!(rig.skin.len(), age.design.source.as_ref().unwrap().vertices.len());
    }

    // One parent grows a second, welded branch. The inherited surface must
    // stay whole, but the shared fin can still inherit its bend and pigment.
    let mut different = (*world.dressing_mut().clay_forms[&2]).clone();
    apply(
        &mut different,
        &Change::Add {
            name: "Spur".into(),
            parent: "Root".into(),
            position: [-0.71, 0.8, 0.],
            grow: true,
            weld: true,
            radius: 0.08,
        },
    )
    .unwrap();
    apply(
        &mut different,
        &Change::Finish {
            mask: ferracotta_core::rig::Mask::Bone("Fin".into()),
            vertex: None,
            radius: None,
            surface: Some(ferracotta_core::SurfaceTexture::Metal),
            rgb: Some([40, 170, 205]),
            strength: 1.,
        },
    )
    .unwrap();
    different.auto_generate_variants();
    apply(
        &mut different.variants.as_mut().unwrap().baby,
        &Change::Flex { bone: "Fin".into(), degrees: [0., 0., -60.] },
    )
    .unwrap();
    world.dressing_mut().clay_forms.insert(2, Arc::new(different.clone()));
    let crossed = world.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
    world.inherit_clay_form(crossed, child, OrganismId(2));
    let state = serde_json::to_vec(&world.save_state()).unwrap();
    let mut world = HeadlessWorld::from_save_state(&serde_json::from_slice(&state).unwrap()).unwrap();
    let egg = &world.dressing_mut().eggs[&crossed.raw()];
    assert_eq!(egg.genome, genome);
    let offspring = egg.form.as_deref().unwrap();
    offspring.validate().unwrap();
    let donor = if offspring.design.rig.as_ref().unwrap().bones.len() == 3 { &different } else { &form };
    let stages = offspring.variants.as_ref().unwrap();
    for (age, baby) in [
        (offspring, false),
        (&stages.baby, true),
        (&stages.elder, false),
        (&stages.pregnant, false),
        (&stages.male, false),
    ] {
        let rig = age.design.rig.as_ref().unwrap();
        let mesh = age.design.source.as_ref().unwrap();
        assert_eq!(rig.skin, donor.design.rig.as_ref().unwrap().skin);
        assert_eq!(mesh.triangles, donor.design.source.as_ref().unwrap().triangles);
        let z = rig.bones[1].flex[2];
        assert!(if baby { z > -60. && z < 30. } else { z > 30. && z < 80. });
        assert!(mesh
            .colors
            .iter()
            .zip(rig.skin.iter())
            .any(|(rgb, w)| w.influence(1) > 0.99 && rgb[0] > 40 && rgb[0] < 170));
        assert_eq!(rig.animations[0].name, "Sway");
    }
}

fn synced_creatures(world: &HeadlessWorld, creatures: &[CreatureSaveState]) -> Vec<CreatureSaveState> {
    creatures
        .iter()
        .filter_map(|creature| {
            let record = world.organism_registry().get(creature.organism_id)?;
            let mut copy = creature.clone();
            copy.mind.tick = record.biochemistry().tick;
            copy.mind.homeostasis = record.biochemistry().homeostasis;
            copy.development_tick = record.biochemistry().development.last_update_tick;
            Some(copy)
        })
        .collect()
}

fn portable_save(world: &HeadlessWorld, creatures: &[CreatureSaveState]) -> PortableSaveFile {
    PortableSaveFile::from_headless_world(
        "lifecycle-safety",
        world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        synced_creatures(world, creatures),
    )
    .unwrap()
}

fn roundtrip_portable(
    world: &HeadlessWorld,
    creatures: &[CreatureSaveState],
) -> Result<HeadlessWorld, crate::PersistenceError> {
    let save = portable_save(world, creatures);
    let json = serde_json::to_string(&save).unwrap();
    PortableSaveFile::from_json_str(&json)?.restore_headless_world()
}

fn dressing_state_mut(world: &mut HeadlessWorld) -> &mut IslandDressingState {
    world.island_life.as_mut().unwrap().dressing.as_mut().unwrap()
}

fn lethal_damage_event() -> BodyEventDelta {
    BodyEventDelta { damage: 1.0, ..BodyEventDelta::zero() }
}

fn kill_via_body_events(world: &mut HeadlessWorld, organism: OrganismId) {
    let events = BTreeMap::from([(organism.raw(), lethal_damage_event())]);
    for _ in 0..80 {
        world.try_advance_tick_with_body_events(&events).unwrap();
        if !world.organism_registry().get(organism).unwrap().lifecycle().is_alive() {
            return;
        }
    }
    panic!("organism {organism:?} did not reach terminal body failure");
}

fn find_unwalkable_site(world: &HeadlessWorld) -> Vec3f {
    let terrain = world.terrain().unwrap();
    let surface = terrain.surface();
    for x in (-280..=280).step_by(8) {
        for z in (-280..=280).step_by(8) {
            let (fx, fz) = (x as f32, z as f32);
            if let Some(y) = surface.height(fx, fz) {
                if !terrain.walkable(fx, fz) {
                    return Vec3f::new(fx, y, fz);
                }
            }
        }
    }
    panic!("expected unwalkable site on Island terrain");
}

#[test]
fn retire_dead_organism_cleans_island_body_and_refs_without_pending_care_and_restores() {
    let mut game = island_game(2026122201, 2);
    let world = &mut game.world;
    let first = OrganismId(1);
    let second = OrganismId(2);
    let mut bp1 = CreatureBlueprint::preset_biped();
    bp1.auto_generate_variants();
    let mut bp2 = CreatureBlueprint::preset_kilnivore();
    bp2.auto_generate_variants();
    world.seed_clay_forms(&[Arc::new(bp1), Arc::new(bp2)]);

    let pos1 = world.agent_for(first).unwrap().position;
    world.queue_player_interaction_v1(first, pos1, PlayerInteractionV1::Praise).unwrap();
    world.try_advance_tick().unwrap();
    assert!(world.last_player_care(first).is_some());
    assert!(world.last_player_familiarity(first).is_some());

    kill_via_body_events(world, first);
    assert!(world.island_dressing_state().unwrap().memorials.contains(&first.raw()));
    let memorial_entity = world.entity_id("memorial-1").unwrap();
    dressing_state_mut(world).wildlife[0].victim = Some(first);

    let birth_digest = Blake3Digest::from_bytes([0x11; 32]);
    let life_digest = Blake3Digest::from_bytes([0x22; 32]);
    world.link_birth_manifest(first, birth_digest).unwrap();
    world.link_life_manifest(first, life_digest).unwrap();

    let (final_record, final_body) = world.retire_dead_organism(first).unwrap();
    assert_eq!(final_record.archive().birth_manifest_digest(), Some(birth_digest));
    assert_eq!(final_record.archive().life_manifest_digest(), Some(life_digest));
    assert!(world.island_vitals(first).is_none());
    assert!(world.island_vitals(second).is_some());
    assert!(world.last_player_care(first).is_none());
    assert!(world.last_player_familiarity(first).is_none());
    assert!(!world.island_dressing_state().unwrap().clay_forms.contains_key(&first.raw()));
    assert!(world.island_dressing_state().unwrap().clay_forms.contains_key(&second.raw()));
    assert!(world.island_dressing_state().unwrap().wildlife.iter().all(|a| a.victim != Some(first)));
    assert!(world.island_dressing_state().unwrap().memorials.contains(&first.raw()));
    assert!(world.entity(memorial_entity).is_some());

    let restored = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
    assert_eq!(restored.save_state().next_organism_id, 3);
    assert!(restored.island_dressing_state().unwrap().memorials.contains(&first.raw()));
    let memorial = &restored.island_dressing_state().unwrap().memorial_archives[&first.raw()];
    assert_eq!(memorial.name, final_body.label);
    assert_eq!(Some(memorial.death_tick), final_record.lifecycle().death_tick());
    assert_eq!(memorial.life_manifest_digest, life_digest);

    // A pre-link save retains its original stones and does not invent a life.
    let mut legacy = restored.clone();
    legacy.dressing_mut().memorial_archives.clear();
    let old = roundtrip_portable(&legacy, &game.creatures).unwrap();
    assert!(old.island_dressing_state().unwrap().memorial_archives.is_empty());
    assert!(old.island_dressing_state().unwrap().memorials.contains(&first.raw()));
    let mut invalid = restored.clone();
    invalid.dressing_mut().memorial_archives.get_mut(&first.raw()).unwrap().death_tick = Tick(world.tick().raw() + 1);
    assert!(HeadlessWorld::from_save_state(&invalid.save_state()).is_err());
    assert!(restored.entity(memorial_entity).is_some());
    assert!(restored.organism_registry().get(second).is_some());
}

#[test]
fn death_and_retirement_with_pending_care_and_player_hold_restore_cleanly() {
    let mut game = island_game(2026122202, 2);
    let world = &mut game.world;
    let first = OrganismId(1);
    let entity1 = world.organism_registry().get(first).unwrap().world_entity_id();

    let lethal = BTreeMap::from([(first.raw(), lethal_damage_event())]);
    loop {
        let bio = world.organism_registry().get(first).unwrap().biochemistry();
        if bio.body.health <= 0.03 {
            break;
        }
        world.try_advance_tick_with_body_events(&lethal).unwrap();
        assert!(world.organism_registry().get(first).unwrap().lifecycle().is_alive());
    }

    let pos1 = world.entity(entity1).unwrap().position;
    let hazard = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "lethal-bramble-test".to_string(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position: pos1,
            radius: 0.6,
            nutrition: 0.0,
            hazard_pain: 1.0,
            token_id: None,
        })
        .unwrap();
    assert!(world.entity(hazard).is_some());

    let mut reached_terminal_before_tick = false;
    for _ in 0..120 {
        let command = ChannelCommand::new(
            MotorChannel::Posture,
            ActionKind::Idle.canonical_id(),
            None,
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            alife_core::DurationTicks::new(1),
            0.0,
            Confidence::new(0.9).unwrap(),
            0,
        )
        .unwrap();
        let bundle = MotorCommandBundle::new(
            first,
            alife_core::ExperienceSequenceId::new(world.tick().raw() + 1).unwrap(),
            world.tick(),
            vec![command],
        )
        .unwrap();
        world.apply_registered_motor_bundle(&bundle, entity1).unwrap();
        let body = world.organism_registry().get(first).unwrap().biochemistry().body;
        if PassiveBodyUpkeepPolicy::body_has_failed(&body) {
            reached_terminal_before_tick = true;
            break;
        }
        world.try_advance_tick().unwrap();
    }
    assert!(reached_terminal_before_tick);
    assert!(world.organism_registry().get(first).unwrap().lifecycle().is_alive());

    let current_pos = world.entity(entity1).unwrap().position;
    world.queue_player_interaction_v1(first, current_pos, PlayerInteractionV1::Praise).unwrap();
    assert!(world.pending_player_care.contains_key(&first.raw()));
    world.begin_player_hold(entity1).unwrap();
    assert_eq!(world.player_held_object(), Some(entity1));

    world.try_advance_tick().unwrap();
    assert!(!world.organism_registry().get(first).unwrap().lifecycle().is_alive());
    assert!(!world.pending_player_care.contains_key(&first.raw()));
    assert_eq!(world.player_held_object(), None);

    let before_retire = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(before_retire.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());

    world.link_birth_manifest(first, Blake3Digest::from_bytes([0x33; 32])).unwrap();
    world.link_life_manifest(first, Blake3Digest::from_bytes([0x44; 32])).unwrap();
    world.retire_dead_organism(first).unwrap();

    let after_retire = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(after_retire.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
}

#[test]
fn death_in_hand_over_finished_masonry_preserves_archive_and_resume() {
    let mut game = island_game(20261209, 4);
    let world = &mut game.world;
    let (resident, body) = world.organism_entity_ids()[0];
    let village = world.village_snapshot();
    let (&id, pavilion) = village.pieces.iter().find(|(_, p)| p.kind == "hearth_pavilion").unwrap();
    let [x, z] = pavilion.hearth();
    world.shape_island(Shape::Remove(id)).unwrap();
    world.shape_island(Shape::Place(pavilion.clone(), None)).unwrap();
    world.begin_player_hold(body).unwrap();
    let raised = world.move_player_hold(Vec3f::new(x, 0., z)).unwrap();
    world.advance_shaping(Village::duration(pavilion), None, None).unwrap();
    assert!(matches!(world.release_player_hold(), Err(ScaffoldContractError::InvalidActionDecision)));
    assert_eq!(world.player_held_object(), Some(body));
    assert_eq!(world.entity(body).unwrap().position, raised);

    kill_via_body_events(world, resident);
    let ground = Vec3f::new(x, world.terrain().unwrap().surface().height(x, z).unwrap(), z);
    assert_eq!(world.player_held_object(), None);
    assert_eq!(world.entity(body).unwrap().position, ground);
    let mut pending = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(pending.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
    assert!(pending.retire_dead_organism(resident).is_err());

    let life = Blake3Digest::from_bytes([0x55; 32]);
    pending.link_birth_manifest(resident, Blake3Digest::from_bytes([0x66; 32])).unwrap();
    pending.link_life_manifest(resident, life).unwrap();
    pending.retire_dead_organism(resident).unwrap();
    let mut restored = roundtrip_portable(&pending, &game.creatures).unwrap();
    assert_eq!(restored.canonical_signature_digest().unwrap(), pending.canonical_signature_digest().unwrap());
    assert!(restored.entity(body).is_none());
    assert_eq!(restored.player_held_object(), None);
    let memorial = &restored.island_dressing_state().unwrap().memorial_archives[&resident.raw()];
    assert_eq!(memorial.life_manifest_digest, life);
    restored.try_advance_tick().unwrap();
}

#[test]
fn kin_scent_history_survives_pregnancy_egg_and_hatch_after_resume() {
    use alife_core::{ContinuousLocus, KinScentLoci, KIN_SCENT_CHANNELS};

    // A small headless fixture forces a change on both sides of every channel.
    let mut game = island_game(21419, 2);
    let world = &mut game.world;
    for (creature, value) in game.creatures.iter_mut().zip([0.25, 0.75]) {
        let original = world.organism_registry().get(creature.organism_id).unwrap();
        let mut genome = original.genome().clone();
        genome.kin_scent = Some(KinScentLoci::homozygous([value; KIN_SCENT_CHANNELS]).unwrap());
        genome.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        creature.weights.genetic_fixed_digest =
            crate::PortableAssetDigest::for_bytes(&serde_json::to_vec(&genome).unwrap()).0;
        let phenotype = genome.express().unwrap();
        let mut record = WorldOrganismRecord::newborn(
            creature.organism_id,
            original.world_entity_id(),
            genome,
            phenotype,
            Tick::ZERO,
        )
        .unwrap();
        record.birth_appearance = original.birth_appearance();
        world.replace_organism_record_exact(record).unwrap();
    }
    let (a, b) = (game.creatures[0].organism_id, game.creatures[1].organism_id);
    assert!(world.breeding_pair(a, b).is_none());
    world.start_with_adult_founders().unwrap();
    let (mother, father) = world.breeding_pair(a, b).unwrap();

    let mut control = world.clone();
    control.disable_island_offspring_mutations().unwrap();
    control.conceive(mother, father).unwrap();
    let inherited = &control.organism_registry().get(mother).unwrap().pregnancy().unwrap().genome;
    assert!(inherited.provenance.mutations.is_empty());

    world.conceive(mother, father).unwrap();
    let pregnancy = world.organism_registry().get(mother).unwrap().pregnancy().unwrap();
    let due_at = pregnancy.due_at;
    let genome = pregnancy.genome.clone();
    assert_eq!(genome.parent_genome_ids, inherited.parent_genome_ids);
    assert_eq!(genome.conception_seed, inherited.conception_seed);
    assert_eq!(genome.provenance.kin_scent_mutations().count(), 2 * KIN_SCENT_CHANNELS);
    assert_ne!(genome.kin_scent, inherited.kin_scent);

    let mut resumed = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(resumed.organism_registry().get(mother).unwrap().pregnancy().unwrap().genome, genome);
    while world.tick() < due_at {
        world.try_advance_tick().unwrap();
        resumed.try_advance_tick().unwrap();
    }
    let egg = resumed.island_dressing_state().unwrap().eggs.values().next().unwrap();
    assert_eq!(&egg.genome, genome.as_ref());
    let hatch_at = egg.hatch_at;
    resumed = roundtrip_portable(&resumed, &game.creatures).unwrap();
    let newborn = OrganismId(world.next_organism_id);
    while world.tick() < hatch_at {
        world.try_advance_tick().unwrap();
        resumed.try_advance_tick().unwrap();
    }
    let child = resumed.organism_registry().get(newborn).unwrap();
    assert_eq!(child.genome(), genome.as_ref());
    assert_eq!(child.phenotype().genetic_provenance, genome.provenance);
    assert_eq!(child.biochemistry().homeostasis.drives.reproductive_drive, 0.0);
    assert_eq!(resumed.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
}

#[test]
fn retire_dead_father_preserves_clay_form_for_pregnant_mother_until_delivery() {
    let mut game = island_game(2026122206, 4);
    let world = &mut game.world;
    let (mother, father) = {
        let mut female = None;
        let mut male = None;
        for record in world.organism_registry().iter() {
            match record.birth_appearance().map(|a| a.sex()) {
                Some(crate::AppearanceSex::Female) if female.is_none() => female = Some(record.organism_id()),
                Some(crate::AppearanceSex::Male) if male.is_none() => male = Some(record.organism_id()),
                _ => {}
            }
        }
        (female.expect("female founder"), male.expect("male founder"))
    };

    // Mature all founders to adult age at the same world tick so conception is valid.
    let adult_tick = Tick::new(
        world
            .organism_registry()
            .iter()
            .map(|r| u64::from(r.phenotype().development.maturation_duration_ticks) + 1)
            .max()
            .unwrap(),
    );
    let mut snapshot = world.save_state();
    for record in snapshot.organism_records.as_mut().unwrap() {
        let phenotype = record.phenotype().clone();
        let biology = BiochemistryState::new_with_age(&phenotype, adult_tick, adult_tick).unwrap();
        let mut updated = WorldOrganismRecord::new(
            record.organism_id(),
            record.world_entity_id(),
            record.genome().clone(),
            phenotype,
            biology,
            Tick::ZERO,
        )
        .unwrap();
        updated.birth_appearance = record.birth_appearance();
        *record = updated;
    }
    snapshot.tick = adult_tick;
    if let Some(climate) = snapshot.island_climate {
        snapshot.island_climate = Some(crate::IslandClimate::at(world.seed(), adult_tick, climate.start_offset));
    }
    *world = HeadlessWorld::from_save_state(&snapshot).unwrap();

    let mut mom_bp = CreatureBlueprint::preset_biped();
    mom_bp.auto_generate_variants();
    let mut dad_bp = CreatureBlueprint::preset_kilnivore();
    dad_bp.auto_generate_variants();
    dressing_state_mut(world).clay_forms.insert(mother.raw(), Arc::new(mom_bp.clone()));
    dressing_state_mut(world).clay_forms.insert(father.raw(), Arc::new(dad_bp));

    world.conceive(mother, father).unwrap();
    let due_at = world.organism_registry().get(mother).unwrap().pregnancy().unwrap().due_at;

    kill_via_body_events(world, father);
    world.link_birth_manifest(father, Blake3Digest::from_bytes([0x77; 32])).unwrap();
    world.link_life_manifest(father, Blake3Digest::from_bytes([0x88; 32])).unwrap();
    world.retire_dead_organism(father).unwrap();

    // Father's clay form must stay available while mother is still pregnant.
    assert!(world.island_dressing_state().unwrap().clay_forms.contains_key(&father.raw()));
    let mut restored = roundtrip_portable(world, &game.creatures).unwrap();

    // Advance to delivery tick and verify blended clay form differs from mother-only fallback,
    // and father's clay form is pruned once no remaining pregnancy references him.
    while restored.tick() < due_at {
        restored.try_advance_tick().unwrap();
    }
    assert_eq!(restored.island_dressing_state().unwrap().eggs.len(), 1);
    let egg = restored.island_dressing_state().unwrap().eggs.values().next().unwrap();
    assert!(egg.form.is_some());
    assert_ne!(egg.form.as_deref(), Some(&mom_bp));
    assert!(!restored.island_dressing_state().unwrap().clay_forms.contains_key(&father.raw()));
}

#[test]
fn preexisting_save_with_proven_retired_orphans_restores_while_corrupt_entries_still_fail() {
    let mut game = island_game(2026122203, 2);
    let world = &mut game.world;
    let first = OrganismId(1);
    let vitals_snapshot = world.island_vitals(first).unwrap();
    kill_via_body_events(world, first);
    world.link_birth_manifest(first, Blake3Digest::from_bytes([0x55; 32])).unwrap();
    world.link_life_manifest(first, Blake3Digest::from_bytes([0x66; 32])).unwrap();
    world.retire_dead_organism(first).unwrap();

    let mut save = portable_save(world, &game.creatures);
    save.world.island_life.as_mut().unwrap().bodies.insert(first.raw(), vitals_snapshot);
    save.world.pending_player_care.insert(first.raw(), BodyEventDelta { player_reward: 1.0, ..BodyEventDelta::zero() });
    save.world.island_life.as_mut().unwrap().dressing.as_mut().unwrap().wildlife[0].victim = Some(first);

    let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert!(restored.island_vitals(first).is_none());
    assert!(!restored.pending_player_care.contains_key(&first.raw()));
    assert!(restored.island_dressing_state().unwrap().wildlife.iter().all(|a| a.victim != Some(first)));

    // Unrelated/corrupt validation must stay strict:
    let mut bad_body_id = save.clone();
    bad_body_id.world.island_life.as_mut().unwrap().bodies.insert(999, vitals_snapshot);
    assert!(bad_body_id.restore_headless_world().is_err());

    let mut bad_vitals = save.clone();
    let mut corrupt = vitals_snapshot;
    corrupt.warmth = 2.0;
    bad_vitals.world.island_life.as_mut().unwrap().bodies.insert(first.raw(), corrupt);
    assert!(bad_vitals.restore_headless_world().is_err());

    let mut bad_care_damage = save.clone();
    bad_care_damage
        .world
        .pending_player_care
        .insert(first.raw(), BodyEventDelta { damage: 0.5, ..BodyEventDelta::zero() });
    assert!(bad_care_damage.restore_headless_world().is_err());

    let mut bad_care_id = save.clone();
    bad_care_id.world.pending_player_care.insert(999, BodyEventDelta { player_reward: 1.0, ..BodyEventDelta::zero() });
    assert!(bad_care_id.restore_headless_world().is_err());
}

#[test]
fn unwalkable_and_carried_eggs_wait_safely_and_hatch_once_on_walkable_ground_with_rollback_guard() {
    let mut game = island_game(2026122204, 1);
    let world = &mut game.world;
    let founder = OrganismId(1);
    let genome = world.organism_registry().get(founder).unwrap().genome().clone();
    let appearance = world.organism_registry().get(founder).unwrap().birth_appearance();
    let habitat = world.habitat_authority().membership(founder).unwrap().habitat_id;
    let walkable_site = world.agent_for(founder).unwrap().position;
    let unwalkable_site = find_unwalkable_site(world);

    let egg = world.lay_island_egg(walkable_site, habitat, genome.clone(), appearance, 0.25).unwrap();
    assert!(!world.tick_needs_rollback_guard());
    assert_eq!(world.ready_island_egg_count(), 0);

    world.editor_move_object(egg, unwalkable_site).unwrap();
    dressing_state_mut(world).eggs.get_mut(&egg.raw()).unwrap().hatch_at = Tick::new(1);

    assert_eq!(world.ready_island_egg_count(), 0);
    assert!(!world.tick_needs_rollback_guard());
    let next_org_before = world.next_organism_id;
    world.try_advance_tick().unwrap();
    assert_eq!(world.tick(), Tick::new(1));
    assert_eq!(world.next_organism_id, next_org_before);
    assert!(world.island_dressing_state().unwrap().eggs.contains_key(&egg.raw()));
    assert_eq!(world.organism_registry().len(), 1);

    let mut restored = roundtrip_portable(world, &game.creatures).unwrap();
    assert_eq!(restored.ready_island_egg_count(), 0);
    assert_eq!(restored.island_dressing_state().unwrap().eggs[&egg.raw()].genome, genome);

    // An egg stranded on unsafe ground by an earlier save can still be picked up
    // and rescued to walkable ground by the player's hand, without allowing drops on unsafe ground.
    restored.begin_player_hold(egg).unwrap();
    assert!(restored.move_player_hold(unwalkable_site).is_err());
    restored.move_player_hold(walkable_site).unwrap();
    assert_eq!(restored.ready_island_egg_count(), 0);
    assert!(!restored.tick_needs_rollback_guard());
    restored.try_advance_tick().unwrap();
    assert!(restored.island_dressing_state().unwrap().eggs.contains_key(&egg.raw()));
    assert_eq!(restored.organism_registry().len(), 1);

    restored.release_player_hold().unwrap();
    // Carried by an organism also preserves the egg without stalling ticks.
    let grab =
        HeadlessWorldCommand::structured(founder, HeadlessActionIds::GRAB, ActionKind::Hold, Some(egg), None).unwrap();
    assert!(restored.apply_command(&grab).unwrap().execution.succeeded);
    assert_eq!(restored.entity(egg).unwrap().carried_by, Some(founder));
    assert_eq!(restored.ready_island_egg_count(), 0);
    assert!(!restored.tick_needs_rollback_guard());
    restored.try_advance_tick().unwrap();
    assert!(restored.island_dressing_state().unwrap().eggs.contains_key(&egg.raw()));
    assert_eq!(restored.organism_registry().len(), 1);
    // Same-target Grab releases the carried egg onto walkable ground.
    assert!(restored.apply_command(&grab).unwrap().execution.succeeded);
    assert_eq!(restored.entity(egg).unwrap().carried_by, None);

    restored.set_island_hatch_limit(1);
    assert_eq!(restored.ready_island_egg_count(), 1);
    assert!(!restored.tick_needs_rollback_guard());
    restored.try_advance_tick().unwrap();
    assert!(restored.island_dressing_state().unwrap().eggs.contains_key(&egg.raw()));

    restored.set_island_hatch_limit(4);
    assert!(restored.tick_needs_rollback_guard());

    let mut rollback_world = restored.clone();
    dressing_state_mut(&mut rollback_world).eggs.get_mut(&egg.raw()).unwrap().habitat =
        crate::HabitatId::new(999).unwrap();
    let before_fail = rollback_world.save_state();
    assert!(rollback_world.try_advance_tick().is_err());
    assert_eq!(rollback_world.save_state(), before_fail);

    let expected_child = OrganismId(restored.next_organism_id);
    restored.try_advance_tick().unwrap();
    assert!(!restored.island_dressing_state().unwrap().eggs.contains_key(&egg.raw()));
    assert!(restored.entity(egg).is_none());
    assert_eq!(restored.organism_registry().len(), 2);
    let child = restored.organism_registry().get(expected_child).unwrap();
    assert_eq!(child.genome(), &genome);
    assert_eq!(child.birth_appearance(), appearance);

    restored.try_advance_tick().unwrap();
    assert_eq!(restored.organism_registry().len(), 2);
}

#[test]
fn composted_orchard_fruit_removal_clears_bed_refs_and_unlocks_planter() {
    let mut game = island_game(2026122205, 1);
    let world = &mut game.world;
    let founder_entity = world.organism_entity_ids()[0].1;
    let tile = VoxelTileCoord::new(101, 187);

    let mut fruit = None;
    for _ in 0..500 {
        if world.orchard_gesture(tile) == Some(OrchardGesture::Pick) {
            if let OrchardReceipt::Picked(id) = world.tend_orchard(tile).unwrap() {
                fruit = Some(id);
                break;
            }
        }
        world.tick = Tick::new(world.tick.raw() + 1);
    }
    let fruit = fruit.expect("starter orchard bed should become ripe");
    let born = world.tick().raw();
    let bed_idx = world.ecology.orchard_beds.binary_search_by_key(&tile, |b| b.tile).unwrap();
    assert_eq!(world.ecology.orchard_beds[bed_idx].last_fruit, Some(fruit));

    world.editor_move_object(founder_entity, Vec3f::new(tile.x as f32 + 0.5, 0.0, tile.z as f32 + 0.5)).unwrap();
    let offer_tile = VoxelTileCoord::new(tile.x + 1, tile.z);
    let offered_id = world.offer_orchard_fruit(founder_entity, offer_tile).unwrap();
    assert_eq!(offered_id, fruit);
    assert!(world.ecology.orchard_beds[bed_idx].offered);

    let fresh_ticks = world.island_food(fruit).unwrap().variety.recipe().fresh_ticks;
    for tick in [born + fresh_ticks * 3 / 4, born + fresh_ticks, born + fresh_ticks + ISLAND_DAY_TICKS / 2] {
        world.tick = Tick::new(tick);
        world.advance_island_climate();
        world.advance_island_food().unwrap();
    }
    assert_eq!(world.island_food(fruit).unwrap().stage, FoodStage::Composted);

    world.tick = Tick::new(born + fresh_ticks + ISLAND_DAY_TICKS);
    world.advance_island_climate();
    world.advance_island_food().unwrap();
    assert!(world.entity(fruit).is_none());

    let bed = world.ecology.orchard_beds[bed_idx];
    assert_eq!(bed.last_fruit, None);
    assert!(!bed.offered);
    assert!(world.orchard_crop_clears_planter(bed, tile));

    // Also verify an unripe planter is immediately movable after its harvested fruit is removed.
    let mut unripe = world.clone();
    let fresh_fruit = match unripe.tend_orchard(tile).unwrap() {
        OrchardReceipt::Picked(id) => id,
        other => panic!("expected Picked, got {other:?}"),
    };
    assert_eq!(unripe.ecology.orchard_beds[bed_idx].last_fruit, Some(fresh_fruit));
    #[cfg(feature = "qualia-village-review")]
    assert_eq!(unripe.movable_orchard_planter(tile), None);
    unripe.editor_remove_object(fresh_fruit).unwrap();
    let cleared_bed = unripe.ecology.orchard_beds[bed_idx];
    assert_eq!(cleared_bed.last_fruit, None);
    assert!(!cleared_bed.offered);
    assert!(unripe.orchard_crop_clears_planter(cleared_bed, tile));
    #[cfg(feature = "qualia-village-review")]
    assert_eq!(unripe.movable_orchard_planter(tile), Some(cleared_bed));

    let mut legacy = world.save_state();
    legacy.ecology.orchard_beds[bed_idx].last_fruit = Some(fruit);
    legacy.ecology.orchard_beds[bed_idx].offered = true;
    let restored = HeadlessWorld::from_save_state(&legacy).unwrap();
    let restored_bed = restored.ecology.orchard_beds[bed_idx];
    assert_eq!(restored_bed.last_fruit, None);
    assert!(!restored_bed.offered);
    assert!(restored.orchard_crop_clears_planter(restored_bed, tile));
}

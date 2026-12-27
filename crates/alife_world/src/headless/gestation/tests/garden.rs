//! Test-only Garden shared by the genetics regression and the hardware replay.
//! Both exercise the public pairing and delivery paths with the same parents.
use super::world::{
    create_canonical_new_game_with_n2048_germline_and_breeds, CanonicalNewGame, CanonicalNewGameConfig,
    FoundingBreedPlan, Habitat, HabitatActor, HabitatAuthority, HabitatBreedingKind, HabitatBreedingRequest, HabitatId,
    HabitatMode, HeadlessWorld, Pregnancy, WorldOrganismRecord, GESTATION_TICKS,
};
use alife_core::{BrainScaleTier, ChromosomeKind, CreatureGenome, MutationRecord, OrganismId, SensorProfile, Tick};

pub(super) const CHILD: OrganismId = OrganismId(5);

pub(super) fn founders() -> CanonicalNewGame {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/standard-n2048-r86");
    let asset = |name| std::fs::read(path.join(name)).unwrap();
    let inputs = serde_json::from_slice(&asset("compiler-inputs.json")).unwrap();
    let donor = serde_json::from_slice(&asset("donor-genome.json")).unwrap();
    let wiring = serde_json::from_slice(&asset("inherited-wiring.json")).unwrap();
    let mut config = CanonicalNewGameConfig::phase3(53047, 4).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    create_canonical_new_game_with_n2048_germline_and_breeds(
        &config,
        &inputs,
        Some(&donor),
        Some(&wiring),
        FoundingBreedPlan::RivalLineages,
        false,
    )
    .unwrap()
}

pub(super) fn advance(world: &mut HeadlessWorld, ticks: u64) {
    for _ in 0..ticks {
        world.try_advance_tick().unwrap();
    }
}

fn narrow(g: &mut CreatureGenome) {
    let c = &mut g.brain.construction;
    for rates in [&mut c.maternal_learning, &mut c.paternal_learning] {
        let mut wire = serde_json::to_value(*rates).unwrap();
        wire["fast_min"] = serde_json::json!(-0.001);
        *rates = serde_json::from_value(wire).unwrap();
    }
}

fn conceive(world: &mut HeadlessWorld) -> Pregnancy {
    // Use the public managed wrapper for the one explicit pairing. Restore
    // the original Garden membership before advancing a single world tick.
    let original = world.habitat_authority().clone();
    let nursery = HabitatId::new(2).unwrap();
    let mut habitats = HabitatAuthority::new(vec![
        Habitat::new(HabitatId::DEFAULT_WILD, "Wild", HabitatMode::Wild).unwrap(),
        Habitat::new(nursery, "Nursery", HabitatMode::Managed).unwrap(),
    ])
    .unwrap();
    for record in world.organism_registry().iter() {
        habitats.register_creature(record.organism_id(), nursery, world.tick()).unwrap();
    }
    world.replace_habitat_authority(habitats).unwrap();
    let receipt = world
        .habitat_authority()
        .authorize_breeding(HabitatBreedingRequest {
            habitat_id: nursery,
            first_parent: OrganismId(1),
            second_parent: OrganismId(2),
            actor: HabitatActor::Player,
            kind: HabitatBreedingKind::Explicit,
            tick: world.tick(),
        })
        .unwrap();
    let mother = world.begin_managed_pregnancy(receipt).unwrap();
    world.replace_habitat_authority(original).unwrap();
    world.organism_registry().get(mother).unwrap().pregnancy().unwrap().clone()
}

pub(super) fn birth_pair() -> (HeadlessWorld, HeadlessWorld, Pregnancy) {
    let mut world = founders().world;
    // Sensitize only the two parents. Leave normal mutation, the founder
    // asset and all other settings alone. Neither newborn is ever edited.
    for id in [OrganismId(1), OrganismId(2)] {
        let old = world.organism_registry().get(id).unwrap();
        let mut g = old.genome().clone();
        narrow(&mut g);
        let g = g.bind_newborn_foundation().unwrap();
        let phenotype = g.express().unwrap();
        let parent = WorldOrganismRecord::newborn(id, old.world_entity_id(), g, phenotype, Tick::ZERO)
            .unwrap()
            .with_missing_birth_appearance(old.birth_appearance().unwrap());
        world.replace_organism_record_exact(parent).unwrap();
    }
    let mut treatment = world.clone();
    treatment.enable_guided_evolution_for_new_game().unwrap();
    for w in [&mut world, &mut treatment] {
        w.start_with_adult_founders().unwrap();
        advance(w, 68);
    }
    let original = conceive(&mut world);
    assert!(conceive(&mut treatment) == original);
    for w in [&mut world, &mut treatment] {
        advance(w, GESTATION_TICKS);
        assert_eq!(w.tick(), original.due_at);
        assert_eq!(w.organism_registry().get(CHILD).unwrap().birth_tick(), w.tick());
    }
    assert!(world.guided_evolution_stats().is_none());
    let stats = treatment.guided_evolution_stats().unwrap();
    assert_eq!((stats.restored_circuits, stats.restored_alleles, stats.inconclusive_checks), (1, 1, 0));
    let control = world.organism_registry().get(CHILD).unwrap();
    let repaired = treatment.organism_registry().get(CHILD).unwrap();
    assert_eq!(control.genome().conception_seed, 4_367_762_093_591_053_887);
    assert_eq!(control.biochemistry(), repaired.biochemistry());
    let before = control.phenotype().brain_genome.plasticity_parameters().fast_bounds();
    let after = repaired.phenotype().brain_genome.plasticity_parameters().fast_bounds();
    assert!(before.0 > 0.);
    assert_eq!(after, (-0.001, before.1));
    let mut expected = control.genome().clone();
    narrow(&mut expected);
    expected.provenance.mutations.retain(|m| {
        !matches!(m, MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index: 85, .. })
    });
    assert_eq!(control.genome().provenance.mutations.len(), expected.provenance.mutations.len() + 1);
    assert!(repaired.genome() == &expected);
    println!(
        "spontaneous cross after 68 ticks at seed {}, {before:?} -> {after:?}, {stats:?}",
        expected.conception_seed
    );
    (world, treatment, original)
}

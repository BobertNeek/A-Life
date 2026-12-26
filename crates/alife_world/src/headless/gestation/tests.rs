use super::*;
use crate::{
    create_canonical_new_game_with_n2048_germline_and_breeds, AssetManifest, CanonicalNewGame, CanonicalNewGameConfig,
    CreatureSaveState, FoundingBreedPlan, PortableSaveFile, RuntimeConfig,
};
use alife_core::{
    AlleleSide, BrainScaleTier, ChromosomeKind, CompiledSynapseKind, DevelopmentState, MutationRecord,
    NormalizedScalar, PhenotypeCompiler, SensorProfile,
};
use std::time::Instant;

fn founders() -> CanonicalNewGame {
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

fn advance(world: &mut HeadlessWorld, ticks: u64) {
    for _ in 0..ticks {
        world.try_advance_tick().unwrap();
    }
}

fn portable_round_trip(world: &HeadlessWorld, founders: &[CreatureSaveState]) -> HeadlessWorld {
    let mut creatures = founders.to_vec();
    for creature in &mut creatures {
        let state = world.organism_registry().get(creature.organism_id).unwrap().biochemistry();
        creature.development_tick = state.development.last_update_tick;
        creature.mind.tick = state.tick;
        creature.mind.homeostasis = state.homeostasis;
    }
    let save = PortableSaveFile::from_headless_world(
        "prenatal-test",
        world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Standard2048),
        AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let json = save.to_json_string_pretty().unwrap();
    assert_eq!(json.contains("guided_evolution_v1"), world.guided_evolution_stats().is_some());
    let loaded = PortableSaveFile::from_json_str(&json).unwrap().restore_headless_world().unwrap();
    assert_eq!(loaded.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
    loaded
}

fn pregnancy(world: &HeadlessWorld, id: OrganismId) -> &Pregnancy {
    world.organism_registry().get(id).unwrap().pregnancy().unwrap()
}

fn brain_record_at(m: &MutationRecord, index: u16) -> bool {
    matches!(m, MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index, .. } if *locus_index == index)
}

// Inject damage into the conceived genome, never the living parents or the
// bundle. Use the wire names independently of the production locus mapping.
fn substitute(genome: &mut CreatureGenome, index: u16, field: &str, value: f32) {
    let construction = &mut genome.brain.construction;
    genome.provenance.mutations.retain(|m| !brain_record_at(m, index));
    for (allele, architecture, learning) in [
        (AlleleSide::Maternal, &mut construction.maternal_architecture, &mut construction.maternal_learning),
        (AlleleSide::Paternal, &mut construction.paternal_architecture, &mut construction.paternal_learning),
    ] {
        let mut wire = if index < 81 {
            serde_json::to_value(*architecture).unwrap()
        } else {
            serde_json::to_value(*learning).unwrap()
        };
        let before = wire[field].as_f64().unwrap() as f32;
        wire[field] = if index == 69 { serde_json::json!(value as u16) } else { serde_json::json!(value) };
        if index < 81 {
            *architecture = serde_json::from_value(wire).unwrap();
        } else {
            *learning = serde_json::from_value(wire).unwrap();
        }
        let (lower, upper) = if index == 69 { (1., 256.) } else { (0., 1.) };
        genome.provenance.mutations.push(MutationRecord::Continuous {
            chromosome: ChromosomeKind::Brain,
            locus_index: index,
            allele,
            before,
            after: value,
            lower,
            upper,
        });
    }
}

fn compile(genome: &CreatureGenome) -> alife_core::BrainPhenotype {
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
    PhenotypeCompiler::compile_n2048_foundation_candidate(
        genome.express().unwrap().brain_genome,
        development,
        genome.n2048_foundation_candidate.clone().unwrap(),
    )
    .unwrap()
    .0
}

#[test]
fn guided_evolution_r86_pregnancy_repair_resume_laying_and_hatch() {
    let CanonicalNewGame { mut world, creatures, .. } = founders();
    world.enable_island_v2_for_new_game().unwrap();
    world.enable_guided_evolution_for_new_game().unwrap();
    world.start_with_adult_founders().unwrap();
    let (mother, father) = world.breeding_pair(OrganismId(1), OrganismId(2)).unwrap();
    world.conceive(mother, father).unwrap();
    let original = pregnancy(&world, mother).clone();
    let mut expected = (*original.genome).clone();
    // A change to a second rate in the same circuit must survive repair.
    substitute(&mut expected, 73, "predictor_learning_rate", 0.017);
    let expected = expected.bind_newborn_foundation().unwrap();
    let mut damaged = expected.clone();
    substitute(&mut damaged, 69, "motor_head_width", 4.);
    substitute(&mut damaged, 81, "eligibility_decay", 0.);
    substitute(&mut damaged, 79, "motor_learning_rate", 0.);
    substitute(&mut damaged, 87, "sleep_staging_rate", 0.);
    let damaged = damaged.bind_newborn_foundation().unwrap();
    let before = compile(&damaged);
    assert_eq!(before.cognitive_architecture().motor_head_width(), 4);
    assert_eq!(before.cognitive_architecture().motor_learning_rate(), 0.);
    assert_eq!(before.effective_sleep_staging_rate(), 0.);
    assert!(before.plasticity_receptors().iter().all(|r| r.eligibility_decay() == 0.));
    let mut carrier = world.organism_registry().get(mother).unwrap().clone();
    carrier.set_pregnancy(Some(Pregnancy { genome: damaged.into(), ..original.clone() })).unwrap();
    world.replace_organism_record_exact(carrier).unwrap();

    // A stale receipt must leave the accepted genome intact. Exercise the
    // world's fail-safe and its counter independently of the successful case.
    let mut stale = pregnancy(&world, mother).clone();
    for m in &mut std::sync::Arc::make_mut(&mut stale.genome).provenance.mutations {
        if let MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index: 69, after, .. } = m {
            *after = 3.;
            break;
        }
    }
    let mut mismatch = GuidedEvolutionStats::default();
    for age in 1..=GESTATION_TICKS / 4 {
        assert!(mismatch.inspect(&stale, Tick(stale.conceived_at.raw() + age)).is_none());
    }
    assert_eq!(mismatch, GuidedEvolutionStats { motor_checks: 1, inconclusive_checks: 1, ..Default::default() });

    // Isolate the exceptional repair cost from the unrelated world tick, save
    // and incubation costs below. The measurement uses a disposable copy.
    let mut probe = pregnancy(&world, mother).clone();
    let mut counters = GuidedEvolutionStats::default();
    for age in 1..GESTATION_TICKS {
        let tick = Tick(probe.conceived_at.raw() + age);
        if let Some(circuit) = scheduled_circuit(&probe, tick) {
            let at = Instant::now();
            let restored = counters.inspect(&probe, tick).unwrap();
            println!("{circuit:?} repair at age {age} including expression {:?}", at.elapsed());
            probe.genome = restored.into();
            // Full admission is an independent test oracle, outside the timer.
            compile(&probe.genome);
        }
    }
    assert!(probe.genome.as_ref() == &expected);
    let started = Instant::now();
    advance(&mut world, GESTATION_TICKS / 2);
    let early = world.guided_evolution_stats().unwrap();
    assert_eq!(
        (early.motor_checks, early.waking_credit_checks, early.learning_checks, early.sleep_checks),
        (1, 1, 0, 0)
    );
    assert_eq!((early.restored_circuits, early.restored_alleles), (2, 4));
    let midway = compile(&pregnancy(&world, mother).genome);
    assert_eq!(midway.cognitive_architecture().motor_head_width(), 8);
    assert_eq!(midway.cognitive_architecture().motor_learning_rate(), 0.);
    assert_eq!(midway.effective_sleep_staging_rate(), 0.);
    let mut replay = portable_round_trip(&world, &creatures);
    for w in [&mut world, &mut replay] {
        advance(w, GESTATION_TICKS / 2 - 1);
        let preg = pregnancy(w, mother);
        assert_eq!(preg.appearance, original.appearance);
        assert_eq!(preg.provision, original.provision);
        assert_eq!(preg.due_at, original.due_at);
        assert!(preg.genome.as_ref() == &expected, "alleles, wiring, kin scent and journal must match");
        let report = w.guided_evolution_stats().unwrap();
        assert_eq!((report.restored_circuits, report.restored_alleles, report.inconclusive_checks), (4, 8, 0));
        assert_eq!((report.learning_checks, report.sleep_checks, report.skipped_circuits), (1, 1, 0));
        assert_eq!(w.try_advance_tick().unwrap(), original.due_at);
        let egg = w.island_dressing_state().unwrap().eggs.values().next().unwrap();
        assert!(egg.genome == expected);
        assert_eq!(egg.appearance, Some(original.appearance));
        let hatch_at = egg.hatch_at;
        while w.tick() < hatch_at && w.organism_registry().len() == 4 {
            w.try_advance_tick().unwrap();
        }
        let baby = w.organism_registry().get(OrganismId(5)).expect("the laid egg hatched");
        assert_eq!(baby.age_at(w.tick()).unwrap(), Tick::ZERO);
        assert!(!baby.biochemistry().development.puberty_reached);
        assert_eq!(baby.biochemistry().homeostasis.drives.reproductive_drive, 0.);
        assert_eq!(baby.birth_appearance(), Some(original.appearance));
        assert!(baby.genome() == &expected);
        assert!(baby.phenotype().matches_expressed(&expected.express().unwrap()));
        assert_eq!(w.guided_evolution_stats(), Some(report));
    }
    assert_eq!(world.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
    let baby = world.organism_registry().get(OrganismId(5)).unwrap();
    let compiled = compile(baby.genome());
    assert_eq!(compiled.cognitive_architecture().predictor_learning_rate(), 0.017);
    assert!(compiled.cognitive_architecture().motor_learning_rate() > 0.);
    assert!(compiled.effective_sleep_staging_rate() > 0.);
    assert!(compiled.synapses().iter().any(|s| {
        let r = compiled.plasticity_receptors()[s.receptor_index() as usize];
        matches!(s.kind(), CompiledSynapseKind::Recurrent) && r.learning_rate() > 0. && r.eligibility_decay() > 0.
    }));
    let parent = world.organism_registry().get(mother).unwrap();
    let weights = parent.genome().n2048_foundation_candidate.as_ref().unwrap().weights();
    assert_eq!(weights.len(), 32_768);
    assert_eq!(compiled.synapses().len(), weights.len());
    assert!(weights.iter().zip(compiled.synapses()).all(|(a, b)| a.to_bits() == b.genetic_weight().to_bits()));
    assert_eq!(compiled.cognitive_architecture().inherited_wiring().unwrap().dendritic_branches.branches().len(), 512);
    // A further genetic cross must transmit the surviving novel predictor
    // allele and the repaired settings. Disable only this cross's new draws.
    let next = CreatureGenome::reproduce_with_mutation(baby.genome(), parent.genome(), 914, false).unwrap();
    let passed = next.brain.construction.maternal_architecture;
    assert_eq!(passed.predictor_learning_rate(), 0.017);
    assert!(passed.motor_learning_rate() > 0.);
    assert!(next.brain.construction.maternal_learning.sleep_staging_rate() > 0.);
    assert!(next.brain.construction.maternal_learning.eligibility_decay() > 0.);
    println!(
        "induced damage, two continuations including hatch {:?}, {:?}",
        started.elapsed(),
        world.guided_evolution_stats()
    );
}

#[test]
fn guided_evolution_r86_rebinds_the_recall_decoder_and_keeps_the_plasticity_coordinates() {
    let world = founders().world;
    let a = world.organism_registry().get(OrganismId(1)).unwrap().genome();
    let b = world.organism_registry().get(OrganismId(2)).unwrap().genome();
    let mut control = CreatureGenome::reproduce_with_mutation(a, b, 901, false).unwrap();
    let c = &mut control.brain.construction;
    for arch in [&mut c.maternal_architecture, &mut c.paternal_architecture] {
        *arch = arch.with_memory_candidate_bound_v4(0.5).unwrap();
    }
    let control = control.bind_newborn_foundation().unwrap();
    let mut damaged = control.clone();
    let c = &mut damaged.brain.construction;
    let p = &mut damaged.brain.plasticity;
    for (allele, arch, rate) in [
        (AlleleSide::Maternal, &mut c.maternal_architecture, &mut p.maternal),
        (AlleleSide::Paternal, &mut c.paternal_architecture, &mut p.paternal),
    ] {
        for (locus_index, before, upper) in [(5, *rate, 1.), (98, 0.5_f32.ln_1p(), f32::MAX.ln_1p())] {
            damaged.provenance.mutations.push(MutationRecord::Continuous {
                chromosome: ChromosomeKind::Brain,
                locus_index,
                allele,
                before,
                after: 0.,
                lower: 0.,
                upper,
            });
        }
        *arch = arch.with_memory_candidate_bound_v4(0.).unwrap();
        *rate = 0.;
    }
    let damaged = damaged.bind_newborn_foundation().unwrap();
    let baseline = compile(&damaged);
    let PrenatalCheck::Restored(credit) = PrenatalCircuit::WakingCredit.check(&damaged).unwrap() else {
        panic!("disabled recurrent plasticity");
    };
    let partial = compile(&credit);
    assert_eq!(partial.candidate_decoder(), baseline.candidate_decoder());
    assert_eq!(credit.n2048_foundation_candidate, damaged.n2048_foundation_candidate);
    assert_ne!(partial.plasticity_receptors(), baseline.plasticity_receptors());
    let at = Instant::now();
    let PrenatalCheck::Restored(repaired) = PrenatalCircuit::Learning.check(&credit).unwrap() else {
        panic!("disabled recall");
    };
    println!("restoring the explicit recall bound including decoder rebind {:?}", at.elapsed());
    let admitted = compile(&repaired);
    assert_ne!(admitted.candidate_decoder(), baseline.candidate_decoder());
    assert_eq!(admitted.cognitive_architecture().memory_candidate_bound(), 0.5);
    assert!(repaired.as_ref() == &control);
}

#[test]
fn guided_evolution_spontaneous_fast_interval_loss_during_gestation() {
    let mut world = founders().world;
    // Give both parents the same legal, narrow margin. Leave all mutation
    // settings, learned foundations and other inherited settings alone.
    let narrow = |g: &mut CreatureGenome| {
        let c = &mut g.brain.construction;
        for rates in [&mut c.maternal_learning, &mut c.paternal_learning] {
            let mut wire = serde_json::to_value(*rates).unwrap();
            wire["fast_min"] = serde_json::json!(-0.001);
            *rates = serde_json::from_value(wire).unwrap();
        }
    };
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
    world.start_with_adult_founders().unwrap();
    treatment.start_with_adult_founders().unwrap();
    let (mother, father) = world.breeding_pair(OrganismId(1), OrganismId(2)).unwrap();
    let delay = (0..1024)
        .find(|_| {
            let mut probe = world.clone();
            probe.conceive(mother, father).unwrap();
            let g = &pregnancy(&probe, mother).genome;
            if g.express().unwrap().brain_genome.plasticity_parameters().fast_bounds().0 > 0. {
                true
            } else {
                advance(&mut world, 1);
                false
            }
        })
        .unwrap();
    advance(&mut treatment, delay);
    world.conceive(mother, father).unwrap();
    treatment.conceive(mother, father).unwrap();
    let original = pregnancy(&world, mother).clone();
    assert!(pregnancy(&treatment, mother) == &original);
    let before = original.genome.express().unwrap().brain_genome.plasticity_parameters().fast_bounds();
    assert!(before.0 > 0.);
    let mut expected = (*original.genome).clone();
    narrow(&mut expected);
    expected.provenance.mutations.retain(|m| !brain_record_at(m, 85));
    let count = original.genome.provenance.mutations.len() - expected.provenance.mutations.len();
    assert!(count > 0);
    for w in [&mut world, &mut treatment] {
        advance(w, GESTATION_TICKS);
        assert_eq!(w.tick(), original.due_at);
    }
    let sibling = |w: &HeadlessWorld| w.organism_registry().get(OrganismId(5)).unwrap().genome().clone();
    assert!(sibling(&world) == *original.genome);
    let newborn = sibling(&treatment);
    assert!(newborn == expected);
    let stats = treatment.guided_evolution_stats().unwrap();
    assert_eq!((stats.restored_circuits, stats.restored_alleles, stats.inconclusive_checks), (1, count as u64, 0));
    let after = newborn.express().unwrap().brain_genome.plasticity_parameters().fast_bounds();
    assert_eq!(after, (-0.001, before.1));
    compile(&newborn);
    println!(
        "spontaneous cross after {delay} ticks at seed {}, {before:?} -> {after:?}, {stats:?}",
        newborn.conception_seed
    );
}

#[test]
fn guided_evolution_ordinary_live_birth_matches_default_and_legacy_resume() {
    let CanonicalNewGame { mut world, creatures, .. } = founders();
    let mut guided = world.clone();
    assert_eq!(world.guided_evolution_stats(), None);
    guided.enable_guided_evolution_for_new_game().unwrap();
    assert_ne!(world.canonical_signature_digest().unwrap(), guided.canonical_signature_digest().unwrap());
    for w in [&mut world, &mut guided] {
        w.start_with_adult_founders().unwrap();
        assert!(w.enable_guided_evolution_for_new_game().is_err());
        for (left, right) in [(1, 2), (3, 4)] {
            let (mother, father) = w.breeding_pair(OrganismId(left), OrganismId(right)).unwrap();
            w.conceive(mother, father).unwrap();
        }
        advance(w, GESTATION_TICKS / 2);
    }
    let mut legacy = portable_round_trip(&world, &creatures);
    assert_eq!(legacy.guided_evolution_stats(), None);
    for w in [&mut world, &mut guided, &mut legacy] {
        advance(w, GESTATION_TICKS / 2);
        assert_eq!(w.organism_registry().len(), 6);
    }
    let stats = guided.guided_evolution_stats().unwrap();
    let checked = stats.motor_checks + stats.learning_checks + stats.waking_credit_checks + stats.sleep_checks;
    assert_eq!(checked + stats.skipped_circuits, 8);
    assert_eq!((stats.inconclusive_checks, stats.restored_alleles), (0, 0));
    let mut state = guided.save_state();
    state.guided_evolution_v1 = None;
    let reference = serde_json::to_vec(&world.save_state()).unwrap();
    assert!(serde_json::to_vec(&state).unwrap() == reference);
    assert!(serde_json::to_vec(&legacy.save_state()).unwrap() == reference);
    let a = guided.organism_registry().get(OrganismId(5)).unwrap().genome();
    let b = guided.organism_registry().get(OrganismId(6)).unwrap().genome();
    assert!(!a.provenance.mutations.is_empty() || !b.provenance.mutations.is_empty());
    // The next generation inherits actual gametes, including its own mutation
    // settings and scent, without any relatedness gate or inherited fast bank.
    let parent = guided.organism_registry().iter().find(|r| r.genome().id == a.parent_genome_ids[0]).unwrap();
    let descendant = CreatureGenome::reproduce(a, parent.genome(), 713).unwrap();
    assert_eq!(descendant.parent_genome_ids, [a.id, parent.genome().id]);
    assert!(descendant.kin_scent.is_some());
    assert!(descendant.express().unwrap().reproduction.mutation_rate > 0.);
    assert!(descendant.brain.construction.inherited_wiring == a.brain.construction.inherited_wiring);
}

#[test]
fn guided_evolution_skips_mutation_free_pregnancy_even_after_the_father_dies() {
    let mut world = founders().world;
    world.enable_island_v2_for_new_game().unwrap();
    world.enable_guided_evolution_for_new_game().unwrap();
    world.disable_island_offspring_mutations().unwrap();
    world.start_with_adult_founders().unwrap();
    let (mother, father) = world.breeding_pair(OrganismId(1), OrganismId(2)).unwrap();
    world.conceive(mother, father).unwrap();
    let original = pregnancy(&world, mother).clone();
    assert!(original.genome.provenance.mutations.is_empty());
    world.organism_registry.mark_dead(father, world.tick()).unwrap();
    advance(&mut world, GESTATION_TICKS);
    assert_eq!(
        world.guided_evolution_stats(),
        Some(GuidedEvolutionStats { skipped_circuits: 4, ..Default::default() })
    );
    let egg = world.island_dressing_state().unwrap().eggs.values().next().unwrap();
    assert!(&egg.genome == original.genome.as_ref());
}

/// Measure incremental work independently of reproduction, rendering or any
/// neural activity. No timing measurement participates in a viability decision.
#[test]
#[ignore = "4096 ordinary R86 conceptions with full newborn foundation binding"]
fn guided_evolution_r86_mutation_cohort() {
    const N: u64 = 4096;
    let mut world = founders().world;
    world.start_with_adult_founders().unwrap();
    let (a, b) = world.breeding_pair(OrganismId(1), OrganismId(2)).unwrap();
    let (c, d) = world.breeding_pair(OrganismId(3), OrganismId(4)).unwrap();
    let pairs = [(a, b), (c, d), (a, d), (c, b)];
    let mut stats = GuidedEvolutionStats::default();
    let mut mutations = 0;
    let mut brain_mutations = 0;
    let mut mutated_children = 0;
    let mut brain_mutated_children = 0;
    let mut checked = 0;
    let mut timings = Vec::with_capacity(N as usize);
    let started = Instant::now();
    for seed in 1..=N {
        // A block per pairing keeps both seed parities in each cross. Parity
        // selects the whole inherited decoder-policy and motor-layout alleles.
        let (mother, father) = pairs[((seed - 1) / (N / pairs.len() as u64)) as usize];
        let left = world.organism_registry().get(mother).unwrap();
        let right = world.organism_registry().get(father).unwrap();
        let genome = CreatureGenome::reproduce(left.genome(), right.genome(), seed).unwrap();
        let phenotype = genome.express().unwrap();
        assert!(phenotype.reproduction.mutation_rate > 0.);
        assert!(genome.brain.construction.inherited_wiring == left.genome().brain.construction.inherited_wiring);
        let weights = genome.n2048_foundation_candidate.as_ref().unwrap().weights();
        let original = left.genome().n2048_foundation_candidate.as_ref().unwrap().weights();
        assert_eq!(weights.len(), 32_768);
        assert!(weights.iter().zip(original).all(|(x, y)| x.to_bits() == y.to_bits()));
        mutations += genome.provenance.mutations.len();
        mutated_children += usize::from(!genome.provenance.mutations.is_empty());
        let brain_edits = genome
            .provenance
            .mutations
            .iter()
            .filter(|m| matches!(m, MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, .. }))
            .count();
        brain_mutations += brain_edits;
        brain_mutated_children += usize::from(brain_edits > 0);
        let appearance = crate::CreatureAppearanceGenome::offspring_with_mutation(
            left.birth_appearance().unwrap(),
            right.birth_appearance().unwrap(),
            seed,
            true,
        )
        .with_body_phenotype(&phenotype.body);
        let child = Pregnancy {
            father,
            conceived_at: Tick::ZERO,
            due_at: Tick(GESTATION_TICKS),
            genome: genome.into(),
            appearance,
            provision: 1.,
        };
        let skipped = stats.skipped_circuits;
        let start = Instant::now();
        for age in 1..=GESTATION_TICKS {
            assert!(stats.inspect(&child, Tick(age)).is_none(), "unexpected fallback on seed {seed}");
        }
        timings.push(start.elapsed().as_nanos());
        checked += u64::from(stats.skipped_circuits - skipped < 4);
    }
    timings.sort_unstable();
    let checks = stats.motor_checks + stats.waking_credit_checks + stats.learning_checks + stats.sleep_checks;
    println!(
        "N={N}, mutated_children={mutated_children}, brain_mutated_children={brain_mutated_children}, mutations={mutations}, \
         brain={brain_mutations}, checked_children={checked}, {stats:?}, total={:?}",
        started.elapsed()
    );
    println!(
        "600 schedule calls including checks, ns per pregnancy: total={}, median={}, p95={}, p99={}, max={}",
        timings.iter().sum::<u128>(),
        timings[timings.len() / 2],
        timings[timings.len() * 95 / 100],
        timings[timings.len() * 99 / 100],
        timings.last().unwrap()
    );
    assert_eq!(stats.skipped_circuits + checks, N * 4);
    assert!([stats.motor_checks, stats.waking_credit_checks, stats.learning_checks, stats.sleep_checks]
        .into_iter()
        .all(|n| n > 0));
    assert!(checked > 0 && checked < N);
    assert_eq!((stats.restored_circuits, stats.restored_alleles, stats.inconclusive_checks), (0, 0, 0));
}

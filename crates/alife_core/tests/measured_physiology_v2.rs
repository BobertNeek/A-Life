use alife_core::{
    BiochemistryState, BrainCapacityClass, FoundationGeneticIdentity, MeasuredPhysiologyTransition,
    Tick,
};

fn phenotype() -> alife_core::CreaturePhenotype {
    alife_core::CreatureGenome::early_mammal_founder(
        0xA0A_2004,
        FoundationGeneticIdentity::new(22, 1, 1, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap()
}

fn mature_tick(phenotype: &alife_core::CreaturePhenotype) -> Tick {
    let maturation = u64::from(phenotype.development.maturation_duration_ticks);
    Tick(maturation.div_ceil(120) * 120)
}

#[test]
fn isolation_builds_loneliness_and_contact_relieves_it() {
    let p = phenotype();
    let now = mature_tick(&p);
    let mut adult = BiochemistryState::new(&p, now).unwrap();
    let initial = adult.homeostasis.drives.loneliness;
    for step in 1..=240 {
        adult = adult
            .advance(
                Tick(now.raw() + step),
                alife_core::BodyEventDelta::zero(),
                &p,
            )
            .unwrap();
    }
    let alone = adult.homeostasis.drives.loneliness;
    assert!(alone > initial + 0.05);
    let contact = alife_core::BodyEventDelta {
        social_contact: 0.25 / alife_core::WORLD_TICKS_PER_SECOND as f32,
        ..alife_core::BodyEventDelta::zero()
    };
    let together = adult.advance(Tick(now.raw() + 241), contact, &p).unwrap();
    assert!(together.homeostasis.drives.loneliness < alone);
}

#[test]
fn mating_chemistry_waits_for_puberty_even_in_an_old_world() {
    let p = phenotype();
    let now = Tick(10_000);
    let mut young = BiochemistryState::new_with_age(&p, now, Tick(1)).unwrap();
    let adult = BiochemistryState::new_with_age(&p, now, mature_tick(&p)).unwrap();
    let graph = &p.chemistry.biochemical;
    let signal = graph
        .emitters()
        .iter()
        .find(|e| e.source == alife_core::BiochemicalSourceLocus::MatingOpportunity)
        .unwrap()
        .target;
    let check_juvenile = |b: &BiochemistryState| {
        assert_eq!(b.graph_state().concentration(graph, signal).unwrap(), 0.0);
        assert_eq!(b.homeostasis.drives.reproductive_drive, 0.0);
    };
    check_juvenile(&young);
    young
        .apply_chemical_overrides(
            &p,
            &alife_core::ChemicalOverrides {
                reproductive_drive: Some(1.0),
                loneliness: Some(0.8),
                ..Default::default()
            },
        )
        .unwrap();
    check_juvenile(&young);
    assert_eq!(young.homeostasis.drives.loneliness, 0.8);
    let contact = alife_core::BodyEventDelta {
        mating_opportunity: 1.0,
        social_contact: 1.0,
        ..alife_core::BodyEventDelta::zero()
    };
    let next = |b: BiochemistryState| b.advance(Tick(now.raw() + 8), contact, &p).unwrap();
    let child = next(young);
    assert_eq!(child.development.age_ticks, Tick(9));
    check_juvenile(&child);
    assert_eq!(child.reproduction.mating_opportunity, 0.0);
    assert!(
        next(adult).homeostasis.drives.reproductive_drive
            > adult.homeostasis.drives.reproductive_drive
    );
}

#[test]
fn physical_reserves_and_tissue_damage_have_to_reach_a_receptor() {
    let phenotype = phenotype();
    let before = BiochemistryState::new(&phenotype, mature_tick(&phenotype)).unwrap();
    let mut after = before;
    after.body.set_energy(0.15).unwrap();
    after.body.set_health(0.50).unwrap();
    let physical = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert!(physical.energy_delta.raw() < 0.0);
    assert_eq!(physical.homeostatic_improvement(), 0.0);
    assert_eq!(physical.aversive_value(), 0.0);

    after.homeostasis.drives.brain_atp -= 0.1;
    after.homeostasis.drives.pain += 0.1;
    let sensed = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert!(sensed.homeostatic_improvement() < 0.0);
    assert!(sensed.aversive_value() > 0.0);
}

#[test]
fn harm_signal_counts_fresh_change_once_and_does_not_punish_unchanged_pain() {
    let phenotype = phenotype();
    let mut before = BiochemistryState::new(&phenotype, mature_tick(&phenotype)).unwrap();
    before.homeostasis.drives.pain = 1.0;
    assert_eq!(
        MeasuredPhysiologyTransition::new(before, before)
            .unwrap()
            .aversive_harm(),
        0.0
    );
    let mut recovering = before;
    recovering.homeostasis.drives.pain = 0.8;
    let relief = MeasuredPhysiologyTransition::new(before, recovering).unwrap();
    assert!(relief.homeostatic_improvement() > 0.0);
    assert!(relief.homeostatic_improvement() < 0.2);
    assert_eq!(
        MeasuredPhysiologyTransition::new(before, recovering)
            .unwrap()
            .aversive_harm(),
        0.0
    );

    before.homeostasis.drives.pain = 0.0;
    let mut injured = before;
    injured.homeostasis.drives.pain = 0.25;
    injured.body.set_health(0.75).unwrap();
    assert_eq!(
        MeasuredPhysiologyTransition::new(before, injured)
            .unwrap()
            .homeostatic_improvement(),
        0.0
    );
    assert_eq!(
        MeasuredPhysiologyTransition::new(before, injured)
            .unwrap()
            .aversive_harm(),
        0.25
    );
}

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

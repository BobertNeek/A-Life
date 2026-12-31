//! Body, homeostasis, development, sleep, and reproduction integration.
use crate::fx::{early_mammal_genome, early_mammal_phenotype, mature_tick};
use alife_core::*;

#[test]
fn inherited_waking_fatigue_is_separate_from_food_and_recovery() {
    let mut genome = early_mammal_genome(0xE10_8001, 10, 7, BrainCapacityClass::N512_ID);
    let legacy = genome.express().unwrap();
    assert_eq!(
        BiochemistryState::new(&legacy, Tick(600))
            .unwrap()
            .graph_state()
            .locomotor_capacity(&legacy.chemistry.biochemical)
            .unwrap(),
        None
    );
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome.chemistry.graph.clone().with_waking_recovery(side).unwrap();
    }
    let genome: CreatureGenome = serde_json::from_str(&serde_json::to_string(&genome).unwrap()).unwrap();
    let p = genome.express().unwrap();
    let sleep_ev = BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() };
    let young = BiochemistryState::new(&p, Tick::ZERO).unwrap().advance(Tick(1), sleep_ev, &p).unwrap();
    assert!(young.graph_state().sleep_metabolic_rate(&p.chemistry.biochemical).unwrap().unwrap() < 0.2);

    let tick = mature_tick(&p);
    let start = BiochemistryState::new(&p, tick).unwrap();
    let (mut fed, mut hungry, mut ord) = (start, start, start);
    fed.body.set_energy(1.0).unwrap();
    hungry.body.set_energy(0.1).unwrap();
    ord.body.set_energy(0.5).unwrap();
    for offset in 1..=120 {
        let t = Tick(tick.raw() + offset);
        fed = fed.advance(t, BodyEventDelta::zero(), &p).unwrap();
        hungry = hungry.advance(t, BodyEventDelta::zero(), &p).unwrap();
        ord = ord.advance(t, BodyEventDelta::zero(), &p).unwrap();
    }
    assert!(
        fed.homeostasis.drives.fatigue == hungry.homeostasis.drives.fatigue
            && fed.homeostasis.drives.fatigue > start.homeostasis.drives.fatigue
    );
    assert!(
        hungry.homeostasis.drives.hunger > fed.homeostasis.drives.hunger && ord.homeostasis.drives.brain_atp > 0.25
    );

    let t121 = Tick(tick.raw() + 121);
    let meal = hungry.advance(t121, BodyEventDelta { nutrition: 0.5, ..BodyEventDelta::zero() }, &p).unwrap();
    assert!(
        meal.body.energy > hungry.body.energy
            && meal.homeostasis.drives.hunger < hungry.homeostasis.drives.hunger
            && meal.homeostasis.drives.fatigue >= hungry.homeostasis.drives.fatigue
    );
    let rested = hungry.advance(t121, sleep_ev, &p).unwrap();
    assert!(
        rested.homeostasis.drives.fatigue < hungry.homeostasis.drives.fatigue
            && rested.body.energy <= hungry.body.energy
    );
    let (mut asleep, mut awake) = (hungry, hungry);
    for offset in 121..=132 {
        let t = Tick(tick.raw() + offset);
        asleep = asleep.advance(t, sleep_ev, &p).unwrap();
        awake = awake.advance(t, BodyEventDelta::zero(), &p).unwrap();
    }
    assert!(asleep.body.energy <= hungry.body.energy && asleep.body.energy > awake.body.energy);
    let rate = asleep.graph_state().sleep_metabolic_rate(&p.chemistry.biochemical).unwrap().unwrap();
    assert!(rate > 0.0 && rate < 0.2);
    assert!(!p
        .chemistry
        .biochemical
        .emitters()
        .iter()
        .any(|r| r.source == BiochemicalSourceLocus::SleepRecovery && r.target == ChemicalSpeciesId(7)));
    assert!(
        rested.graph_state().locomotor_capacity(&p.chemistry.biochemical).unwrap().unwrap()
            > hungry.graph_state().locomotor_capacity(&p.chemistry.biochemical).unwrap().unwrap()
    );
}

#[test]
fn puberty_health_and_mating_opportunity_gate_reproduction() {
    let p = early_mammal_phenotype(0xE10_8001, 10, 7, BrainCapacityClass::N512_ID);
    let mate_ev = BodyEventDelta { mating_opportunity: 1.0, ..BodyEventDelta::zero() };
    let juvenile = BiochemistryState::new(&p, Tick::ZERO).unwrap().advance(Tick(120), mate_ev, &p).unwrap();
    assert!(!juvenile.reproduction.puberty_reached && !juvenile.reproduction.ready);
    let adult = BiochemistryState::new(&p, Tick(4_076)).unwrap().advance(Tick(4_080), mate_ev, &p).unwrap();
    assert!(adult.reproduction.puberty_reached && adult.reproduction.ready);
    let mut injured = adult;
    for tick in (4090..=4200).step_by(10) {
        injured = injured.advance(Tick(tick), BodyEventDelta { damage: 1.0, ..mate_ev }, &p).unwrap();
    }
    assert!(!injured.reproduction.healthy_enough && !injured.reproduction.ready);
}

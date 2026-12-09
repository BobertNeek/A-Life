use alife_core::*;

fn fixture() -> (CreaturePhenotype, BiochemistryState) {
    let phenotype = CreatureGenome::early_mammal_founder(
        0xA0A_2001,
        FoundationGeneticIdentity::new(20, 1, 1, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap();
    let maturation = u64::from(phenotype.development.maturation_duration_ticks);
    let tick = Tick(maturation.div_ceil(120) * 120);
    let state = BiochemistryState::new(&phenotype, tick).unwrap();
    (phenotype, state)
}

fn pulse(state: &BiochemistryState) -> BiochemistryState {
    state
        .with_prediction_residual_pulse(ExperienceSequenceId::new(7).unwrap(), 11, 0.8, 1.0)
        .unwrap()
}

#[test]
fn prediction_pulse_changes_next_chemistry_once_and_survives_both_save_boundaries() {
    let (phenotype, state) = fixture();
    let queued = pulse(&state);
    assert_eq!(queued.graph_state(), state.graph_state());
    assert_eq!(queued.homeostasis, state.homeostasis);
    let queued: BiochemistryState =
        serde_json::from_str(&serde_json::to_string(&queued).unwrap()).unwrap();
    let next = Tick(state.tick.raw() + 1);
    let emission = NeuralEmissionFrame::new(
        state.tick,
        11,
        vec![NeuralEmission::new(NeuralEmissionClass::PredictionResidual, 0.8, 1.0).unwrap()],
    )
    .unwrap();
    let expected = state
        .advance_with_neural_emission(
            next,
            next,
            BodyEventDelta::zero(),
            Some(&emission),
            &phenotype,
        )
        .unwrap();
    let actual = queued
        .advance(next, BodyEventDelta::zero(), &phenotype)
        .unwrap();
    assert_eq!(actual, expected);
    let neutral = state
        .advance(next, BodyEventDelta::zero(), &phenotype)
        .unwrap();
    assert!(actual.homeostasis.hormones.adrenaline > neutral.homeostasis.hormones.adrenaline);
    assert!(
        actual.homeostasis.hormones.learning_modulator
            > neutral.homeostasis.hormones.learning_modulator
    );
    assert!(serde_json::to_value(actual)
        .unwrap()
        .get("pending_prediction_residual")
        .is_none());
    let restored: BiochemistryState =
        serde_json::from_str(&serde_json::to_string(&actual).unwrap()).unwrap();
    let later = Tick(next.raw() + 1);
    assert_eq!(
        restored
            .advance(later, BodyEventDelta::zero(), &phenotype)
            .unwrap(),
        expected
            .advance(later, BodyEventDelta::zero(), &phenotype)
            .unwrap()
    );
}

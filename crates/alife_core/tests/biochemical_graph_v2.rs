use alife_core::{
    BiochemicalGraphState, BiochemicalPhenotype, BiochemistryState, BodyEventDelta,
    BrainCapacityClass, ChemicalSpeciesId, FoundationGeneticIdentity, NeuralEmission,
    NeuralEmissionClass, NeuralEmissionFrame, Tick, BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
};
use serde_json::json;

fn founder_phenotype() -> alife_core::CreaturePhenotype {
    alife_core::CreatureGenome::early_mammal_founder(
        0xA0A_2001,
        FoundationGeneticIdentity::new(20, 1, 1, BrainCapacityClass::N512_ID).unwrap(),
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
fn neural_emission_changes_authoritative_chemistry_and_targeted_receptors() {
    let phenotype = founder_phenotype();
    let tick = mature_tick(&phenotype);
    let state = BiochemistryState::new(&phenotype, tick).unwrap();
    let before = state
        .neural_receptor_frame(&phenotype)
        .unwrap()
        .activation_for(alife_core::NeuralReceptorClass::RegionalExcitability);
    let emission = NeuralEmissionFrame::new(
        tick,
        1,
        vec![NeuralEmission::new(NeuralEmissionClass::PredictionResidual, 0.9, 0.8).unwrap()],
    )
    .unwrap();

    let next = state
        .advance_with_neural_emission(
            Tick(tick.raw() + 1),
            Tick(tick.raw() + 1),
            BodyEventDelta::zero(),
            Some(&emission),
            &phenotype,
        )
        .unwrap();
    let after = next
        .neural_receptor_frame(&phenotype)
        .unwrap()
        .activation_for(alife_core::NeuralReceptorClass::RegionalExcitability);

    assert_ne!(next.graph_state(), state.graph_state());
    assert!(after > before);
    assert_eq!(
        next.biochemical_work().neural_emitter_evaluations,
        phenotype.chemistry.biochemical.neuroemitters().len() as u32
    );
}

#[test]
fn founder_graph_produces_reward_social_learning_and_growth_signals() {
    let phenotype = founder_phenotype();
    let tick = mature_tick(&phenotype);
    let state = BiochemistryState::new(&phenotype, tick).unwrap();
    let next_tick = Tick(tick.raw() + 1);
    let neutral = state
        .advance(next_tick, BodyEventDelta::zero(), &phenotype)
        .unwrap();
    let neural = NeuralEmissionFrame::new(
        tick,
        1,
        vec![NeuralEmission::new(NeuralEmissionClass::PredictionResidual, 0.8, 1.0).unwrap()],
    )
    .unwrap();
    let stimulated = state
        .advance_with_neural_emission(
            next_tick,
            next_tick,
            BodyEventDelta {
                nutrition: 0.5,
                social_contact: 0.5,
                player_reward: 0.5,
                ..BodyEventDelta::zero()
            },
            Some(&neural),
            &phenotype,
        )
        .unwrap();
    let graph = &phenotype.chemistry.biochemical;
    for species in [12, 14, 16, 17] {
        let species = ChemicalSpeciesId(species);
        assert!(
            stimulated
                .graph_state()
                .concentration(graph, species)
                .unwrap()
                > neutral.graph_state().concentration(graph, species).unwrap(),
            "species {} lacked a causal producer",
            species.0
        );
    }
}

#[test]
fn emitter_catch_up_replays_persistent_sources_but_not_instantaneous_events() {
    for (source, event, expected) in [
        ("Basal", BodyEventDelta::zero(), 0.20),
        (
            "Nutrition",
            BodyEventDelta {
                nutrition: 0.5,
                ..BodyEventDelta::zero()
            },
            0.05,
        ),
    ] {
        let graph: BiochemicalPhenotype = serde_json::from_value(json!({
            "schema_version": BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
            "species_budget": 1,
            "reaction_budget": 0,
            "species": [{
                "id": 1,
                "kind": "Regulatory",
                "compartment": "Circulation",
                "baseline": 0.0,
                "decay_retention": 1.0,
                "minimum": 0.0,
                "maximum": 1.0,
            }],
            "reactions": [],
            "emitters": [{
                "source": source,
                "target": 1,
                "cadence_ticks": 1,
                "threshold": 0.0,
                "gain": 0.1,
                "response": "Analogue",
                "inverted": false,
                "developmental_expression_floor": 0.0,
            }],
            "receptors": [],
            "neuroemitters": [],
        }))
        .unwrap();
        let body = BiochemistryState::new(&founder_phenotype(), Tick::ZERO)
            .unwrap()
            .body;
        let initial = BiochemicalGraphState::new(&graph, Tick::ZERO, 1.0).unwrap();
        let (first, _) = initial
            .advance(Tick(1), body, event, None, &graph, 1.0)
            .unwrap();
        let (partitioned, _) = first
            .advance(Tick(2), body, BodyEventDelta::zero(), None, &graph, 1.0)
            .unwrap();
        let (jumped, _) = initial
            .advance(Tick(2), body, event, None, &graph, 1.0)
            .unwrap();

        assert!(
            (partitioned
                .concentration(&graph, ChemicalSpeciesId(1))
                .unwrap()
                - expected)
                .abs()
                < 1e-6
        );
        assert_eq!(
            jumped.concentration(&graph, ChemicalSpeciesId(1)).unwrap(),
            partitioned
                .concentration(&graph, ChemicalSpeciesId(1))
                .unwrap()
        );
    }
}

#[test]
fn grouped_receptors_use_inherited_baselines_and_responses_after_reload() {
    for target in [
        json!({"Drive":"Hunger"}),
        json!({"Endocrine":"Cortisol"}),
        json!({"Neural":"Sleep"}),
    ] {
        for digital in [false, true] {
            let receptors = vec![
                json!({"source":1,"target":target,"threshold":0.25,"gain":1.0,"nominal":0.2,"digital":digital}),
                json!({"source":1,"target":target,"threshold":0.5,"gain":0.5,"nominal":0.4}),
                json!({"source":1,"target":target,"threshold":0.5,"gain":-0.5,"nominal":0.3}),
            ];
            let mut wire = json!({"schema_version":BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
                "species_budget":1,"reaction_budget":0,
                "species":[{"id":1,"kind":"Regulatory","compartment":"Circulation","baseline":0.75,
                    "decay_retention":1.0,"minimum":0.0,"maximum":1.0}],
                "reactions":[],"emitters":[],"neuroemitters":[],"receptors":receptors});
            let expected = if digital { 0.7375 } else { 0.4875 };
            for _ in 0..2 {
                let graph: BiochemicalPhenotype = serde_json::from_value(wire.clone()).unwrap();
                let encoded = serde_json::to_value(&graph).unwrap();
                assert!(encoded.get("compiled").is_none());
                let reloaded: BiochemicalPhenotype = serde_json::from_value(encoded).unwrap();
                assert_eq!(graph, reloaded);
                let state = BiochemicalGraphState::new(&reloaded, Tick::ZERO, 1.0).unwrap();
                let home = state.derive_homeostasis(&reloaded).unwrap();
                let actual = if target.get("Drive").is_some() {
                    home.drives.hunger
                } else if target.get("Endocrine").is_some() {
                    home.hormones.cortisol
                } else {
                    state
                        .neural_receptor_frame(&reloaded)
                        .unwrap()
                        .activation_for(alife_core::NeuralReceptorClass::Sleep)
                };
                assert!((actual - expected).abs() < 1e-6, "{target}: {actual}");
                wire["receptors"].as_array_mut().unwrap().reverse();
            }
        }
    }
}

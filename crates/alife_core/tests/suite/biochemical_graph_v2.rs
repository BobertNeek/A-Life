use crate::fx::{early_mammal_phenotype, mature_tick};
use alife_core::*;
use serde_json::json;

fn founder_phenotype() -> CreaturePhenotype {
    early_mammal_phenotype(0xA0A_2001, 20, 1, BrainCapacityClass::N512_ID)
}

#[test]
fn neural_emission_changes_authoritative_chemistry_and_targeted_receptors() {
    let p = founder_phenotype();
    let tick = mature_tick(&p);
    let state = BiochemistryState::new(&p, tick).unwrap();
    let before = state.neural_receptor_frame(&p).unwrap().activation_for(NeuralReceptorClass::RegionalExcitability);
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
            &p,
        )
        .unwrap();
    assert_ne!(next.graph_state(), state.graph_state());
    assert!(next.neural_receptor_frame(&p).unwrap().activation_for(NeuralReceptorClass::RegionalExcitability) > before);
    assert_eq!(
        next.biochemical_work().neural_emitter_evaluations,
        p.chemistry.biochemical.neuroemitters().len() as u32
    );
}

#[test]
fn founder_graph_produces_reward_social_learning_and_growth_signals() {
    let p = founder_phenotype();
    let tick = mature_tick(&p);
    let (state, next_tick) = (BiochemistryState::new(&p, tick).unwrap(), Tick(tick.raw() + 1));
    let neutral = state.advance(next_tick, BodyEventDelta::zero(), &p).unwrap();
    let neural = NeuralEmissionFrame::new(
        tick,
        1,
        vec![NeuralEmission::new(NeuralEmissionClass::PredictionResidual, 0.8, 1.0).unwrap()],
    )
    .unwrap();
    let stim = state
        .advance_with_neural_emission(
            next_tick,
            next_tick,
            BodyEventDelta { nutrition: 0.5, social_contact: 0.5, player_reward: 0.5, ..BodyEventDelta::zero() },
            Some(&neural),
            &p,
        )
        .unwrap();
    let g = &p.chemistry.biochemical;
    for s in [12, 14, 16, 17].map(ChemicalSpeciesId) {
        assert!(
            stim.graph_state().concentration(g, s).unwrap() > neutral.graph_state().concentration(g, s).unwrap(),
            "species {}",
            s.0
        );
    }
}

#[test]
fn emitter_catch_up_replays_persistent_sources_but_not_instantaneous_events() {
    for (source, event, expected) in [
        ("Basal", BodyEventDelta::zero(), 0.20),
        ("Nutrition", BodyEventDelta { nutrition: 0.5, ..BodyEventDelta::zero() }, 0.05),
    ] {
        let graph: BiochemicalPhenotype = serde_json::from_value(json!({
            "schema_version": BIOCHEMICAL_GRAPH_SCHEMA_VERSION, "species_budget": 1, "reaction_budget": 0,
            "species": [{"id": 1, "kind": "Regulatory", "compartment": "Circulation", "baseline": 0.0, "decay_retention": 1.0, "minimum": 0.0, "maximum": 1.0}],
            "reactions": [], "receptors": [], "neuroemitters": [],
            "emitters": [{"source": source, "target": 1, "cadence_ticks": 1, "threshold": 0.0, "gain": 0.1, "response": "Analogue", "inverted": false, "developmental_expression_floor": 0.0}],
        }))
        .unwrap();
        let body = BiochemistryState::new(&founder_phenotype(), Tick::ZERO).unwrap().body;
        let init = BiochemicalGraphState::new(&graph, Tick::ZERO, 1.0).unwrap();
        let (first, _) = init.advance(Tick(1), body, event, None, &graph, 1.0).unwrap();
        let (part, _) = first.advance(Tick(2), body, BodyEventDelta::zero(), None, &graph, 1.0).unwrap();
        let (jumped, _) = init.advance(Tick(2), body, event, None, &graph, 1.0).unwrap();
        let c = part.concentration(&graph, ChemicalSpeciesId(1)).unwrap();
        assert!((c - expected).abs() < 1e-6 && jumped.concentration(&graph, ChemicalSpeciesId(1)).unwrap() == c);
    }
}

#[test]
fn grouped_receptors_use_inherited_baselines_and_responses_after_reload() {
    for target in [json!({"Drive":"Hunger"}), json!({"Endocrine":"Cortisol"}), json!({"Neural":"Sleep"})] {
        for digital in [false, true] {
            let mut wire = json!({
                "schema_version": BIOCHEMICAL_GRAPH_SCHEMA_VERSION, "species_budget": 1, "reaction_budget": 0,
                "species": [{"id": 1, "kind": "Regulatory", "compartment": "Circulation", "baseline": 0.75, "decay_retention": 1.0, "minimum": 0.0, "maximum": 1.0}],
                "reactions": [], "emitters": [], "neuroemitters": [],
                "receptors": [
                    {"source": 1, "target": target, "threshold": 0.25, "gain": 1.0, "nominal": 0.2, "digital": digital},
                    {"source": 1, "target": target, "threshold": 0.5, "gain": 0.5, "nominal": 0.4},
                    {"source": 1, "target": target, "threshold": 0.5, "gain": -0.5, "nominal": 0.3},
                ]
            });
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
                    state.neural_receptor_frame(&reloaded).unwrap().activation_for(NeuralReceptorClass::Sleep)
                };
                assert!((actual - expected).abs() < 1e-6, "{target}: {actual}");
                wire["receptors"].as_array_mut().unwrap().reverse();
            }
        }
    }
}

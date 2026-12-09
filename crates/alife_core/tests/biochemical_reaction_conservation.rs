use alife_core::*;
use serde_json::json;

fn material(id: u16, minimum: f32) -> serde_json::Value {
    json!({
        "id": id,
        "kind": "Material",
        "compartment": "Circulation",
        "baseline": minimum,
        "decay_retention": 1.0,
        "minimum": minimum,
        "maximum": 1.0,
    })
}

fn regulatory(id: u16) -> serde_json::Value {
    json!({
        "id": id,
        "kind": "Regulatory",
        "compartment": "Circulation",
        "baseline": 0.0,
        "decay_retention": 1.0,
        "minimum": 0.0,
        "maximum": 1.0,
    })
}

fn reaction(reactants: &[(u16, f32)], products: &[(u16, f32)], rate: f32) -> serde_json::Value {
    let reactants = reactants
        .iter()
        .map(|&(species, amount)| json!({"species": species, "amount": amount}))
        .collect::<Vec<_>>();
    let products = products
        .iter()
        .map(|&(species, amount)| json!({"species": species, "amount": amount}))
        .collect::<Vec<_>>();
    json!({
        "reactants": reactants,
        "products": products,
        "rate": rate,
        "rate_control": null,
    })
}

fn graph(
    species: Vec<serde_json::Value>,
    reactions: Vec<serde_json::Value>,
) -> BiochemicalPhenotype {
    let species_budget = species.len();
    let reaction_budget = reactions.len();
    let graph: BiochemicalPhenotype = serde_json::from_value(json!({
        "schema_version": BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
        "species_budget": species_budget,
        "reaction_budget": reaction_budget,
        "species": species,
        "reactions": reactions,
        "emitters": [],
        "receptors": [],
        "neuroemitters": [],
    }))
    .unwrap();
    graph.validate_contract().unwrap();
    graph
}

fn baseline_body() -> BodyState {
    let phenotype = CreatureGenome::early_mammal_founder(
        0xA0A_2001,
        FoundationGeneticIdentity::new(20, 1, 1, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap();
    BiochemistryState::new(&phenotype, Tick::ZERO).unwrap().body
}

fn state_with(graph: &BiochemicalPhenotype, concentrations: &[f32]) -> BiochemicalGraphState {
    assert_eq!(concentrations.len(), graph.species().len());
    let state = BiochemicalGraphState::new(graph, Tick::ZERO, 1.0).unwrap();
    let mut wire = serde_json::to_value(state).unwrap();
    let mut padded = vec![0.0_f32; MAX_ACTIVE_CHEMICAL_SPECIES];
    padded[..concentrations.len()].copy_from_slice(concentrations);
    wire["concentrations"] = json!(padded);
    serde_json::from_value(wire).unwrap()
}

fn advance_to(
    graph: &BiochemicalPhenotype,
    state: BiochemicalGraphState,
    next_tick: u64,
) -> BiochemicalGraphState {
    state
        .advance(
            Tick(next_tick),
            baseline_body(),
            BodyEventDelta::zero(),
            None,
            graph,
            1.0,
        )
        .unwrap()
        .0
}

fn concentration(graph: &BiochemicalPhenotype, state: &BiochemicalGraphState, id: u16) -> f32 {
    state.concentration(graph, ChemicalSpeciesId(id)).unwrap()
}

fn total_material(graph: &BiochemicalPhenotype, state: &BiochemicalGraphState) -> f32 {
    graph
        .species()
        .iter()
        .filter(|species| species.kind == ChemicalSpeciesKind::Material)
        .map(|species| concentration(graph, state, species.id.0))
        .sum()
}

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 2.0e-6,
        "actual={actual}, expected={expected}"
    );
}

fn assert_limits(graph: &BiochemicalPhenotype, state: &BiochemicalGraphState) {
    for species in graph.species() {
        let value = concentration(graph, state, species.id.0);
        assert!(
            (species.minimum..=species.maximum).contains(&value),
            "species {:?} value {} outside [{}, {}]",
            species.id,
            value,
            species.minimum,
            species.maximum
        );
    }
}

#[test]
fn long_step_uses_one_feasible_extent_instead_of_creating_product_material() {
    let graph = graph(
        vec![material(1, 0.0), material(2, 0.0)],
        vec![reaction(&[(1, 1.0)], &[(2, 1.0)], 1.0)],
    );
    let state = state_with(&graph, &[0.2, 0.0]);
    let initial_total = total_material(&graph, &state);

    let next = advance_to(&graph, state, 2);

    assert_close(concentration(&graph, &next, 1), 0.0);
    assert_close(concentration(&graph, &next, 2), 0.2);
    assert_close(total_material(&graph, &next), initial_total);
    assert_limits(&graph, &next);
}

#[test]
fn nearly_full_product_caps_extent_without_losing_reactant_material() {
    let graph = graph(
        vec![material(1, 0.0), material(2, 0.0)],
        vec![reaction(&[(1, 1.0)], &[(2, 1.0)], 1.0)],
    );
    let state = state_with(&graph, &[0.2, 0.9]);
    let initial_total = total_material(&graph, &state);

    let next = advance_to(&graph, state, 1);

    assert_close(concentration(&graph, &next, 1), 0.1);
    assert_close(concentration(&graph, &next, 2), 1.0);
    assert_close(total_material(&graph, &next), initial_total);
    assert_limits(&graph, &next);
}

#[test]
fn multiple_reactants_and_products_share_one_limiting_extent() {
    let graph = graph(
        vec![
            material(1, 0.0),
            material(2, 0.0),
            material(3, 0.0),
            material(4, 0.0),
        ],
        vec![reaction(&[(1, 1.0), (2, 2.0)], &[(3, 1.0), (4, 2.0)], 1.0)],
    );
    let state = state_with(&graph, &[0.8, 0.6, 0.0, 0.0]);
    let initial_total = total_material(&graph, &state);

    let next = advance_to(&graph, state, 1);

    assert_close(concentration(&graph, &next, 1), 0.5);
    assert_close(concentration(&graph, &next, 2), 0.0);
    assert_close(concentration(&graph, &next, 3), 0.3);
    assert_close(concentration(&graph, &next, 4), 0.6);
    assert_close(total_material(&graph, &next), initial_total);
    assert_limits(&graph, &next);
}

#[test]
fn mixed_reactions_validate_material_balance_without_restricting_regulatory_terms() {
    let species = vec![
        material(1, 0.0),
        material(2, 0.0),
        regulatory(3),
        regulatory(4),
        material(5, 0.0),
    ];
    let mut catalyst_with_control = reaction(&[(1, 1.0), (5, 1.0)], &[(2, 1.0), (5, 1.0)], 1.0);
    catalyst_with_control["rate_control"] = json!(3);
    let cases = [
        (
            "balanced mixed",
            reaction(&[(1, 1.0), (3, 1.0)], &[(2, 1.0), (4, 1.0)], 1.0),
            true,
        ),
        (
            "unbalanced mixed",
            reaction(&[(1, 1.0), (3, 1.0)], &[(2, 2.0), (4, 1.0)], 1.0),
            false,
        ),
        (
            "regulatory only",
            reaction(&[(3, 1.0)], &[(4, 2.0)], 1.0),
            true,
        ),
        ("catalyst with control", catalyst_with_control, true),
    ];

    for (name, reaction, expected_valid) in cases {
        let graph = serde_json::from_value::<BiochemicalPhenotype>(json!({
            "schema_version": BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
            "species_budget": species.len(),
            "reaction_budget": 1,
            "species": species.clone(),
            "reactions": [reaction],
            "emitters": [],
            "receptors": [],
            "neuroemitters": [],
        }));
        // Loading compiles the immutable graph and rejects invalid chemistry there.
        assert_eq!(graph.is_ok(), expected_valid, "{name}");
        if let Ok(graph) = graph {
            graph.validate_contract().unwrap();
        }
    }
}

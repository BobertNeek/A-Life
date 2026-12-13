use alife_core::*;

fn phenotype() -> CreaturePhenotype {
    CreatureGenome::early_mammal_founder(
        940513,
        FoundationGeneticIdentity::new(
            FoundationId::N512_V1.raw(),
            1,
            FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap(),
    )
    .unwrap()
    .express()
    .unwrap()
}

#[test]
fn newborn_material_reserves_follow_genes_while_regulators_remain_gated() {
    let phenotype = phenotype();
    let newborn = BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
    assert_eq!(newborn.development.biochemical_expression, 0.0);
    let graph = &phenotype.chemistry.biochemical;
    let mut material_count = 0;
    for species in graph.species() {
        let concentration = newborn
            .graph_state()
            .concentration(graph, species.id)
            .unwrap();
        match species.kind {
            ChemicalSpeciesKind::Material => {
                material_count += 1;
                assert_eq!(
                    concentration.to_bits(),
                    species.baseline.to_bits(),
                    "material {:?}",
                    species.id
                );
            }
            ChemicalSpeciesKind::Regulatory => assert_eq!(concentration, species.minimum),
            ChemicalSpeciesKind::ConstitutiveSignal => assert_eq!(concentration, species.baseline),
        }
    }
    assert!(
        material_count > 1,
        "verify per-species reserves, not an ATP special case"
    );
    assert!(
        !ChemistryModulation::recovery_triggers(
            &newborn.homeostasis,
            HomeostaticParameters::reference()
        )
        .unwrap()
        .catatonia_energy_hypoplasia
    );
}

//! Register the organisms in synthetic GPU worlds before admitting their brains.
use alife_core::{
    BiochemistryState, BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationAbiBinding,
    FoundationCompatibilityFamilyId, FoundationGeneticIdentity, FoundationId, FoundationVersion, ScaffoldContractError,
    Tick,
};
use alife_world::{HeadlessWorld, OrganismRegistryError, WorldOrganismRecord};

pub(super) fn register_founders(
    mut world: HeadlessWorld,
    seed: u64,
    tier: BrainScaleTier,
) -> Result<HeadlessWorld, ScaffoldContractError> {
    let capacity = BrainCapacityClass::production_for_id(tier.default_class_id())?;
    let (id, family) = match capacity.id() {
        BrainCapacityClass::N512_ID => {
            (FoundationId::N512_V1.raw(), FoundationCompatibilityFamilyId::N512_FOUNDATION.raw())
        }
        BrainCapacityClass::N2048_ID => {
            (FoundationId::N2048_V1.raw(), FoundationCompatibilityFamilyId::N2048_FOUNDATION.raw())
        }
        BrainCapacityClass::N1024_ID => {
            // The generated N1024 fixture has a canonical layout but no trained asset.
            let layout = FoundationAbiBinding::canonical_for_capacity(&capacity)?.layout_id().0;
            (layout, layout)
        }
        _ => return Err(ScaffoldContractError::UnsupportedProductionBrainClass),
    };
    let foundation = FoundationGeneticIdentity::new(id, FoundationVersion::V1.raw() as u16, family, capacity.id())?;
    for (organism, entity) in world.organism_entity_ids() {
        let birth_seed = seed ^ organism.raw().rotate_left(17);
        let genome = CreatureGenome::early_mammal_founder(if birth_seed == 0 { seed } else { birth_seed }, foundation)?;
        let phenotype = genome.express()?;
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO)?;
        let record =
            WorldOrganismRecord::new(organism, entity, genome, phenotype, biology, Tick::ZERO).map_err(|error| {
                match error {
                    OrganismRegistryError::InvalidRecord(source) => source,
                    _ => ScaffoldContractError::BrainOwnershipMismatch,
                }
            })?;
        world.register_organism_record(record)?;
    }
    world.validate_organism_bindings()?;
    Ok(world)
}

#[cfg(test)]
mod tests {
    use super::super::{acceptance_world, registered_birth_components, tier_for_capacity, GPU_EVIDENCE_ORGANISM_ID};
    use super::*;
    use alife_core::{OrganismId, SensorProfile, Vec3f};
    use alife_world::HeadlessScenarioBuilder;

    #[test]
    fn selection_size_includes_speech_only_in_the_registered_fixture() {
        use super::super::{valid_selection_bytes, GPU_SLICE_A_FIXTURE_SCHEMA};
        use alife_gpu_backend::{GPU_SELECTION_RECORD_BYTES, GPU_SPEECH_PAYLOAD_RECORD_BYTES};
        let selection = GPU_SELECTION_RECORD_BYTES as u32;
        let full = selection + GPU_SPEECH_PAYLOAD_RECORD_BYTES as u32;
        assert!(valid_selection_bytes(1, selection));
        assert!(!valid_selection_bytes(1, full));
        assert!(valid_selection_bytes(GPU_SLICE_A_FIXTURE_SCHEMA, full));
        for invalid in [0, selection, full - 1, full + 1] {
            assert!(!valid_selection_bytes(GPU_SLICE_A_FIXTURE_SCHEMA, invalid));
        }
    }

    #[test]
    fn evidence_birth_matches_the_world_record_for_each_supported_capacity() {
        // Exercise the seed that would otherwise create a zero founder seed.
        let seed = GPU_EVIDENCE_ORGANISM_ID.raw().rotate_left(17);
        for capacity in [BrainCapacityClass::n512(), BrainCapacityClass::n1024(), BrainCapacityClass::n2048()] {
            let tier = tier_for_capacity(capacity.id()).unwrap();
            let world = acceptance_world(seed, tier).unwrap();
            let record = world.organism_registry().get(GPU_EVIDENCE_ORGANISM_ID).unwrap();
            let (phenotype, genome, development) = registered_birth_components(
                &world,
                GPU_EVIDENCE_ORGANISM_ID,
                tier,
                SensorProfile::PrivilegedAffordanceV1,
            )
            .unwrap();
            phenotype.validate_against(&capacity).unwrap();
            assert_eq!(genome, record.phenotype().brain_genome);
            assert_eq!(development, record.phenotype().development_state_at(Tick::ZERO).unwrap());
        }
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn fixed_waking_probe_keeps_charging_for_each_sealed_tick() {
        let tier = BrainScaleTier::Standard2048;
        let seed = 20_261_220;
        let id = GPU_EVIDENCE_ORGANISM_ID;
        let world = acceptance_world(seed, tier).unwrap();
        let energy = world.organism_registry().get(id).unwrap().biochemistry().body.energy;
        let mut runtime = crate::GpuLiveBrainRuntime::new_causal_acceptance_profiled(
            alife_gpu_backend::GpuClosedLoopBackend::new_test_session().unwrap(),
            world,
            seed,
            tier,
            SensorProfile::PrivilegedAffordanceV1,
        )
        .unwrap();
        for _ in 0..32 {
            runtime.prepare_fixed_waking_probe(id, energy).unwrap();
            let before = runtime.evidence_world().organism_registry().get(id).unwrap();
            assert!((before.biochemistry().body.energy - energy).abs() < 1e-6);
            assert!(runtime.tick().unwrap()[0].patch_sealed);
            let after = runtime.evidence_world().organism_registry().get(id).unwrap();
            assert!(after.cognitive_energy_debit() > 0.0);
        }
        assert_eq!(runtime.sealed_patches().len(), 32);
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn lab_feeding_preserves_neural_work_and_leaves_healthy_members_untouched() {
        let id = OrganismId(1);
        let other = OrganismId(2);
        let tier = BrainScaleTier::Nano512;
        // Production disables the cognitive work debit. The fixed waking
        // probe charges it. Feeding must preserve both policies.
        for charged in [false, true] {
            let world = HeadlessScenarioBuilder::new(42)
                .agent("first", id, Vec3f::ZERO)
                .agent("second", other, Vec3f::new(2.0, 0.0, 0.0))
                .build()
                .unwrap();
            let backend = alife_gpu_backend::GpuClosedLoopBackend::new_test_session().unwrap();
            let registered = register_founders(world, 42, tier).unwrap();
            let mut runtime = if charged {
                crate::GpuLiveBrainRuntime::new_causal_acceptance_profiled(
                    backend,
                    registered,
                    42,
                    tier,
                    SensorProfile::PrivilegedAffordanceV1,
                )
            } else {
                crate::GpuLiveBrainRuntime::new(backend, registered, 42, tier)
            }
            .unwrap();
            runtime.tick().unwrap();
            runtime
                .evidence_world_mut()
                .apply_organism_chemical_overrides(
                    id,
                    &alife_core::ChemicalOverrides { energy: Some(0.1), ..Default::default() },
                )
                .unwrap();
            let before = runtime.world_snapshot();
            let first = before.organism_registry().get(id).unwrap();
            if charged {
                assert!(first.cognitive_energy_debit() > 0.0);
            } else {
                assert_eq!(first.cognitive_energy_debit(), 0.0);
            }
            runtime.replenish_lab_energy().unwrap();
            let registry = runtime.evidence_world().organism_registry();
            let fed = registry.get(id).unwrap();
            assert!((fed.biochemistry().body.energy - 0.75).abs() < 1e-6);
            assert_eq!(fed.biochemistry().homeostasis, first.biochemistry().homeostasis);
            assert_eq!(fed.cognitive_energy_debit(), first.cognitive_energy_debit());
            assert_eq!(registry.get(other), before.organism_registry().get(other));
        }
    }

    #[test]
    fn population_fixtures_bind_each_organism_to_its_own_entity() {
        let world = HeadlessScenarioBuilder::new(42)
            .food("food", Vec3f::ZERO, 0.25)
            .agent("first", OrganismId(1), Vec3f::new(1.0, 0.0, 0.0))
            .agent("second", OrganismId(2), Vec3f::new(2.0, 0.0, 0.0))
            .build()
            .unwrap();
        let world = register_founders(world, 42, BrainScaleTier::Nano512).unwrap();
        let bindings = world.organism_entity_ids();
        assert_eq!(bindings.len(), 2);
        for (organism, entity) in bindings {
            let record = world.organism_registry().get(organism).unwrap();
            assert_eq!(record.world_entity_id(), entity);
        }
    }
}

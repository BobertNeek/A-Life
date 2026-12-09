//! CPU host-authority/retained-history contracts. These do not execute a GPU.
use super::*;
use alife_world::HeadlessScenarioBuilder;

fn fixture(owners: &[u64]) -> (HeadlessWorld, BTreeMap<u64, ResidentCognition>) {
    let mut builder = HeadlessScenarioBuilder::new(83017);
    for &owner in owners {
        builder = builder.agent(&format!("owner-{owner}"), OrganismId(owner), Vec3f::ZERO);
    }
    let mut world = builder.build().unwrap();
    let mut residents = BTreeMap::new();
    for &owner in owners {
        let id = OrganismId(owner);
        super::tests::register_sealing_test_organism(&mut world, id);
        let record = world.organism_registry().get(id).unwrap();
        let plan = resident_authority_plan_from_record(
            record,
            id,
            record.world_entity_id(),
            world.tick(),
            BrainScaleTier::Nano512,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        residents.insert(owner, plan.into_fresh_resident().unwrap());
    }
    (world, residents)
}

#[test]
fn replay_rollback_arc_authority_clone_serde_and_failed_tick_preserve_values() {
    struct Owner {
        world: HeadlessWorld,
        residents: BTreeMap<u64, ResidentCognition>,
    }
    impl LiveAuthorityOwner for Owner {
        fn world_and_residents(
            &mut self,
        ) -> (&mut HeadlessWorld, &mut BTreeMap<u64, ResidentCognition>) {
            (&mut self.world, &mut self.residents)
        }
    }
    let (world, residents) = fixture(&[1]);
    let mut owner = Owner { world, residents };
    let before = owner.residents[&1].clone();
    let wire = serde_json::to_value(&before).unwrap();
    assert_eq!(
        wire["phenotype"],
        serde_json::to_value(before.phenotype.as_ref()).unwrap()
    );
    assert_eq!(
        wire["compiler_inputs"],
        serde_json::to_value(before.compiler_inputs.as_ref()).unwrap()
    );
    let restored: PhenotypeCompilerInputs =
        serde_json::from_value(wire["compiler_inputs"].clone()).unwrap();
    assert_eq!(restored, *before.compiler_inputs);
    assert!(std::sync::Arc::ptr_eq(
        &before.phenotype,
        &owner.residents[&1].phenotype
    ));
    assert!(std::sync::Arc::ptr_eq(
        &before.compiler_inputs,
        &owner.residents[&1].compiler_inputs
    ));
    let world_before = owner.world.canonical_signature_digest().unwrap();
    let (result, _) = tick_with_sleep_progress_inner(&mut owner, false, |owner| {
        owner.world.try_advance_tick().unwrap();
        owner.residents.get_mut(&1).unwrap().next_sequence += 1;
        Err::<(), _>(ScaffoldContractError::InvalidId)
    });
    assert!(result.is_err());
    assert_eq!(
        owner.world.canonical_signature_digest().unwrap(),
        world_before
    );
    assert_eq!(serde_json::to_value(&owner.residents[&1]).unwrap(), wire);
    assert!(std::sync::Arc::ptr_eq(
        &before.phenotype,
        &owner.residents[&1].phenotype
    ));
    assert!(std::sync::Arc::ptr_eq(
        &before.compiler_inputs,
        &owner.residents[&1].compiler_inputs
    ));
    let (result, _) = tick_with_sleep_progress_inner(&mut owner, false, |owner| {
        owner.world.try_advance_tick().unwrap();
        owner.residents.get_mut(&1).unwrap().next_sequence += 1;
        Ok::<_, ScaffoldContractError>(())
    });
    assert!(result.is_ok());
    assert_eq!(owner.residents[&1].next_sequence, before.next_sequence + 1);
    assert_ne!(
        owner.world.canonical_signature_digest().unwrap(),
        world_before
    );
}

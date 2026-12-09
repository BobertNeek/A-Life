use alife_core::*;

fn assert_choice_to_action_only_receptor(
    kind: CompiledSynapseKind,
    before: &PlasticityReceptorPlan,
    after: &PlasticityReceptorPlan,
) -> bool {
    let signed = [0.0, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5];
    let memory_changes = before.is_delta_enabled()
        && matches!(kind, CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::MemoryContext);
    let mut expected = serde_json::to_value(before).unwrap();
    if memory_changes {
        // Current founders sign both action-scoring readouts. Action-only V2
        // restores surprise credit on MemoryContext, while ActionCandidate stays signed.
        assert_eq!(before.receptor_profile().weights(), &signed);
        let profile =
            PlasticityReceptorProfile::try_new([0.2, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5])
                .unwrap();
        expected["receptor_profile"] = serde_json::to_value(profile).unwrap();
        assert_ne!(before, after, "enabled memory credit must change");
    } else if before.is_delta_enabled()
        && matches!(kind, CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate)
    {
        assert_eq!(before.receptor_profile().weights(), &signed);
    }
    assert_eq!(
        expected,
        serde_json::to_value(after).unwrap(),
        "only MemoryContext prediction credit may change; preserve unrelated heads, rates, Oja, eligibility, bounds and roles"
    );
    memory_changes
}

fn candidate() -> FoundationWeightAsset {
    let source =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let (baseline, _, _) = PhenotypeCompiler::compile_fixed_legacy_nano512_compatibility_asset(
        SensorProfile::GroundedObjectSlotsV1,
        &source,
    )
    .unwrap()
    .into_runtime_parts();
    let mut weights = source.weights().to_vec();
    let index = baseline.synapses().iter().position(|s| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate)).unwrap();
    weights[index] += 0.125;
    FoundationWeightAsset::from_nano512_readout_candidate(
        &baseline,
        weights,
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap()
}

#[test]
fn action_only_v2_reuses_exact_v1_weights_and_changes_only_memory_credit_and_bound_identities() {
    let asset = candidate();
    let bytes = asset.encode_canonical().unwrap();
    let (v1, old_inputs) = PhenotypeCompiler::compile_nano512_readout_candidate(&asset).unwrap();
    let configured = Nano512ActionCreditCandidateV2::new(
        &asset,
        ActionCandidateCreditProfileV1::SignedConsequences,
    )
    .unwrap();
    let encoded = serde_json::to_vec(&configured).unwrap();
    let restored: Nano512ActionCreditCandidateV2 = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(configured, restored);
    assert_eq!(restored.asset().unwrap().encode_canonical().unwrap(), bytes);
    let (v2, inputs) =
        PhenotypeCompiler::compile_nano512_action_credit_candidate(&restored).unwrap();
    assert_eq!(
        old_inputs
            .genome()
            .plasticity_parameters()
            .action_candidate_credit_profile(),
        Some(ActionCandidateCreditProfileV1::SignedChoiceReadouts)
    );
    assert_eq!(
        inputs
            .genome()
            .plasticity_parameters()
            .action_candidate_credit_profile(),
        Some(ActionCandidateCreditProfileV1::SignedConsequences)
    );
    asset.validate_against(&v1).unwrap();
    asset.validate_against(&v2).unwrap();
    assert_ne!(v1.phenotype_hash(), v2.phenotype_hash());
    assert_ne!(v1.plasticity_plan_digest(), v2.plasticity_plan_digest());
    assert_ne!(old_inputs.canonical_digest(), inputs.canonical_digest());
    assert_ne!(
        old_inputs.foundation_abi().selector_digest(),
        inputs.foundation_abi().selector_digest()
    );
    assert_eq!(
        old_inputs.foundation_abi().foundation_weight_asset(),
        inputs.foundation_abi().foundation_weight_asset()
    );
    assert_eq!(v1.synapses().len(), v2.synapses().len());
    let mut memory_rows = 0;
    for (a, b) in v1.synapses().iter().zip(v2.synapses()) {
        let mut old_synapse = serde_json::to_value(a).unwrap();
        let mut new_synapse = serde_json::to_value(b).unwrap();
        old_synapse
            .as_object_mut()
            .unwrap()
            .remove("receptor_index");
        new_synapse
            .as_object_mut()
            .unwrap()
            .remove("receptor_index");
        assert_eq!(
            old_synapse, new_synapse,
            "topology, alpha, route or genetic weight changed"
        );
        assert_eq!(a.genetic_weight().to_bits(), b.genetic_weight().to_bits());
        let before = &v1.plasticity_receptors()[usize::from(a.receptor_index())];
        let after = &v2.plasticity_receptors()[usize::from(b.receptor_index())];
        memory_rows += usize::from(assert_choice_to_action_only_receptor(
            a.kind(),
            before,
            after,
        ));
    }
    assert!(memory_rows > 0);
    let mut before = serde_json::to_value(&v1).unwrap();
    let mut after = serde_json::to_value(&v2).unwrap();
    for field in [
        "foundation_abi_selection",
        "compiler_inputs_digest",
        "plasticity_receptors",
        "plasticity_plan_digest",
        "phenotype_hash",
        "synapses",
    ] {
        before.as_object_mut().unwrap().remove(field);
        after.as_object_mut().unwrap().remove(field);
    }
    assert_eq!(before, after, "non-plasticity plans changed");
    let restored_inputs: PhenotypeCompilerInputs =
        serde_json::from_slice(&serde_json::to_vec(&inputs).unwrap()).unwrap();
    assert_eq!(
        PhenotypeCompiler::compile_validated(&restored_inputs, &BrainCapacityClass::n512())
            .unwrap(),
        v2
    );
    let restored_phenotype: BrainPhenotype =
        serde_json::from_slice(&serde_json::to_vec(&v2).unwrap()).unwrap();
    assert_eq!(restored_phenotype, v2);
    let mut tampered = serde_json::to_value(&configured).unwrap();
    tampered["action_profile"] = serde_json::json!("UnsignedReward");
    assert!(serde_json::from_value::<Nano512ActionCreditCandidateV2>(tampered).is_err());
    let mut tampered = serde_json::to_value(&configured).unwrap();
    tampered["source"]["canonical_asset"][0] = serde_json::json!(0);
    assert!(serde_json::from_value::<Nano512ActionCreditCandidateV2>(tampered).is_err());
    let mut tampered = serde_json::to_value(&inputs).unwrap();
    tampered["genome"]["plasticity_parameters"]
        .as_object_mut()
        .unwrap()
        .remove("action_candidate_credit_profile");
    assert!(serde_json::from_value::<PhenotypeCompilerInputs>(tampered).is_err());
    let builtin =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    assert!(builtin.validate_against(&v2).is_err());
    assert_eq!(asset.encode_canonical().unwrap(), bytes);
    assert_eq!(
        PhenotypeCompiler::compile_validated(&old_inputs, &BrainCapacityClass::n512()).unwrap(),
        v1
    );
}

#[test]
fn v2_genetic_roundtrip_and_reproduction_preserve_profile_and_source_only() {
    assert_profile_inheritance(ActionCandidateCreditProfileV1::SignedConsequences);
}

fn assert_profile_inheritance(profile: ActionCandidateCreditProfileV1) {
    let asset = candidate();
    let configured = Nano512ActionCreditCandidateV2::new(&asset, profile).unwrap();
    let founder = |seed| {
        CreatureGenome::early_mammal_founder(
            seed,
            FoundationGeneticIdentity::new(
                FoundationId::N512_V1.raw(),
                1,
                FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
                BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap()
    };
    let old = founder(96001);
    assert!(!String::from_utf8(serde_json::to_vec(&old).unwrap())
        .unwrap()
        .contains("nano512_action_credit_candidate_v2"));
    let a = old
        .with_nano512_action_credit_candidate(configured.clone())
        .unwrap();
    let b = founder(96002)
        .with_nano512_action_credit_candidate(configured.clone())
        .unwrap();
    let restored: CreatureGenome =
        serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
    restored.validate_contract().unwrap();
    assert_eq!(a, restored);
    let child = CreatureGenome::reproduce(&a, &b, 96003).unwrap();
    assert_eq!(child.nano512_action_credit_candidate_v2, Some(configured));
    assert!(child.nano512_readout_candidate.is_none());
    let expressed = child.express().unwrap();
    assert_eq!(
        expressed
            .brain_genome
            .plasticity_parameters()
            .action_candidate_credit_profile(),
        Some(profile)
    );
    let (_, compiled_inputs) = PhenotypeCompiler::compile_nano512_action_credit_candidate(
        child.nano512_action_credit_candidate_v2.as_ref().unwrap(),
    )
    .unwrap();
    assert_eq!(
        expressed
            .brain_genome
            .plasticity_parameters()
            .action_candidate_credit_profile(),
        compiled_inputs
            .genome()
            .plasticity_parameters()
            .action_candidate_credit_profile()
    );
    let newborn =
        BiochemistryState::new_with_age(&child.express().unwrap(), Tick::ZERO, Tick::ZERO).unwrap();
    assert_eq!(newborn.homeostasis.drives.pain, 0.0);
    let v1 = founder(96004)
        .with_nano512_readout_candidate(&asset)
        .unwrap();
    assert!(CreatureGenome::reproduce(&a, &v1, 96005).is_err());
    let mut dual = a.clone();
    dual.nano512_readout_candidate = v1.nano512_readout_candidate;
    assert!(dual.validate_contract().is_err());
    let mut missing = a;
    missing.nano512_action_credit_candidate_v2 = None;
    assert!(missing.validate_contract().is_err());
}

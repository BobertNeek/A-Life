//! N2048 foundation and language ABI checks.
use crate::fx::{early_mammal_phenotype, ns};
use alife_core::*;

fn assert_inputs_roundtrip(inputs: &PhenotypeCompilerInputs, cap: &BrainCapacityClass, expected: &BrainPhenotype) {
    let restored: PhenotypeCompilerInputs = serde_json::from_slice(&serde_json::to_vec(inputs).unwrap()).unwrap();
    assert_eq!(PhenotypeCompiler::compile_validated(&restored, cap).unwrap(), *expected);
}

#[test]
fn n2048_layout_routes_and_decoder_partitions_are_exact() {
    use LobeKind::*;
    let layout = N2048FoundationLayoutV1::lobe_layout();
    for (kind, start, len) in [
        (PerceptualIntegration, 0, 256),
        (InteroceptiveMotivational, 256, 128),
        (SocialCommunication, 384, 256),
        (MultimodalAssociation, 640, 256),
        (TemporalPredictive, 896, 448),
        (MemoryInterface, 1_344, 256),
        (WorkingContextExecutive, 1_600, 128),
        (ActionPlanning, 1_728, 224),
        (FlexibleReserve, 1_952, 96),
    ] {
        let r = layout.region(kind).unwrap();
        assert_eq!((r.start, r.len, r.enabled), (start, len, true));
    }
    assert_eq!(layout.total_neurons(), 2_048);
    let expected_routes = [
        (PerceptualIntegration, TemporalPredictive, 3_584, (0, 3_584, 0)),
        (SocialCommunication, TemporalPredictive, 3_072, (0, 3_072, 0)),
        (InteroceptiveMotivational, FlexibleReserve, 1_024, (0, 1_024, 0)),
        (FlexibleReserve, TemporalPredictive, 1_024, (0, 1_024, 0)),
        (FlexibleReserve, ActionPlanning, 768, (0, 768, 0)),
        (TemporalPredictive, ActionPlanning, 3_072, (0, 2_048, 1_024)),
        (ActionPlanning, ActionPlanning, 1_536, (0, 1_536, 0)),
        (TemporalPredictive, WorkingContextExecutive, 1_536, (0, 0, 1_536)),
        (WorkingContextExecutive, TemporalPredictive, 1_536, (0, 0, 1_536)),
        (TemporalPredictive, MemoryInterface, 1_536, (0, 0, 1_536)),
        (MemoryInterface, TemporalPredictive, 1_536, (0, 0, 1_536)),
        (TemporalPredictive, MultimodalAssociation, 1_536, (0, 0, 1_536)),
        (MultimodalAssociation, TemporalPredictive, 1_536, (0, 0, 1_536)),
        (MultimodalAssociation, WorkingContextExecutive, 768, (0, 0, 768)),
        (WorkingContextExecutive, MultimodalAssociation, 512, (0, 0, 512)),
    ];
    let route_specs = N2048FoundationLayoutV1::route_specs();
    assert_eq!(
        (route_specs.len(), route_specs.iter().map(|r| r.synapse_count()).sum::<u32>()),
        (expected_routes.len(), 24_576)
    );
    for (spec, (src, dst, count, policy)) in route_specs.iter().zip(expected_routes) {
        let p = spec.section_policy();
        assert_eq!(
            (spec.source_lobe(), spec.target_lobe(), spec.synapse_count(), p.total_synapses()),
            (src, dst, count, count)
        );
        assert_eq!(
            (
                p.count(LifetimePlasticityBand::Fixed),
                p.count(LifetimePlasticityBand::Slow),
                p.count(LifetimePlasticityBand::Fast)
            ),
            policy
        );
    }
    let cap = BrainCapacityClass::n2048();
    let g = BrainGenome::scaffold(0x2048_F00D, cap.id());
    let phenotype = PhenotypeCompiler::compile(
        &g,
        &cap,
        &DevelopmentState::new(g.id, Tick::ZERO, ns(1.0)),
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();
    assert_eq!((phenotype.lobe_layout(), phenotype.projections().len()), (&layout, route_specs.len() + 2));
    for (i, (spec, proj)) in route_specs.iter().zip(phenotype.projections()).enumerate() {
        assert_eq!(
            (proj.route_index(), proj.source_lobe(), proj.target_lobe(), proj.synapse_range().1),
            (i as u16, spec.source_lobe(), spec.target_lobe(), spec.synapse_count())
        );
    }
    let (s0, slen) = phenotype.projections()[1].synapse_range();
    let srows = &phenotype.synapses()[s0 as usize..(s0 + slen) as usize];
    assert!(
        slen == 3_072
            && srows[..1_536].iter().all(|r| (384..512).contains(&r.source()))
            && srows[1_536..].iter().all(|r| (512..640).contains(&r.source()))
    );
    assert!(srows.iter().all(|r| (896..1_344).contains(&r.target()) && r.route_index() == 1));
    let bg = &phenotype.budgets().global;
    assert_eq!(
        (bg.recurrent_synapses, bg.action_decoder_synapses, bg.memory_decoder_synapses, bg.total_synapses),
        (24_576, 4_096, 4_096, 32_768)
    );
    assert_eq!(
        (
            phenotype.candidate_decoder().decoder_synapse_count(),
            phenotype.speech_decoder().unwrap().decoder_synapse_count(),
            phenotype.memory_decoder().unwrap().decoder_synapse_count()
        ),
        (3_072, 1_024, 4_096)
    );
}

#[test]
fn production_n2048_birth_loads_immutable_foundation_asset_and_binds_payload_identity() {
    let cap = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0xF0A0_DA71, cap.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, ns(1.0));
    let asset = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &genome,
        &cap,
        &dev,
        SensorProfile::PrivilegedAffordanceV1,
        &asset,
    )
    .unwrap();
    let f = phenotype.foundation_abi();
    assert!(f.canonical_v2().is_none());
    let m = f.migrated_n2048_foundation_v1().unwrap();
    assert_eq!(
        m.migration_recipe_digest(),
        [0x0ed9_76a6_7662_5381, 0x7f63_ccf0_ce75_07df, 0x8a99_0a43_017d_da13, 0x6323_baab_7821_2ea6]
    );
    assert_eq!(m.runtime_address_map_digest(), phenotype.persistent_address_map().digest());
    assert_eq!(
        (
            f.capacity_class_id(),
            f.foundation_id().unwrap().raw(),
            f.foundation_version().unwrap().raw(),
            f.foundation_payload_digest()
        ),
        (BrainCapacityClass::N2048_ID, 0x4E32_3034_385F_5631, 1, Some(asset.digest()))
    );
    let changed = phenotype
        .synapses()
        .iter()
        .zip(asset.weights())
        .filter(|(s, w)| s.genetic_weight().to_bits() != w.to_bits())
        .count();
    assert!(changed > 0 && changed <= asset.weights().len() / 8);
    let inputs = PhenotypeCompilerInputs::try_new_with_foundation_selection(
        genome,
        &cap,
        dev,
        SensorProfile::PrivilegedAffordanceV1,
        phenotype.foundation_abi().clone(),
    )
    .unwrap();
    assert_eq!(PhenotypeCompiler::compile_validated(&inputs, &cap).unwrap(), phenotype);
    let mut forged = serde_json::to_value(&phenotype).unwrap();
    let word = forged.pointer_mut("/foundation_abi_selection/contract/migration_recipe_digest/0").unwrap();
    *word = serde_json::json!(word.as_u64().unwrap() ^ 1);
    assert!(serde_json::from_value::<BrainPhenotype>(forged).is_err());
}

#[test]
fn foundation_payload_codec_round_trips_and_rejects_corruption() {
    let cap = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(0xF0A0_DA76, cap.id());
    let baseline = PhenotypeCompiler::compile_testing_procedural_baseline(
        &genome,
        &cap,
        &DevelopmentState::new(genome.id, Tick::ZERO, ns(1.0)),
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&baseline).unwrap();
    let mut bytes = asset.encode_canonical().unwrap();
    let decoded = FoundationWeightAsset::decode_canonical(&bytes).unwrap();
    assert_eq!(
        (
            &decoded,
            decoded.encode_canonical().unwrap(),
            decoded.manifest().training_stage().completed_stage_count(),
            decoded.manifest().promotion_receipt().is_promoted()
        ),
        (&asset, bytes.clone(), 0, false)
    );
    *bytes.last_mut().unwrap() ^= 0x01;
    assert!(FoundationWeightAsset::decode_canonical(&bytes).is_err());
}

#[test]
fn builtin_n512_and_n2048_grounded_terrain_vision_compile_restore_and_preserve_foundation_identity() {
    let check_builtin = |loader: fn(SensorProfile) -> Result<FoundationWeightAsset, ContractError>| {
        let (slots, terrain) = (
            loader(SensorProfile::GroundedObjectSlotsV1).unwrap(),
            loader(SensorProfile::GroundedTerrainVisionV1).unwrap(),
        );
        assert_eq!(
            (&terrain, terrain.digest(), terrain.manifest().sensor_profile()),
            (&slots, slots.digest(), SensorProfile::GroundedObjectSlotsV1)
        );
        assert_eq!(loader(SensorProfile::GroundedTerrainObjectPortsV2), Err(ContractError::SensorProfileMismatch));
        (slots, terrain)
    };
    let (n512_slots, n512_terrain) = check_builtin(FoundationWeightAsset::builtin_nano512_v1);
    let (n2048_slots, n2048_terrain) = check_builtin(FoundationWeightAsset::builtin_n2048_v1);
    let express_for = |a: &FoundationWeightAsset, cid, seed| {
        let m = a.manifest();
        early_mammal_phenotype(seed, m.foundation_id().raw(), m.compatibility_family_id().raw(), cid)
    };

    let (n512_cap, n512_exp) =
        (BrainCapacityClass::n512(), express_for(&n512_terrain, BrainCapacityClass::N512_ID, 0x5120_7E57));
    let n512_proj =
        N512FounderFoundationProjection::compile(&n512_exp, SensorProfile::GroundedTerrainVisionV1, &n512_terrain)
            .unwrap();
    n512_proj.validate().unwrap();
    let n512_p = n512_proj.compiled_phenotype();
    assert_eq!(n512_p.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
    n512_terrain.validate_against(n512_p).unwrap();
    assert_inputs_roundtrip(&n512_proj.compiler_inputs().unwrap(), &n512_cap, n512_p);

    let (legacy_p, legacy_in, legacy_rcpt) = PhenotypeCompiler::compile_fixed_legacy_nano512_compatibility_asset(
        SensorProfile::GroundedTerrainVisionV1,
        &n512_terrain,
    )
    .unwrap()
    .into_runtime_parts();
    assert_eq!(legacy_p.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
    legacy_rcpt.validate_against(&legacy_p, &n512_terrain).unwrap();
    assert_inputs_roundtrip(&legacy_in, &n512_cap, &legacy_p);
    let n512_slots_p =
        N512FounderFoundationProjection::compile(&n512_exp, SensorProfile::GroundedObjectSlotsV1, &n512_slots).unwrap();
    assert_ne!(n512_p.phenotype_hash(), n512_slots_p.compiled_phenotype().phenotype_hash());
    assert!(legacy_rcpt.validate_against(n512_slots_p.compiled_phenotype(), &n512_slots).is_err());

    let (n2048_cap, n2048_exp) =
        (BrainCapacityClass::n2048(), express_for(&n2048_terrain, BrainCapacityClass::N2048_ID, 0x2048_7E57));
    let n2048_dev = DevelopmentState::new(n2048_exp.brain_genome.id, Tick::ZERO, ns(1.0));
    let n2048_p = PhenotypeCompiler::compile_from_foundation_asset(
        &n2048_exp.brain_genome,
        &n2048_cap,
        &n2048_dev,
        SensorProfile::GroundedTerrainVisionV1,
        &n2048_terrain,
    )
    .unwrap();
    assert!(
        n2048_p.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
            && n2048_p.migrated_n2048_foundation_v1().is_some()
    );
    n2048_terrain.validate_against(&n2048_p).unwrap();
    let n2048_in = PhenotypeCompilerInputs::try_new_with_foundation_selection(
        n2048_exp.brain_genome.clone(),
        &n2048_cap,
        n2048_dev.clone(),
        SensorProfile::GroundedTerrainVisionV1,
        n2048_p.foundation_abi().clone(),
    )
    .unwrap();
    assert_inputs_roundtrip(&n2048_in, &n2048_cap, &n2048_p);
    let n2048_slots_p = PhenotypeCompiler::compile_from_foundation_asset(
        &n2048_exp.brain_genome,
        &n2048_cap,
        &n2048_dev,
        SensorProfile::GroundedObjectSlotsV1,
        &n2048_slots,
    )
    .unwrap();
    assert_ne!(n2048_p.phenotype_hash(), n2048_slots_p.phenotype_hash());
    assert!(PhenotypeCompilerInputs::try_new_with_foundation_selection(
        n2048_exp.brain_genome.clone(),
        &n2048_cap,
        n2048_dev,
        SensorProfile::GroundedObjectSlotsV1,
        n2048_p.foundation_abi().clone()
    )
    .is_err());

    for p in [n512_p, &n2048_p] {
        let a = p.sensor_encoder().assignments();
        for (group, lanes) in [
            (SensorEncoderSourceGroup::SensoryChannel, 0..16),
            (SensorEncoderSourceGroup::SensoryChannel, 24..32),
            (SensorEncoderSourceGroup::SensoryChannel, 32..40),
            (SensorEncoderSourceGroup::Body, 0..13),
            (SensorEncoderSourceGroup::Homeostasis, 0..9),
        ] {
            assert!(lanes.clone().all(|lane| a.iter().any(|x| x.source_group() == group && x.source_index() == lane)));
        }
    }
    for group in [SensorEncoderSourceGroup::HeardLanguage, SensorEncoderSourceGroup::SemanticPrior] {
        assert!(n2048_p.sensor_encoder().assignments().iter().any(|a| a.source_group() == group));
    }
}

//! Construct procedural founders through the New Game compiler.
use super::*;

fn compile_birth_asset(
    genome: &BrainGenome,
    development: &DevelopmentState,
    profile: SensorProfile,
) -> Result<FoundationWeightAsset> {
    let native = PhenotypeCompiler::compile_testing_procedural_baseline(
        genome,
        &BrainCapacityClass::n2048(),
        development,
        profile,
    )?;
    Ok(FoundationWeightAsset::from_phenotype_for_genetic_birth(&native)?)
}

pub(super) fn for_canonical_founder(seed: u64, profile: SensorProfile) -> Result<FoundationWeightAsset> {
    chk(profile.uses_terrain_vision_v1_layout(), "unsupported fresh care sensor layout")?;
    let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    let provisional = scaffold_asset(seed, profile)?;
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = provisional.manifest().sensor_profile();
    let game = alife_world::create_canonical_new_game_with_n2048_candidate(&config, &provisional)?;
    let record =
        game.world.organism_registry().iter().next().ok_or("initial founder missing from canonical New Game")?;
    let genome = &record.phenotype().brain_genome;
    let development = crate::gpu_live_runtime::foundation_construction_development(
        genome,
        &BrainCapacityClass::n2048(),
        &record.phenotype().development_state_at(record.age_at(game.world.tick())?)?,
    )?;
    compile_birth_asset(genome, &development, config.sensor_profile)
}

fn scaffold_asset(seed: u64, profile: SensorProfile) -> Result<FoundationWeightAsset> {
    let genome = BrainGenome::scaffold(seed, BrainCapacityClass::n2048().id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0)?);
    compile_birth_asset(&genome, &development, profile)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn newborn(asset: &FoundationWeightAsset, founder: u64, scene: u64) -> alife_world::CanonicalNewGame {
        let mut config = alife_world::CanonicalNewGameConfig::phase3(scene, 1).unwrap();
        config.brain_class = BrainScaleTier::Standard2048;
        config.sensor_profile = asset.manifest().sensor_profile();
        config.founder_seed_base = founder;
        alife_world::create_canonical_new_game_with_n2048_candidate(&config, asset).unwrap()
    }

    #[test]
    fn raw_scaffold_asset_is_rejected_by_the_expressed_founder_contract() {
        let raw = scaffold_asset(77_777, SensorProfile::GroundedTerrainVisionV1).unwrap();
        let game = newborn(&raw, 77_777, 99_001);
        let expressed = &game.world.organism_registry().iter().next().unwrap().phenotype().brain_genome;
        assert_ne!(
            expressed.innate_priority.food_attraction.to_bits(),
            BrainGenome::scaffold(77_777, BrainCapacityClass::N2048_ID).innate_priority.food_attraction.to_bits(),
        );
        let repaired = initial_n2048_care_asset(77_777).unwrap();
        assert_ne!(raw.manifest().action_decoder_digest(), repaired.manifest().action_decoder_digest());
        assert_eq!(raw.manifest().layout_digest(), repaired.manifest().layout_digest());
        assert_eq!(raw.manifest().address_map_digest(), repaired.manifest().address_map_digest());
        assert!(matches!(
            GpuLiveBrainRuntime::validate_foundation_birth_for_test(
                &game.world,
                raw.manifest().sensor_profile(),
                alife_core::OrganismId(1),
            ),
            Err(crate::GameAppShellError::Core(ScaffoldContractError::PhenotypeCompile))
        ));
    }

    #[test]
    fn initial_asset_admits_a_canonical_newborn_without_a_device() {
        for (founder, scene) in [(77_777, 99_001), (53, 53)] {
            let asset = initial_n2048_care_asset(founder).unwrap();
            let game = newborn(&asset, founder, scene);
            GpuLiveBrainRuntime::validate_foundation_birth_for_test(
                &game.world,
                asset.manifest().sensor_profile(),
                alife_core::OrganismId(1),
            )
            .unwrap();
            assert_eq!(
                asset.encode_canonical().unwrap(),
                initial_n2048_care_asset(founder).unwrap().encode_canonical().unwrap()
            );
        }
    }

    #[test]
    fn fresh_motion_founder_cannot_substitute_a_legacy_foundation() {
        let profile = SensorProfile::GroundedTerrainMotionV3;
        let seed = 77_777;
        let legacy = initial_n2048_care_asset(seed).unwrap();
        let motion = for_canonical_founder(seed, profile).unwrap();
        assert_eq!(legacy.manifest().sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
        assert_eq!(motion.manifest().sensor_profile(), profile);
        assert_ne!(legacy.digest(), motion.digest());
        assert!(FoundationWeightAsset::builtin_n2048_v1(profile).is_err());
        assert!(FoundationWeightAsset::builtin_nano512_v1(profile).is_err());
        assert!(for_canonical_founder(seed, SensorProfile::GroundedTerrainObjectPortsV2).is_err());
        let mut cfg = alife_world::CanonicalNewGameConfig::phase3(seed, 1).unwrap();
        cfg.brain_class = BrainScaleTier::Standard2048;
        for (expected, wrong) in [(profile, &legacy), (SensorProfile::GroundedTerrainVisionV1, &motion)] {
            cfg.sensor_profile = expected;
            assert!(alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, wrong).is_err());
            let wrong_world = newborn(wrong, seed, seed);
            assert!(GpuLiveBrainRuntime::validate_foundation_birth_for_test(
                &wrong_world.world,
                expected,
                alife_core::OrganismId(1)
            )
            .is_err());
        }
    }

    #[cfg(feature = "cpu-training")]
    #[test]
    fn motion_cpu_collection_matches_packed_gpu_inputs_and_restores() {
        use alife_gpu_backend::{GpuClassBucketPlan, GpuPerceptionUpload};
        use alife_runtime::canonical_preparation::{
            grounded_semantic_state_from_frame, grounded_successor_state, predictor_for_phenotype,
        };
        use alife_training::cpu::{CpuCanonicalCheckpoint, CpuCanonicalHost, CpuFoundationTrainer};
        use alife_training::{AdamWConfig, StageTrainableMask};

        let seed = 77_777;
        let make = |profile| {
            let asset = for_canonical_founder(seed, profile).unwrap();
            let brain = crate::foundation_archived_success_replay::compile_source(asset.clone(), seed, seed).unwrap();
            let mask = StageTrainableMask::all(&brain).unwrap();
            let game = newborn(&asset, seed, seed);
            (game, CpuFoundationTrainer::new(brain, asset, mask, AdamWConfig::default()).unwrap())
        };
        let (mut game, trainer) = make(SensorProfile::GroundedTerrainMotionV3);
        let (legacy_game, legacy) = make(SensorProfile::GroundedTerrainVisionV1);
        assert!(CpuCanonicalHost::new_cohort(legacy_game, &trainer, 42).is_err());
        let id = alife_core::OrganismId(1);
        let actor = game.world.organism_registry().get(id).unwrap().world_entity_id();
        let pos = game.world.entity(actor).unwrap().position;
        let ahead = Vec3f::new(pos.x, pos.y, pos.z + 1.0);
        game.world.editor_face_newborn(id, ahead).unwrap();
        let food = game.world.entity_id("food-01").unwrap();
        game.world.editor_move_object(food, ahead).unwrap();
        for (object, velocity) in [(actor, Vec3f::new(0.05, 0., 0.1)), (food, Vec3f::ZERO)] {
            let mut properties = game.world.entity(object).unwrap().grounded_physical;
            properties.velocity = velocity;
            game.world.set_grounded_physical_properties(object, properties).unwrap();
        }
        let predictor = predictor_for_phenotype(trainer.phenotype()).unwrap();
        let expected_state = grounded_successor_state(
            &game.world,
            actor,
            game.world.organism_registry().get(id).unwrap().biochemistry(),
            SensorProfile::GroundedTerrainMotionV3,
            &predictor,
        )
        .unwrap();
        let mut host = CpuCanonicalHost::new_cohort(game, &trainer, 42).unwrap();
        let step = host.step(&trainer, 1.0).unwrap();
        let row = &step.decisions[0];
        let frame = row.patch.pre_action().perception();
        assert_eq!(grounded_semantic_state_from_frame(frame, &predictor).unwrap(), expected_state);
        let mut bucket = GpuClassBucketPlan::new(BrainCapacityClass::n2048(), 2).unwrap();
        let slot = bucket.insert_phenotype(0, 1, trainer.phenotype()).unwrap();
        let wrong = bucket.insert_phenotype(1, 1, legacy.phenotype()).unwrap();
        assert!(GpuPerceptionUpload::try_from_frame(frame, &wrong, 0).is_err());
        let packed = GpuPerceptionUpload::try_from_frame(frame, &slot, 0).unwrap();
        packed.validate_against(frame, &slot).unwrap();
        let words = &packed.frame_payload_words;
        let start = frame.sensory().channels.as_flat_array().len() + 7;
        for (bits, expected) in words[start..start + 3].iter().zip([0.5, 0., -0.25]) {
            assert!((f32::from_bits(*bits) - expected).abs() < 1e-6);
        }
        // All raw candidate features must agree before the decoder adds memory context.
        assert_eq!(packed.candidates.len(), frame.candidates().len());
        assert_eq!(packed.candidates.len(), row.replay_tick.candidates.len());
        for (i, candidate) in frame.candidates().iter().enumerate() {
            let offset = packed.candidates[i].feature_offset as usize;
            let cpu = &row.replay_tick.candidates[i].decoder_inputs;
            for (lane, expected) in candidate.features.0.iter().enumerate() {
                assert_eq!(words[offset + lane], expected.to_bits(), "GPU candidate {i} lane {lane}");
                assert_eq!(cpu[lane].to_bits(), expected.to_bits(), "CPU candidate {i} lane {lane}");
            }
        }
        let index = frame.candidates().iter().position(|c| c.target.entity == Some(food)).unwrap();
        let lanes = &row.replay_tick.candidates[index].decoder_inputs;
        for (v, expected) in lanes[3..6].iter().zip([-0.5, 0., 0.25]) {
            assert!((*v - expected).abs() < 1e-6);
        }
        let bytes = serde_json::to_vec(&host.checkpoint(&trainer).unwrap()).unwrap();
        let state: CpuCanonicalCheckpoint = serde_json::from_slice(&bytes).unwrap();
        assert!(CpuCanonicalHost::from_checkpoint(state.clone(), &legacy).is_err());
        let mut restored = CpuCanonicalHost::from_checkpoint(state, &trainer).unwrap();
        // Read from cloned worlds so this observation cannot advance either tracker.
        let observe = |host: &CpuCanonicalHost| {
            let mut world = host.world().clone();
            let homeostasis = world.organism_registry().get(id).unwrap().biochemistry().homeostasis;
            let frame = world.perception_frame(id, world.tick(), trainer.phenotype().sensor_profile(), homeostasis);
            serde_json::to_vec(&frame.unwrap()).unwrap()
        };
        assert_eq!(observe(&host), observe(&restored));
        let next = host.step(&trainer, 1.0).unwrap();
        let resumed = restored.step(&trainer, 1.0).unwrap();
        assert_eq!(serde_json::to_vec(&next.decisions).unwrap(), serde_json::to_vec(&resumed.decisions).unwrap());
    }
}

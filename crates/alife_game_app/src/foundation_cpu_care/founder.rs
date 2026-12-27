//! Device-free, zero-step source construction for disposable scenario discovery.
use std::path::Path;

/// Initialize only. This deliberately bypasses care episode preparation and its
/// teacher, biology, decision collection, replay, and optimizer paths.
pub fn initialize_cpu_care_founder(output: &Path, seed: u64) -> super::Result<serde_json::Value> {
    initialize_cpu_care_founder_for_profile(output, seed, alife_core::SensorProfile::GroundedTerrainVisionV1)
}

pub fn initialize_cpu_care_founder_for_profile(
    output: &Path,
    seed: u64,
    profile: alife_core::SensorProfile,
) -> super::Result<serde_json::Value> {
    let asset = crate::initial_n2048_care_asset_for_profile(seed, profile)?;
    alife_training::cpu::initialize_cpu_untrained_founder(output, seed, asset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_training::{cpu::read_cpu_founder_source, native_receipt::sha256};
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{collections::BTreeMap, fs, path::PathBuf};

    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let now = std::time::SystemTime::now();
            let ns = now.duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("alife-zero-step-founder-{}-{ns}-{id}", std::process::id());
            let root = std::env::temp_dir().join(name);
            fs::create_dir(&root).unwrap();
            Self(root)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    fn bytes(root: &Path) -> BTreeMap<String, Vec<u8>> {
        fs::read_dir(root)
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                let n = e.file_name().to_str().unwrap().to_owned();
                (n, fs::read(e.path()).unwrap())
            })
            .collect()
    }

    #[test]
    fn motion_founder_is_procedural_untrained_and_profile_pinned() {
        use alife_core::SensorProfile;
        let dir = Dir::new();
        let src = dir.0.join("motion");
        let profile = SensorProfile::GroundedTerrainMotionV3;
        let seed = 77_777;
        initialize_cpu_care_founder_for_profile(&src, seed, profile).unwrap();
        let source = read_cpu_founder_source(&src).unwrap();
        let handoff = source.handoff;
        assert_eq!(source.receipt["sensor_profile"], "GroundedTerrainMotionV3");
        assert_eq!(handoff.compiler_inputs.sensor_profile(), profile);
        assert_eq!(handoff.actor.optimizer_step, 0);
        assert_eq!(handoff.value.optimizer_step, 0);
        assert_eq!(source.receipt["training_rows"], 0);
        let (legacy, _) = crate::foundation_archived_success_replay::compile_source_with_inputs(
            crate::initial_n2048_care_asset(seed).unwrap(),
            seed,
            seed,
        )
        .unwrap();
        let digest = handoff.compiler_inputs.n2048_candidate_asset().unwrap().digest();
        assert!(handoff.actor.validate_for(&legacy, digest).is_err());
        let mut mislabeled = source.receipt;
        mislabeled["sensor_profile"] = json!("GroundedTerrainVisionV1");
        fs::write(src.join("cpu-cycle.json"), serde_json::to_vec(&mislabeled).unwrap()).unwrap();
        assert!(read_cpu_founder_source(&src).is_err());
    }

    #[test]
    fn motion_current_rejects_a_different_sensor_in_an_otherwise_valid_private_world() {
        use alife_core::{BrainScaleTier, FoundationWeightAsset, SensorProfile};
        use alife_training::{CheckpointSeedsV1, CurrentLifeCheckpointV1, CurrentTrainingCheckpointV1};
        use alife_world::persistence::{AssetManifest, PortableSaveFile, RuntimeConfig};
        let dir = Dir::new();
        let seed = 77_777;
        let private = |profile| {
            let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1).unwrap();
            let game = if profile == SensorProfile::GroundedObjectSlotsV1 {
                let asset = FoundationWeightAsset::builtin_nano512_v1(profile).unwrap();
                alife_world::create_canonical_new_game(&config, &asset).unwrap()
            } else {
                config.brain_class = BrainScaleTier::Standard2048;
                config.sensor_profile = profile;
                let asset = crate::initial_n2048_care_asset_for_profile(seed, profile).unwrap();
                alife_world::create_canonical_new_game_with_n2048_candidate(&config, &asset).unwrap()
            };
            let save = PortableSaveFile::from_headless_world(
                "motion-profile",
                &game.world,
                RuntimeConfig::deterministic_default(seed, config.brain_class),
                AssetManifest::empty(),
                game.creatures,
            )
            .unwrap();
            CurrentLifeCheckpointV1 {
                world_json: save.to_json_string_pretty().unwrap(),
                sleep_journal_json: String::new(),
                assets_base64: BTreeMap::new(),
            }
        };
        let motion = SensorProfile::GroundedTerrainMotionV3;
        let legacy = SensorProfile::GroundedTerrainVisionV1;
        for (expected, wrong) in [(motion, legacy), (legacy, motion)] {
            let src = dir.0.join(expected.raw().to_string());
            initialize_cpu_care_founder_for_profile(&src, seed, expected).unwrap();
            let mut current = CurrentTrainingCheckpointV1 {
                schema_version: 1,
                seed,
                founder_seed_base: seed,
                seeds: CheckpointSeedsV1 {
                    historical_freshness: "unknown".into(),
                    excluded_ranges: vec![[seed, seed]],
                    pending_range: None,
                },
                handoff: read_cpu_founder_source(&src).unwrap().handoff,
                life: Some(private(expected)),
                same_individual: None,
                terminal_disposition: None,
                training_attempt_origin: None,
                new_life_origin: None,
            };
            let raw = current.encode().unwrap();
            assert!(CurrentTrainingCheckpointV1::decode(&raw).unwrap().encode().unwrap() == raw);
            current.life = Some(private(wrong));
            assert!(current.encode().unwrap_err().to_string().contains("different motion profiles"));
            if expected == motion {
                current.life = Some(private(SensorProfile::GroundedObjectSlotsV1));
                assert!(current.encode().unwrap_err().to_string().contains("different motion profiles"));
            }
        }
    }

    #[test]
    fn untrained_founder_constructs_zero_state_and_admits_without_running_a_life() {
        let dir = Dir::new();
        let src = dir.0.join("source");
        let res = initialize_cpu_care_founder(&src, 77_777).unwrap();
        assert_eq!(res["mode"], "construction_only_zero_updates_v1");
        assert_eq!(res["founder_seed"], 77_777);
        let zeros = "world_steps training_rows actor_optimizer_updates value_optimizer_updates actor_optimizer_step value_optimizer_step";
        for k in zeros.split(' ') {
            assert_eq!(res[k], 0, "{k}");
        }
        assert_eq!(res["teacher_present"], false);
        assert_eq!(res["semantic_prior_enabled"], false);
        let frozen = bytes(&src);
        assert_eq!(frozen.len(), 6);
        let adm = read_cpu_founder_source(&src).unwrap();
        let (actor, value) = (&adm.handoff.actor, &adm.handoff.value);
        assert_eq!(actor.optimizer_step, 0);
        assert!(actor.first_moment.iter().chain(&actor.second_moment).all(|v| v.to_bits() == 0));
        assert!(actor.update_ages.iter().all(|age| *age == 0));
        assert_eq!(value.optimizer_step, 0);
        assert!(value.parameters.iter().all(|v| v.to_bits() == 0));
        assert_eq!(value.last_updated_policy_version, Some(1));
        assert_eq!(adm.handoff.policy_version, 1);
        assert_eq!(adm.receipt["mode"], "native_cpu_untrained_founder");
        assert_eq!(adm.receipt["fixture"], true);
        assert_eq!(adm.receipt["canonical_valid_decisions"], 0);
        let cand = adm.handoff.compiler_inputs.n2048_candidate_asset().unwrap();
        assert_eq!(cand.manifest().training_stage(), alife_core::TrainingStageManifest::bootstrap());
        let expected = crate::initial_n2048_care_asset(77_777).unwrap().encode_canonical().unwrap();
        assert_eq!(frozen["trained.alife-foundation"], expected);
        for (n, c) in &frozen {
            assert_eq!(res["source_sha256"][n], sha256(c));
        }
        let val = crate::validate_foundation_training_group_source(&src).unwrap();
        assert_eq!(val["source_execution_domain"], "native-cpu");
        let hist = dir.0.join("history.json");
        let pins: BTreeMap<_, _> =
            super::super::SOURCE_CORE_FILES.split(' ').map(|n| (n, sha256(&frozen[n]))).collect();
        let doc = json!({"schema":1,"kind":"mixed-care-seed-history","complete":true,
            "source_sha256":pins,"consumed_seed_ranges":[[77_777,77_777]],"assessment_seeds":[99_001],"imports":[]});
        fs::write(&hist, serde_json::to_vec(&doc).unwrap()).unwrap();
        let out = dir.0.join("never-run-assessment");
        let prov =
            crate::foundation_training_cycle::admit_native_cpu_care_assessment_seed(&src, &hist, &out, 99_001, false)
                .unwrap();
        assert_eq!(prov["training_seed_reserved"], false);
        assert!(!out.exists());
        assert_eq!(bytes(&src), frozen);
        assert!(initialize_cpu_care_founder(&src, 77_777).is_err());
        assert_eq!(bytes(&src), frozen);
    }
}

//! Device-free, zero-step source construction for disposable scenario discovery.
use std::path::Path;

/// Initialize only. This deliberately bypasses care episode preparation and its
/// teacher, biology, decision collection, replay, and optimizer paths.
pub fn initialize_cpu_care_founder(output: &Path, seed: u64) -> super::Result<serde_json::Value> {
    alife_training::cpu::initialize_cpu_untrained_founder(output, seed, crate::initial_n2048_care_asset(seed)?)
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

//! Native group admission is checked without constructing a device.
use super::*;
use crate::foundation_archived_success_replay::compile_source_with_inputs;
use alife_training::{
    FoundationTrainerCheckpoint, FoundationTrainingBackendV1, FoundationTrainingHandoffV1, PpoValueHeadCheckpoint,
};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Source(PathBuf);
impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn accepted_asset() -> (FoundationWeightAsset, u64) {
    static ASSET: std::sync::OnceLock<FoundationWeightAsset> = std::sync::OnceLock::new();
    let asset = ASSET.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/terrain-care-n2048-v2");
        let source =
            FoundationWeightAsset::decode_canonical(&fs::read(root.join("trained.alife-foundation")).unwrap()).unwrap();
        let receipt: FoundationAdaptationReceipt =
            serde_json::from_slice(&fs::read(root.join("adaptation.json")).unwrap()).unwrap();
        let (cur, _, _) = super::super::prepare_terrain_founder_refresh(&root, &receipt, &source).unwrap();
        assert!(cur.weights().iter().zip(source.weights()).all(|(a, b)| a.to_bits() == b.to_bits()));
        cur
    });
    (asset.clone(), 539_363_617)
}

fn fixture_bundle() -> (
    Source,
    FoundationWeightAsset,
    alife_core::PhenotypeCompilerInputs,
    FoundationTrainerCheckpoint,
    PpoValueHeadCheckpoint,
) {
    let (asset, founder_seed) = accepted_asset();
    let (p, inputs) = compile_source_with_inputs(asset.clone(), 872_991, founder_seed).unwrap();
    let n = p.synapses().len();
    let age = (1 << 24) + 17;
    let actor = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: p.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: age,
        config: AdamWConfig::default(),
        stage_mask: StageTrainableMask::all(&p).unwrap(),
        weights: asset.weights().to_vec(),
        first_moment: vec![0.125; n],
        second_moment: vec![0.25; n],
        update_ages: vec![age; n],
    };
    let value = PpoValueHeadCheckpoint {
        feature_count: p.neuron_count(),
        optimizer_step: age + 2,
        parameters: vec![0.125; (p.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(7),
    };
    let path = std::env::temp_dir().join(format!(
        "alife-native-group-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&path).unwrap();
    fs::write(path.join("trained.alife-foundation"), asset.encode_canonical().unwrap()).unwrap();
    let a_bytes = serde_json::to_vec(&actor).unwrap();
    let v_bytes = serde_json::to_vec(&value).unwrap();
    fs::write(path.join("actor-checkpoint.json"), &a_bytes).unwrap();
    fs::write(path.join("value-checkpoint.json"), &v_bytes).unwrap();
    let receipt = json!({
        "schema":1,"complete":true,"mode":"group50_shared_habitat","population":50,"seed":872991,
        "founder_seed_base":founder_seed,"policy_version":7,"biological_objective_version":2,
        "critic_objective_version":1,"next_cohort_optimizer_rebound":true,
        "new_asset_digest":digest(&asset),"actor_optimizer_step":actor.optimizer_step,
        "value_optimizer_step":value.optimizer_step,
        "actor_checkpoint_sha256":admission::hash(&a_bytes),
        "value_checkpoint_sha256":admission::hash(&v_bytes)
    });
    fs::write(path.join("group50.json"), serde_json::to_vec(&receipt).unwrap()).unwrap();
    (Source(path), asset, inputs, actor, value)
}

#[test]
fn group_native_admission_preserves_complete_learned_state_and_exact_large_ages() {
    let (source, _, _, actor, value) = fixture_bundle();
    let loaded = group_source(&source.0).unwrap();
    assert_eq!((loaded.actor.clone(), loaded.value.clone(), loaded.policy_version), (actor, value, 8));
    assert!(loaded.actor.update_ages.iter().all(|age| *age == (1 << 24) + 17));
    assert!(loaded.actor.first_moment.iter().all(|m| *m == 0.125));
    let v = validate_foundation_training_group_source(&source.0).unwrap();
    assert_eq!(v["actor_optimizer_step"], (1 << 24) + 17);
    assert_eq!(v["actor_update_age_max"], (1 << 24) + 17);
    assert_eq!(v["seed_reserved"], false);
    assert!(!source.0.join(".eat-held-food-owner.lock").exists());
}

#[test]
fn cpu_native_source_import_preserves_full_state_and_execution_domain_without_gpu() {
    let (source, asset, inputs, actor, value) = fixture_bundle();
    let handoff = FoundationTrainingHandoffV1::new(
        FoundationTrainingBackendV1::NativeCpu,
        7,
        inputs,
        actor.clone(),
        value.clone(),
    )
    .unwrap();
    fs::write(source.0.join("training-handoff.json"), serde_json::to_vec(&handoff).unwrap()).unwrap();
    let hashes: BTreeMap<_, _> =
        ["trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json", "training-handoff.json"]
            .into_iter()
            .map(|n| (n, admission::hash(&fs::read(source.0.join(n)).unwrap())))
            .collect();
    let receipt = json!({
        "schema_version":1,"complete":true,"mode":"native_cpu_fresh_cohort","backend":"native-cpu",
        "receipt_filename":"cpu-cycle.json","handoff_filename":"training-handoff.json",
        "seed":872991,"founder_seed_base":539_363_617,"policy_version":7,
        "biological_objective_version":2,"critic_objective_version":1,"objective_state_reset":false,
        "new_asset_digest":digest(&asset),"actor_optimizer_step":actor.optimizer_step,
        "value_optimizer_step":value.optimizer_step,"native_output_sha256":hashes
    });
    fs::remove_file(source.0.join("group50.json")).unwrap();
    fs::write(source.0.join("cpu-cycle.json"), serde_json::to_vec(&receipt).unwrap()).unwrap();
    fs::write(source.0.join("phase.txt"), "complete-fresh-cohort-cpu").unwrap();
    let loaded = group_source(&source.0).unwrap();
    assert_eq!((loaded.actor, loaded.value, loaded.policy_version), (actor, value, 8));
    let report = validate_foundation_training_group_source(&source.0).unwrap();
    assert_eq!(report["source_receipt_filename"], "cpu-cycle.json");
    assert_eq!(report["source_execution_domain"], "native-cpu");
    assert_eq!(report["seed_reserved"], false);
    fs::write(source.0.join("phase.txt"), "collecting-canonical-cpu").unwrap();
    assert!(group_source(&source.0).is_err());
}

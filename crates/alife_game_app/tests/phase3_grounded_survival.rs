#![cfg(feature = "gpu-tests")]

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::{BrainScaleTier, Vec3f};
use alife_game_app::{
    create_canonical_new_game_runtime, CanonicalNewGameLaunchRequest, LiveBrainCausalStage,
};
use alife_world::{AssetManifest, RuntimeConfig, WorldObjectKind};

const MAX_SLEEP_TO_ORDINARY_TICKS: usize = 384;
static NEXT_TEST_ROOT: AtomicU64 = AtomicU64::new(0);

fn new_game_request(label: &str) -> CanonicalNewGameLaunchRequest {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time must follow the Unix epoch")
        .as_nanos();
    let ordinal = NEXT_TEST_ROOT.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "alife-phase3-grounded-{label}-{}-{nonce}-{ordinal}",
        std::process::id()
    ));
    let mut config = RuntimeConfig::deterministic_default(240_825, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    std::fs::create_dir_all(root.join("assets"))
        .expect("isolated canonical New Game asset root must be creatable");
    CanonicalNewGameLaunchRequest {
        world_seed: 240_825,
        population: 4,
        disable_age_death: false,
        save_path: root.join("phase3-save.json"),
        asset_root: root.join("assets"),
        config,
        assets: AssetManifest::empty(),
    }
}

fn planar_distance(left: Vec3f, right: Vec3f) -> f32 {
    (left.x - right.x).hypot(left.z - right.z)
}

#[test]
fn ordinary_gpu_tick_reaches_registered_transaction_and_applies_contact_hazard() {
    let mut launched = create_canonical_new_game_runtime(new_game_request("hazard"))
        .expect("canonical New Game must launch on the required production GPU");
    let initial = launched.runtime.world_snapshot();
    let resource_founder = launched.receipt.founders[0].clone();
    let hazard_founder = launched.receipt.founders[1].clone();
    let food = initial
        .entity_id("food-01")
        .expect("one canonical resource");
    let hazard = initial
        .entity_id("hazard-01")
        .expect("one canonical hazard");
    assert_eq!(
        initial
            .object_snapshots()
            .iter()
            .filter(|object| object.kind == WorldObjectKind::Hazard)
            .count(),
        1
    );
    assert!(
        planar_distance(
            initial
                .entity(resource_founder.world_entity_id)
                .unwrap()
                .position,
            initial.entity(food).unwrap().position,
        ) <= initial.entity(food).unwrap().radius
    );
    assert!(
        planar_distance(
            initial
                .entity(hazard_founder.world_entity_id)
                .unwrap()
                .position,
            initial.entity(hazard).unwrap().position,
        ) <= initial.entity(hazard).unwrap().radius
    );

    for _ in 0..MAX_SLEEP_TO_ORDINARY_TICKS {
        let before = launched.runtime.world_snapshot();
        let summaries = launched
            .runtime
            .tick()
            .expect("ordinary production GPU tick");
        let Some(hazard_summary) = summaries.iter().find(|summary| {
            summary.organism_id == hazard_founder.organism_id
                && summary
                    .causal_stages
                    .contains(&LiveBrainCausalStage::ExecuteAction)
        }) else {
            continue;
        };
        let resource_summary = summaries
            .iter()
            .find(|summary| summary.organism_id == resource_founder.organism_id)
            .expect("resource-contacted founder must share the ordinary GPU batch");
        assert!(resource_summary
            .causal_stages
            .contains(&LiveBrainCausalStage::ExecuteAction));
        assert!(resource_summary.patch_sealed);
        assert!(hazard_summary.patch_sealed);
        let after = launched.runtime.world_snapshot();
        let biology_before = before
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("hazard-contacted founder before tick")
            .biochemistry();
        let biology_after = after
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("hazard-contacted founder after tick")
            .biochemistry();
        assert!(biology_after.body.health < biology_before.body.health);
        assert!(biology_after.body.injury > biology_before.body.injury);
        assert!(biology_after.homeostasis.drives.pain > biology_before.homeostasis.drives.pain);
        assert!(
            biology_after.homeostasis.hormones.cortisol
                > biology_before.homeostasis.hormones.cortisol
        );
        assert!(after
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("contacted founder remains registered")
            .lifecycle()
            .is_alive());
        return;
    }

    panic!("canonical newborns did not reach one ordinary production GPU action transaction");
}

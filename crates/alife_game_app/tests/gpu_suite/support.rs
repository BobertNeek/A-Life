#![cfg(feature = "gpu-tests")]

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::{
    BiochemistryState, BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity,
    FoundationWeightAsset, OrganismId, SensorProfile, Tick,
};
use alife_game_app::{
    create_canonical_new_game_runtime_with_founder, gpu_new_game_config_for_tier, CanonicalNewGameLaunchRequest,
    GpuLiveBrainRuntime, NewGameFounderSelection,
};
use alife_world::{AssetManifest, HeadlessWorld, WorldOrganismRecord};

static NEXT_ROOT: AtomicU64 = AtomicU64::new(0);

pub(super) fn isolated_root(label: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let seq = NEXT_ROOT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("alife-gpu-{label}-{}-{nonce}-{seq}", std::process::id()))
}

pub(super) struct CanonicalRuntimeFixture {
    pub root: PathBuf,
    pub asset_root: PathBuf,
    pub save_path: PathBuf,
    pub runtime: GpuLiveBrainRuntime,
    #[cfg(feature = "production-voxel-frontend")]
    pub exact_save: alife_world::PortableSaveFile,
    pub organisms: Vec<OrganismId>,
}

pub(super) fn canonical_runtime(label: &str, seed: u64, population: u16) -> CanonicalRuntimeFixture {
    let root = isolated_root(label);
    let asset_root = root.join("assets");
    let save_path = root.join("save.json");
    fs::create_dir_all(&asset_root).unwrap();
    let created = create_canonical_new_game_runtime_with_founder(
        CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population,
            disable_age_death: false,
            save_path: save_path.clone(),
            asset_root: asset_root.clone(),
            config: gpu_new_game_config_for_tier(seed, BrainScaleTier::Nano512),
            assets: AssetManifest::empty(),
        },
        NewGameFounderSelection::BuiltinNano512,
    )
    .unwrap();
    assert_eq!(created.exact_save.config.brain_class, BrainScaleTier::Nano512);
    let mut organisms: Vec<_> =
        created.runtime.world_snapshot().organism_registry().iter().map(|r| r.organism_id()).collect();
    organisms.sort_by_key(|id| id.raw());
    assert_eq!(organisms.len(), usize::from(population));
    CanonicalRuntimeFixture {
        root,
        asset_root,
        save_path,
        runtime: created.runtime,
        #[cfg(feature = "production-voxel-frontend")]
        exact_save: created.exact_save,
        organisms,
    }
}

pub(super) fn register_founders(
    world: &mut HeadlessWorld,
    entries: &[(OrganismId, alife_core::WorldEntityId, u64)],
    tier: BrainScaleTier,
) {
    let profile = SensorProfile::GroundedObjectSlotsV1;
    let (asset, class_id) = match tier {
        BrainScaleTier::Standard2048 => {
            (FoundationWeightAsset::builtin_n2048_v1(profile).unwrap(), BrainCapacityClass::N2048_ID)
        }
        _ => (FoundationWeightAsset::builtin_nano512_v1(profile).unwrap(), BrainCapacityClass::N512_ID),
    };
    let m = asset.manifest();
    let foundation = FoundationGeneticIdentity::new(
        m.foundation_id().raw(),
        m.foundation_version().raw() as u16,
        m.compatibility_family_id().raw(),
        class_id,
    )
    .unwrap();
    for &(org_id, entity_id, seed) in entries {
        let genome = CreatureGenome::early_mammal_founder(seed, foundation).unwrap();
        let phenotype = genome.express().unwrap();
        let bio = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(org_id, entity_id, genome, phenotype, bio, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }
}

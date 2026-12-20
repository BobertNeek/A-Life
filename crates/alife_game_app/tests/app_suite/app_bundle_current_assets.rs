//! CPU-only bundle admission against current organism authority and approved art.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use alife_game_app::{
    ca12_workspace_root, default_app_bundle_manifest_path, default_environment_manifest_path,
    load_visible_world_from_p34_save, select_environment_scenario, validate_app_bundle_manifest, EnvironmentManifest,
    GameAppShellError, CA10_ENVIRONMENT_MANIFEST_SCHEMA, CA10_ENVIRONMENT_MANIFEST_SCHEMA_VERSION,
    CA12_MAX_BUNDLE_FILE_BYTES,
};
use alife_world::{PortableSaveFile, WorldObjectKind};
use serde_json::Value;

struct CurrentBundleFixture {
    root: PathBuf,
    manifest: Value,
}

impl CurrentBundleFixture {
    fn new() -> Self {
        let workspace = ca12_workspace_root();
        let root = workspace.join("target").join(format!(
            "current-bundle-admission-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let relative = PathBuf::from("crates/alife_world/tests/fixtures/production_voxel");
        let source = workspace.join(&relative);
        let destination = root.join(&relative);
        // The developer's GPU cache can hold gigabytes of unrelated learned state.
        fs::create_dir_all(destination.join("assets")).unwrap();
        for file in ["tiny_config.json", "tiny_asset_manifest.json", "assets/tiny_generated_weights_ref.json"] {
            fs::copy(source.join(file), destination.join(file)).unwrap();
        }
        // Exercise the save shipped by the package builder. Regenerating it
        // here would hide schema drift from the loader used at startup.
        let save = PortableSaveFile::from_json_file(source.join("tiny_save.json")).unwrap();
        save.validate_with_asset_root(&source).unwrap();
        save.to_json_file(destination.join("tiny_save.json")).unwrap();
        let mut environment: Value =
            serde_json::from_slice(&fs::read(default_environment_manifest_path()).unwrap()).unwrap();
        environment["scenarios"][0]["fixture_root"] =
            serde_json::json!(root.join("crates/alife_world/tests/fixtures/production_voxel"));
        fs::write(root.join("environment_manifest.json"), serde_json::to_vec(&environment).unwrap()).unwrap();
        let mut manifest: Value =
            serde_json::from_slice(&fs::read(default_app_bundle_manifest_path()).unwrap()).unwrap();
        manifest["environment_manifest"] =
            serde_json::json!(workspace_relative(&root.join("environment_manifest.json")));
        for entry in manifest["entries"].as_array_mut().unwrap() {
            entry["relative_path"] =
                serde_json::json!(workspace_relative(&root.join(entry["relative_path"].as_str().unwrap())));
        }
        Self { root, manifest }
    }

    fn write_manifest(&self) -> PathBuf {
        let path = self.root.join("app_bundle_manifest.json");
        fs::write(&path, serde_json::to_vec(&self.manifest).unwrap()).unwrap();
        path
    }

    fn entry_path(&self, id: &str) -> PathBuf {
        let entry = self.manifest["entries"].as_array().unwrap().iter().find(|entry| entry["id"] == id).unwrap();
        ca12_workspace_root().join(entry["relative_path"].as_str().unwrap())
    }
}

impl Drop for CurrentBundleFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn workspace_relative(path: &Path) -> String {
    path.strip_prefix(ca12_workspace_root()).unwrap().to_string_lossy().replace('\\', "/")
}

#[test]
fn shipped_demo_uses_current_untrained_founders() {
    let selection = select_environment_scenario(default_environment_manifest_path(), None).unwrap();
    let save = PortableSaveFile::from_json_file(selection.launch.save_path).unwrap();
    assert_eq!(save.world.tick, alife_core::Tick::ZERO);
    assert!(save.creatures.iter().all(|c| c.gpu_brain.is_none()));
    let config = alife_world::CanonicalNewGameConfig::phase3(save.deterministic_seed, 3).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let founders = alife_world::create_canonical_new_game(&config, &foundation).unwrap();
    assert_eq!(save.creatures, founders.creatures);
    let world = save.restore_headless_world().unwrap();
    for creature in &save.creatures {
        let stored = world.organism_registry().get(creature.organism_id).unwrap();
        let newborn = founders.world.organism_registry().get(creature.organism_id).unwrap();
        assert_eq!(stored.genome(), newborn.genome());
        assert_eq!(stored.biochemistry(), newborn.biochemistry());
    }
}

#[test]
fn full_current_bundle_accepts_pretty_saves_and_canonical_production_assets() {
    let fixture = CurrentBundleFixture::new();
    let manifest_path = default_environment_manifest_path();
    let manifest = EnvironmentManifest::from_json_file(&manifest_path).unwrap();
    manifest.validate(&manifest_path).unwrap();
    assert_eq!(manifest.schema, CA10_ENVIRONMENT_MANIFEST_SCHEMA);
    assert_eq!(manifest.schema_version, CA10_ENVIRONMENT_MANIFEST_SCHEMA_VERSION);
    assert_eq!(manifest.default_scenario_id, "production-voxel");
    assert_eq!(manifest.scenario_ids(), vec!["production-voxel"]);

    let selection = select_environment_scenario(fixture.root.join("environment_manifest.json"), None).unwrap();
    assert_eq!(selection.entry.id, "production-voxel");
    assert!(selection.launch.fixture_root.ends_with("crates/alife_world/tests/fixtures/production_voxel"));
    let visible = load_visible_world_from_p34_save(&selection.launch).unwrap();
    assert_eq!(visible.seed, 4242);
    assert_eq!(visible.object_count, 12);
    assert_eq!(visible.kind_count(WorldObjectKind::Agent), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Food), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Hazard), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Obstacle), 3);
    let bytes = fs::metadata(fixture.entry_path("production-voxel-save")).unwrap().len();
    assert!(bytes > CA12_MAX_BUNDLE_FILE_BYTES);
    let summary = validate_app_bundle_manifest(fixture.write_manifest()).unwrap();
    assert_eq!(summary.config_entries, fixture.manifest["entries"].as_array().unwrap().len());
    assert_eq!(summary.shader_assets, summary.discovered_shader_assets);
    assert!(summary.shader_discovery_complete);
    assert!(summary.production_voxel_generated_assets > 0);
    assert!(summary.largest_file_bytes >= summary.largest_production_asset_bytes);
    summary.validate().unwrap();

    // A validated bundle summary cannot omit its approved asset size or claim
    // that an admitted asset is larger than every admitted file.
    let mut corrupted = summary.clone();
    corrupted.largest_production_asset_bytes = 0;
    assert!(corrupted.validate().is_err());
    corrupted = summary.clone();
    corrupted.largest_file_bytes = summary.largest_production_asset_bytes - 1;
    assert!(corrupted.validate().is_err());
}

#[test]
fn full_current_bundle_rejects_missing_save_and_incomplete_runtime_shader_inventory() {
    let mut fixture = CurrentBundleFixture::new();
    // Isolate inventory errors with one real verified asset. The positive
    // test above checks all shipping assets and their digests.
    let workspace = ca12_workspace_root();
    let relative = fixture.manifest["production_voxel_asset_manifest"].as_str().unwrap();
    let mut assets: Value = serde_json::from_slice(&fs::read(workspace.join(relative)).unwrap()).unwrap();
    let entries = assets["entries"].as_array_mut().unwrap();
    let index = entries.iter().enumerate().min_by_key(|(_, e)| e["size_bytes"].as_u64()).unwrap().0;
    entries.swap(0, index);
    entries.truncate(1);
    let file = entries[0]["local_path"].as_str().unwrap();
    let manifest = fixture.root.join(relative);
    fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    fs::create_dir_all(fixture.root.join(file).parent().unwrap()).unwrap();
    fs::copy(workspace.join(file), fixture.root.join(file)).unwrap();
    fs::write(&manifest, serde_json::to_vec(&assets).unwrap()).unwrap();
    fixture.manifest["production_voxel_asset_manifest"] = serde_json::json!(workspace_relative(&manifest));

    let save_index = fixture.manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .position(|entry| entry["id"] == "production-voxel-save")
        .unwrap();
    let original_path = fixture.manifest["entries"][save_index]["relative_path"].clone();
    // Leave the environment's valid startup save intact so this isolates the
    // bundle registry's own required-file rejection.
    fixture.manifest["entries"][save_index]["relative_path"] =
        serde_json::json!(workspace_relative(&fixture.root.join("missing_save.json")));
    assert!(matches!(
        validate_app_bundle_manifest(fixture.write_manifest()),
        Err(GameAppShellError::VisibleWorldMismatch { message: "required app bundle entry is missing" })
    ));
    fixture.manifest["entries"][save_index]["relative_path"] = original_path;

    let shaders = fixture.manifest["shader_assets"].clone();
    for id in ["closed-loop-recurrent", "hearthling-fur", "island-terrain"] {
        fixture.manifest["shader_assets"] = shaders.clone();
        fixture.manifest["shader_assets"].as_array_mut().unwrap().retain(|shader| shader["id"] != id);
        assert!(validate_app_bundle_manifest(fixture.write_manifest()).is_err(), "missing {id}");
    }
    fixture.manifest["shader_assets"] = shaders.clone();
    fixture.manifest["shader_assets"].as_array_mut().unwrap().push(serde_json::json!({
        "id": "offline-training-rollout",
        "relative_path": "crates/alife_gpu_backend/shaders/training_rollout.wgsl",
        "required": true
    }));
    assert!(validate_app_bundle_manifest(fixture.write_manifest()).is_err());
    fixture.manifest["shader_assets"] = shaders;
    // A valid config/asset bundle isolates the missing-shader contract. The
    // full-bundle test separately covers authoritative portable-save entries.
    fixture.manifest["entries"].as_array_mut().unwrap().retain(|entry| entry["kind"] != "portable-save");
    let shader = fixture.manifest["shader_assets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|shader| shader["relative_path"] == "crates/alife_gpu_backend/shaders/closed_loop_recurrent.wgsl")
        .unwrap();
    shader["relative_path"] = serde_json::json!("crates/alife_gpu_backend/shaders/missing_recurrent.wgsl");
    let err = validate_app_bundle_manifest(fixture.write_manifest()).unwrap_err().to_string();
    assert!(err.contains("required shader asset is missing"));
}

use crate::prelude::*;

use super::*;

#[path = "test_fixtures.rs"]
pub(crate) mod fixtures;

struct CurrentAppFixtures {
    root: PathBuf,
}

impl CurrentAppFixtures {
    fn new() -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let root = ca12_workspace_root().join("target").join(format!(
            "app-test-fixtures-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for name in ["p34", "production_voxel"] {
            let relative = PathBuf::from("crates/alife_world/tests/fixtures").join(name);
            let source = ca12_workspace_root().join(&relative);
            let destination = root.join(&relative);
            copy_test_fixture_tree(&source, &destination);
            let population = if name == "p34" { 1 } else { 3 };
            let save = fixtures::current_scene_save(&source, population);
            std::fs::write(
                destination.join("tiny_save.json"),
                serde_json::to_vec(&save).unwrap(),
            )
            .unwrap();
        }
        let mut environment: serde_json::Value =
            serde_json::from_slice(&std::fs::read(default_environment_manifest_path()).unwrap())
                .unwrap();
        environment["scenarios"][0]["fixture_root"] =
            serde_json::json!(root.join("crates/alife_world/tests/fixtures/production_voxel"));
        std::fs::write(
            root.join("environment_manifest.json"),
            serde_json::to_vec_pretty(&environment).unwrap(),
        )
        .unwrap();
        let mut bundle: serde_json::Value =
            serde_json::from_slice(&std::fs::read(default_app_bundle_manifest_path()).unwrap())
                .unwrap();
        bundle["environment_manifest"] = serde_json::json!(root
            .join("environment_manifest.json")
            .strip_prefix(ca12_workspace_root())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/"));
        for entry in bundle["entries"].as_array_mut().unwrap() {
            let relative = entry["relative_path"].as_str().unwrap();
            entry["relative_path"] = serde_json::json!(root
                .join(relative)
                .strip_prefix(ca12_workspace_root())
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/"));
        }
        std::fs::write(
            root.join("app_bundle_manifest.json"),
            serde_json::to_vec_pretty(&bundle).unwrap(),
        )
        .unwrap();
        Self { root }
    }

    fn environment_manifest(&self) -> PathBuf {
        self.root.join("environment_manifest.json")
    }

    fn bundle_manifest(&self) -> PathBuf {
        self.root.join("app_bundle_manifest.json")
    }
}

impl Drop for CurrentAppFixtures {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}

fn copy_test_fixture_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let destination = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_test_fixture_tree(&entry.path(), &destination);
        } else {
            std::fs::copy(entry.path(), destination).unwrap();
        }
    }
}

fn path_ends_with(path: &Path, suffix: &str) -> bool {
    path.to_string_lossy().replace('\\', "/").ends_with(suffix)
}

#[test]
fn ca10_environment_manifest_validates_and_selects_default_production_voxel() {
    let manifest_path = default_environment_manifest_path();
    let manifest = EnvironmentManifest::from_json_file(&manifest_path).unwrap();
    manifest.validate(&manifest_path).unwrap();
    assert_eq!(manifest.schema, CA10_ENVIRONMENT_MANIFEST_SCHEMA);
    assert_eq!(
        manifest.schema_version,
        CA10_ENVIRONMENT_MANIFEST_SCHEMA_VERSION
    );
    assert_eq!(manifest.default_scenario_id, "production-voxel");
    assert_eq!(manifest.scenario_ids(), vec!["production-voxel"]);

    let fixtures = CurrentAppFixtures::new();
    let selection = select_environment_scenario(fixtures.environment_manifest(), None).unwrap();
    assert_eq!(selection.entry.id, "production-voxel");
    assert!(path_ends_with(
        &selection.launch.fixture_root,
        "crates/alife_world/tests/fixtures/production_voxel"
    ));
    let visible = load_visible_world_from_p34_save(&selection.launch).unwrap();
    assert_eq!(visible.seed, 4242);
    assert_eq!(visible.object_count, 12);
    assert_eq!(visible.kind_count(WorldObjectKind::Agent), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Food), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Hazard), 3);
    assert_eq!(visible.kind_count(WorldObjectKind::Obstacle), 3);
}

#[test]
fn ca12_app_bundle_manifest_rejects_missing_shader_assets() {
    let fixtures = CurrentAppFixtures::new();
    let mut broken: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.bundle_manifest()).unwrap()).unwrap();
    // A valid config/asset bundle isolates the missing-shader contract. The
    // full-bundle test separately covers authoritative portable-save entries.
    broken["entries"]
        .as_array_mut()
        .unwrap()
        .retain(|entry| entry["kind"] != "portable-save");
    let shader = broken["shader_assets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|shader| {
            shader["relative_path"] == "crates/alife_gpu_backend/shaders/closed_loop_recurrent.wgsl"
        })
        .unwrap();
    shader["relative_path"] =
        serde_json::json!("crates/alife_gpu_backend/shaders/missing_recurrent.wgsl");
    let path = std::env::temp_dir().join("alife_ca12_broken_shader_manifest.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&broken).unwrap()).unwrap();
    let err = validate_app_bundle_manifest(&path).unwrap_err().to_string();
    assert!(err.contains("required shader asset is missing"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn sleep_and_pain_override_action_visual_states_without_cognitive_mutation() {
    let mut homeostasis = HomeostaticSnapshot::baseline(Tick::new(11));
    homeostasis.drives.pain = 0.80;
    let pain_visual = creature_visual_snapshot_from_parts(
        OrganismId(1),
        WorldEntityId(1),
        Vec3f::ZERO,
        None,
        None,
        &homeostasis,
        SleepPhase::Awake,
        Some(ActionKind::Move),
    )
    .unwrap();
    assert_eq!(pain_visual.animation, CreatureAnimationState::Hurt);
    assert_eq!(pain_visual.expression, CreatureExpressionState::Pained);

    let sleep_visual = creature_visual_snapshot_from_parts(
        OrganismId(1),
        WorldEntityId(1),
        Vec3f::ZERO,
        None,
        None,
        &homeostasis,
        SleepPhase::Consolidating,
        Some(ActionKind::Move),
    )
    .unwrap();
    assert_eq!(sleep_visual.animation, CreatureAnimationState::Sleeping);
    assert_eq!(sleep_visual.expression, CreatureExpressionState::Tired);
}

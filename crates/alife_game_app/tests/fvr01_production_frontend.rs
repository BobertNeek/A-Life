#[cfg(feature = "gpu-runtime")]
use alife_game_app::ProductionFrontendProfileId;
use alife_game_app::{default_environment_manifest_path, select_environment_scenario};

#[cfg(feature = "gpu-runtime")]
use alife_game_app::{
    run_production_voxel_frontend_dry_run, ProductionAppState, FVR01_PRODUCTION_FRONTEND_SCHEMA,
};
#[cfg(feature = "gpu-runtime")]
use alife_world::FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA;

#[cfg(feature = "gpu-runtime")]
#[path = "support/current_production_launch.rs"]
mod current_production_launch;

#[test]
fn fvr01_default_environment_selects_production_voxel_not_alpha() {
    let manifest_path = default_environment_manifest_path();
    let selection = select_environment_scenario(&manifest_path, None).unwrap();
    assert_eq!(selection.entry.id, "production-voxel");
    assert_eq!(selection.entry.title, "A-Life Voxel Frontend");
    assert!(selection.entry.player_visible);
    assert!(selection.entry.tags.iter().any(|tag| tag == "production"));
    assert!(selection.entry.tags.iter().any(|tag| tag == "voxel"));
    assert!(!selection.entry.tags.iter().any(|tag| tag == "alpha"));
}

#[test]
#[cfg(feature = "gpu-runtime")]
fn fvr01_dry_run_uses_real_save_and_production_state_pipeline() {
    let fixture = current_production_launch::CurrentProductionLaunchFixture::new();
    let launch = fixture.launch.clone();
    let summary = run_production_voxel_frontend_dry_run(&launch).unwrap();
    assert_eq!(summary.schema, FVR01_PRODUCTION_FRONTEND_SCHEMA);
    assert_eq!(
        summary.profile_id,
        ProductionFrontendProfileId::MinSpecComfort1080p
    );
    assert_eq!(
        summary.state_trace,
        vec![
            ProductionAppState::Boot,
            ProductionAppState::ValidateRuntime,
            ProductionAppState::LoadAssets,
            ProductionAppState::LoadOrCreateWorld,
            ProductionAppState::Running,
            ProductionAppState::Shutdown,
        ]
    );
    assert_eq!(
        summary.state_labels(),
        vec![
            "Boot",
            "ValidateRuntime",
            "LoadAssets",
            "LoadOrCreateWorld",
            "Running",
            "Shutdown"
        ]
    );
    assert_eq!(summary.window_title, "A-Life Voxel Frontend");
    assert_eq!(summary.renderer_profile, "internal-layered-grid");
    assert!(summary.real_save_loaded);
    assert!(!summary.mock_data_source);
    assert_eq!(
        summary.save_metadata.selected_profile,
        "MinSpecComfort1080p"
    );
    assert_eq!(summary.save_metadata.profile_budget_version, 1);
    assert_eq!(
        summary.save_path.file_name().and_then(|name| name.to_str()),
        Some("tiny_save.json")
    );
    assert_eq!(
        summary
            .asset_manifest_path
            .file_name()
            .and_then(|name| name.to_str()),
        Some("tiny_asset_manifest.json")
    );
    assert!(!summary.diagnostics.selected_backend.is_empty());
    assert!(!summary.diagnostics.renderer_profile.is_empty());
    assert!(!summary.diagnostics.save_path.as_os_str().is_empty());
    assert!(!summary
        .diagnostics
        .asset_manifest_path
        .as_os_str()
        .is_empty());
}

#[test]
#[cfg(feature = "gpu-runtime")]
fn fvr01_minimum_profile_is_available_as_hard_fallback_floor() {
    let fixture = current_production_launch::CurrentProductionLaunchFixture::new();
    let mut launch = fixture.launch.clone();
    launch.profile_id = ProductionFrontendProfileId::MinimumSettings30x30;
    launch.population = Some(30);
    launch.dry_run = true;
    let summary = run_production_voxel_frontend_dry_run(&launch).unwrap();
    assert_eq!(
        summary.profile_id,
        ProductionFrontendProfileId::MinimumSettings30x30
    );
    assert_eq!(summary.effective_population, 30);
    assert_eq!(summary.profile_budget.target_fps, 30);
    assert_eq!(summary.profile_budget.active_chunk_cap, 128);
    assert_eq!(
        summary.save_metadata.selected_profile,
        "MinimumSettings30x30"
    );
    assert!(summary.profile_budget.hard_floor);
    assert_eq!(
        summary.save_metadata.voxel_backend_schema.as_deref(),
        Some(FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA)
    );
    assert!(summary.save_metadata.voxel_visible_chunk_signatures > 0);
    assert!(summary.save_metadata.voxel_materialized_chunks > 0);
    assert!(summary.save_metadata.voxel_resource_hazard_refs > 0);
    assert!(
        summary.save_metadata.voxel_stable_selection_refs >= summary.save_metadata.creature_count
    );
    assert!(
        summary.save_metadata.voxel_dirty_region_count
            <= summary.save_metadata.voxel_visible_chunk_signatures
    );
}

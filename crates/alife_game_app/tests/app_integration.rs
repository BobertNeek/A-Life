mod app_suite {
    mod app_bundle_current_assets;
    mod canonical_new_game_lifecycle;
    mod cpu_policy_boundary;
    #[cfg(any(feature = "bevy-app", feature = "gpu-runtime"))]
    #[path = "../support/current_production_launch.rs"]
    mod current_production_launch;
    mod fvr01_production_frontend;
    mod fvr03_voxel_renderer;
}

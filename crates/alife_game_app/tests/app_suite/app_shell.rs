use alife_core::PolicyBackend;
use alife_game_app::{GraphicalBrainPolicyMode, ProductionFrontendProfileId, ProductionVoxelLaunchConfig};

#[test]
fn graphical_product_default_is_gpu_required() {
    let launch = ProductionVoxelLaunchConfig::from_manifest(
        alife_game_app::default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    )
    .unwrap();
    assert_eq!(launch.app_launch.brain_policy, PolicyBackend::NeuralClosedLoopGpu);
    assert_eq!(launch.gpu_mode, GraphicalBrainPolicyMode::GpuRequired);
    assert!(launch.app_launch.brain_policy.requires_gpu());
}

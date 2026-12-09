use alife_core::PolicyBackend;
use alife_game_app::{
    load_geneforge_creature_part_catalog, resolve_creature_part_display_sources,
    GraphicalBrainPolicyMode, ProductionFrontendProfileId, ProductionVoxelLaunchConfig,
};
use alife_world::{CreatureAppearanceGenome, CreaturePartFamilyId};

#[test]
fn graphical_product_default_is_gpu_required() {
    let launch = ProductionVoxelLaunchConfig::from_manifest(
        alife_game_app::default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    )
    .unwrap();
    assert_eq!(
        launch.app_launch.brain_policy,
        PolicyBackend::NeuralClosedLoopGpu
    );
    assert_eq!(launch.gpu_mode, GraphicalBrainPolicyMode::GpuRequired);
    assert!(launch.app_launch.brain_policy.requires_gpu());
}

#[test]
fn display_resolution_keeps_unknown_saved_part_id_byte_for_byte() {
    let mut appearance = CreatureAppearanceGenome::founder_for_species(0, 73);
    appearance.part_sources.head = CreaturePartFamilyId(999);
    let before = serde_json::to_vec(&appearance).unwrap();

    let display = resolve_creature_part_display_sources(
        appearance.part_sources,
        &load_geneforge_creature_part_catalog().unwrap(),
    )
    .unwrap();

    assert!(display.warning.is_some());
    assert_eq!(display.saved_sources.head, CreaturePartFamilyId(999));
    assert_eq!(
        display.displayed_sources.head,
        display.displayed_sources.torso
    );
    assert!(display.display_only);
    assert!(display.warning.unwrap().visible_message().contains("999"));
    assert_eq!(serde_json::to_vec(&appearance).unwrap(), before);
    let roundtrip: CreatureAppearanceGenome = serde_json::from_slice(&before).unwrap();
    assert_eq!(roundtrip.part_sources.head, CreaturePartFamilyId(999));
    assert_eq!(serde_json::to_vec(&roundtrip).unwrap(), before);
}

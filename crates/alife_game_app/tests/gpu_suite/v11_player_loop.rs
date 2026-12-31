//! Player-loop integration: spatial teaching, GPU ticks, recovery sleep,
//! and managed breeding with lineage archives.
#![cfg(feature = "gpu-tests")]

use std::fs;

use alife_archive::LineageLibraryConfig;
use alife_core::{
    ArchiveLearnedCapturePolicy, BrainScaleTier, OrganismId, SensorProfile, TeacherPerceptionChannel, Tick, Vec3f,
};
use alife_game_app::{produce_habitat_lab_explicit_breed_receipt, GpuLiveBrainRuntime};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{
    persistence::{AssetManifest, CreatureSaveState, PortableSaveFile, RuntimeConfig},
    CreatureAppearanceGenome, Habitat, HabitatActor, HabitatAuthority, HabitatId, HabitatMode, HeadlessScenarioBuilder,
};

fn player_loop_base_save(runtime: &GpuLiveBrainRuntime) -> PortableSaveFile {
    let world = runtime.world_snapshot();
    let creatures = world
        .organism_registry()
        .iter()
        .map(|record| {
            CreatureSaveState::from_record(record, BrainScaleTier::Standard2048, CreatureAppearanceGenome::default())
        })
        .collect();
    let mut config = RuntimeConfig::deterministic_default(13_001, BrainScaleTier::Standard2048);
    config.features.gpu_backend_enabled = true;
    PortableSaveFile::from_headless_world("task-13-v11-player-loop", &world, config, AssetManifest::empty(), creatures)
        .unwrap()
}

#[test]
fn v11_player_actions_execute_live_school_and_managed_breeding() {
    let organism_id = OrganismId(1);
    let managed_id = HabitatId::new(2).unwrap();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let mut world = HeadlessScenarioBuilder::new(13_001)
        .agent("learner", organism_id, Vec3f::ZERO)
        .agent("parent-b", OrganismId(2), Vec3f::new(-1.0, 0.0, 0.0))
        .social_agent("teacher", OrganismId(3), Vec3f::new(0.5, 0.0, 0.0), 0.75)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
        .build()
        .unwrap();
    let teacher_entity = world.entity_id("teacher").unwrap();
    world
        .grounded_teacher_actor(teacher_entity)
        .unwrap()
        .emit_perceptual_cue(&mut world, "teacher-word", 77, TeacherPerceptionChannel::Hearing, None)
        .unwrap();
    let (learner_entity, parent_b_entity) = (world.entity_id("learner").unwrap(), world.entity_id("parent-b").unwrap());
    super::support::register_founders(
        &mut world,
        &[(organism_id, learner_entity, 13_001), (OrganismId(2), parent_b_entity, 13_002)],
        BrainScaleTier::Standard2048,
    );
    let mut authority = HabitatAuthority::new(vec![
        Habitat::new(HabitatId::DEFAULT_WILD, "Wild", HabitatMode::Wild).unwrap(),
        Habitat::new(managed_id, "Managed Nursery", HabitatMode::Managed).unwrap(),
    ])
    .unwrap();
    for id in [organism_id, OrganismId(2)] {
        authority.register_creature(id, managed_id, Tick::ZERO).unwrap();
    }
    world.replace_habitat_authority(authority).unwrap();

    let archive_root = super::support::isolated_root("v11-player-actions");
    let _ = fs::remove_dir_all(&archive_root);
    let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
        world,
        13_001,
        BrainScaleTier::Standard2048,
        SensorProfile::GroundedObjectSlotsV1,
        LineageLibraryConfig::profile_default(&archive_root),
        "task-13-v11-player-actions",
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )
    .unwrap();

    let education = runtime.authorize_structured_education(organism_id, managed_id, HabitatActor::Teacher).unwrap();
    let summaries = runtime.execute_structured_education(education).unwrap();
    let s = summaries.iter().find(|s| s.organism_id == organism_id).unwrap();
    assert_eq!((s.tick_before, s.tick_after, s.patch_sealed, s.learning_updates), (Tick::ZERO, Tick::new(1), true, 1));
    assert!(runtime.sealed_patches().iter().any(|p| p.pre_action().organism_id == organism_id));

    let durable_root = archive_root.join("focused-durable");
    let (asset_root, save_path) = (durable_root.join("assets"), durable_root.join("player-actions.json"));
    fs::create_dir_all(&asset_root).unwrap();
    runtime.attach_durable_checkpoint_boundary(&save_path, &asset_root, player_loop_base_save(&runtime)).unwrap();

    let breeding =
        produce_habitat_lab_explicit_breed_receipt(&runtime.world_snapshot(), organism_id, managed_id, OrganismId(2))
            .unwrap();
    let before_stale = runtime.world_snapshot().canonical_signature_digest().unwrap();
    let stale = alife_world::HabitatBreedingReceipt { tick: Tick::ZERO, ..breeding.clone() };
    assert!(runtime.apply_managed_breed_receipt(stale, OrganismId(4), 0xBEEF_1301).is_err());
    assert_eq!(runtime.world_snapshot().canonical_signature_digest().unwrap(), before_stale);

    let child_id = runtime.execute_managed_breed(breeding).unwrap();
    // The external teacher already owns ID 3, even without a resident brain.
    assert_eq!(child_id, OrganismId(4));
    let child_world = runtime.world_snapshot();
    assert_eq!(child_world.entity(child_world.entity_id("teacher").unwrap()).unwrap().organism_id, Some(OrganismId(3)));
    assert!(child_world.organism_registry().get(child_id).unwrap().archive().birth_manifest_digest().is_some());
    assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(3));
    assert!(runtime
        .capture_portable_checkpoint()
        .unwrap()
        .creatures
        .into_iter()
        .any(|c| c.organism_id == child_id && c.gpu_brain.is_some()));
    assert_eq!(child_world.habitat_authority().membership(child_id).map(|m| m.habitat_id), Some(managed_id));

    drop(runtime);
    fs::remove_dir_all(&archive_root).unwrap();
}

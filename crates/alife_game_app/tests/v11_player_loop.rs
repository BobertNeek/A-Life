//! Player-loop integration: spatial teaching, GPU ticks, recovery sleep,
//! and managed breeding with lineage archives.
#![cfg(feature = "gpu-tests")]

use std::fs;

use alife_archive::LineageLibraryConfig;
use alife_core::{
    ArchiveLearnedCapturePolicy, BrainCapacityClass, BrainScaleTier, FoundationGeneticIdentity,
    FoundationWeightAsset, OrganismId, SensorProfile, TeacherPerceptionChannel, Tick, Vec3f,
};
use alife_game_app::{produce_habitat_lab_explicit_breed_receipt, GpuLiveBrainRuntime};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{
    persistence::{
        AssetManifest, CreatureMindSaveSummary, CreatureSaveState, LearningTraceSaveSummary,
        PortableAssetDigest, PortableSaveFile, RuntimeConfig, WeightLayerSaveSummary,
    },
    CreatureAppearanceGenome, Habitat, HabitatActor, HabitatAuthority, HabitatId, HabitatMode,
    HeadlessScenarioBuilder, WorldOrganismRecord,
};

fn player_loop_base_save(runtime: &GpuLiveBrainRuntime) -> PortableSaveFile {
    let world = runtime.world_snapshot();
    let creatures = world
        .organism_registry()
        .iter()
        .map(|record| {
            let organism_id = record.organism_id();
            let biochemistry = *record.biochemistry();
            let genetic_fixed_digest = PortableAssetDigest::for_bytes(
                &serde_json::to_vec(record.phenotype()).expect("canonical phenotype serializes"),
            )
            .0;
            CreatureSaveState {
                organism_id,
                genome_id: record.genome().id,
                brain_class: BrainScaleTier::Standard2048,
                development_tick: biochemistry.development.last_update_tick,
                appearance: CreatureAppearanceGenome::default(),
                mind: CreatureMindSaveSummary {
                    tick: biochemistry.tick,
                    homeostasis: biochemistry.homeostasis,
                    memory_record_count: 0,
                    memory_source_ids: Vec::new(),
                    concept_count: 0,
                    edge_count: 0,
                    simplex_count: 0,
                    unresolved_gap_count: 0,
                    sleep_state_label: "awake".to_string(),
                    diagnostics: Vec::new(),
                },
                weights: WeightLayerSaveSummary {
                    generated_weight_asset_id: None,
                    genetic_fixed_digest,
                    genetic_layer_mutable: false,
                    lifetime_consolidated_entries: 0,
                    h_operational_entries: 0,
                    h_shadow_entries: 0,
                },
                learning: LearningTraceSaveSummary {
                    lifetime_learning_enabled: true,
                    lamarckian_mode_enabled: false,
                    last_consolidated_tick: None,
                },
                composite_genetics: None,
                lifetime_state_asset: None,
                gpu_brain: None,
            }
        })
        .collect();
    let mut config = RuntimeConfig::deterministic_default(13_001, BrainScaleTier::Standard2048);
    config.features.gpu_backend_enabled = true;
    PortableSaveFile::from_headless_world(
        "task-13-v11-player-loop",
        &world,
        config,
        AssetManifest::empty(),
        creatures,
    )
    .expect("canonical player-loop base save")
}

fn focused_player_action_runtime(
    label: &str,
) -> (
    GpuLiveBrainRuntime,
    OrganismId,
    HabitatId,
    std::path::PathBuf,
) {
    let organism_id = OrganismId(1);
    let managed_id = HabitatId::new(2).expect("non-zero managed habitat id");
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())
        .expect("focused player actions require the production GPU backend");
    let mut world = HeadlessScenarioBuilder::new(13_001)
        .agent("learner", organism_id, Vec3f::ZERO)
        .agent("parent-b", OrganismId(2), Vec3f::new(-1.0, 0.0, 0.0))
        .social_agent("teacher", OrganismId(3), Vec3f::new(0.5, 0.0, 0.0), 0.75)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.8)
        .build()
        .expect("bounded focused player-action world");
    let teacher_entity = world.entity_id("teacher").expect("grounded teacher entity");
    world
        .grounded_teacher_actor(teacher_entity)
        .expect("grounded teacher actor")
        .emit_perceptual_cue(
            &mut world,
            "teacher-word",
            77,
            TeacherPerceptionChannel::Hearing,
            None,
        )
        .expect("grounded teacher cue");
    let world_entity_id = world
        .organism_entity_ids()
        .into_iter()
        .find(|(candidate, _)| *candidate == organism_id)
        .map(|(_, entity)| entity)
        .expect("learner world entity");
    let sensor_profile = SensorProfile::GroundedObjectSlotsV1;
    let foundation_asset = FoundationWeightAsset::builtin_n2048_v1(sensor_profile)
        .expect("checked N2048 foundation asset");
    let foundation_manifest = foundation_asset.manifest();
    let foundation = FoundationGeneticIdentity::new(
        foundation_manifest.foundation_id().raw(),
        foundation_manifest.foundation_version().raw() as u16,
        foundation_manifest.compatibility_family_id().raw(),
        BrainCapacityClass::N2048_ID,
    )
    .expect("valid N2048 foundation identity");
    let genome = alife_core::CreatureGenome::early_mammal_founder(13_001, foundation)
        .expect("valid learner genome");
    let phenotype = genome.express().expect("valid learner phenotype");
    let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO)
        .expect("valid learner biochemistry");
    world
        .register_organism_record(
            WorldOrganismRecord::new(
                organism_id,
                world_entity_id,
                genome,
                phenotype,
                biochemistry,
                Tick::ZERO,
            )
            .expect("valid learner world-organism record"),
        )
        .expect("register learner world-organism record");
    let second_world_entity_id = world
        .entity_id("parent-b")
        .expect("second parent world entity");
    let second_genome = alife_core::CreatureGenome::early_mammal_founder(13_002, foundation)
        .expect("valid second-parent genome");
    let second_phenotype = second_genome
        .express()
        .expect("valid second-parent phenotype");
    let second_biochemistry = alife_core::BiochemistryState::new(&second_phenotype, Tick::ZERO)
        .expect("valid second-parent biochemistry");
    world
        .register_organism_record(
            WorldOrganismRecord::new(
                OrganismId(2),
                second_world_entity_id,
                second_genome,
                second_phenotype,
                second_biochemistry,
                Tick::ZERO,
            )
            .expect("valid second-parent world-organism record"),
        )
        .expect("register second-parent world-organism record");
    let mut authority = HabitatAuthority::new(vec![
        Habitat::new(HabitatId::DEFAULT_WILD, "Wild", HabitatMode::Wild)
            .expect("valid wild habitat"),
        Habitat::new(managed_id, "Managed Nursery", HabitatMode::Managed)
            .expect("valid managed habitat"),
    ])
    .expect("valid habitat authority");
    authority
        .register_creature(organism_id, managed_id, Tick::ZERO)
        .expect("managed membership for the learner");
    authority
        .register_creature(OrganismId(2), managed_id, Tick::ZERO)
        .expect("managed membership for the second parent");
    world
        .replace_habitat_authority(authority)
        .expect("world-owned focused action authority");

    let archive_root =
        std::env::temp_dir().join(format!("alife-v11-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&archive_root);
    let runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
        world,
        13_001,
        BrainScaleTier::Standard2048,
        sensor_profile,
        LineageLibraryConfig::profile_default(&archive_root),
        format!("task-13-v11-{label}"),
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )
    .expect("supported profiled Standard2048 production runtime");
    (runtime, organism_id, managed_id, archive_root)
}

#[test]
fn v11_player_actions_execute_live_school_and_managed_breeding() {
    let (mut runtime, organism_id, managed_id, archive_root) =
        focused_player_action_runtime("player-actions");

    let education = runtime
        .authorize_structured_education(organism_id, managed_id, HabitatActor::Teacher)
        .expect("teacher structured education must return an authority receipt");
    let summaries = runtime
        .execute_structured_education(education)
        .expect("structured education must execute against live learner cognition");
    let learner_summary = summaries
        .iter()
        .find(|summary| summary.organism_id == organism_id)
        .expect("live school action learner summary");
    assert_eq!(learner_summary.tick_before, Tick::ZERO);
    assert_eq!(learner_summary.tick_after, Tick::new(1));
    assert!(learner_summary.patch_sealed);
    assert_eq!(learner_summary.learning_updates, 1);
    assert!(runtime
        .sealed_patches()
        .iter()
        .any(|patch| patch.pre_action().organism_id == organism_id));

    let durable_root = archive_root.join("focused-durable");
    let asset_root = durable_root.join("assets");
    let save_path = durable_root.join("player-actions.json");
    fs::create_dir_all(&asset_root).expect("create focused durable asset root");
    runtime
        .attach_durable_checkpoint_boundary(
            &save_path,
            &asset_root,
            player_loop_base_save(&runtime),
        )
        .expect("attach focused durable checkpoint boundary");

    let breeding = produce_habitat_lab_explicit_breed_receipt(
        &runtime.world_snapshot(),
        organism_id,
        managed_id,
        OrganismId(2),
    )
    .expect("managed habitat authority must authorize explicit breeding");
    let before_stale_world = runtime
        .world_snapshot()
        .canonical_signature_digest()
        .expect("canonical world signature before stale breeding");
    let stale_breeding = alife_world::HabitatBreedingReceipt {
        tick: Tick::ZERO,
        ..breeding.clone()
    };
    assert!(runtime
        .apply_managed_breed_receipt(stale_breeding, OrganismId(3), 0xBEEF_1301)
        .is_err());
    assert_eq!(
        runtime
            .world_snapshot()
            .canonical_signature_digest()
            .expect("canonical world signature after stale breeding"),
        before_stale_world
    );

    let child_id = runtime
        .execute_managed_breed(breeding)
        .expect("managed breeding must execute through the live runtime executor");
    assert_eq!(child_id, OrganismId(3));
    let child_world = runtime.world_snapshot();
    let child = child_world
        .organism_registry()
        .get(child_id)
        .expect("live managed-breeding child record");
    assert!(child.archive().birth_manifest_digest().is_some());
    assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(3));
    assert!(runtime
        .capture_portable_checkpoint()
        .expect("GPU checkpoint after live managed breeding")
        .creatures
        .into_iter()
        .any(|creature| creature.organism_id == child_id && creature.gpu_brain.is_some()));
    assert_eq!(
        child_world
            .habitat_authority()
            .membership(child_id)
            .map(|membership| membership.habitat_id),
        Some(managed_id)
    );

    drop(runtime);
    fs::remove_dir_all(&archive_root).expect("remove temporary focused action archive");
}

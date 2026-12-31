//! Natural reproduction fixtures shared by CPU transaction and GPU admission checks.
use super::*;
use alife_core::{ContinuousLocus, CreatureGenome};
use alife_world::HeadlessScenarioBuilder;

const PARENTS: [OrganismId; 2] = [OrganismId(1), OrganismId(2)];
const CHILD: OrganismId = OrganismId(3);
const SEED: u64 = 0x43B1_0001;

fn ready_parent_world() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(SEED)
        .agent("parent-a", PARENTS[0], Vec3f::ZERO)
        .agent("parent-b", PARENTS[1], Vec3f::new(0.5, 0.0, 0.0))
        .build()
        .unwrap();
    let identity = FoundationGeneticIdentity::new(
        FoundationId::N512_V1.raw(),
        FoundationVersion::V1.raw() as u16,
        FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
        BrainCapacityClass::N512_ID,
    )
    .unwrap();
    let mut puberty = 0;
    for (parent, seed) in PARENTS.into_iter().zip([0xE10_43A1, 0xE10_43B3]) {
        let mut genome = CreatureGenome::early_mammal_founder(seed, identity).unwrap();
        genome.reproduction.fertility = ContinuousLocus::mean(1.0, 1.0).unwrap();
        let phenotype = genome.express().unwrap();
        puberty = puberty.max(phenotype.development.puberty_tick.raw());
        let body =
            world.organism_entity_ids().into_iter().find_map(|(id, body)| (id == parent).then_some(body)).unwrap();
        let sex =
            if parent == PARENTS[0] { alife_world::AppearanceSex::Female } else { alife_world::AppearanceSex::Male };
        let appearance = (1..100)
            .map(|n| CreatureAppearanceGenome::founder_for_species((parent.raw() - 1) as u8, 0xA11F_7100 + n))
            .find(|a| a.sex() == sex)
            .unwrap()
            .with_body_phenotype(&phenotype.body);
        world
            .register_organism_record(
                WorldOrganismRecord::newborn(parent, body, genome, phenotype, Tick::ZERO)
                    .unwrap()
                    .with_missing_birth_appearance(appearance),
            )
            .unwrap();
    }
    let mut habitats = world.habitat_authority().clone();
    for parent in PARENTS {
        habitats.register_creature(parent, HabitatId::DEFAULT_WILD, Tick::ZERO).unwrap();
    }
    world.replace_habitat_authority(habitats).unwrap();
    let period = u64::from(alife_core::BiochemistryCadence::early_mammal().reproduction_ticks);
    let boundary = puberty.div_ceil(period) * period;
    let rest =
        BTreeMap::from(PARENTS.map(|id| (id.raw(), BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })));
    while world.tick().raw() + 2 < boundary {
        world.try_advance_tick_with_body_events(&rest).unwrap();
    }
    world.try_advance_tick().unwrap();
    let partner = world.entity_id("parent-b").unwrap();
    assert!(
        world
            .apply_command(&alife_world::HeadlessWorldCommand::push(PARENTS[0], partner).unwrap())
            .unwrap()
            .execution
            .succeeded
    );
    world.try_advance_tick().unwrap();
    let due = world.organism_registry().get(PARENTS[0]).unwrap().pregnancy().unwrap().due_at;
    while world.tick().raw() + 1 < due.raw() {
        world.try_advance_tick_with_body_events(&rest).unwrap();
    }
    world
}

#[test]
fn natural_newborn_checkpoint_and_reopened_save_keep_the_live_inherited_appearance() {
    let mut world = ready_parent_world();
    let mut appearances = CreatureAppearanceCache::default();
    let mut summaries = Vec::new();
    for id in PARENTS {
        let record = world.organism_registry().get(id).unwrap().clone();
        appearances.admit(&record).unwrap();
        GpuLiveBrainRuntime::compile_birth(&world, BrainScaleTier::Nano512, SensorProfile::PrivilegedAffordanceV1, id)
            .unwrap();
        summaries.push(
            checkpoint_creature_save_state(
                appearances.get(id, record.genome().id).unwrap(),
                &record,
                BrainScaleTier::Nano512,
            )
            .unwrap(),
        );
    }
    appearances.seed_saved(&summaries).unwrap();
    world.try_advance_tick().unwrap();
    let child = world.organism_registry().get(CHILD).unwrap();
    let record_before = serde_json::to_vec(child).unwrap();
    let expected = CreatureAppearanceGenome::offspring_from_parents(
        summaries[0].appearance,
        summaries[1].appearance,
        child.genome().conception_seed,
    )
    .with_body_phenotype(&child.phenotype().body);
    appearances.admit(child).unwrap();
    let live_appearance = appearances.get(CHILD, child.genome().id).unwrap();
    assert_eq!(live_appearance, expected);
    GpuLiveBrainRuntime::compile_birth(&world, BrainScaleTier::Nano512, SensorProfile::PrivilegedAffordanceV1, CHILD)
        .unwrap();
    summaries.push(checkpoint_creature_save_state(live_appearance, child, BrainScaleTier::Nano512).unwrap());
    for saved in &mut summaries {
        let r = world.organism_registry().get(saved.organism_id).unwrap();
        saved.development_tick = r.biochemistry().development.last_update_tick;

        saved.mind.homeostasis = r.biochemistry().homeostasis;
    }
    let save = PortableSaveFile::from_headless_world(
        "hearthling-natural-birth-appearance",
        &world,
        alife_world::RuntimeConfig::deterministic_default(SEED, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        summaries,
    )
    .unwrap();
    let bytes = serde_json::to_vec(&save).unwrap();
    let reopened: PortableSaveFile = serde_json::from_slice(&bytes).unwrap();
    let restored_world = reopened.restore_headless_world().unwrap();
    let mut restored_appearances = CreatureAppearanceCache::default();
    restored_appearances.seed_saved(&reopened.creatures).unwrap();
    let restored_child = restored_world.organism_registry().get(CHILD).unwrap();
    restored_appearances.admit(restored_child).unwrap();
    assert_eq!(restored_appearances.get(CHILD, restored_child.genome().id), Some(live_appearance));
    assert_eq!(serde_json::to_vec(restored_child).unwrap(), record_before);
}

#[cfg(feature = "gpu-tests")]
mod gpu {
    use super::*;

    struct PassiveSleepDriver;
    impl GpuSleepConsolidationDriver for PassiveSleepDriver {
        fn progress(&mut self, _: OrganismId, _: SleepState, _: Option<ConsolidationIntent>) -> SleepProgressResult {
            Ok(None)
        }
    }

    fn open_newborn_runtime(archive_root: &std::path::Path) -> GpuLiveBrainRuntime {
        let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
            GpuClosedLoopBackend::new_test_session().expect("in-process GPU backend"),
            ready_parent_world(),
            SEED,
            BrainScaleTier::Nano512,
            SensorProfile::PrivilegedAffordanceV1,
            LineageLibraryConfig::profile_default(archive_root),
            "task-4.3b1-newborn",
            ArchiveLearnedCapturePolicy::GeneticOnly,
        )
        .unwrap();
        for parent in PARENTS {
            runtime.request_recovery_sleep(parent).unwrap();
        }
        runtime
    }

    fn temp_root(label: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("alife-gpu-newborn-{label}-{}-{nonce}", std::process::id()))
    }

    fn assert_admitted_newborn(runtime: &GpuLiveBrainRuntime, birth_tick: Tick) -> Blake3Digest {
        assert_eq!(runtime.world.tick(), birth_tick);
        let record = runtime.world.organism_registry().get(CHILD).unwrap();
        assert!(record.lifecycle().is_alive() && record.age_at(birth_tick).unwrap() == Tick::ZERO);
        record.validate_contract().unwrap();
        let digest = runtime.archive_birth_manifest(CHILD).expect("newborn archive manifest");
        assert_eq!(record.archive().birth_manifest_digest(), Some(digest));
        assert_eq!(runtime.handle_for(CHILD).unwrap().organism_id(), CHILD);
        assert_eq!(runtime.backend.admission_receipt().live_brains, 3);
        digest
    }

    #[test]
    fn newborn_is_archived_linked_and_admitted_before_tick_returns() {
        let root = temp_root("success");
        let mut runtime = open_newborn_runtime(&root);
        let birth_tick = Tick(runtime.world.tick().raw() + 1);
        runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
        assert_admitted_newborn(&runtime, birth_tick);
        drop(runtime);
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(feature = "hot-weight-workbench")]
    #[test]
    fn newborn_germline_rejection_identifies_stage_and_inherited_capacity() {
        use alife_core::{DendriticBranch, DendriticBranchSet, DendriticInputRef};
        let root = temp_root("germline");
        let mut runtime = open_newborn_runtime(&root);
        runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
        let phenotype = &runtime.residents[&CHILD.raw()].phenotype;
        let cap = phenotype.cognitive_architecture().dendritic_branch_capacity();
        let neurons = phenotype.neuron_count();
        let input = DendriticInputRef::new(0, 1.0).unwrap();
        let branches =
            (0..=u32::from(cap)).map(|i| DendriticBranch::new(i % neurons, 0.5, 1.0, vec![input]).unwrap()).collect();
        assert!(matches!(
            runtime.apply_germline_v11_topology(CHILD, DendriticBranchSet::new(branches).unwrap(), Default::default(), vec![]),
            Err(GameAppShellError::GermlineTopology { organism: CHILD, stage: "dendritic capacity", capacity, .. }) if capacity == cap
        ));
        let edge = alife_gpu_backend::GpuV11SparseEdge { source: neurons, target: 0, route: 0, weight: 1.0 };
        assert!(matches!(
            runtime.apply_germline_v11_topology(CHILD, DendriticBranchSet::default(), Default::default(), vec![edge]),
            Err(GameAppShellError::GermlineTopology { organism: CHILD, stage: "sparse edge validation", edges: 1, .. })
        ));
        drop(runtime);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn failed_newborn_admission_publishes_nothing_and_retry_reuses_manifest() {
        let root = temp_root("retry");
        let mut runtime = open_newborn_runtime(&root);
        let birth_tick = Tick(runtime.world.tick().raw() + 1);
        let before = runtime.world.canonical_signature_digest().unwrap();
        let count_before = runtime.lineage_archive_manifest_count().unwrap().unwrap();
        runtime.backend.force_admission_failures_for_test(1);
        assert!(runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).is_err());
        assert_eq!(runtime.world.canonical_signature_digest().unwrap(), before);
        assert_eq!(runtime.backend.admission_receipt().live_brains, 2);
        assert!(runtime.world.organism_registry().get(CHILD).is_none());
        let retained = runtime
            .lineage_library
            .as_ref()
            .unwrap()
            .latest_manifest_for(runtime.lineage_run_id.as_deref().unwrap(), CHILD)
            .unwrap()
            .expect("birth was archived before injected GPU admission failure");
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(count_before + 1));
        drop(runtime);
        let mut runtime = open_newborn_runtime(&root);
        runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
        assert_eq!(assert_admitted_newborn(&runtime, birth_tick), retained);
        assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(count_before + 1));
        drop(runtime);
        let _ = std::fs::remove_dir_all(root);
    }
}

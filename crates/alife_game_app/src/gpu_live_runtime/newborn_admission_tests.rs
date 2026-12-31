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
        assert_eq!(world.organism_registry().iter().count(), 2, "premature birth");
    }
    world.try_advance_tick().unwrap();
    assert_eq!(world.tick().raw() + 1, boundary);
    for record in parent_records(&world) {
        assert!(!record.biochemistry().body.sleeping);
        assert!(record.biochemistry().homeostasis.drives.brain_atp >= 0.25);
    }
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
    assert_eq!(world.organism_registry().len(), 2);
    world
}

fn parent_records(world: &HeadlessWorld) -> Vec<WorldOrganismRecord> {
    PARENTS.into_iter().map(|id| world.organism_registry().get(id).unwrap().clone()).collect()
}

#[test]
fn natural_newborn_checkpoint_and_reopened_save_keep_the_live_inherited_appearance() {
    let mut world = ready_parent_world();
    let mut appearances = CreatureAppearanceCache::default();
    let mut summaries = Vec::new();
    for record in &parent_records(&world) {
        appearances.admit(record).unwrap();
        let (_, resident) = GpuLiveBrainRuntime::compile_birth(
            &world,
            BrainScaleTier::Nano512,
            SensorProfile::PrivilegedAffordanceV1,
            record.organism_id(),
        )
        .unwrap();
        summaries.push(
            checkpoint_creature_save_state(
                appearances.get(record.organism_id(), record.genome().id).unwrap(),
                record,
                &resident,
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
    let (_, resident) = GpuLiveBrainRuntime::compile_birth(
        &world,
        BrainScaleTier::Nano512,
        SensorProfile::PrivilegedAffordanceV1,
        CHILD,
    )
    .unwrap();
    summaries.push(checkpoint_creature_save_state(live_appearance, child, &resident, BrainScaleTier::Nano512).unwrap());
    assert_eq!(serde_json::to_vec(child).unwrap(), record_before);
    for saved in &mut summaries {
        let r = world.organism_registry().get(saved.organism_id).unwrap();
        saved.development_tick = r.biochemistry().development.last_update_tick;
        saved.mind.tick = r.biochemistry().tick;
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
    let path = std::env::temp_dir().join(format!("alife-natural-birth-appearance-{}.json", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let reopened = PortableSaveFile::from_json_file(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let restored_world = reopened.restore_headless_world().unwrap();
    let mut restored_appearances = CreatureAppearanceCache::default();
    restored_appearances.seed_saved(&reopened.creatures).unwrap();
    let restored_child = restored_world.organism_registry().get(CHILD).unwrap();
    restored_appearances.admit(restored_child).unwrap();
    assert_eq!(restored_appearances.get(CHILD, restored_child.genome().id), Some(live_appearance));
    assert_eq!(serde_json::to_vec(restored_child).unwrap(), record_before);
    assert_eq!(serde_json::to_vec(&reopened).unwrap(), bytes);
}

#[cfg(feature = "gpu-tests")]
struct PassiveSleepDriver;
#[cfg(feature = "gpu-tests")]
impl GpuSleepConsolidationDriver for PassiveSleepDriver {
    fn progress(&mut self, _: OrganismId, _: SleepState, _: Option<ConsolidationIntent>) -> SleepProgressResult {
        Ok(None)
    }
}

#[cfg(feature = "gpu-tests")]
fn archived_newborn_runtime(label: &str) -> (GpuLiveBrainRuntime, PathBuf) {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let archive_root = std::env::temp_dir().join(format!("alife-gpu-newborn-{label}-{}-{nonce}", std::process::id()));
    (open_newborn_runtime(&archive_root), archive_root)
}

#[cfg(feature = "gpu-tests")]
fn open_newborn_runtime(archive_root: &std::path::Path) -> GpuLiveBrainRuntime {
    let backend = GpuClosedLoopBackend::new_test_session().expect("in-process GPU backend");
    let mut runtime = GpuLiveBrainRuntime::new_profiled_archived(
        backend,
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

#[cfg(feature = "gpu-tests")]
fn assert_admitted_newborn(runtime: &GpuLiveBrainRuntime, birth_tick: Tick) -> Blake3Digest {
    assert_eq!(runtime.world.tick(), birth_tick);
    assert_eq!(runtime.world.organism_registry().iter().count(), 3);
    let record = runtime.world.organism_registry().get(CHILD).unwrap();
    assert!(record.lifecycle().is_alive());
    assert_eq!(record.age_at(birth_tick).unwrap(), Tick::ZERO);
    assert_eq!(record.biochemistry().tick, birth_tick);
    record.validate_contract().unwrap();
    assert!(runtime.world.organism_entity_ids().contains(&(CHILD, record.world_entity_id())));
    assert!(runtime.world.habitat_authority().membership(CHILD).is_some());
    let digest = runtime.archive_birth_manifest(CHILD).expect("newborn archive manifest");
    assert_eq!(record.archive().birth_manifest_digest(), Some(digest));
    let handle = runtime.handle_for(CHILD).expect("newborn GPU handle");
    assert_eq!(handle.organism_id(), CHILD);
    assert_eq!(runtime.residents[&CHILD.raw()].phenotype.phenotype_hash(), handle.phenotype_hash());
    assert_eq!(runtime.residents[&CHILD.raw()].homeostasis, record.biochemistry().homeostasis);
    assert_eq!(runtime.memories[&CHILD.raw()].bank().lifetime_len(), 0);
    assert_eq!(runtime.topologies[&CHILD.raw()].organism_id(), CHILD);
    assert_eq!(runtime.backend.admission_receipt().live_brains, 3);
    for keys in [
        runtime.handles.keys().copied().collect::<Vec<_>>(),
        runtime.residents.keys().copied().collect(),
        runtime.memories.keys().copied().collect(),
        runtime.topologies.keys().copied().collect(),
    ] {
        assert_eq!(keys, vec![1, 2, 3]);
    }
    digest
}

#[cfg(feature = "gpu-tests")]
#[test]
fn newborn_is_archived_linked_and_admitted_before_tick_returns() {
    let (mut runtime, archive_root) = archived_newborn_runtime("success");
    let birth_tick = Tick(runtime.world.tick().raw() + 1);
    runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
    assert_admitted_newborn(&runtime, birth_tick);
    drop(runtime);
    std::fs::remove_dir_all(archive_root).unwrap();
}

#[cfg(all(feature = "gpu-tests", feature = "hot-weight-workbench"))]
#[test]
fn newborn_germline_rejection_identifies_stage_and_inherited_capacity() {
    use alife_core::{DendriticBranch, DendriticBranchSet, DendriticInputRef};
    let (mut runtime, archive_root) = archived_newborn_runtime("germline");
    runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
    let phenotype = &runtime.residents[&CHILD.raw()].phenotype;
    let capacity = phenotype.cognitive_architecture().dendritic_branch_capacity();
    let neurons = phenotype.neuron_count();
    let input = DendriticInputRef::new(0, 1.0).unwrap();
    let branches =
        (0..=u32::from(capacity)).map(|i| DendriticBranch::new(i % neurons, 0.5, 1.0, vec![input]).unwrap()).collect();
    let error = runtime
        .apply_germline_v11_topology(CHILD, DendriticBranchSet::new(branches).unwrap(), Default::default(), vec![])
        .unwrap_err();
    assert!(
        matches!(
            error,
            GameAppShellError::GermlineTopology {
                organism: CHILD,
                stage: "dendritic capacity",
                branches,
                capacity: inherited,
                source: ScaffoldContractError::InvalidSparseProjectionSchema,
                ..
            } if inherited == capacity && branches == usize::from(capacity) + 1
        ),
        "{error}"
    );
    let edge = alife_gpu_backend::GpuV11SparseEdge { source: neurons, target: 0, route: 0, weight: 1.0 };
    let error = runtime
        .apply_germline_v11_topology(CHILD, DendriticBranchSet::default(), Default::default(), vec![edge])
        .unwrap_err();
    assert!(
        matches!(
            error,
            GameAppShellError::GermlineTopology { organism: CHILD, stage: "sparse edge validation", edges: 1, .. }
        ),
        "{error}"
    );
    drop(runtime);
    std::fs::remove_dir_all(archive_root).unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn failed_newborn_admission_publishes_nothing_and_retry_reuses_manifest() {
    let (mut runtime, archive_root) = archived_newborn_runtime("retry");
    let birth_tick = Tick(runtime.world.tick().raw() + 1);
    let before = runtime.world.canonical_signature_digest().unwrap();
    let before_parents = parent_records(&runtime.world);
    let before_residents = serde_json::to_vec(&runtime.residents).unwrap();
    let before_memories = runtime.memories.clone();
    let before_topologies = runtime.topologies.clone();
    let before_handles = runtime.handles.clone();
    let before_manifests = runtime.archive_birth_manifests.clone();
    let archive_count_before = runtime.lineage_archive_manifest_count().unwrap().unwrap();
    runtime.backend.force_admission_failures_for_test(1);
    assert!(runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).is_err());
    assert_eq!(runtime.world.canonical_signature_digest().unwrap(), before);
    assert_eq!(parent_records(&runtime.world), before_parents);
    assert_eq!(serde_json::to_vec(&runtime.residents).unwrap(), before_residents);
    assert_eq!(runtime.memories, before_memories);
    assert_eq!(runtime.topologies, before_topologies);
    assert_eq!(runtime.handles, before_handles);
    assert_eq!(runtime.archive_birth_manifests, before_manifests);
    assert_eq!(runtime.backend.admission_receipt().live_brains, 2);
    assert!(runtime.world.organism_registry().get(CHILD).is_none());
    assert!(runtime.world.organism_entity_ids().iter().all(|(id, _)| *id != CHILD));
    let retained = runtime
        .lineage_library
        .as_ref()
        .unwrap()
        .latest_manifest_for(runtime.lineage_run_id.as_deref().unwrap(), CHILD)
        .unwrap()
        .expect("birth was archived before injected GPU admission failure");
    assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(archive_count_before + 1));
    // The injected backend loss is terminal. Recreate the deterministic
    // pre-birth session against the same archive and retry on a fresh backend.
    assert!(runtime.backend.ensure_neural_actions_available().is_err());
    drop(runtime);
    let mut runtime = open_newborn_runtime(&archive_root);
    assert_eq!(runtime.world.canonical_signature_digest().unwrap(), before);
    runtime.tick_with_sleep_driver(&mut PassiveSleepDriver).unwrap();
    assert_eq!(assert_admitted_newborn(&runtime, birth_tick), retained);
    assert_eq!(runtime.lineage_archive_manifest_count().unwrap(), Some(archive_count_before + 1));
    drop(runtime);
    std::fs::remove_dir_all(archive_root).unwrap();
}

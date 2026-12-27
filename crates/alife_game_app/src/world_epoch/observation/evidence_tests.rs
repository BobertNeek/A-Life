use super::*;
use alife_archive::{GeneticArchiveInput, LifeArchiveInput};
use alife_core::{
    ArchiveCheckpointRetention, BrainCapacityClass, BrainGenome, DevelopmentState, NormalizedScalar,
    PassiveLifeStatistics, PhenotypeCompiler, SensorProfile, SleepState, Tick,
};

fn life(id: u64, birth_tick: u64) -> Life {
    Life {
        id,
        genome_id: id,
        lineage_id: id,
        parents: vec![],
        generation: 1,
        founder_ids: BTreeSet::from([id]),
        egg: None,
        birth_tick,
        birth_manifest: String::new(),
        sex: AppearanceSex::Female,
        genome_mutations: 0,
        appearance_mutations: 0,
        chemistry: Value::Null,
        scent: [0.; alife_core::KIN_SCENT_CHANNELS],
        reference_lifespan_ticks: 0,
        age_ticks: 0,
        last_seen_alive: birth_tick,
        last_energy: 0.,
        last_health: 0.,
        peak_hunger: 0.,
        peak_fear: 0.,
        peak_cortisol: 0.,
        puberty: None,
        adulthood: None,
        premature_drive_ticks: 0,
        retired_drive_ticks: 0,
        death_tick: None,
        life_manifest: None,
        feeding: Feeding::default(),
        experience: Experience::default(),
    }
}

#[test]
fn resumed_archive_preserves_birth_ticks_and_checks_local_admissions_after_retirement() -> Result<()> {
    let temp = alife_storage::TemporaryDirectory::new()?;
    let path = temp.path().join("resumed");
    let mut earlier = LineageLibrary::open(LineageLibraryConfig::profile_default(temp.path().join("earlier")))?;
    let mut local = LineageLibrary::open(LineageLibraryConfig::profile_default(&path))?;
    let mut observations = Observations::new(21419);
    let mut restored = BTreeMap::new();
    let start = 72_000;
    observations.tick = start + 4;
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID)?;
    for (id, born, died) in [(1, 0, None), (2, 71_000, Some(72_002)), (3, 72_001, None), (4, 72_002, Some(72_004))] {
        let mut row = life(id, born);
        let genome = BrainGenome::scaffold(1000 + id, capacity.id());
        row.genome_id = genome.id.raw();
        let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25)?);
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::GroundedObjectSlotsV1)?;
        let admit = |lib: &mut LineageLibrary, run: &str| {
            lib.archive_birth(GeneticArchiveInput {
                source_run_id: run,
                organism_id: OrganismId(id),
                birth_tick: Tick::new(born),
                genome: &genome,
                phenotype: &phenotype,
                foundation_asset_bytes: None,
            })
        };
        let admission = admit(&mut local, "resumed")?;
        row.birth_manifest = if born <= start {
            restored.insert(id, admission.to_string());
            admit(&mut earlier, "earlier")?.to_string()
        } else {
            admission.to_string()
        };
        if let Some(death) = died {
            let mut stats = PassiveLifeStatistics::new(OrganismId(id), Tick::new(born))?;
            stats.finalize(Tick::new(death), "fixture retirement")?;
            let retired = local.archive_life(LifeArchiveInput {
                birth_manifest_digest: admission,
                death_tick: Tick::new(death),
                final_experience_sequence: None,
                statistics_bytes: &serde_json::to_vec(&stats)?,
                learned_checkpoint_bytes: None,
                checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
            })?;
            row.death_tick = Some(death);
            row.life_manifest = Some(retired.committed_manifest_digest.to_string());
        }
        observations.lives.insert(id, row);
    }
    drop(local);
    let report = observations.verify_archive(&path, start, &restored)?;
    assert_eq!(report["start_tick"], start);
    assert_eq!(report["verified_deaths"], 2);
    assert_eq!(report["admissions"].as_object().unwrap().len(), 4);
    assert_eq!(report["admissions"]["2"], restored[&2]);
    assert_ne!(report["admissions"]["2"], observations.lives[&2].birth_manifest);
    assert_eq!(report["admissions"]["4"], observations.lives[&4].birth_manifest);
    observations.lives.get_mut(&1).unwrap().birth_tick = start;
    assert!(observations.verify_archive(&path, start, &restored).is_err());
    observations.lives.get_mut(&1).unwrap().birth_tick = 0;
    restored.insert(2, observations.lives[&2].birth_manifest.clone());
    assert!(observations.verify_archive(&path, start, &restored).is_err());
    Ok(())
}

#[test]
fn bound_living_evidence_is_required_after_the_pristine_opening() {
    let mut row = life(1, 0);
    let awake = SleepState::awake_at(Tick::ZERO);
    let completed = SleepState { cycles_completed: 1, last_consolidated_cycle_id: 1, ..awake };
    assert!(row.check_sleep(awake, false, false, 0, Some(0)).is_ok());
    assert!(row.check_sleep(completed, false, false, 1, Some(0)).is_err());
    assert!(row.check_sleep(awake, true, false, 0, Some(0)).is_err());
    row.last_seen_alive = 72_000;
    assert!(row.check_sleep(completed, false, false, 1, None).is_ok());
    assert!(row.check_sleep(awake, false, false, 0, Some(0)).is_err());
    row.experience.native_cycles = Some(awake.into());
    assert!(row.check_sleep(completed, false, false, 1, None).is_err());
    assert!(row.check_sleep(awake, false, false, 0, Some(0)).is_err());
    row.experience.sleep_detail = Some(SleepDetail::default());
    assert!(row.check_sleep(awake, false, false, 0, Some(0)).is_ok());
    assert!(row.check_sleep(completed, false, false, 1, Some(0)).is_err());
    row.experience.native_cycles = None;
    assert!(row.check_sleep(awake, false, false, 0, Some(0)).is_err());
    assert!(row.check_sleep(awake, false, false, 0, None).is_ok());
}

#[test]
fn legacy_split_can_begin_late_but_must_match_the_living_boundary() {
    let mut row = life(2, 200);
    row.last_seen_alive = 72_002;
    row.feeding.last_sleep = Some(72_002);
    let state = SleepState { cycles_completed: 1, last_consolidated_cycle_id: 1, ..SleepState::awake_at(Tick::ZERO) };
    row.experience.native_cycles = Some(state.into());
    row.experience.sleep_ticks = 14;
    let mut detail = SleepDetail { from_tick: 72_001, ..Default::default() };
    detail.observe(72_001, false, true);
    detail.observe(72_002, true, false);
    row.experience.sleep_detail = Some(detail);
    assert!(row.check_sleep(state, true, false, 1, Some(72_000)).is_ok());
    assert!(row.check_sleep(state, true, false, 1, Some(0)).is_err());
    assert!(row.check_sleep(state, false, false, 1, Some(72_000)).is_err());
    row.experience.sleep_detail.as_mut().unwrap().scheduler_ticks = 3;
    assert!(row.check_sleep(state, true, false, 1, Some(72_000)).is_err());
    assert!(row.check_sleep(state, true, false, 1, None).is_err());
}

//! Opt-in observation of unattended, ordinary New Game colonies. This module
//! neither constructs benchmark populations nor supplies actions or rewards.
mod observation;
mod scratch;
mod snapshot;

pub use snapshot::verify_snapshot;

use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use alife_core::{BrainActivityPolicyV1, OrganismId, SensorProfile};
use alife_runtime::GpuSessionConsumerKind;
use alife_world::{AppearanceSex, AssetManifest, FoundingBreedPlan, HeadlessWorld};
use observation::{edible, Observations};
use serde::Serialize;
use serde_json::json;

use crate::{
    certified_n2048_germline, create_canonical_new_game_runtime_with_founder, new_game_lifecycle::gpu_new_game_config,
    CanonicalNewGameLaunchRequest, GpuLiveBrainRuntime, GpuLiveNoProgressReason, GpuLiveTickOutcome,
    NewGameFounderSelection, CERTIFIED_N2048_CANDIDATE_ID, CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256,
};

pub enum Start {
    New(u64),
    Resume(PathBuf),
}

/// Both comparison arms stop world time while the same completed work
/// waits for its durable checkpoint. Normal observation keeps gameplay timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Protocol {
    Ordinary,
    MatchedControl,
    RestOnsetV1,
}

impl Protocol {
    fn schema(self) -> &'static str {
        match self {
            Self::Ordinary => "qualia.world_epoch.run.v1",
            Self::MatchedControl | Self::RestOnsetV1 => "qualia.world_epoch.run.v2",
        }
    }

    fn from_run(run: &serde_json::Value) -> Result<Self> {
        let protocol: Self = match run.get("protocol") {
            Some(value) => serde_json::from_value(value.clone())?,
            None => Self::Ordinary,
        };
        check(run["schema"] == protocol.schema(), "epoch schema and sleep protocol disagree")?;
        match run.get("hold_completed") {
            None if protocol == Self::Ordinary => {}
            Some(value) if *value == (protocol != Self::Ordinary) => {}
            _ => return Err("epoch checkpoint policy mismatch".into()),
        }
        Ok(protocol)
    }
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn check(condition: bool, message: &'static str) -> Result<()> {
    if !condition {
        return Err(message.into());
    }
    Ok(())
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut file = fs::File::create_new(path)?;
    file.write_all(&serde_json::to_vec_pretty(data)?)?;
    file.sync_all()?;
    Ok(())
}

fn hash(path: &Path) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hasher)?;
    Ok(hasher.finalize().to_hex().to_string())
}

// Logs are advisory. A closed observer pipe cannot undo a publication or
// prevent the remaining evidence files from being written.
fn progress(value: serde_json::Value) {
    let _ = writeln!(std::io::stdout().lock(), "{value}");
}

fn validate_founders(world: &HeadlessWorld) -> Result<()> {
    let certified = certified_n2048_germline()?.compiler_inputs.n2048_candidate_asset().ok_or("missing R86 asset")?;
    check(
        world.tick().raw() == 0 && world.organism_registry().len() == 4 && edible(world) == 476,
        "unexpected starting tick, population or Island supplies",
    )?;
    check(
        certified.weights().len() == 32768
            && certified.manifest().sensor_profile() == SensorProfile::GroundedTerrainVisionV1,
        "unexpected certified brain layout",
    )?;
    let mut females = [0, 0];
    for slot in 0..4 {
        let breed = FoundingBreedPlan::RivalLineages.breed_for_slot(slot).ok_or("missing breed")?;
        let id = OrganismId(u64::from(slot) + 1);
        let record = world.organism_registry().get(id).ok_or("missing founder")?;
        let genome = record.genome();
        let bio = record.biochemistry();
        check(
            genome.lineage_id == breed.lineage_id(world.seed())
                && record.phenotype().kin_scent == Some(breed.kin_scent_signature())
                && genome.n2048_foundation_candidate.as_ref() == Some(certified)
                && genome.brain.construction.n2048_germline_branches == Some(512)
                && bio.development.age_ticks.raw() == 0
                && !bio.development.puberty_reached
                && bio.homeostasis.drives.reproductive_drive == 0.,
            "not a juvenile certified rival founder",
        )?;
        let sex = record.birth_appearance().ok_or("missing founder appearance")?.sex();
        females[usize::from(slot / 2)] += usize::from(sex == AppearanceSex::Female);
    }
    check(females == [1, 1], "founding breeds require one female and one male each")
}

fn validate_ecology(world: &HeadlessWorld) -> Result<()> {
    check(
        !world.age_death_disabled()
            && world.guided_evolution_stats().is_none()
            && world.island_hatch_limit() == Some(24)
            && world.island_dressing_state().is_some_and(|d| !d.offspring_mutations_disabled),
        "expected ordinary Island aging, hatch limit and unguided spontaneous mutations",
    )
}

fn validate_runtime(runtime: &GpuLiveBrainRuntime) -> Result<()> {
    let world = runtime.world();
    runtime.session_authority().ensure_neural_actions_available()?;
    check(
        runtime.session_authority().consumer() == GpuSessionConsumerKind::Gameplay
            && runtime.activity_policy_digest() == BrainActivityPolicyV1::production_v2().policy_digest,
        "expected gameplay GPU authority and production_v2",
    )?;
    validate_ecology(world)?;
    let res = runtime.residency_summary();
    let count = world.organism_registry().len();
    check(
        [res.handle_count, res.resident_count, res.memory_sidecar_count, res.topology_sidecar_count] == [count; 4],
        "incomplete GPU residency",
    )
}

fn create(seed: u64, work: &Path) -> Result<(GpuLiveBrainRuntime, Observations)> {
    fs::create_dir(work)?;
    let launch = create_canonical_new_game_runtime_with_founder(
        CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population: 4,
            disable_age_death: false,
            save_path: work.join("active.json"),
            asset_root: work.to_owned(),
            config: gpu_new_game_config(seed),
            assets: AssetManifest::empty(),
        },
        NewGameFounderSelection::CertifiedStandard2048,
    )?;
    let runtime = launch.runtime;
    validate_founders(runtime.world())?;
    let mut observations = Observations::new(seed);
    observations.observe(&runtime, &[])?;
    Ok((runtime, observations))
}

// Large exact checkpoints can remain in the same stage while writing assets
// for many residents. Only the production writer can declare a failed write.
fn wait_for_publication(last_log: &mut Instant, runtime: &GpuLiveBrainRuntime) -> Result<()> {
    if runtime.persistence_failed_for_shutdown() {
        return Err(runtime.persistence_shutdown_diagnostics().into());
    }
    if last_log.elapsed() >= Duration::from_secs(60) {
        progress(json!({
            "publication_hold_tick": runtime.world().tick().raw(),
            "persistence": runtime.persistence_shutdown_diagnostics(),
        }));
        *last_log = Instant::now();
    }
    std::thread::sleep(Duration::from_millis(2));
    Ok(())
}

fn drain(runtime: &mut GpuLiveBrainRuntime) -> Result<()> {
    let mut last_log = Instant::now();
    while !runtime.persistence_idle_for_shutdown() {
        runtime.poll_persistence_for_shutdown()?;
        if !runtime.persistence_idle_for_shutdown() {
            wait_for_publication(&mut last_log, runtime)?;
        }
    }
    Ok(())
}

fn advance(runtime: &mut GpuLiveBrainRuntime, observations: &mut Observations, protocol: Protocol) -> Result<()> {
    let mut last_log = Instant::now();
    loop {
        let outcome = match protocol {
            Protocol::Ordinary => runtime.tick_outcome(),
            Protocol::MatchedControl => runtime.survivor_tick_outcome(),
            Protocol::RestOnsetV1 => runtime.survivor_tick_outcome_with_rest_onset_v1(),
        }?;
        match outcome {
            GpuLiveTickOutcome::Progressed(rows) => {
                check(runtime.world().tick().raw() == observations.tick + 1, "tick skip or duplicate")?;
                validate_runtime(runtime)?;
                return observations.observe(runtime, &rows);
            }
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending) => {
                check(runtime.world().tick().raw() == observations.tick, "world advanced on publication hold")?;
                wait_for_publication(&mut last_log, runtime)?;
            }
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointFailed) => {
                return Err(runtime.persistence_shutdown_diagnostics().into());
            }
        }
    }
}

fn execute(
    start: Start,
    output: &Path,
    until: u64,
    interval: u64,
    protocol: Protocol,
    reclaim_work: bool,
) -> Result<()> {
    let work = output.join("work");
    let fresh = reclaim_work.then(|| scratch::Fresh::before_launch(&work));
    let parent_receipt = match &start {
        Start::New(_) => None,
        Start::Resume(path) => Some(hash(&path.join("receipt.json"))?),
    };
    let (mut runtime, mut observations) = match &start {
        Start::New(seed) => create(*seed, &work)?,
        Start::Resume(path) => snapshot::resume(path, &work, until, protocol)?,
    };
    validate_runtime(&runtime)?;
    let mut scratch = fresh.map(|ticket| ticket.and_then(scratch::Fresh::start));
    // Keep this segment's actual admissions separate from the birth manifests
    // in the inherited observations, including residents who later retire.
    let mut readmissions = BTreeMap::new();
    if matches!(start, Start::Resume(_)) {
        for id in observations.living_ids() {
            let digest = runtime.archive_birth_manifest(OrganismId(id)).ok_or("missing restore admission")?;
            readmissions.insert(id, digest.to_string());
        }
    }
    let source = match &start {
        Start::New(_) => None,
        Start::Resume(path) => {
            check(Some(hash(&path.join("receipt.json"))?) == parent_receipt, "continuation changed during restore")?;
            Some(json!({"snapshot": std::path::absolute(path)?, "receipt_blake3": parent_receipt}))
        }
    };
    let policy = BrainActivityPolicyV1::production_v2();
    let mut run = json!({
        "schema": protocol.schema(), "snapshot_schema": snapshot::SCHEMA,
        "protocol": protocol, "hold_completed": protocol != Protocol::Ordinary,
        "seed": observations.seed, "start_tick": observations.tick,
        "until_tick": until, "snapshot_every": interval, "continuation_of": source,
        "source_revision": option_env!("QUALIA_EPOCH_REVISION"), "executable_blake3": hash(&std::env::current_exe()?)?,
        "selection": "CertifiedStandard2048", "germline": CERTIFIED_N2048_CANDIDATE_ID,
        "source_checkpoint_sha256": CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256,
        "founders": ["Hearthkin M+F", "Bramblekin M+F"], "island": "nursery-grove-v5",
        "hatch_limit": runtime.world().island_hatch_limit(), "spontaneous_mutations": true, "organ_aging": true,
        "authority": "Gameplay", "hardware": runtime.hardware_receipt(), "activity_policy": "production_v2",
        "policy_digest": runtime.activity_policy_digest(), "policy_version": policy.policy_version,
        "runtime_profile_digest": runtime.runtime_profile_digest()?,
        "archive": "work/.active.lineage", "retirement_capture": "GeneticOnly",
        "benchmark_score": null, "teacher": false, "player_input": false, "promotion": false,
    });
    if reclaim_work {
        run["reclaim_work"] = true.into();
    }
    // Pin the settings actually used for advance(), before any file can be
    // replaced. A copied run label alone must never change the observed arm.
    let segment = snapshot::Segment {
        protocol,
        start_tick: observations.tick,
        parent_receipt,
        run_blake3: blake3::hash(&serde_json::to_vec_pretty(&run)?).to_string(),
    };
    write_json(&output.join("run.json"), &run)?;
    let mut publish = |runtime: &mut GpuLiveBrainRuntime, observations: &Observations| -> Result<()> {
        let assets = snapshot::capture(output, runtime, observations, &segment)?;
        if let Some(scratch) = &mut scratch {
            scratch::after_publication(scratch, runtime, observations.tick, &assets);
        }
        Ok(())
    };
    let result = (|| -> Result<()> {
        if matches!(start, Start::New(_)) {
            publish(&mut runtime, &observations)?;
        }
        while observations.tick < until && !observations.extinct() {
            advance(&mut runtime, &mut observations, segment.protocol)?;
            let tick = observations.tick;
            if tick % interval == 0 || tick == until || observations.extinct() {
                publish(&mut runtime, &observations)?;
            } else if tick % 300 == 0 {
                progress(observations.summary(runtime.world()));
            }
        }
        drain(&mut runtime)
    })();
    if result.is_err() {
        let _ = write_json(
            &output.join("last-observed.json"),
            &json!({
                "world_tick": runtime.world().tick().raw(), "last_observations": observations,
                "persistence": runtime.persistence_shutdown_diagnostics(), "authority": format!("{:?}", runtime.session_authority().state()),
            }),
        );
    }
    result?;
    let summary = observations.summary(runtime.world());
    drop(runtime);
    let archive = observations.verify_archive(&work.join(".active.lineage"), segment.start_tick, &readmissions)?;
    write_json(&output.join("archive.json"), &archive)?;
    write_json(&output.join("result.json"), &summary)
}

/// Run to an absolute world tick or a natural extinction. Requires a fresh directory.
pub fn run(start: Start, output: &Path, until: u64, interval: u64) -> Result<()> {
    run_with_protocol(start, output, until, interval, Protocol::Ordinary)
}

/// Continue only a matching protocol. The default runner can never silently
/// import observations made with a different sleep admission policy.
pub fn run_with_protocol(start: Start, output: &Path, until: u64, interval: u64, protocol: Protocol) -> Result<()> {
    run_with_options(start, output, until, interval, protocol, false)
}

/// Opt in to reclaiming superseded private writes only after verified publications.
pub fn run_with_options(
    start: Start,
    output: &Path,
    until: u64,
    interval: u64,
    protocol: Protocol,
    reclaim_work: bool,
) -> Result<()> {
    check(interval > 0 && until > 0, "positive horizon and snapshot interval required")?;
    for key in ["ALIFE_GRAPHICS_CAPTURE_DIR", "ALIFE_ACTION_TRACE_PATH", "ALIFE_LOCOMOTION_TRACE", "ALIFE_TRACE_SAVE"] {
        if std::env::var_os(key).is_some() {
            return Err(format!("unset {key} for an isolated unattended world").into());
        }
    }
    fs::create_dir(output)?;
    if let Err(error) = execute(start, output, until, interval, protocol, reclaim_work) {
        let _ = write_json(
            &output.join("failure.json"),
            &json!({"error": error.to_string(), "detail": format!("{error:?}")}),
        );
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_and_restored_worlds_require_ordinary_unguided_ecology() {
        let mut world = HeadlessWorld::new(53047);
        world.enable_island_v2_for_new_game().unwrap();
        validate_ecology(&world).unwrap();
        world.set_island_hatch_limit(48);
        assert!(validate_ecology(&world).is_err());
        world.set_island_hatch_limit(24);
        validate_ecology(&world).unwrap();
        world.enable_guided_evolution_for_new_game().unwrap();
        assert!(validate_ecology(&world).is_err());
    }

    #[test]
    fn protocol_requires_a_matched_checkpoint_policy_and_keeps_v1_history() {
        let legacy = json!({"schema":"qualia.world_epoch.run.v1"});
        assert_eq!(Protocol::from_run(&legacy).unwrap(), Protocol::Ordinary);
        for protocol in [Protocol::Ordinary, Protocol::MatchedControl, Protocol::RestOnsetV1] {
            let hold = protocol != Protocol::Ordinary;
            let mut record = json!({"protocol":protocol,"hold_completed":hold,"schema":protocol.schema()});
            assert_eq!(Protocol::from_run(&record).unwrap(), protocol);
            record["hold_completed"] = json!(!hold);
            assert!(Protocol::from_run(&record).is_err());
        }
        for record in [
            json!({"schema":"qualia.world_epoch.run.v2","hold_completed":true}),
            json!({"schema":"qualia.world_epoch.run.v1","protocol":"rest-onset-v1","hold_completed":true}),
            json!({"schema":"qualia.world_epoch.run.v2","protocol":"unknown","hold_completed":true}),
            json!({"schema":"qualia.world_epoch.run.v2","protocol":"matched-control"}),
        ] {
            assert!(Protocol::from_run(&record).is_err());
        }
    }

    #[test]
    fn refuses_an_existing_destination_before_starting_gpu_work() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let existing = root.path().join("active.json");
        fs::write(&existing, "preserve").unwrap();
        assert!(run(Start::New(21419), root.path(), 100, 50).is_err());
        assert_eq!(fs::read_to_string(existing).unwrap(), "preserve");
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn rejects_changed_observations_before_copy_or_gpu_restore() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let path = root.path();
        for name in ["observations", "candidates", "save"] {
            fs::write(path.join(format!("{name}.json")), "{}").unwrap();
        }
        let digest = hash(&path.join("observations.json")).unwrap();
        write_json(
            &path.join("receipt.json"),
            &json!({
                "schema": "qualia.world_epoch.snapshot.v1", "snapshot_reopened": true,
                "save_blake3": digest, "observations_blake3": digest, "candidates_blake3": digest,
            }),
        )
        .unwrap();
        fs::write(path.join("observations.json"), "{\"tick\":42}").unwrap();
        let error = snapshot::resume(path, &path.join("work"), 100, Protocol::Ordinary).err().unwrap();
        assert_eq!(error.to_string(), "snapshot digest mismatch");
        fs::write(path.join("observations.json"), "{}").unwrap();
        fs::write(path.join("run.json"), "{}").unwrap();
        let error = verify_snapshot(path).unwrap_err();
        assert_eq!(error.to_string(), "run record digest mismatch");
        assert!(!path.join("work").exists());
    }

    #[test]
    fn production_new_game_matches_epoch_and_generic_founders_do_not() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        for selection in [NewGameFounderSelection::CertifiedStandard2048, NewGameFounderSelection::BuiltinStandard2048]
        {
            let seed = 21419;
            let staged = crate::stage_phase3_new_game_with_founder(
                CanonicalNewGameLaunchRequest {
                    world_seed: seed,
                    population: 4,
                    disable_age_death: false,
                    save_path: root.path().join("active.json"),
                    asset_root: root.path().to_owned(),
                    config: gpu_new_game_config(seed),
                    assets: AssetManifest::empty(),
                },
                selection.clone(),
            )
            .unwrap();
            assert_eq!(
                validate_founders(&staged.world).is_ok(),
                selection == NewGameFounderSelection::CertifiedStandard2048
            );
        }
    }
}

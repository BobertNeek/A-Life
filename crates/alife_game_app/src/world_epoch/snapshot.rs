//! A milestone is visible only after a full publication, independent asset copy,
//! validated reopen, and matching observations. Resume always starts a new run.
use std::{collections::BTreeSet, fs, io::Write, path::Path};

use alife_archive::LineageLibraryConfig;
use alife_core::{
    sleep::SleepTrigger, ArchiveLearnedCapturePolicy, BrainActivityPolicyV1, BrainScaleTier, PolicyBackend,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{HeadlessWorld, PortableSaveFile};
use serde_json::{json, Value};

use super::{check, drain, hash, observation::Observations, validate_founders, write_json, Protocol, Result};
use crate::{AppShellLaunchConfig, GpuDurableSaveManifest, GpuLiveBrainRuntime};

const LEGACY: &str = "qualia.world_epoch.snapshot.v1";
pub(super) const SCHEMA: &str = "qualia.world_epoch.snapshot.v2";

pub(super) struct Segment {
    pub protocol: Protocol,
    pub start_tick: u64,
    pub parent_receipt: Option<String>,
    pub run_blake3: String,
}

#[derive(serde::Serialize)]
struct Publication<'a> {
    #[serde(flatten)]
    observations: &'a Observations,
    execution: Value,
}

impl Segment {
    fn execution(&self, save_blake3: &str) -> Value {
        json!({
            "protocol": self.protocol, "hold_completed": self.protocol != Protocol::Ordinary,
            "start_tick": self.start_tick, "continuation_receipt_blake3": self.parent_receipt,
            "run_blake3": self.run_blake3, "save_blake3": save_blake3,
        })
    }

    fn verify(run: &Value, receipt: &Value, observations: &Value) -> Result<Self> {
        let protocol = Protocol::from_run(run)?;
        let tick = observations["tick"].as_u64().ok_or("missing observation tick")?;
        let start_tick = run["start_tick"].as_u64().ok_or("missing segment start")?;
        check(
            start_tick <= tick && run["until_tick"].as_u64().is_some_and(|end| tick <= end),
            "snapshot outside recorded segment",
        )?;
        let parent_receipt = match run.get("continuation_of") {
            Some(Value::Null) if start_tick == 0 => None,
            Some(parent) if parent["snapshot"].as_str().is_some_and(|path| !path.is_empty()) => {
                let digest = parent["receipt_blake3"].as_str().ok_or("missing continuation receipt")?;
                blake3::Hash::from_hex(digest)?;
                Some(digest.to_owned())
            }
            _ => return Err("invalid segment start or continuation".into()),
        };
        let segment = Self {
            protocol,
            start_tick,
            parent_receipt,
            run_blake3: receipt["run_blake3"].as_str().ok_or("missing run digest")?.to_owned(),
        };
        let tag = observations.get("execution");
        if receipt["schema"] == LEGACY {
            check(
                run.get("snapshot_schema").is_none() && tag.is_none(),
                "partial execution binding in legacy snapshot",
            )?;
        } else {
            let save = receipt["save_blake3"].as_str().ok_or("missing save digest")?;
            check(
                receipt["schema"] == SCHEMA
                    && run["snapshot_schema"] == SCHEMA
                    && run.get("protocol").is_some()
                    && run.get("hold_completed").is_some()
                    && tag == Some(&segment.execution(save)),
                "snapshot execution binding mismatch",
            )?;
        }
        Ok(segment)
    }
}

fn matches_trigger(protocol: Protocol, trigger: Option<SleepTrigger>, completed: u32) -> bool {
    match trigger {
        None => completed == 0,
        Some(
            SleepTrigger::FatigueThreshold
            | SleepTrigger::SeizureHyperactivity
            | SleepTrigger::CatatoniaEnergyHypoplasia,
        ) => true,
        Some(SleepTrigger::RestOnsetV1) => protocol == Protocol::RestOnsetV1,
        _ => false,
    }
}

fn copy_assets(save: &PortableSaveFile, from: &Path, to: &Path) -> Result<()> {
    // The manifest validator rejects traversal and checks digests before any copy.
    save.validate_with_asset_root(from)?;
    fs::create_dir(to)?;
    for entry in &save.assets.entries {
        let src = from.join(&entry.relative_path);
        let dest = to.join(&entry.relative_path);
        if !src.try_exists()? || dest.try_exists()? {
            continue;
        }
        fs::create_dir_all(dest.parent().ok_or("asset has no parent")?)?;
        let mut output = fs::File::create_new(dest)?;
        std::io::copy(&mut fs::File::open(src)?, &mut output)?;
        output.sync_all()?;
    }
    save.validate_with_asset_root(to)?;
    Ok(())
}

fn match_population(
    save: &PortableSaveFile,
    world: &HeadlessWorld,
    observations: &Observations,
    protocol: Protocol,
    bound_start: Option<u64>,
) -> Result<()> {
    let cfg = &save.config;
    check(
        save.world.tick.raw() == observations.tick
            && save.deterministic_seed == observations.seed
            && cfg.brain_class == BrainScaleTier::Standard2048
            && cfg.brain_policy.policy == PolicyBackend::NeuralClosedLoopGpu
            && cfg.features.gpu_backend_enabled
            && !cfg.features.school_enabled
            && !cfg.school.teacher_enabled
            && !save.world.disable_age_death,
        "snapshot world, policy or tick mismatch",
    )?;
    let living: BTreeSet<_> = observations.living_ids().collect();
    let saved: BTreeSet<_> = save.creatures.iter().map(|c| c.organism_id.raw()).collect();
    check(living == saved && living.len() == save.creatures.len(), "snapshot resident mismatch")?;
    let policy = BrainActivityPolicyV1::production_v2();
    for creature in &save.creatures {
        let brain = creature.gpu_brain.as_ref().ok_or("resident without a GPU checkpoint")?;
        let record = world.organism_registry().get(creature.organism_id).ok_or("missing resident record")?;
        observations.match_sleep(record, brain.sleep, bound_start)?;
        check(
            matches_trigger(protocol, brain.sleep.last_trigger, brain.sleep.cycles_completed),
            "resident sleep trigger differs from the executed protocol",
        )?;
        check(
            brain.organism_id == creature.organism_id
                && brain.checkpoint_tick == save.world.tick
                && brain.exact_cognitive_state.is_some()
                && brain.life_statistics.is_some()
                && brain.activity_policy_digest == policy.policy_digest
                && brain.activity_policy_version == policy.policy_version
                && creature.brain_class == BrainScaleTier::Standard2048,
            "incomplete exact GPU resident",
        )?;
    }
    Ok(())
}

pub(super) fn capture(
    output: &Path,
    runtime: &mut GpuLiveBrainRuntime,
    observations: &Observations,
    segment: &Segment,
) -> Result<alife_world::AssetManifest> {
    drain(runtime)?;
    let tick = observations.tick;
    let partial = output.join(format!(".{tick:08}.partial"));
    let complete = output.join(format!("{tick:08}"));
    fs::create_dir(&partial)?;
    let exact = runtime.capture_portable_checkpoint()?;
    match_population(&exact, runtime.world(), observations, segment.protocol, Some(segment.start_tick))?;
    observations.match_world(runtime.world())?;
    let assets = partial.join("assets");
    copy_assets(&exact, &output.join("work"), &assets)?;
    let path = partial.join("save.json");
    GpuDurableSaveManifest::publish_snapshot(&path, &assets, &exact)?;
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&path, &assets)?;
    check(loaded.save == exact, "world changed during exact snapshot publication")?;
    let summary = observations.summary(runtime.world());
    let mut candidates = Vec::new();
    for creature in &exact.creatures {
        let id = creature.organism_id;
        if !observations.is_candidate(id) {
            continue;
        }
        let brain = creature.gpu_brain.as_ref().ok_or("missing exact brain")?;
        candidates.push(json!({
            "organism_id": id.raw(), "genome_id": creature.genome_id.raw(), "phenotype_hash": brain.phenotype_hash,
            "learning_transaction_generation": brain.learning_transaction_generation,
            "memory_compactions": brain.memory.summary.compaction_count,
            "memory_records": brain.memory.summary.record_count, "sleep": brain.sleep,
            "lifetime_weights": brain.lifetime_weights, "fast_weights": brain.fast_weights,
            "exact_cognitive_state": brain.exact_cognitive_state,
            "pending_credit": brain.pending_eligibility.is_some() || brain.memory.retained_learning.is_some(),
            "birth_manifest_in_this_run": runtime.archive_birth_manifest(id).ok_or("missing birth receipt")?.to_string(),
        }));
    }
    let run_bytes = fs::read(output.join("run.json"))?;
    check(blake3::hash(&run_bytes).to_string() == segment.run_blake3, "run record changed during execution")?;
    let save_blake3 = hash(&path)?;
    write_json(
        &partial.join("observations.json"),
        &Publication { observations, execution: segment.execution(&save_blake3) },
    )?;
    let mut run_copy = fs::File::create_new(partial.join("run.json"))?;
    run_copy.write_all(&run_bytes)?;
    run_copy.sync_all()?;
    drop(run_copy);
    write_json(
        &partial.join("candidates.json"),
        &json!({
            "seed": observations.seed, "tick": tick, "save": "save.json", "asset_root": "assets",
            "review_only": true, "promotion_performed": false, "living_adults": candidates,
        }),
    )?;
    let manifests = runtime.lineage_archive_manifest_count()?.ok_or("missing lineage archive")?;
    check(manifests == observations.archive_manifests(segment.start_tick)?, "archive inventory mismatch")?;
    let receipt = json!({
        "schema": SCHEMA, "summary": summary, "snapshot_reopened": true,
        "archive_manifests_this_run": manifests,
        "exact_residents": exact.creatures.len(), "asset_entries": exact.assets.entries.len(),
        "save_blake3": save_blake3, "observations_blake3": hash(&partial.join("observations.json"))?,
        "candidates_blake3": hash(&partial.join("candidates.json"))?,
        "run_blake3": segment.run_blake3,
    });
    write_json(&partial.join("receipt.json"), &receipt)?;
    fs::rename(partial, complete)?;
    super::progress(json!({"snapshot": tick, "summary": summary}));
    Ok(exact.assets)
}

fn read_snapshot(source: &Path, expected: Option<Protocol>) -> Result<(Observations, PortableSaveFile, Value)> {
    let receipt: Value = serde_json::from_slice(&fs::read(source.join("receipt.json"))?)?;
    check(
        (receipt["schema"] == SCHEMA || receipt["schema"] == LEGACY) && receipt["snapshot_reopened"] == true,
        "not a published World Epoch snapshot",
    )?;
    for file in ["save", "candidates"] {
        check(
            receipt[format!("{file}_blake3")] == hash(&source.join(format!("{file}.json")))?,
            "snapshot digest mismatch",
        )?;
    }
    let data = fs::read(source.join("observations.json"))?;
    check(receipt["observations_blake3"] == blake3::hash(&data).to_string(), "snapshot digest mismatch")?;
    let local = source.join("run.json");
    let shared = source.parent().ok_or("missing source directory")?.join("run.json");
    let bytes = if local.try_exists()? {
        let bytes = fs::read(local)?;
        check(!shared.try_exists()? || fs::read(shared)? == bytes, "snapshot and parent run records disagree")?;
        bytes
    } else {
        fs::read(shared)?
    };
    check(receipt["run_blake3"] == blake3::hash(&bytes).to_string(), "run record digest mismatch")?;
    let run: Value = serde_json::from_slice(&bytes)?;
    let segment = Segment::verify(&run, &receipt, &serde_json::from_slice(&data)?)?;
    check(expected.is_none_or(|protocol| protocol == segment.protocol), "cannot change protocol on resume")?;
    // Keep the original typed observation decoder for both generations.
    let observations: Observations = serde_json::from_slice(&data)?;
    check(
        receipt["archive_manifests_this_run"] == observations.archive_manifests(segment.start_tick)?,
        "archive inventory mismatch",
    )?;
    check(
        run["seed"] == observations.seed
            && run["selection"] == "CertifiedStandard2048"
            && run["germline"] == crate::CERTIFIED_N2048_CANDIDATE_ID
            && run["source_checkpoint_sha256"] == crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256
            && run["authority"] == "Gameplay"
            && run["activity_policy"] == "production_v2"
            && run["island"] == "nursery-grove-v5"
            && run["hatch_limit"] == 24
            && run.get("benchmark_score").is_some_and(Value::is_null)
            && run["spontaneous_mutations"] == true
            && run["organ_aging"] == true
            && run["teacher"] == false
            && run["player_input"] == false
            && run["promotion"] == false,
        "source run did not observe a certified colony",
    )?;
    let assets = source.join("assets");
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(source.join("save.json"), &assets)?;
    check(manifest.load_sleep_transaction_journal(&loaded)?.entries.is_empty(), "snapshot has a later sleep journal")?;
    let save = &loaded.save;
    let world = save.restore_headless_world()?;
    let bound_start = (receipt["schema"] == SCHEMA).then_some(segment.start_tick);
    match_population(save, &world, &observations, segment.protocol, bound_start)?;
    super::validate_ecology(&world)?;
    if observations.tick == 0 {
        validate_founders(&world)?;
    }
    observations.match_world(&world)?;
    check(
        observations.summary(&world) == receipt["summary"]
            && receipt["exact_residents"] == save.creatures.len()
            && receipt["asset_entries"] == save.assets.entries.len(),
        "snapshot summary or inventory changed",
    )?;
    Ok((observations, loaded.into_save(), receipt))
}

/// Reopen a published snapshot using the production loader without creating a
/// GPU session or changing the save, archive, or observation history.
pub fn verify_snapshot(source: &Path) -> Result<Value> {
    let (_, _, receipt) = read_snapshot(source, None)?;
    Ok(receipt)
}

#[cfg(all(test, feature = "gpu-tests", not(feature = "foundation-training")))]
mod blocked_steps;
#[cfg(test)]
mod restart;
#[cfg(test)]
mod voluntary_speech;

#[cfg(test)]
mod evidence_tests;

fn restore_runtime(save: &PortableSaveFile, assets: &Path, work: &Path) -> Result<GpuLiveBrainRuntime> {
    copy_assets(save, assets, work)?;
    let launch = AppShellLaunchConfig {
        fixture_root: work.to_owned(),
        asset_root: work.to_owned(),
        config_path: work.join("config.json"),
        asset_manifest_path: work.join("assets.json"),
        save_path: work.join("active.json"),
        start_paused: false,
        brain_policy: PolicyBackend::NeuralClosedLoopGpu,
    };
    write_json(&launch.config_path, &save.config)?;
    write_json(&launch.asset_manifest_path, &save.assets)?;
    GpuDurableSaveManifest::publish_snapshot(&launch.save_path, work, save)?;
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut runtime = GpuLiveBrainRuntime::from_p34_launch(backend, &launch)?;
    // This is a separate archive generation. Initial manifests here are restore
    // admissions. Historical birth ticks and digests stay in observations.
    runtime.attach_lineage_archive(
        LineageLibraryConfig::profile_default(work.join(".active.lineage")),
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    Ok(runtime)
}

pub(super) fn resume(
    source: &Path,
    work: &Path,
    until: u64,
    protocol: Protocol,
) -> Result<(GpuLiveBrainRuntime, Observations)> {
    let (mut observations, save, receipt) = read_snapshot(source, Some(protocol))?;
    check(!observations.extinct() && observations.tick < until, "no continuation requested or colony extinct")?;
    let assets = source.join("assets");
    let runtime = restore_runtime(&save, &assets, work)?;
    check(
        runtime.world().tick() == save.world.tick && runtime.world_seed() == observations.seed,
        "restored session differs from snapshot",
    )?;
    observations.match_world(runtime.world())?;
    check(observations.summary(runtime.world()) == receipt["summary"], "restored ecology summary changed")?;
    observations.recover_sleep_detail(runtime.world());
    for c in &save.creatures {
        let brain = c.gpu_brain.as_ref().ok_or("missing resident")?;
        check(
            runtime.passive_life_statistics(c.organism_id) == brain.life_statistics.as_ref(),
            "passive life statistics changed on restore",
        )?;
    }
    Ok((runtime, observations))
}

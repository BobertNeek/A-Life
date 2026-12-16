//! An explicitly selected training birth. No source/private state is mutated.
use super::*;
use alife_core::{BrainCapacityClass, N2048LivePolicyTransition, OrganismId, PhenotypeCompiler};
mod neural_inheritance;

/// Preflight through the ordinary newborn constructor and the exact existing learned-policy overlay.
pub(super) fn prepare(
    source: &CurrentTrainingCheckpointV1,
    seed: u64,
    id: u64,
) -> Result<(alife_world::CanonicalNewGame, N2048LivePolicyTransition)> {
    prepare_mode(source, seed, id, false)
}

fn prepare_mode(
    source: &CurrentTrainingCheckpointV1,
    seed: u64,
    id: u64,
    retained_neural: bool,
) -> Result<(alife_world::CanonicalNewGame, N2048LivePolicyTransition)> {
    source.new_life_seeds(seed, id)?;
    let life = source.life.as_ref().ok_or("terminal private life missing")?;
    let saved = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
    let old_world = saved.restore_headless_world()?;
    let old = old_world.organism_registry().iter().next().ok_or("terminal organism missing")?;
    let birth_asset = old.genome().n2048_foundation_candidate.as_ref().ok_or("terminal birth foundation missing")?;
    let mut cfg = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    cfg.founder_seed_base = source.founder_seed_base;
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.sensor_profile = source.handoff.compiler_inputs.sensor_profile();
    let game = alife_world::create_canonical_training_new_life(&cfg, birth_asset, OrganismId(id))?;
    let newborn = game.world.organism_registry().get(OrganismId(id)).ok_or("newborn missing")?;
    check!(
        newborn.genome() == old.genome() && newborn.phenotype() == old.phenotype(),
        "canonical new body is incompatible with terminal inherited identity"
    );
    let cap = BrainCapacityClass::n2048();
    let genome = &newborn.phenotype().brain_genome;
    let dev = alife_runtime::canonical_preparation::foundation_construction_development(
        genome,
        &cap,
        &newborn.phenotype().development_state_at(alife_core::Tick::ZERO)?,
    )?;
    let (_, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), dev, birth_asset.clone())?;
    let learned_asset = source.handoff.compiler_inputs.n2048_candidate_asset().ok_or("learned asset missing")?.clone();
    let transition =
        N2048LivePolicyTransition::adopt_existing_policy(&inputs, source.handoff.policy_version, learned_asset)?;
    check!(
        serde_json::to_vec(transition.next_inputs())? == serde_json::to_vec(&source.handoff.compiler_inputs)?
            && transition.next_phenotype().phenotype_hash() == source.handoff.actor.phenotype_hash,
        "new-life compiler/topology differs from terminal learned heads"
    );
    if retained_neural {
        neural_inheritance::RetainedNeural::read(source)?;
    } else if let Some(r) = saved.creatures[0].gpu_brain.as_ref().and_then(|b| b.live_structural_topology.as_ref()) {
        let entry = saved
            .assets
            .entries
            .iter()
            .find(|e| e.asset_id == r.asset_id)
            .ok_or("source live topology asset missing")?;
        let top: alife_gpu_backend::GpuLiveTopologyCheckpointV1 =
            serde_json::from_slice(&life.asset_bytes(&entry.relative_path)?)?;
        top.validate_for_capacity(&cap)?;
        let canon = alife_gpu_backend::GpuV11Checkpoint::canonical_for_phenotype(transition.next_phenotype())?;
        check!(
            top.v11_checkpoint.sparse_spans.is_empty()
                && top.v11_checkpoint.pending_lifetime_synapse.is_none()
                && top.v11_checkpoint.structural.connection_count() == 0
                && top.v11_checkpoint.dendritic_branches == canon.dendritic_branches,
            "new life rejects acquired structural topology outside the exact global optimizer coordinates; preserve the terminal source"
        );
    }
    Ok((game, transition))
}

/// Full native source admission and canonical compatibility check.
pub fn check_new_individual_training_life(source_path: &Path, seed: u64, organism_id: u64) -> Result<Value> {
    let source = read_current_training_checkpoint(source_path)?;
    let bytes = fs::read(source_path)?;
    let source_sha = source.admitted_source_sha256(&bytes)?;
    let (game, _) = prepare(&source, seed, organism_id)?;
    let seeds = source.new_life_seeds(seed, organism_id)?;
    check!(fs::read(source_path)? == bytes, "terminal source changed during new-life preflight");
    Ok(json!({
        "kind":"explicit-new-life-preflight-v1","source_current_sha256":source_sha,"compatible":true,
        "policy_version":source.handoff.policy_version,
        "actor_optimizer_step":source.handoff.actor.optimizer_step,
        "value_optimizer_step":source.handoff.value.optimizer_step,
        "world_seed":game.world.seed(),"organism_id":organism_id,"initialization_nonce":seed+1,
        "planned_pending_range":seeds.pending_range,"historical_freshness":seeds.historical_freshness,
        "source_unchanged":true,"seeds_consumed":0,"world_ticks":0,"gpu_initialization":false
    }))
}

/// Creates a separate store containing the exact terminal source, a new private birth and its immutable baseline.
pub fn begin_new_individual_training_life(
    source_path: &Path,
    seed: u64,
    organism_id: u64,
    output: &Path,
) -> Result<Value> {
    begin_mode(source_path, seed, organism_id, output, false)
}
pub fn begin_new_individual_training_life_with_retained_neural(
    source_path: &Path,
    seed: u64,
    organism_id: u64,
    output: &Path,
) -> Result<Value> {
    begin_mode(source_path, seed, organism_id, output, true)
}
pub fn check_new_individual_retained_neural(source_path: &Path, seed: u64, organism_id: u64) -> Result<Value> {
    let original = fs::read(source_path)?;
    let source = read_current_training_checkpoint(source_path)?;
    let source_sha = source.admitted_source_sha256(&original)?;
    prepare_mode(&source, seed, organism_id, true)?;
    let mut report = neural_inheritance::inspect(&source)?;
    check!(fs::read(source_path)? == original, "terminal source changed during retained-neural preflight");
    if let Some(obj) = report.as_object_mut() {
        obj.extend([
            ("source_current_sha256".into(), json!(source_sha)),
            ("organism_id".into(), json!(organism_id)),
            ("world_seed".into(), json!(seed)),
            ("policy_version".into(), json!(source.handoff.policy_version)),
            ("actor_optimizer_step".into(), json!(source.handoff.actor.optimizer_step)),
            ("value_optimizer_step".into(), json!(source.handoff.value.optimizer_step)),
        ]);
    }
    Ok(report)
}

fn begin_mode(source_path: &Path, seed: u64, organism_id: u64, output: &Path, retained_neural: bool) -> Result<Value> {
    let source = read_current_training_checkpoint(source_path)?;
    let source_path = source_path.canonicalize()?;
    let original = fs::read(&source_path)?;
    source.admitted_source_sha256(&original)?;
    let output = resolve_current_training_destination(&source_path, output)?;
    check!(fs::symlink_metadata(&output).is_err(), "new-life output must be a new isolated directory");
    let (game, transition) = prepare_mode(&source, seed, organism_id, retained_neural)?;
    let src_samp = source.saved_training_sampling()?.ok_or("terminal sampler missing")?;
    let sampling = super::super::cycle_sampling_config(seed + 1, source.handoff.policy_version, src_samp.temperature)?;
    check!(sampling.seed != src_samp.seed, "new-life sampling seed collides with the terminal stream");
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    check!(fs::read(&source_path)? == original, "terminal source changed before new-life construction");
    fs::create_dir_all(output.parent().ok_or("new-life output has no parent")?)?;
    fs::create_dir(&output)?;
    write_new(&output.join("terminal-source.alife-checkpoint"), &original)?;
    let life = initialize(&source, game, &transition, sampling, backend, &output)?;
    let next = if retained_neural {
        let (life, proof) = neural_inheritance::inherit(&source, life)?;
        let root = output.join("inherited-life");
        fs::create_dir(&root)?;
        super::life::materialize(&life, &root)?;
        source.seal_new_life_with_retained_neural(&original, seed, organism_id, life, proof)?
    } else {
        source.seal_new_life(&original, seed, organism_id, life)?
    };
    let bytes = next.encode()?;
    admit_current_training_checkpoint(next)?;
    check!(fs::read(&source_path)? == original, "terminal source changed during new-life admission");
    write_new(&output.join("new-life-baseline.alife-checkpoint"), &bytes)?;
    let store = output.join("store");
    fs::create_dir(&store)?;
    write_new(&store.join("current.alife-checkpoint"), &bytes)?;
    let mut report = inspect_current_training_checkpoint(&store.join("current.alife-checkpoint"))?;
    if let Some(obj) = report.as_object_mut() {
        obj.extend([
            ("kind".into(), json!("explicit-new-individual-training-life-created-v1")),
            ("source_unchanged".into(), json!(true)),
            ("trained_rows".into(), json!(0)),
            ("new_private_life".into(), json!(true)),
            ("neural_execution".into(), json!(false)),
            ("gpu_initialization".into(), json!(true)),
            ("output".into(), serde_json::to_value(&output)?),
            ("store".into(), serde_json::to_value(&store)?),
        ]);
    }
    check!(
        fs::read(&source_path)? == original,
        "terminal source changed after new-life publication; preserve both outputs for inspection"
    );
    Ok(report)
}

fn initialize(
    source: &CurrentTrainingCheckpointV1,
    game: alife_world::CanonicalNewGame,
    transition: &N2048LivePolicyTransition,
    sampling: alife_gpu_backend::GpuTrainingSamplingConfig,
    backend: GpuClosedLoopBackend,
    output: &Path,
) -> Result<alife_training::CurrentLifeCheckpointV1> {
    let (seed, oid) = (game.world.seed(), game.creatures[0].organism_id);
    let assets = output.join("world-assets");
    fs::create_dir(&assets)?;
    let mut rt = GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        game.world,
        seed,
        BrainScaleTier::Standard2048,
        source.handoff.compiler_inputs.sensor_profile(),
        alife_archive::LineageLibraryConfig::profile_default(output.join("lineage")),
        format!("explicit-training-new-life-{seed}-{}", oid.raw()),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
        sampling,
    )?;
    rt.install_live_foundation_policy(oid, transition)?;
    check!(
        serde_json::to_vec(rt.live_foundation_compiler_inputs(oid)?)?
            == serde_json::to_vec(&source.handoff.compiler_inputs)?,
        "installed new-life compiler differs from source"
    );
    let mut cfg = alife_world::RuntimeConfig::deterministic_default(seed, BrainScaleTier::Standard2048);
    cfg.features.gpu_backend_enabled = true;
    let base = alife_world::PortableSaveFile::from_headless_world(
        "explicit-training-new-life-v1",
        rt.world(),
        cfg,
        alife_world::AssetManifest::empty(),
        game.creatures,
    )?;
    let save_path = output.join("world.json");
    rt.attach_durable_checkpoint_boundary(&save_path, &assets, base)?;
    let exact = rt.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)?;
    super::life::capture(output)
}

#[cfg(test)]
mod tests;

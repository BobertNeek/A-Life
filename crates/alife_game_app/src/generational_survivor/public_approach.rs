//! Public post-training diagnostic. Both starting scenes are accepted or rejected
//! together before constructing a GPU session. No result changes the next scene.
use super::{
    is_edible_food, load_checkpoint_germline, CohortTracker, GpuLiveBrainRuntime, GpuLiveNoProgressReason,
    GpuLiveTickOutcome, LoadedCheckpointGermline,
};
use alife_core::{BrainActivityPolicyV1, BrainScaleTier, OrganismId, SensorProfile, Tick, Vec3f, WorldEntityId};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_runtime::{GpuSessionAuthorityState, GpuSessionConsumerKind};
use alife_training::{native_receipt::sha256, CurrentTrainingCheckpointV1};
use alife_world::{
    create_canonical_new_game_with_n2048_germline_and_breeds, AssetManifest, CanonicalNewGame, CanonicalNewGameConfig,
    FoundingBreedPlan, HeadlessActionIds as Action, HeadlessWorld, PortableSaveFile, WorldObjectKind,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

mod evidence;
mod layout;
mod proof;
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SCHEMA: &str = "qualia.public_island_approach.v1";
const R86: &str = "certified-r86";
const TIER: BrainScaleTier = BrainScaleTier::Standard2048;
const BREEDS: FoundingBreedPlan = FoundingBreedPlan::RivalLineages;
const PROFILES: [SensorProfile; 2] = [SensorProfile::GroundedTerrainVisionV1, SensorProfile::GroundedTerrainMotionV3];
const TIMEOUT: Duration = Duration::from_secs(120);

fn hash(data: &impl Serialize) -> Result<String> {
    Ok(blake3::hash(&serde_json::to_vec(data)?).to_hex().to_string())
}

struct Trial {
    source: String,
    seed: u64,
    layout_seed: u64,
    mirror: bool,
    ticks: u64,
    output: PathBuf,
}

impl Trial {
    fn from_env() -> Result<Self> {
        let get = |field: &str| env::var(format!("QUALIA_APPROACH_{field}"));
        let trial = Self {
            source: get("SUBJECT")?,
            seed: get("SEED")?.parse()?,
            layout_seed: get("LAYOUT")?.parse()?,
            mirror: match get("MIRROR")?.as_str() {
                "0" => false,
                "1" => true,
                _ => return Err("MIRROR must be 0 or 1".into()),
            },
            ticks: get("TICKS")?.parse()?,
            output: get("OUTPUT")?.into(),
        };
        if !matches!(trial.seed, 21419 | 53047) || !matches!(trial.ticks, 2400 | 18000) {
            return Err("Use a public biology seed (21419 or 53047) and 2400 or 18000 ticks".into());
        }
        if !env::var("ALIFE_SLM_PRIOR").is_ok_and(|v| v == "off") || env::var_os("QUALIA_LESSON_DIR").is_some() {
            return Err("Set ALIFE_SLM_PRIOR=off and unset QUALIA_LESSON_DIR before admission".into());
        }
        if trial.output.try_exists()?
            || !trial.output.extension().is_some_and(|e| e == "json")
            || trial.output.parent().is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
        {
            return Err("OUTPUT must name a new JSON file in an existing directory".into());
        }
        Ok(trial)
    }
}

fn certified() -> Result<LoadedCheckpointGermline> {
    let source = crate::certified_n2048_germline()?;
    Ok(LoadedCheckpointGermline {
        sha256: crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256.into(),
        policy_version: source.compiler_inputs.live_policy().map_or(0, |p| p.policy_version),
        sensor_profile: source.compiler_inputs.sensor_profile(),
        compiler_inputs: source.compiler_inputs.clone(),
        germline_v11: Some(source.inherited_wiring.clone()),
        germline_source: "embedded_certified_r86",
        donor: Some(source.donor_genome.clone()),
        #[cfg(feature = "cpu-training")]
        actor_config: Default::default(),
    })
}

fn subject(source: &str) -> Result<(LoadedCheckpointGermline, Value)> {
    let (loaded, origin) = if source == R86 {
        (certified()?, Value::Null)
    } else {
        let path = Path::new(source);
        let meta = fs::symlink_metadata(path)?;
        if !meta.is_file() || meta.len() > alife_training::MAX_CURRENT_CHECKPOINT_BYTES {
            return Err("Expected a bounded regular Current file".into());
        }
        let bytes = fs::read(path)?;
        let digest = sha256(&bytes);
        let cp = CurrentTrainingCheckpointV1::decode(&bytes)?;
        drop(bytes);
        if let Some(life) = &cp.life {
            let save = PortableSaveFile::from_json_str(&life.world_json)?;
            if save.creatures.len() != 1 {
                return Err("Expected a single-subject Current".into());
            }
        }
        let origin = json!({"seed":cp.seed, "founder_seed_base":cp.founder_seed_base,
            "policy_version":cp.handoff.policy_version, "compiler_blake3":hash(&cp.handoff.compiler_inputs)?});
        drop(cp);
        let loaded = load_checkpoint_germline(path)?;
        if loaded.sha256 != digest
            || origin["compiler_blake3"] != hash(&loaded.compiler_inputs)?
            || origin["policy_version"] != loaded.policy_version
        {
            return Err("Current changed during admission".into());
        }
        (loaded, origin)
    };
    let profile = loaded.sensor_profile;
    if !PROFILES.contains(&profile)
        || loaded.compiler_inputs.sensor_profile() != profile
        || loaded.compiler_inputs.capacity_class_id() != alife_core::BrainCapacityClass::N2048_ID
    {
        return Err("Expected Standard2048 grounded terrain V1 or motion V3".into());
    }
    let asset = loaded.compiler_inputs.n2048_candidate_asset().ok_or("Missing N2048 asset")?;
    let receipt = json!({
        "source":if source == R86 {R86} else {"current"}, "checkpoint_sha256":loaded.sha256,
        "policy_version":origin["policy_version"], "current":origin,
        "compiler_policy":loaded.compiler_inputs.live_policy(),
        "sensor_profile":profile, "sensor_profile_raw":profile.raw(), "tier":"Standard2048",
        "compiler_blake3":hash(&loaded.compiler_inputs)?, "asset_digest":asset.digest(),
        "weight_count":asset.weights().len(), "germline_source":loaded.germline_source,
        "wiring_blake3":hash(&loaded.germline_v11)?,
    });
    Ok((loaded, receipt))
}

fn cohort(loaded: &LoadedCheckpointGermline, seed: u64) -> Result<CanonicalNewGame> {
    let mut config = CanonicalNewGameConfig::phase3(seed, 4)?;
    config.brain_class = TIER;
    config.sensor_profile = loaded.sensor_profile;
    let mut game = create_canonical_new_game_with_n2048_germline_and_breeds(
        &config,
        &loaded.compiler_inputs,
        loaded.donor.as_ref(),
        loaded.germline_v11.as_ref(),
        BREEDS,
        false,
    )?;
    game.world.enable_island_v2_for_new_game()?;
    game.world.disable_island_offspring_mutations()?;
    game.world.validate_organism_bindings()?;
    Ok(game)
}

// The editor correctly reports a moved object's displacement. A fresh starting
// pose has no preceding movement. The Island also keeps a separate saved
// location and shelter for construction and weather. Synchronize those two
// fields before any observer, prior, replay history or GPU brain exists.
fn stage(game: CanonicalNewGame, root: &Path) -> Result<crate::StagedCanonicalNewGame> {
    let seed = game.world.seed();
    let mut save = PortableSaveFile::from_headless_world(
        format!("phase3-new-game-{seed}"),
        &game.world,
        crate::new_game_lifecycle::gpu_new_game_config_for_tier(seed, TIER),
        AssetManifest::empty(),
        game.creatures,
    )?;
    let bodies = &mut save.world.island_life.as_mut().ok_or("Missing Island life")?.bodies;
    for (id, entity) in game.world.organism_entity_ids() {
        let p = game.world.entity(entity).ok_or("Missing body")?.position;
        let body = bodies.get_mut(&id.raw()).ok_or("Missing Island vitals")?;
        let mut wire = serde_json::to_value(*body)?;
        *wire.get_mut("last_position").ok_or("Missing Island position field")? = serde_json::to_value(p)?;
        *body = serde_json::from_value(wire)?;
        body.shelter = alife_world::island_shelter_at(p);
    }
    let world = save.restore_headless_world()?;
    world.validate_organism_bindings()?;
    Ok(crate::StagedCanonicalNewGame {
        world,
        save,
        receipt: game.receipt,
        save_path: root.join("world.json"),
        asset_root: root.to_owned(),
    })
}

fn check_session(rt: &GpuLiveBrainRuntime) -> Result<()> {
    if rt.session_authority().consumer() != GpuSessionConsumerKind::Gameplay
        || rt.session_authority().state() != &GpuSessionAuthorityState::Ready
        || rt.activity_policy_digest() != BrainActivityPolicyV1::production_v2().policy_digest
        || rt.foundation_training_sampling_state().is_some()
        || rt.semantic_prior_metrics().is_some()
    {
        return Err("Gameplay authority, production activity or no-prior contract violated".into());
    }
    Ok(())
}

fn admission(
    rt: &mut GpuLiveBrainRuntime,
    save: &PortableSaveFile,
    loaded: &LoadedCheckpointGermline,
) -> Result<Value> {
    check_session(rt)?;
    let members = rt.resident_organism_ids();
    if members != [OrganismId(1), OrganismId(2), OrganismId(3), OrganismId(4)]
        || save.creatures.len() != 4
        || rt.live_world().tick() != Tick::ZERO
        || rt.sealed_patch_count() != 0
    {
        return Err("Expected four fresh GPU residents at tick zero".into());
    }
    let source = loaded.compiler_inputs.n2048_candidate_asset().ok_or("Missing input asset")?;
    let mut founders = Vec::new();
    for (slot, &id) in members.iter().enumerate() {
        let private = rt.qualia_private_inventory(id)?;
        let record = rt.live_world().organism_registry().get(id).ok_or("Missing founder")?;
        let brain = save
            .creatures
            .iter()
            .find(|c| c.organism_id == id)
            .and_then(|c| c.gpu_brain.as_ref())
            .ok_or("Missing GPU birth checkpoint")?;
        let live = rt.live_foundation_compiler_inputs(id)?;
        let asset = live.n2048_candidate_asset().ok_or("Missing admitted foundation")?;
        let breed = BREEDS.breed_for_slot(slot as u16).ok_or("Missing founding chemistry")?;
        if record.birth_tick() != Tick::ZERO
            || record.biochemistry().development.puberty_reached
            || record.genome().lineage_id != breed.lineage_id(rt.live_world().seed())
            || record.genome().kin_scent != Some(alife_core::KinScentLoci::homozygous(breed.kin_scent_signature())?)
            || brain.organism_id != id
            || brain.capacity_class_id != alife_core::BrainCapacityClass::N2048_ID
            || brain.checkpoint_tick != Tick::ZERO
            || brain.sensor_profile.profile()? != loaded.sensor_profile
            || brain.live_structural_topology.is_none()
            || !brain.tracked_objects.records.is_empty()
            || brain.tracked_objects.world_seed != rt.live_world().seed()
            || brain.pending_eligibility.is_some()
            || brain.pending_experience_transaction.is_some()
            || private["next_sequence"] != 1
            || private["has_retained_sampler"] != false
            || private["pending_eligibility"] != false
            || private["learning_key"] != false
            || private["replay_events"] != 0
            || private["fast_state_words"] != 0
            || private["lifetime_state_words"] != 0
            || private["language_groundings"] != 0
            || private["memory_entries"] != 0
            || live.sensor_profile() != loaded.sensor_profile
            || asset.weights() != source.weights()
            || live.genome().seeds.sensor_layout_seed != loaded.compiler_inputs.genome().seeds.sensor_layout_seed
        {
            return Err(format!("Founder {} did not admit the requested fresh germline", id.raw()).into());
        }
        founders.push(json!({
            "id":id.raw(), "breed":breed, "lineage_id":record.genome().lineage_id.0,
            "conception_seed":record.genome().conception_seed,"chemistry_blake3":hash(&record.genome().chemistry)?,
            "phenotype_hash":brain.phenotype_hash,
            "genome_blake3":hash(record.genome())?, "compiler_blake3":hash(live)?,
            "sensor_layout_seed":live.genome().seeds.sensor_layout_seed, "asset_digest":asset.digest(),
            "birth_checkpoint_blake3":hash(brain)?, "private":private,
        }));
    }
    Ok(Value::Array(founders))
}

fn step(rt: &mut GpuLiveBrainRuntime) -> Result<Vec<crate::LiveBrainTickSummary>> {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match rt.survivor_tick_outcome()? {
            GpuLiveTickOutcome::Progressed(rows) => return Ok(rows),
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)
                if Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(1))
            }
            GpuLiveTickOutcome::NoProgress(reason) => {
                return Err(format!("Tick stalled: {reason:?}, {}", rt.persistence_shutdown_diagnostics()).into())
            }
        }
    }
}

fn run(trial: &Trial) -> Result<Value> {
    let (loaded, mut identity) = subject(&trial.source)?;
    let mut game = cohort(&loaded, trial.seed)?;
    let opening = layout::arrange(&mut game.world, trial.layout_seed, trial.mirror)?;
    let scratch = alife_storage::TemporaryDirectory::new()?;
    let staged = stage(game, scratch.path())?;
    opening.verify(&staged.world)?;
    let launch = crate::new_game_lifecycle::admit_staged_new_game(staged, loaded.sensor_profile, None, false, || {
        GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())
    })?;
    let mut rt = launch.runtime;
    rt.disable_semantic_prior();
    opening.verify(rt.live_world())?;
    proof::check(rt.live_world().seed() == trial.seed, "Wrong biological seed after admission")?;
    identity["residents"] = admission(&mut rt, &launch.exact_save, &loaded)?;
    let initial_signature = rt.live_world().canonical_signature_digest()?;
    let admission = hash(rt.admission_receipt())?;
    let mut tracker = CohortTracker::new(rt.live_world());
    let mut audit = evidence::Audit::new(&opening, loaded.sensor_profile);
    let mut executed = 0;
    while executed < trial.ticks && !tracker.is_extinct() {
        // No provisioner, model-side capture policy, prompts, intervention or retries.
        let before = audit.before(rt.live_world())?;
        let mut rows = step(&mut rt)?;
        // Death removes a resident from the live presentation. Include the
        // final world transaction retained by the headless epoch observer.
        rows.extend(rt.epoch_final_ticks.iter().map(|terminal| terminal.summary.clone()));
        rows.sort_by_key(|row| row.organism_id.raw());
        executed += 1;
        tracker.observe_tick(rt.live_world(), &rows);
        tracker.observe_retirements(|id| rt.foundation_terminal_biology(id));
        audit.observe(&rt, &rows, before, executed)?;
    }
    rt.finish_checkpoint_publication(TIMEOUT)?;
    rt.live_world().validate_organism_bindings()?;
    check_session(&rt)?;
    let (founders, events, closure) = audit.close(&mut rt, &tracker, executed)?;
    if trial.source != R86 && sha256(&fs::read(&trial.source)?) != loaded.sha256 {
        return Err("Current changed while the trial was running".into());
    }
    let mut result = json!({
        "schema":SCHEMA, "seed":trial.seed, "layout_seed":trial.layout_seed, "mirror":trial.mirror,
        "layout_rules_blake3":blake3::hash(include_bytes!("public_approach/layout.rs")).to_hex().to_string(),
        "ticks_requested":trial.ticks, "ticks_executed":executed, "subject":identity,
        "hardware":rt.live_hardware_receipt(), "runtime_profile":rt.runtime_profile_digest()?,
        "activity_policy":rt.activity_policy_digest(), "admission_blake3":admission,
        "conditions":{"authority":"Gameplay","sampling":"ordinary bounded exploration keyed by organism, tick and action identity",
            "training_sampler":false,"prior":false,"teacher":false,"supplies":"natural","mutations":false,
            "age_death":true,"hatch_limit":rt.live_world().island_hatch_limit(),
            "breeds":"RivalLineages","juveniles":4,"clock_offset":0},
        "opening_blake3":opening.geometry_blake3,"opening":opening,"initial_world":initial_signature,
        "founders":founders,"events":events,"closure":closure,
    });
    let digest = hash(&result)?;
    result["receipt_blake3"] = json!(digest);
    Ok(result)
}

#[test]
#[ignore = "public mirrored Island diagnostic, requires a physical GPU and explicit QUALIA_APPROACH_* settings"]
fn public_island_approach_v1() -> Result<()> {
    let trial = Trial::from_env()?;
    let bytes = serde_json::to_vec(&run(&trial)?)?;
    let mut file = fs::File::create_new(&trial.output)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

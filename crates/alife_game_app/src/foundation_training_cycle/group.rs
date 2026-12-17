//! Fifty organism slots in one ordinary world/GPU transaction, one offline policy.
use super::*;
use crate::foundation_archived_success_replay::compile_source;
use crate::foundation_training::{ground_foundation_training_world, snapshot_activation, CohortReplayWriter};
use crate::{FoundationReplayRecordRef, FoundationReplaySource};
use alife_archive::LineageLibraryConfig;
use alife_core::{
    ArchiveLearnedCapturePolicy, BiochemistryState, BrainPhenotype, BrainWorkCounters, CreaturePhenotype,
    MeasuredPhysiologyTransition, OrganismId, OutcomeCreditPacket,
};
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use alife_training::native_receipt::sha256_file;
use alife_training::{FoundationTrainerCheckpoint, PpoValueHeadCheckpoint};
use alife_world::{
    create_canonical_foundation_training_group, create_canonical_new_game_with_n2048_candidate, AssetManifest,
    CanonicalNewGameConfig, PortableSaveFile, RuntimeConfig,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::PathBuf,
};

macro_rules! check {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err($m.into());
        }
    };
}
mod admission;
#[cfg(test)]
mod checkpoint_tests;
mod cpu_handoff;

pub const FOUNDATION_TRAINING_GROUP_SIZE: usize = 50;

fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    Ok(fs::write(path, serde_json::to_vec_pretty(value)?)?)
}
#[cfg(feature = "cpu-training")]
pub(crate) fn admit_native_cpu_care_seed(p: &Path, h: &Path, o: &Path, s: u64, k: bool) -> Result<Value> {
    admission::admit(p, h, o, s, k)
}
#[cfg(feature = "cpu-training")]
pub(crate) fn admit_native_cpu_care_collection_seed(p: &Path, h: &Path, o: &Path, s: u64, k: bool) -> Result<Value> {
    admission::admit_collection(p, h, o, s, k)
}
#[cfg(feature = "cpu-training")]
pub(crate) fn admit_native_cpu_care_assessment_seed(p: &Path, h: &Path, o: &Path, s: u64, k: bool) -> Result<Value> {
    admission::admit_assessment(p, h, o, s, k)
}
#[cfg(feature = "cpu-training")]
pub(crate) fn verify_native_cpu_care_recovery(p: &Path, h: &Path, l: &Path) -> Result<()> {
    admission::verify_recovery(p, h, l)
}
#[cfg(feature = "cpu-training")]
pub(crate) fn read_native_cpu_care_evidence(path: &Path) -> Result<(Vec<u8>, Value)> {
    admission::read(path)
}

struct GroupProgress {
    started: Instant,
    next_phase: std::cell::Cell<u64>,
}
struct GroupPhase<'a> {
    progress: &'a GroupProgress,
    id: u64,
    name: String,
    started: Instant,
}
impl GroupProgress {
    fn emit(&self, event: &str, mut fields: Value) {
        fields["kind"] = json!("group50_progress");
        fields["event"] = json!(event);
        fields["elapsed_seconds"] = json!(self.started.elapsed().as_secs_f64());
        let mut s = std::io::stderr().lock();
        let _ = writeln!(s, "{fields}");
        let _ = s.flush();
    }
    fn counts(&self, phase: &str, counts: Value) {
        self.emit("progress", json!({"phase": phase, "counts": counts}));
    }
    fn begin(&self, name: impl Into<String>) -> GroupPhase<'_> {
        let id = self.next_phase.get();
        self.next_phase.set(id + 1);
        let p = GroupPhase { progress: self, id, name: name.into(), started: Instant::now() };
        p.emit("begin");
        p
    }
}
impl GroupPhase<'_> {
    fn emit(&self, ev: &str) {
        self.progress.emit(
            ev,
            json!({"phase":self.name,"phase_id":self.id,"phase_seconds":self.started.elapsed().as_secs_f64()}),
        );
    }
    fn complete(self) {
        self.emit("complete");
    }
    fn done<T>(self, val: T) -> T {
        self.complete();
        val
    }
}

pub struct FoundationGroupRequest<'a> {
    pub previous: &'a Path,
    pub output: &'a Path,
    pub seed_history: &'a Path,
    pub seed: u64,
    pub decisions_per_organism: usize,
    /// Explicit incomplete-history opt-in. It never asserts historical freshness.
    pub known_exclusions: bool,
    pub replay_device_limit_bytes: u64,
    pub replay_host_limit_bytes: u64,
    pub sampling_temperature: f32,
}
struct Life {
    id: OrganismId,
    phenotype: CreaturePhenotype,
    directory: PathBuf,
    writer: FoundationReplayWriter,
    references: Vec<FoundationReplayRecordRef>,
    features: Vec<Vec<f32>>,
    death: Option<(u64, BiochemistryState)>,
    initial_energy: f32,
    minimum_energy: f32,
    last_captured_energy: f32,
    initial_sensory_sha256: Option<String>,
    successes: Vec<Value>,
}
#[derive(Debug, Clone, Copy)]
struct Span {
    life: usize,
    burn: usize,
    start: usize,
    end: usize,
}
#[derive(Clone, Copy)]
struct ReplayLimits {
    peak: u64,
    binding: u64,
}
struct ReplayCtx<'a> {
    source: &'a FoundationReplaySource,
    phenotype: &'a BrainPhenotype,
    budget: FoundationReplayBudget,
    limits: ReplayLimits,
}

fn truncated(captured: usize, requested: usize) -> bool {
    captured > requested
}
fn spans(life: usize, refs: &[FoundationReplayRecordRef], rows: usize, w: usize) -> Vec<Span> {
    let (mut out, mut s0) = (Vec::new(), 0);
    while s0 < rows {
        let seg = refs[s0].segment;
        let end = refs[s0..rows].iter().position(|r| r.segment != seg).map_or(rows, |o| s0 + o);
        for start in (s0..end).step_by(w) {
            out.push(Span { life, burn: start.saturating_sub(128).max(s0), start, end: (start + w).min(end) });
        }
        s0 = end;
    }
    out
}
fn admitted_actor_rows(spans: &[Span], updates: u32, lives: usize) -> (Vec<usize>, u64) {
    let batches = spans.len().div_ceil(50);
    let (mut seen, mut exposures) = (vec![false; spans.len()], 0);
    if batches > 0 {
        for u in 0..updates as usize {
            let s = u % batches * 50;
            let e = (s + 50).min(spans.len());
            for (slot, sp) in seen[s..e].iter_mut().zip(&spans[s..e]) {
                *slot = true;
                exposures += (sp.end - sp.start) as u64;
            }
        }
    }
    let mut counts = vec![0; lives];
    for (sp, hit) in spans.iter().zip(seen) {
        if hit {
            counts[sp.life] += sp.end - sp.start;
        }
    }
    (counts, exposures)
}

fn group_source(prev: &Path) -> Result<SealedCycleContinuation> {
    if admission::source_name(prev)? == "cpu-cycle.json" {
        return cpu_handoff::source(prev);
    }
    if !prev.join("group50.json").is_file() {
        let src = load_cycle_continuation(prev, None)?;
        let r: FoundationCycleReceipt = serde_json::from_slice(&fs::read(prev.join("cycle.json"))?)?;
        let p = compile_source(src.asset.clone(), r.seed, src.founder_seed_base)?;
        src.actor.validate_for(&p, src.asset.digest())?;
        PpoTrainingState::from_checkpoint(src.value.clone())?;
        check!(src.value.feature_count == p.neuron_count(), "native cycle critic feature coordinates changed");
        return Ok(src);
    }
    let r: Value = serde_json::from_slice(&fs::read(prev.join("group50.json"))?)?;
    let asset = FoundationWeightAsset::decode_canonical(&fs::read(prev.join("trained.alife-foundation"))?)?;
    let ab = fs::read(prev.join("actor-checkpoint.json"))?;
    let vb = fs::read(prev.join("value-checkpoint.json"))?;
    let actor: FoundationTrainerCheckpoint = serde_json::from_slice(&ab)?;
    let value: PpoValueHeadCheckpoint = serde_json::from_slice(&vb)?;
    let policy = r["policy_version"].as_u64().ok_or("missing group policy version")?;
    PpoTrainingState::from_checkpoint(value.clone())?;
    check!(
        r["schema"] == 1
            && r["complete"] == true
            && r["mode"] == "group50_shared_habitat"
            && r["population"] == 50
            && r["biological_objective_version"] == BIOLOGICAL_OBJECTIVE_VERSION
            && r["critic_objective_version"] == critic_residual::OBJECTIVE_VERSION
            && r["next_cohort_optimizer_rebound"] == true
            && r["new_asset_digest"] == digest(&asset)
            && actor.source_foundation_digest == asset.digest()
            && r["actor_optimizer_step"].as_u64() == Some(u64::from(actor.optimizer_step))
            && r["value_optimizer_step"].as_u64() == Some(u64::from(value.optimizer_step))
            && value.last_updated_policy_version == Some(policy)
            && actor.weights.len() == asset.weights().len()
            && actor.weights.iter().zip(asset.weights()).all(|(a, b)| a.to_bits() == b.to_bits())
            && r["actor_checkpoint_sha256"] == admission::hash(&ab)
            && r["value_checkpoint_sha256"] == admission::hash(&vb),
        "group checkpoint is not an exact complete native handoff"
    );
    let founder = r["founder_seed_base"].as_u64().filter(|s| *s > 0).ok_or("missing founder seed")?;
    let seed = r["seed"].as_u64().ok_or("missing source seed")?;
    let p = compile_source(asset.clone(), seed, founder)?;
    actor.validate_for(&p, asset.digest())?;
    check!(value.feature_count == p.neuron_count(), "group critic feature coordinates changed");
    Ok(SealedCycleContinuation {
        asset,
        actor,
        value,
        policy_version: policy.checked_add(1).ok_or("policy overflow")?,
        founder_seed_base: founder,
        objective_transition_from: None,
    })
}

/// Read-only native handoff validation. It allocates no seed and opens no GPU.
pub fn validate_foundation_training_group_source(prev: &Path) -> Result<Value> {
    let s = group_source(prev)?;
    let name = admission::source_name(prev)?;
    Ok(json!({
        "schema":1,"native_checkpoint_valid":true,"source_receipt_filename":name,
        "source_execution_domain":if name == "cpu-cycle.json" {"native-cpu"} else {"native-gpu"},
        "next_policy_version":s.policy_version,"biological_objective_version":BIOLOGICAL_OBJECTIVE_VERSION,
        "critic_objective_version":critic_residual::OBJECTIVE_VERSION,"objective_state_reset":false,
        "founder_seed_base":s.founder_seed_base,"foundation_digest":digest(&s.asset),
        "learned_weight_count":s.actor.weights.len(),"actor_optimizer_step":s.actor.optimizer_step,
        "actor_update_age_min":s.actor.update_ages.iter().min(),"actor_update_age_max":s.actor.update_ages.iter().max(),
        "actor_checkpoint_sha256":sha256_file(prev.join("actor-checkpoint.json"))?,
        "value_optimizer_step":s.value.optimizer_step,
        "value_checkpoint_sha256":sha256_file(prev.join("value-checkpoint.json"))?,
        "seed_reserved":false,"historical_freshness":"not_asserted","personal_lifetime_restored":false
    }))
}

fn replay_peak_bytes(p: &BrainPhenotype, seq: &alife_training::TrainingSequence) -> Result<u64> {
    let (n, s) = (u64::from(p.neuron_count()), p.synapses().len() as u64);
    let aux = s * 24
        + n * 257 * 8
        + (n + 1) * 64
        + alife_training::MAX_TRAINING_SEQUENCE_TICKS as u64 * (64 + 45 + 8) * 4
        + 2 * 1024 * 1024;
    Ok(FoundationTrainer::replay_allocation_bytes(p, seq)? * 2 + aux)
}
fn check_limits(p: &BrainPhenotype, seq: &alife_training::TrainingSequence, l: ReplayLimits) -> Result<(u64, bool)> {
    let peak = replay_peak_bytes(p, seq)?;
    let over = peak > l.peak || FoundationTrainer::replay_storage_binding_bytes(p, seq)? > l.binding;
    Ok((peak, over))
}
fn load(life: &Life, sp: Span, ctx: &ReplayCtx<'_>) -> Result<crate::FoundationReplayWindow> {
    let r = load_foundation_replay_window(
        &life.directory,
        &life.references[sp.burn..sp.end],
        sp.start - sp.burn,
        ctx.source,
        ctx.phenotype,
        ctx.budget,
    )?;
    check!(
        !check_limits(ctx.phenotype, &r.sequence, ctx.limits)?.1,
        "replay exceeds peak allocation or measured adapter storage binding limit"
    );
    Ok(r)
}
fn make_runtime(
    backend: GpuClosedLoopBackend,
    world: alife_world::HeadlessWorld,
    seed: u64,
    sensor: SensorProfile,
    lineage: PathBuf,
    run_id: String,
    sampling: GpuTrainingSamplingConfig,
) -> Result<GpuLiveBrainRuntime> {
    Ok(GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        world,
        seed,
        BrainScaleTier::Standard2048,
        sensor,
        LineageLibraryConfig::profile_default(lineage),
        run_id,
        ArchiveLearnedCapturePolicy::GeneticOnly,
        sampling,
    )?)
}

/// Native continuation with no optimizer reset or historical rollout injection.
pub fn run_foundation_training_group(req: FoundationGroupRequest<'_>) -> Result<Value> {
    check!(
        req.seed != 0
            && (1..=2048).contains(&req.decisions_per_organism)
            && (16 * 1024 * 1024..=2 * 1024 * 1024 * 1024).contains(&req.replay_device_limit_bytes),
        "group50 needs a nonzero seed, 1..=2048 decisions per organism and 16..=2048 MiB replay budget"
    );
    check!(!req.output.exists(), "group output must be a new directory");
    check!(
        req.replay_host_limit_bytes > 0 && req.replay_host_limit_bytes <= 8 * 1024 * 1024 * 1024,
        "group replay host ceiling must be in1..=8192 MiB"
    );
    cycle_ppo_config(req.sampling_temperature)?;
    let admitted = group_source(req.previous)?;
    let admit = || admission::admit(req.previous, req.seed_history, req.output, req.seed, req.known_exclusions);
    let prov = admit()?;
    let lane = admission::lane_dir(req.output);
    fs::create_dir_all(lane)?;
    let lock_path = lane.join(".eat-held-food-owner.lock");
    let lock = fs::OpenOptions::new().write(true).create_new(true).open(&lock_path)?;
    struct Lock(PathBuf, Option<fs::File>);
    impl Drop for Lock {
        fn drop(&mut self) {
            drop(self.1.take());
            let _ = fs::remove_file(&self.0);
        }
    }
    let _lock = Lock(lock_path, Some(lock));
    check!(prov == admit()?, "seed evidence changed before reservation");
    let ledger = json!({"schema":1,"kind":"grab-food-seed-ledger","training_seed_ranges":[[req.seed,req.seed]],
        "assessment_seeds":[],"allocations":[],"group50_reservation":{"output":req.output,"world_seed":req.seed,"admission":prov}});
    let mut res = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(lane.join(format!(".group50-seed-{}.json", req.seed)))?;
    res.write_all(&serde_json::to_vec(&ledger)?)?;
    res.sync_all()?;
    crate::foundation_training_output::in_new_directory(
        req.output,
        || run_owned(&req, admitted, &prov),
        |e| {
            let _ = write_json(
                &req.output.join("failure.json"),
                &json!({"error": e.to_string(), "seed_admission": prov, "seed_consumed": true}),
            );
        },
    )
}

fn copy_source(prev: &Path, out: &Path, prov: &Value, adm: &SealedCycleContinuation) -> Result<Value> {
    let (sb, sr) = admission::read(&prev.join(admission::source_name(prev)?))?;
    let mut lin = alife_training::native_receipt::Lineage::load(&sr, prev)?;
    let mut out_prov = prov.clone();
    out_prov.as_object_mut().ok_or("invalid group provenance")?.remove("native_source_receipt");
    out_prov["native_source_receipt_ref"] = json!(admission::hash(&sb));
    write_json(&out.join("seed-provenance.json"), prov)?;
    let dir = out.join("source-receipts");
    fs::create_dir(&dir)?;
    for e in fs::read_dir(prev)? {
        let e = e?;
        if e.file_type()?.is_file()
            && (e.path().extension().is_some_and(|x| x == "json")
                || e.file_name() == "trained.alife-foundation"
                || e.file_name() == "phase.txt")
        {
            fs::copy(e.path(), dir.join(e.file_name()))?;
        }
    }
    lin.write_to(&dir)?;
    lin.retain_parent(sb)?;
    lin.write_to(out)?;
    for (k, exp) in prov["source_sha256"].as_object().ok_or("missing native source bindings")? {
        check!(
            sha256_file(dir.join(k))? == exp.as_str().ok_or("bad source hash")?,
            "source changed between admission and immutable copy"
        );
    }
    let c = group_source(&dir)?;
    check!(
        c.asset == adm.asset
            && c.actor == adm.actor
            && c.value == adm.value
            && c.policy_version == adm.policy_version
            && c.founder_seed_base == adm.founder_seed_base,
        "copied source differs from admitted native optimizer state"
    );
    fs::write(out.join("initial.alife-foundation"), adm.asset.encode_canonical()?)?;
    Ok(out_prov)
}
fn add_gap(
    acts: &mut [(PpoJointAction, f32)],
    prev: BiochemistryState,
    next: BiochemistryState,
    dt: u64,
    p: &CreaturePhenotype,
    hl: f32,
) -> Result<()> {
    let gap = MeasuredPhysiologyTransition::new(prev, next)?;
    let disc = (-std::f32::consts::LN_2 * (dt as f32 / 20.0) / hl).exp();
    let prior = acts.last_mut().ok_or("missing group gap predecessor")?;
    prior.1 = (prior.1 + training_biological_value(&gap, p)? * disc).clamp(-1.0, 1.0);
    Ok(())
}
fn fit_spans(life: &Life, rows: usize, idx: usize, ctx: &ReplayCtx<'_>, peak: &mut u64) -> Result<Vec<Span>> {
    let (mut plan, mut i) = (spans(idx, &life.references, rows, 256), 0);
    while i < plan.len() {
        let s = plan[i];
        let r = load_foundation_replay_window(
            &life.directory,
            &life.references[s.burn..s.end],
            s.start - s.burn,
            ctx.source,
            ctx.phenotype,
            ctx.budget,
        )?;
        let (bytes, over) = check_limits(ctx.phenotype, &r.sequence, ctx.limits)?;
        if over {
            check!(s.end - s.start > 1, "device replay ceiling cannot hold required burn-in");
            let mid = s.start + (s.end - s.start) / 2;
            plan[i] = Span { end: mid, ..s };
            plan.insert(i + 1, Span { burn: mid.saturating_sub(128).max(s.burn), start: mid, ..s });
        } else {
            *peak = (*peak).max(bytes);
            i += 1;
        }
    }
    Ok(plan)
}

fn run_owned(req: &FoundationGroupRequest<'_>, admitted: SealedCycleContinuation, prov: &Value) -> Result<Value> {
    let (out, started) = (req.output, Instant::now());
    let pg = GroupProgress { started, next_phase: std::cell::Cell::new(0) };
    let budget = FoundationReplayBudget { host_limit_bytes: req.replay_host_limit_bytes };
    budget.check_additional(256 * 1024 * 1024)?;
    let setup = pg.begin("source_copy_and_world_setup");
    let out_prov = copy_source(req.previous, out, prov, &admitted)?;
    let SealedCycleContinuation { asset, policy_version: pv, founder_seed_base: fsb, actor, value: old_val, .. } =
        admitted;
    let mut game = create_canonical_foundation_training_group(req.seed, fsb, &asset)?;
    ground_foundation_training_world(&mut game.world)?;
    game.world.set_age_death_disabled_for_new_game(true)?;
    let pop: Vec<_> = game
        .world
        .organism_registry()
        .iter()
        .map(|r| (r.organism_id(), r.phenotype().clone(), r.biochemistry().body.energy))
        .collect();
    check!(pop.len() == FOUNDATION_TRAINING_GROUP_SIZE, "group admission did not create fifty private organisms");
    let founders: Vec<_> = game.receipt.founders.iter()
        .map(|f| json!({"organism_id":f.organism_id.raw(),"position":game.world.entity(f.world_entity_id).map(|e|e.position.to_array())})).collect();
    write_json(
        &out.join("scenario.json"),
        &json!({"world_seed":req.seed,"founder_seed_base":fsb,
        "habitat":"shared_canonical_world","population":50,"founders":founders,"age_death_disabled":true}),
    )?;
    setup.complete();
    let prof = GpuRuntimeProfile::production_v1();
    let backend = pg.begin("live_backend_create").done(GpuClosedLoopBackend::new_required(prof)?);
    let samp = cycle_sampling_config(req.seed, pv, req.sampling_temperature)?;
    let mut rt = pg.begin("live_runtime_create").done(make_runtime(
        backend,
        game.world,
        req.seed,
        asset.manifest().sensor_profile(),
        out.join("lineage"),
        format!("n2048-group50-{}", req.seed),
        samp,
    )?);
    let (aroot, spath) = (out.join("world-assets"), out.join("world.json"));
    let base = {
        let p = pg.begin("initial_checkpoint_prepare");
        fs::create_dir(&aroot)?;
        let mut c = RuntimeConfig::deterministic_default(req.seed, BrainScaleTier::Standard2048);
        c.features.gpu_backend_enabled = true;
        let b = PortableSaveFile::from_headless_world(
            format!("n2048-group50-{}", req.seed),
            rt.world(),
            c,
            AssetManifest::empty(),
            game.creatures,
        )?;
        b.validate_with_asset_root(&aroot)?;
        p.done(b)
    };
    pg.begin("initial_boundary_attach").done(rt.attach_durable_checkpoint_boundary(&spath, &aroot, base)?);
    let exact = pg.begin("initial_checkpoint_capture").done(rt.capture_portable_checkpoint()?);
    let p = pg.begin("initial_snapshot_publish");
    check!(
        GpuDurableSaveManifest::publish_snapshot(&spath, &aroot, &exact)?.save == exact,
        "group exact initial save changed"
    );
    p.complete();
    pg.begin("durable_boundary_rebind").done(rt.rebind_durable_checkpoint_boundary(&spath, &aroot, &exact)?);
    rt.set_performance_measurement_enabled(true);
    let col_start = Instant::now();
    pg.begin("first_runtime_tick").done(rt.tick()?);
    let mut batch_sec = col_start.elapsed().as_secs_f64();
    let p = pg.begin("first_capture_check");
    let mut captured = rt.take_foundation_training_steps();
    if captured.len() != 50 {
        return Err(format!("group initial tick expected50 GPU decisions, got{}", captured.len()).into());
    }
    let pheno = captured[0].before.phenotype.as_ref().clone();
    p.complete();
    let staging = pg.begin("trainer_staging_create").done(rt.new_staging_like_live()?);
    let limits = {
        let p = pg.begin("initial_trainer_memory_check");
        let l = staging.offline_training_device_queue()?.0.limits();
        let lim = ReplayLimits {
            peak: req.replay_device_limit_bytes,
            binding: l.max_storage_buffer_binding_size.min(l.max_buffer_size),
        };
        let seq = crate::foundation_replay_sequence(&captured[..1], 0)?;
        check!(
            !check_limits(&pheno, &seq, lim)?.1,
            "initial trainer exceeds replay allocation or adapter binding limit"
        );
        p.done(lim)
    };
    let mut trainer = pg.begin("trainer_create").done(FoundationTrainer::from_session(
        GpuAuthoritativeSession::new(staging, GpuSessionConsumerKind::Training),
        pheno.clone(),
        asset.clone(),
        actor.stage_mask.clone(),
        actor.config,
    )?);
    pg.begin("actor_checkpoint_restore").done(trainer.restore_checkpoint(&actor)?);
    let p = pg.begin("replay_writers_create");
    let cb = initial_actor_checkpoint_bytes(Some(&actor), || Ok(serde_json::to_vec(&trainer.checkpoint()?)?))?;
    let source = foundation_replay_source(&pheno, &asset, pv, &cb)?;
    let mut cohort = CohortReplayWriter::new(&out.join("replay"), source.clone())?;
    let mut lives = pop
        .into_iter()
        .map(|(id, body, e)| {
            let dir = out.join("replay").join(format!("organism-{}", id.raw()));
            Ok((
                id.raw(),
                Life {
                    id,
                    phenotype: body,
                    writer: FoundationReplayWriter::new(&dir, source.clone(), pheno.clone(), &asset, budget)?,
                    directory: dir,
                    references: Vec::new(),
                    features: Vec::new(),
                    death: None,
                    initial_energy: e,
                    minimum_energy: e,
                    last_captured_energy: e,
                    initial_sensory_sha256: None,
                    successes: Vec::new(),
                },
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    p.complete();
    let col_phase = pg.begin("collection");
    let mut work = BrainWorkCounters::default();
    let (mut max_rows, mut no_prog, mut verified, mut col_rows) = (0usize, 0u64, 0u64, 0usize);
    let mut hist = BTreeMap::<usize, u64>::new();
    let (mut stalled, mut tick_phase) = (Instant::now(), None);
    let dpo = req.decisions_per_organism;
    loop {
        max_rows = max_rows.max(captured.len());
        if !captured.is_empty() {
            *hist.entry(captured.len()).or_default() += 1;
        }
        for step in captured.drain(..) {
            let l = lives
                .get_mut(&step.frame.organism_id().raw())
                .ok_or("unexpected organism admitted into pinned group")?;
            if truncated(l.references.len(), dpo) {
                continue;
            }
            check!(step.before.phenotype.as_ref() == &pheno, "group organism does not share the pinned founder graph");
            let new_seg = l.references.last().is_some_and(|r| r.tick + 1 != step.frame.tick().raw());
            if l.references.is_empty() || new_seg {
                let name = format!("replay_boundary_verify organism={} row={}", l.id.raw(), l.references.len());
                pg.begin(name).done(verify_foundation_replay_step(&mut trainer, &step)?);
                verified += 1;
            }
            if new_seg {
                l.writer.start_segment()?;
            }
            let m = step.patch.outcome().measured_physiology.ok_or("group patch lacks organism-owned biology")?;
            l.minimum_energy = l.minimum_energy.min(m.after.body.energy);
            l.last_captured_energy = m.after.body.energy;
            if l.initial_sensory_sha256.is_none() {
                l.initial_sensory_sha256 = Some(admission::hash(&serde_json::to_vec(step.frame.sensory())?));
            }
            if consumed(&step) {
                l.successes.push(json!({"row":l.references.len(),"decision_tick":step.frame.tick().raw(),
                    "outcome_tick":step.patch.outcome().outcome_tick.raw(),"elapsed_seconds":batch_sec,"patch":step.patch.header()}));
            }
            let c = &step.work.counters;
            work.microsteps = work.microsteps.saturating_add(c.microsteps);
            work.neuron_updates += c.neuron_updates;
            work.synapse_ops += c.synapse_ops;
            work.tile_visits += c.tile_visits;
            work.decoder_candidate_ops += c.decoder_candidate_ops;
            work.memory_context_ops += c.memory_context_ops;
            l.features.push(snapshot_activation(&step.after_inference)?);
            l.references.push(l.writer.append_cohort(&step, &mut cohort)?);
            col_rows += 1;
            pg.counts("collection_row_staged", json!({"organism_id":l.id.raw(),"organism_rows":l.references.len(),
                "organism_row_target":dpo+1,"captured_rows_total":col_rows,"maximum_captured_rows":50*(dpo+1),"decision_tick":step.frame.tick().raw()}));
        }
        for l in lives.values_mut() {
            if l.death.is_some() || truncated(l.references.len(), dpo) {
                continue;
            }
            if let Some(rec) = rt.world().organism_registry().get(l.id) {
                l.minimum_energy = l.minimum_energy.min(rec.biochemistry().body.energy);
                if !rec.lifecycle().is_alive() {
                    let d = rec.lifecycle().death_tick().ok_or("dead organism lacks death tick")?.raw();
                    l.death = Some((d, *rec.biochemistry()));
                }
            } else {
                let d = rt
                    .archive_retirement_receipt(l.id)
                    .ok_or("group organism disappeared without archived retirement")?
                    .death_tick
                    .raw();
                let bio = rt
                    .take_foundation_terminal_biology(l.id)
                    .ok_or("archived group death lacks canonical terminal biology")?;
                check!(bio.tick.raw() == d, "terminal group biology tick mismatch");
                l.death = Some((d, bio));
            }
        }
        check!(
            rt.last_memory_preparation_errors().is_empty() && rt.last_post_seal_learning_failures().is_empty(),
            "group encountered rejected canonical preparation/learning; refusing PPO"
        );
        if lives.values().all(|l| l.death.is_some() || truncated(l.references.len(), dpo)) {
            break;
        }
        let tick = rt.world().tick();
        check!(tick.raw() <= dpo as u64 * 8 + 4096, "group reached bounded world-tick limit");
        budget.check_additional(256 * 1024 * 1024)?;
        tick_phase.get_or_insert_with(|| pg.begin(format!("collector_tick_until_progress world_tick={}", tick.raw())));
        rt.tick_outcome()?;
        batch_sec = col_start.elapsed().as_secs_f64();
        if rt.world().tick() == tick {
            no_prog += 1;
            check!(stalled.elapsed().as_secs() <= 300, "group checkpoint made no progress for five minutes");
        } else {
            stalled = Instant::now();
            if let Some(p) = tick_phase.take() {
                p.complete();
            }
        }
        captured = rt.take_foundation_training_steps();
    }
    check!(
        lives.values().all(|l| l.references.len().saturating_sub(usize::from(l.death.is_none())) > 0),
        "group organism has no complete learning transition; cohort remains uncommitted"
    );
    let replay_commit = pg.begin("replay_cohort_seal").done(cohort.seal()?);
    pg.counts("replay_cohort_sealed", serde_json::to_value(&replay_commit)?);
    col_phase.complete();
    let col_sec = col_start.elapsed().as_secs_f64();
    let config = cycle_ppo_config(req.sampling_temperature)?;
    let ctx = ReplayCtx { source: &source, phenotype: &pheno, budget, limits };
    let (rt_m, cap_m) = (rt.performance_metrics(), rt.foundation_training_capture_metrics());
    let rep_phase = pg.begin("value_restore_and_replay_prepare");
    let mut value = PpoTrainingState::from_checkpoint(old_val.clone())?;
    let (mut batches, mut lvec, mut all_spans) = (Vec::new(), Vec::new(), Vec::new());
    let (mut peak, mut c_ckpt) = (0u64, None);
    for (idx, l) in lives.into_values().enumerate() {
        let p = pg.begin(format!("replay_prepare organism={}", l.id.raw()));
        let rows = l.references.len().saturating_sub(usize::from(l.death.is_none()));
        check!(rows > 0, "group organism has no complete learning transition");
        fs::write(l.directory.join("manifest.json"), serde_json::to_vec(&l.references)?)?;
        let (mut vals, mut acts, mut prev_a) = (Vec::new(), Vec::new(), None);
        for sp in spans(0, &l.references, l.references.len(), 128) {
            let r = load(&l, Span { burn: sp.start, ..sp }, &ctx)?;
            peak = peak.max(replay_peak_bytes(&pheno, &r.sequence)?);
            vals.extend(value.predict_values(&mut trainer, &r.sequence)?);
            if c_ckpt.is_none() {
                let res = value.checkpoint(trainer.session())?;
                check!(res == old_val, "group value/Adam changed before any training");
                c_ckpt = Some(res);
            }
            for (off, (beh, patch)) in r.behavior.iter().zip(&r.patches).enumerate() {
                let i = sp.start + off;
                let ph = patch.outcome().measured_physiology.ok_or("group replay lacks measured biology")?;
                if i > 0 && l.references[i].tick > l.references[i - 1].tick + 1 {
                    let dt = l.references[i].tick - l.references[i - 1].tick - 1;
                    add_gap(
                        &mut acts,
                        prev_a.ok_or("missing prior group biology")?,
                        ph.before,
                        dt,
                        &l.phenotype,
                        config.discount_half_life_seconds,
                    )?;
                }
                prev_a = Some(ph.after);
                if i == rows {
                    continue;
                }
                let rec = ph.before.neural_receptor_frame(&l.phenotype)?;
                let m = OutcomeCreditPacket::from_sealed_patch(patch)?.with_biochemical_receptors(&rec)?.modulator();
                acts.push((joint_action(beh)?, training_receptor_profile(&l.phenotype).project(&m.frame())?));
            }
        }
        if let Some((_, term)) = l.death {
            let prev = prev_a.ok_or("terminal group life lacks sealed biology")?;
            add_gap(
                &mut acts,
                prev,
                term,
                term.tick.raw() - prev.tick.raw(),
                &l.phenotype,
                config.discount_half_life_seconds,
            )?;
        }
        let trs = acts
            .into_iter()
            .enumerate()
            .map(|(i, (action, reward))| {
                let term = l.death.is_some() && i + 1 == rows;
                let next_t = if term { l.death.unwrap().0 } else { l.references[i + 1].tick };
                let boundary = if term {
                    PpoBoundary::Terminated
                } else if i + 1 == rows {
                    PpoBoundary::Truncated
                } else {
                    PpoBoundary::Continuing
                };
                PpoTransition {
                    policy_version: pv,
                    trajectory_id: l.id.raw(),
                    step: i as u64,
                    action,
                    reward,
                    old_value: vals[i],
                    next_value: if term { 0.0 } else { vals[i + 1] },
                    elapsed_seconds: (next_t - l.references[i].tick) as f32 / 20.0,
                    boundary,
                }
            })
            .collect();
        batches.push(PpoBatch::from_rollout(pv, trs, config)?);
        all_spans.extend(fit_spans(&l, rows, lvec.len(), &ctx, &mut peak)?);
        lvec.push(l);
        p.complete();
        pg.counts("replay_prepare", json!({"lives_complete":idx+1,"lives_total":50,"windows_planned":all_spans.len()}));
    }
    rep_phase.complete();
    all_spans.sort_by_key(|s| (s.start, s.life));
    let (actor_age, upd_start) = (trainer.optimizer_step(), Instant::now());
    let act_phase = pg.begin("actor_update");
    let (mut w_load, mut w_phase) = (0usize, None::<GroupPhase<'_>>);
    let max_calls = all_spans.len() * (config.epochs as usize + 1);
    let upd = train_recurrent_ppo_cohort(
        &mut trainer,
        &mut value,
        all_spans.len(),
        50,
        |index| {
            if let Some(prev) = w_phase.take() {
                prev.complete();
                pg.counts("actor_windows", json!({"windows_completed":w_load,"maximum_window_calls":max_calls}));
            }
            w_load += 1;
            pg.counts("actor_windows", json!({"windows_started":w_load,"window_index":index,"pass_index":(w_load-1)/all_spans.len(),"windows_per_pass":all_spans.len(),"maximum_window_calls":max_calls}));
            w_phase = Some(pg.begin(format!("actor_window_until_next_load_or_return index={index} call={w_load}")));
            let sp = all_spans[index];
            let r = load(&lvec[sp.life], sp, &ctx)
                .map_err(|_| alife_training::TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence))?;
            Ok(PpoTrainingWindow {
                speech_targets: vec![None; r.sequence.ticks.len()],
                sequence: r.sequence,
                batch: batches[sp.life].window(sp.start..sp.end)?,
                auxiliary: None,
            })
        },
        PpoConfig { value_coefficient: 0.0, ..config },
        pv,
    )?;
    if let Some(last) = w_phase.take() {
        last.complete();
    }
    pg.counts("actor_update", json!({"windows_completed":w_load,"completed_epochs":upd.completed_epochs,"actor_optimizer_step":upd.actor_optimizer_step,"actor_optimizer_updates":upd.actor_optimizer_step-actor_age,"stopped_for_kl":upd.stopped_for_kl}));
    act_phase.complete();
    let crit_phase = pg.begin("critic_update");
    let mut c_ckpt = c_ckpt.ok_or("group lacks restored value head")?;
    let mut c_upds = 0u64;
    let c_ep = upd.completed_epochs.max(u32::from(upd.actor_optimizer_step > actor_age));
    let c_tot = batches.iter().map(|b| b.len().div_ceil(256)).sum::<usize>() * c_ep as usize;
    for ep in 0..c_ep {
        for (l, b) in lvec.iter().zip(&batches) {
            for s in (0..b.len()).step_by(256) {
                let e = (s + 256).min(b.len());
                let tr = &b.transitions()[s..e];
                let fe =
                    (e + usize::from(tr.last().unwrap().boundary != PpoBoundary::Terminated)).min(l.features.len());
                pg.counts("critic_update", json!({"completed_updates":c_upds,"total_updates":c_tot,"active_organism_id":l.id.raw(),"epoch_index":ep,"loss_row_start":s,"value_optimizer_step":c_ckpt.optimizer_step}));
                let cp = pg.begin(format!("critic_window_update organism={} epoch={ep} start={s}", l.id.raw()));
                let (next, _) =
                    critic_residual::train(trainer.session(), c_ckpt, &l.features[s..fe], tr, config, 1, pv)?;
                c_ckpt = next;
                c_upds += 1;
                cp.complete();
                pg.counts("critic_update", json!({"completed_updates":c_upds,"total_updates":c_tot,"value_optimizer_step":c_ckpt.optimizer_step}));
            }
        }
    }
    check!(upd.actor_optimizer_step != actor_age && c_upds > 0, "group completed without accepted actor/value updates");
    crit_phase.complete();
    let upd_sec = upd_start.elapsed().as_secs_f64();
    let next_pv = pv.checked_add(1).ok_or("next policy overflow")?;
    let p = pg.begin("candidate_export");
    let trained = trainer.export_candidate(TrainingStageManifest::new(1, 1, u16::try_from(next_pv)?))?;
    fs::write(out.join("trained.alife-foundation"), trained.encode_canonical()?)?;
    p.complete();
    let p = pg.begin("next_world_and_staging_create");
    let mut ncfg = CanonicalNewGameConfig::phase3(req.seed, 1)?;
    ncfg.brain_class = BrainScaleTier::Standard2048;
    ncfg.founder_seed_base = fsb;
    ncfg.sensor_profile = trained.manifest().sensor_profile();
    let mut ng = create_canonical_new_game_with_n2048_candidate(&ncfg, &trained)?;
    ground_foundation_training_world(&mut ng.world)?;
    let nstg = rt.new_staging_like_live()?;
    p.complete();
    let nsamp = cycle_sampling_config(req.seed, next_pv, req.sampling_temperature)?;
    let mut next = pg.begin("next_runtime_create").done(make_runtime(
        nstg,
        ng.world,
        req.seed,
        ncfg.sensor_profile,
        out.join("next-lineage"),
        next_cohort_run_id(req.seed),
        nsamp,
    )?);
    let p = pg.begin("next_runtime_tick_and_capture_check");
    next.tick()?;
    let nsteps = next.take_foundation_training_steps();
    check!(nsteps.len() == 1, "exported group policy did not produce native next-cohort decision");
    p.complete();
    let p = pg.begin("next_cohort_optimizer_rebind");
    trainer.rebind_for_next_cohort(nsteps[0].before.phenotype.as_ref().clone(), trained.clone())?;
    p.complete();
    let p = pg.begin("updated_checkpoints_write");
    let (ab, vb) = (serde_json::to_vec(&trainer.checkpoint()?)?, serde_json::to_vec(&c_ckpt)?);
    fs::write(out.join("actor-checkpoint.json"), &ab)?;
    fs::write(out.join("value-checkpoint.json"), &vb)?;
    p.complete();
    let p = pg.begin("final_receipt_write");
    let decs: usize = batches.iter().map(PpoBatch::len).sum();
    let (adm_rows, exps) = admitted_actor_rows(&all_spans, upd.actor_optimizer_step - actor_age, lvec.len());
    let adm_decs: usize = adm_rows.iter().sum();
    let succ = lvec.iter().filter(|l| !l.successes.is_empty()).count();
    let episodes: Vec<_> = lvec.iter().zip(&batches).zip(&adm_rows).map(|((l, b), adm)| {
        let ls: Vec<_> = l.successes.iter().map(|ev| {
            let mut e = ev.clone();
            e["training_loss_row"] = json!(ev["row"].as_u64().is_some_and(|r| r < b.len() as u64));
            e
        }).collect();
        json!({"organism_id":l.id.raw(),"world_seed":req.seed,"policy_version":pv,"captured_rows":l.references.len(),
            "available_on_policy_decisions":b.len(),"valid_learning_decisions":adm,"terminal_death_tick":l.death.map(|v|v.0),
            "initial_energy":l.initial_energy,"minimum_energy":l.minimum_energy,"last_captured_outcome_energy":l.last_captured_energy,
            "initial_sensory_sha256":l.initial_sensory_sha256,"success_definition":"sealed_world_consumption","successes":ls,
            "replay_manifest":l.directory.join("manifest.json"),"disclosed_retry":false,"seed_admission":prov["seed_admission"]})
    }).collect();
    let elapsed = started.elapsed().as_secs_f64();
    let receipt = json!({
        "schema":1,"complete":true,"mode":"group50_shared_habitat","population":50,"world_seed":req.seed,"seed":req.seed,
        "founder_seed_base":fsb,"policy_version":pv,"biological_objective_version":BIOLOGICAL_OBJECTIVE_VERSION,"critic_objective_version":critic_residual::OBJECTIVE_VERSION,
        "objective_state_reset":false,"sampling_temperature":req.sampling_temperature,"source":source,"seed_provenance":out_prov,"episodes":episodes,
        "new_asset_digest":digest(&trained),"actor_checkpoint_sha256":admission::hash(&ab),"value_checkpoint_sha256":admission::hash(&vb),
        "actor_optimizer_step":upd.actor_optimizer_step,"value_optimizer_step":c_ckpt.optimizer_step,"actor_optimizer_updates":upd.actor_optimizer_step-actor_age,
        "value_optimizer_updates":c_upds,"next_cohort_optimizer_rebound":true,"completed_epochs":upd.completed_epochs,"stopped_for_kl":upd.stopped_for_kl,
        "valid_learning_decisions":adm_decs,"available_on_policy_decisions":decs,"actor_loss_row_exposures":exps,
        "learning_counter_basis":"committed_actor_optimizer_steps_and_deterministic_window_schedule; unique_rows_separate_from_epoch_exposures",
        "collection_seconds":col_sec,"update_seconds":upd_sec,"total_seconds":elapsed,
        "valid_learning_decisions_per_collection_second":adm_decs as f64/col_sec,"valid_learning_decisions_per_total_second":adm_decs as f64/elapsed,
        "successful_episodes":succ,"successful_training_row_episodes":lvec.iter().zip(&batches).filter(|(l,b)|l.successes.iter().any(|s|s["row"].as_u64().is_some_and(|r|r<b.len() as u64))).count(),
        "distinct_initial_sensory_states":lvec.iter().filter_map(|l|l.initial_sensory_sha256.as_ref()).collect::<BTreeSet<_>>().len(),
        "distinct_successful_initial_sensory_states":lvec.iter().filter(|l|!l.successes.is_empty()).filter_map(|l|l.initial_sensory_sha256.as_ref()).collect::<BTreeSet<_>>().len(),
        "successful_organism_ids":lvec.iter().filter(|l|!l.successes.is_empty()).map(|l|l.id.raw()).collect::<Vec<_>>(),
        "time_to_first_genuine_success_seconds":lvec.iter().flat_map(|l|&l.successes).filter_map(|v|v["elapsed_seconds"].as_f64()).reduce(f64::min),
        "success_diversity_scope":"distinct_organisms_and_initial_local_scenes_in_one_shared_world; correlated_outcomes_possible",
        "retention_evidence":"unknown_requires_trainer_removed_followup","neural_work_captured":work,"max_collector_batch_rows":max_rows,
        "GPU_batch_path":"staged_tick/tick_memory_batch_training/class_arena_hardware_rows","collector_batch_row_histogram":hist,"no_progress_poll_count":no_prog,
        "runtime_performance":rt_m,"training_capture":cap_m,"replay_persistence":replay_commit,"hardware":rt.hardware_receipt(),"collector_admission":rt.admission_receipt(),
        "replay_windows":all_spans.len(),"effective_gradient_batch_windows":50,"active_BPTT_graphs":1,"transient_packed_buffer_sets_bound":2,
        "peak_replay_device_bound_bytes":peak,"replay_device_limit_bytes":req.replay_device_limit_bytes,"adapter_storage_binding_limit_bytes":limits.binding,
        "replay_host_limit_bytes":req.replay_host_limit_bytes,"verified_replay_boundaries":verified,
        "replay_numerical_tolerance":"abs<=1e-4+1e-4*abs(expected)","GPU_qualification":"requires_real_adapter_run; no_CPU_receipt_substitution"
    });
    write_json(&out.join("runtime-performance.json"), &rt_m)?;
    write_json(&out.join("group50.json"), &receipt)?;
    p.complete();
    Ok(receipt)
}

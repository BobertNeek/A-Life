//! Offline imitation of immutable successful learner records from older actors.
use std::{
    collections::{HashSet, VecDeque},
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::Instant,
};

use crate::{FoundationCycleReceipt, FoundationReplayBudget, FoundationReplayRecordRef, FoundationReplaySource};
use alife_core::{
    Blake3Digest, BrainCapacityClass, BrainPhenotype, BrainScaleTier, FoundationWeightAsset, MotorChannel as Chan,
    PhenotypeCompiler, PhenotypeCompilerInputs, PhysicalContactKind as Ct, ScaffoldContractError, Tick,
};
use alife_training::{
    train_recurrent_imitation, FoundationTrainer, FoundationTrainerCheckpoint, ImitationExample, ImitationTarget,
    ImitationTrainingWindow, PpoTrainingState, PpoValueHeadCheckpoint, TrainingError,
};
use alife_world::{
    create_canonical_new_game_with_n2048_candidate, CanonicalNewGameConfig as NewGameCfg, HeadlessActionIds as Id,
};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Entry = ArchivedSuccessEntry;
type Receipt = FoundationCycleReceipt;
type RecRef = FoundationReplayRecordRef;
type Validated = (Receipt, Blake3Digest, u32, u32, BrainPhenotype, Vec<FoundationCheckpointFileDigest>);
const MAX_EXAMPLES: usize = 128;
const MAX_EPOCHS: u32 = 128;
const BATCH_SIZE: usize = 8;

fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
fn hex(d: Blake3Digest) -> String {
    d.bytes().iter().map(|b| format!("{b:02x}")).collect()
}
fn read_json<T: serde::de::DeserializeOwned>(p: PathBuf) -> Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(p)?)?)
}
pub(crate) fn read_archive_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.take(1024 * 1024 + 1).read_to_end(&mut b)?;
    chk(b.len() <= 1024 * 1024, "archived success manifest exceeds 1 MiB")?;
    Ok(b)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessEntry {
    pub episode: PathBuf,
    pub previous: PathBuf,
    pub row: usize,
    pub action: u32,
    pub source: FoundationReplaySource,
    pub record_digest: [u8; 32],
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessManifest {
    pub schema: u32,
    pub founder_seed_base: u64,
    pub entries: Vec<ArchivedSuccessEntry>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessReplayReceipt {
    pub manifest_digest: Blake3Digest,
    pub requested_epochs: u32,
    pub completed_epochs: u32,
    pub grab_examples: usize,
    pub eating_examples: usize,
    pub effective_batch_size: usize,
    pub imitation_temperature: f32,
    pub actor_optimizer_step_before: u32,
    pub actor_optimizer_step_after: u32,
    pub value_checkpoint_unchanged: bool,
    pub original_rewards_preserved: bool,
    pub action_losses: Vec<f32>,
    pub examples: Vec<ArchivedSuccessEntry>,
}

#[derive(Debug, serde::Serialize)]
pub struct ArchivedSuccessInspection {
    pub manifest_digest: Blake3Digest,
    pub source_policy_version: u64,
    pub founder_seed_base: u64,
    pub checked_examples: usize,
    pub grab_examples: usize,
    pub eating_examples: usize,
    pub neural_execution: bool,
    pub weights_modified: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct FoundationCheckpointInspection {
    pub expected_policy_version: u64,
    pub policy_version: u64,
    pub founder_seed_base: u64,
    pub foundation_digest: Blake3Digest,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub file_digests: Vec<FoundationCheckpointFileDigest>,
    pub neural_execution: bool,
    pub weights_modified: bool,
    pub archive_checked: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct FoundationCheckpointFileDigest {
    pub file_name: &'static str,
    pub encoded_bytes: usize,
    pub digest: Blake3Digest,
    pub sha256: String,
}

fn read_ckpt(dir: &Path, name: &str) -> Result<Vec<u8>> {
    std::fs::read(dir.join(name)).map_err(|e| std::io::Error::new(e.kind(), format!("cannot read {name}: {e}")).into())
}

fn validate_source(
    dir: &Path,
    exp_pol: Option<u64>,
    exp_fnd: Option<u64>,
    prog: Option<Instant>,
    digests: bool,
) -> Result<Validated> {
    let cb = read_ckpt(dir, "cycle.json")?;
    let cyc: Receipt = serde_json::from_slice(&cb)?;
    if let Some(e) = exp_pol {
        if cyc.policy_version != e {
            return Err(format!("checkpoint policy mismatch: expected {e}, found {}", cyc.policy_version).into());
        }
    }
    cyc.policy_version.checked_add(1).ok_or("policy version overflow")?;
    let ok = cyc.biological_objective_version == 2
        && !cyc.objective_state_reset
        && cyc.founder_seed_base != 0
        && exp_fnd.is_none_or(|f| f == cyc.founder_seed_base);
    chk(ok, "checkpoint requires a compatible sealed objective2 source with a nonzero founder")?;
    let ab = read_ckpt(dir, "trained.alife-foundation")?;
    let asset = FoundationWeightAsset::decode_canonical(&ab)?;
    let ad = asset.digest();
    chk(hex(ad) == cyc.new_asset_digest, "checkpoint export digest disagrees with its cycle")?;
    let acb = read_ckpt(dir, "actor-checkpoint.json")?;
    let act: FoundationTrainerCheckpoint = serde_json::from_slice(&acb)?;
    let vb = read_ckpt(dir, "value-checkpoint.json")?;
    let val: PpoValueHeadCheckpoint = serde_json::from_slice(&vb)?;
    crate::foundation_critic_correction::validate_cycle_optimizer_handoff_at(dir, &cyc, &asset, &act, &val)?;
    if let Some(t) = prog {
        eprintln!(
            "archive inspection: source handoff checked at {:.3}s; compiling source graph",
            t.elapsed().as_secs_f64()
        );
    }
    let ph = compile_source(asset, cyc.seed, cyc.founder_seed_base)?;
    act.validate_for(&ph, ad)?;
    chk(val.feature_count == ph.neuron_count(), "checkpoint value head is bound to a different feature count")?;
    let vstep = val.optimizer_step;
    PpoTrainingState::from_checkpoint(val)?;
    let fds = if digests {
        [
            ("cycle.json", cb),
            ("trained.alife-foundation", ab),
            ("actor-checkpoint.json", acb),
            ("value-checkpoint.json", vb),
        ]
        .into_iter()
        .map(|(file_name, b)| FoundationCheckpointFileDigest {
            file_name,
            encoded_bytes: b.len(),
            digest: Blake3Digest::from_bytes(*blake3::hash(&b).as_bytes()),
            sha256: format!("{:x}", Sha256::digest(&b)),
        })
        .collect()
    } else {
        Vec::new()
    };
    Ok((cyc, ad, act.optimizer_step, vstep, ph, fds))
}

pub fn inspect_foundation_checkpoint(
    src: &Path,
    expected_policy_version: u64,
) -> Result<FoundationCheckpointInspection> {
    for m in ["adaptation.json", "warmup.json"] {
        match std::fs::symlink_metadata(src.join(m)) {
            Ok(_) => return Err(format!("checkpoint inspection rejects route marker {m}").into()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    let (cyc, ad, astep, vstep, _, fds) = validate_source(src, Some(expected_policy_version), None, None, true)?;
    Ok(FoundationCheckpointInspection {
        expected_policy_version,
        policy_version: cyc.policy_version,
        founder_seed_base: cyc.founder_seed_base,
        foundation_digest: ad,
        actor_optimizer_step: astep,
        value_optimizer_step: vstep,
        file_digests: fds,
        neural_execution: false,
        weights_modified: false,
        archive_checked: false,
    })
}

pub fn inspect_archived_successes(src: &Path, manifest_path: &Path) -> Result<ArchivedSuccessInspection> {
    let prog = std::env::var_os("ALIFE_ARCHIVE_INSPECT_PROGRESS").map(|_| Instant::now());
    if prog.is_some() {
        eprintln!("archive inspection: reading selected source");
    }
    let bytes = read_archive_bytes(manifest_path)?;
    let man: ArchivedSuccessManifest = serde_json::from_slice(&bytes)?;
    validate_archive_request(&man, 1)?;
    let (cyc, _, _, _, ph, _) = validate_source(src, None, Some(man.founder_seed_base), prog, false)?;
    let cont_pol = cyc.policy_version.checked_add(1).ok_or("policy version overflow")?;
    let mut grabs = 0;
    for (i, e) in man.entries.iter().enumerate() {
        if let Some(t) = prog {
            eprintln!(
                "archive inspection: preparing example {}/{} at {:.3}s",
                i + 1,
                man.entries.len(),
                t.elapsed().as_secs_f64()
            );
        }
        let prep = prepare(e, cyc.founder_seed_base, &ph, cont_pol)?;
        if let Some(t) = prog {
            eprintln!("archive inspection: loading example {} at {:.3}s", i + 1, t.elapsed().as_secs_f64());
        }
        load(e, &prep, &ph)?;
        grabs += usize::from(e.action == 211);
    }
    Ok(ArchivedSuccessInspection {
        manifest_digest: Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()),
        source_policy_version: cyc.policy_version,
        founder_seed_base: cyc.founder_seed_base,
        checked_examples: man.entries.len(),
        grab_examples: grabs,
        eating_examples: man.entries.len() - grabs,
        neural_execution: false,
        weights_modified: false,
    })
}

pub(crate) fn validate_archive_request(m: &ArchivedSuccessManifest, epochs: u32) -> Result<()> {
    let ok = m.schema == 1
        && m.founder_seed_base != 0
        && !m.entries.is_empty()
        && m.entries.len() <= MAX_EXAMPLES
        && (1..=MAX_EPOCHS).contains(&epochs);
    chk(ok, "archived success replay requires schema1, 1..128 examples and 1..128 epochs")?;
    let mut seen = HashSet::new();
    for e in &m.entries {
        let ok = matches!(e.action, 210 | 211) && seen.insert(e.record_digest);
        chk(ok, "archived replay requires distinct genuine Grab/Eat records")?;
    }
    Ok(())
}

fn graph_without_weights(p: &BrainPhenotype) -> Result<serde_json::Value> {
    let mut v: serde_json::Value = serde_json::from_slice(&serde_json::to_vec(p)?)?;
    let o = v.as_object_mut().ok_or("phenotype is not an object")?;
    o.remove("phenotype_hash");
    o.remove("compiler_inputs_digest");
    let abi = o.get_mut("foundation_abi_selection").ok_or("foundation ABI missing")?;
    chk(abi["abi_selection"] == "CanonicalV2", "archived replay requires the native canonical foundation ABI")?;
    abi["contract"]["weight_asset"].as_object_mut().ok_or("foundation weight asset binding missing")?.remove("digest");
    for s in o.get_mut("synapses").and_then(serde_json::Value::as_array_mut).ok_or("synapses missing")? {
        s.as_object_mut().ok_or("synapse is not an object")?.remove("genetic_weight");
    }
    Ok(v)
}

struct Prepared {
    phenotype: BrainPhenotype,
    refs: Vec<RecRef>,
    cycle: Receipt,
    burn_start: usize,
    end: usize,
    weight: f32,
}

pub(crate) fn compile_source(asset: FoundationWeightAsset, seed: u64, founder: u64) -> Result<BrainPhenotype> {
    Ok(compile_source_with_inputs(asset, seed, founder)?.0)
}

pub(crate) fn compile_source_with_inputs(
    asset: FoundationWeightAsset,
    seed: u64,
    founder: u64,
) -> Result<(BrainPhenotype, PhenotypeCompilerInputs)> {
    type Item = (u64, u64, Blake3Digest, FoundationWeightAsset, BrainPhenotype, PhenotypeCompilerInputs);
    static CACHE: OnceLock<Mutex<VecDeque<Item>>> = OnceLock::new();
    let d = asset.digest();
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
    let same = |e: &Item| e.0 == seed && e.1 == founder && e.2 == d && e.3 == asset;
    if let Ok(mut g) = cache.lock() {
        if let Some(pos) = g.iter().position(same) {
            let e = g.remove(pos).expect("checked cache index");
            let res = (e.4.clone(), e.5.clone());
            g.push_back(e);
            return Ok(res);
        }
    }
    let mut cfg = NewGameCfg::phase3(seed, 1)?;
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.founder_seed_base = founder;
    cfg.sensor_profile = asset.manifest().sensor_profile();
    let game = create_canonical_new_game_with_n2048_candidate(&cfg, &asset)?;
    let org = game.world.organism_registry().iter().next().ok_or("archived founder missing")?;
    let g = org.phenotype().brain_genome.clone();
    let dev = crate::gpu_live_runtime::foundation_construction_development(
        &g,
        &BrainCapacityClass::n2048(),
        &org.phenotype().development_state_at(Tick::ZERO)?,
    )?;
    let out = PhenotypeCompiler::compile_n2048_foundation_candidate(g, dev, asset.clone())?;
    if let Ok(mut g) = cache.lock() {
        if !g.iter().any(same) {
            if g.len() >= 8 {
                g.pop_front();
            }
            g.push_back((seed, founder, d, asset, out.0.clone(), out.1.clone()));
        }
    }
    Ok(out)
}

fn prepare(e: &Entry, founder: u64, cur: &BrainPhenotype, cur_pol: u64) -> Result<Prepared> {
    let cyc: Receipt = read_json(e.episode.join("cycle.json"))?;
    let par: Receipt = read_json(e.previous.join("cycle.json"))?;
    let ok = cyc.biological_objective_version == 2
        && !cyc.objective_state_reset
        && cyc.founder_seed_base == founder
        && cyc.next_cohort_tick_captured
        && cyc.next_cohort_optimizer_rebound
        && cyc.policy_version < cur_pol
        && e.source.policy_version == cyc.policy_version
        && par.policy_version.checked_add(1) == Some(cyc.policy_version);
    chk(ok, "archived episode is not a sealed older continuation of this founder")?;
    let asset = FoundationWeightAsset::decode_canonical(&std::fs::read(e.episode.join("initial.alife-foundation"))?)?;
    let par_a = FoundationWeightAsset::decode_canonical(&std::fs::read(e.previous.join("trained.alife-foundation"))?)?;
    let act: FoundationTrainerCheckpoint = read_json(e.previous.join("actor-checkpoint.json"))?;
    let par_ok = par_a.digest() == asset.digest()
        && e.source.foundation_asset_digest == asset.digest()
        && e.source.actor_checkpoint_digest.bytes() == blake3::hash(&serde_json::to_vec(&act)?).as_bytes();
    chk(par_ok, "archived replay source disagrees with its actual frozen parent actor")?;
    let ph = compile_source(asset, cyc.seed, founder)?;
    let g_ok = e.source.phenotype_hash == ph.phenotype_hash()
        && e.source.compiler_inputs_digest == ph.compiler_inputs_digest()
        && graph_without_weights(&ph)? == graph_without_weights(cur)?;
    chk(
        g_ok,
        "archived replay requires the same complete graph, encoder and decoder, allowing only changed genetic weights",
    )?;
    let refs: Vec<RecRef> = read_json(e.episode.join("replay-manifest.json"))?;
    chk(
        refs.get(e.row).is_some_and(|r| r.digest == e.record_digest),
        "archived selection disagrees with the sealed replay manifest",
    )?;
    let (burn_start, end) =
        crate::foundation_acquisition_rehearsal::rehearsal_window(&refs, cyc.trained_replay_rows, e.row)?;
    Ok(Prepared { phenotype: ph, refs, cycle: cyc, burn_start, end, weight: 1.0 })
}

fn load(e: &Entry, prep: &Prepared, cur: &BrainPhenotype) -> Result<ImitationTrainingWindow> {
    let rep = crate::load_foundation_replay_window(
        &e.episode.join("replay"),
        &prep.refs[prep.burn_start..prep.end],
        e.row - prep.burn_start,
        &e.source,
        &prep.phenotype,
        FoundationReplayBudget::default(),
    )?;
    let (b, p) =
        (rep.behavior.last().ok_or("archived behavior missing")?, rep.patches.last().ok_or("archived patch missing")?);
    let example = if e.action == 211 {
        let ev = prep
            .cycle
            .grab_food_acquisitions
            .iter()
            .find(|x| x.row == e.row)
            .ok_or("selected row is not a genuine acquisition")?;
        let has_cmd = p.selected_bundle().is_some_and(|x| x.channels.iter().any(|c| c == &ev.selected_command));
        let has_ph = p.outcome().joint.as_ref().is_some_and(|j| {
            j.channel_outcomes.iter().any(|o| o.channel == Chan::Manipulation && o.physical == ev.physical)
        });
        let ok = p.header().sequence_id.raw() == ev.sequence_id
            && p.outcome().outcome_tick.raw() == ev.outcome_tick
            && has_cmd
            && has_ph;
        chk(ok, "archived Grab label disagrees with the original sealed outcome")?;
        crate::foundation_acquisition_rehearsal::acquisition_target(b, ev)?
    } else {
        b.on_policy_log_probability()?;
        let tgt = prep.cycle.grab_food_setup.as_ref().ok_or("archived eating has no acquisition setup")?.target;
        let prior = prep.cycle.grab_food_acquisitions.iter().any(|x| x.row < e.row && x.target == tgt);
        let has_eat = p.selected_bundle().is_some_and(|x| {
            x.channels.iter().any(|c| {
                c.channel == Chan::Manipulation
                    && c.primitive == Id::EAT
                    && c.target.and_then(|t| t.entity) == Some(tgt)
            })
        });
        let cons = p.outcome().joint.as_ref().is_some_and(|j| {
            j.channel_outcomes.iter().any(|o| {
                o.channel == Chan::Manipulation
                    && o.physical.contact == Ct::Consumed
                    && o.physical.target_entity == Some(tgt)
            })
        });
        chk(
            prior && has_eat && cons,
            "archived eating label lacks a real acquisition followed by consumption of the same target",
        )?;
        let idx = usize::from(b.motor_indices[2]);
        chk(
            idx < 32 && b.forced_motor_slots.get(idx) == Some(&2),
            "archived meal has no corresponding manipulation action",
        )?;
        let mut motors = [None; 6];
        motors[2] = Some(1u32 << idx);
        let ex = ImitationExample {
            candidate_count: u16::try_from(b.forced_motor_slots.len())?,
            representative_mask: b.representative_mask,
            motor_masks: b.motor_masks,
            forced_slots: b.forced_motor_slots.iter().copied().map(Some).collect(),
            target: ImitationTarget { representative: None, motors },
        };
        ex.validate()?;
        ex
    };
    let mut seq = rep.sequence;
    seq.phenotype_hash = cur.phenotype_hash();
    seq.validate_for(cur)?;
    Ok(ImitationTrainingWindow {
        speech_targets: vec![None; rep.behavior.len()],
        sequence: seq,
        examples: vec![example],
        episode_weight: prep.weight,
    })
}

pub(crate) fn rehearse_archived_successes(
    trainer: &mut FoundationTrainer,
    value: &mut PpoTrainingState,
    manifest_path: &Path,
    epochs: u32,
    founder: u64,
    current: &BrainPhenotype,
    current_policy: u64,
) -> Result<ArchivedSuccessReplayReceipt> {
    let bytes = read_archive_bytes(manifest_path)?;
    let man: ArchivedSuccessManifest = serde_json::from_slice(&bytes)?;
    validate_archive_request(&man, epochs)?;
    chk(man.founder_seed_base == founder, "archived manifest belongs to another founder")?;
    let mut preps: Vec<_> =
        man.entries.iter().map(|e| prepare(e, founder, current, current_policy)).collect::<Result<_>>()?;
    let grabs = man.entries.iter().filter(|e| e.action == 211).count();
    let eating = man.entries.len() - grabs;
    for (e, pr) in man.entries.iter().zip(&mut preps) {
        pr.weight = if grabs > 0 && eating > 0 {
            man.entries.len() as f32 / (2 * if e.action == 211 { grabs } else { eating }) as f32
        } else {
            1.0
        };
        load(e, pr, current)?;
    }
    let before = trainer.optimizer_step();
    let v_before = serde_json::to_vec(&value.checkpoint(trainer.session())?)?;
    let batch = BATCH_SIZE.min(man.entries.len());
    let losses = train_recurrent_imitation(trainer, value, man.entries.len(), batch, epochs, 1.0, 1.0, |i| {
        load(&man.entries[i], &preps[i], current)
            .map_err(|_| TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence))
    })?;
    let exp = epochs.checked_mul(u32::try_from(man.entries.len().div_ceil(batch))?).ok_or("archive update overflow")?;
    let after = trainer.optimizer_step();
    let ok = after.checked_sub(before) == Some(exp)
        && losses.len() == exp as usize
        && losses.iter().all(|l| l.is_finite())
        && serde_json::to_vec(&value.checkpoint(trainer.session())?)? == v_before;
    chk(ok, "archived replay did not preserve value state or complete its reported actor dose")?;
    Ok(ArchivedSuccessReplayReceipt {
        manifest_digest: Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()),
        requested_epochs: epochs,
        completed_epochs: epochs,
        grab_examples: grabs,
        eating_examples: eating,
        effective_batch_size: batch,
        imitation_temperature: 1.0,
        actor_optimizer_step_before: before,
        actor_optimizer_step_after: after,
        value_checkpoint_unchanged: true,
        original_rewards_preserved: true,
        action_losses: losses,
        examples: man.entries,
    })
}

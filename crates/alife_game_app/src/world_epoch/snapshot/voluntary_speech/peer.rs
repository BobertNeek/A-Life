//! Ignored companion to r86_voluntary_speech. Set QUALIA_SPEECH_SNAPSHOT to
//! the ordinary seed 21419 tick 48000 milestone and QUALIA_SPEECH_PEER_REPORT
//! to a new file outside it. Each child restores once and runs 512 ordinary ticks.
mod encounter;
mod placement;

use super::super::restart::exact_brains;
use super::{check, drain, resume, write_json, GpuLiveBrainRuntime as Runtime, Protocol, Result, Trace, SNAPSHOT};
use crate::world_epoch::{advance, hash, validate_runtime};
use alife_core::OrganismId;
use alife_storage::TemporaryDirectory;
use alife_world::DEFAULT_UTTERANCE_LIFETIME_TICKS;
use serde_json::{json, Value};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const CASE: &str = "world_epoch::snapshot::voluntary_speech::peer::r86_peer_hearing";
const CHILD: &str = "QUALIA_SPEECH_PEER_ARM";
const DIR: &str = "QUALIA_SPEECH_PEER_DIR";
const REPORT: &str = "QUALIA_SPEECH_PEER_REPORT";
const SPEAKER: OrganismId = OrganismId(20);
const STEPS: u64 = 512;

fn sample(source: &Path, dir: &Path, arm: &str) -> Result<()> {
    check(!dir.starts_with(source) && env::var("ALIFE_SLM_PRIOR")? == "off", "invalid peer trial environment")?;
    let scratch = TemporaryDirectory::new()?;
    let work = scratch.path().join("work");
    let (mut runtime, mut observations) = resume(source, &work, u64::MAX, Protocol::Ordinary)?;
    validate_runtime(&runtime)?;
    check(
        (observations.seed, observations.tick, runtime.world().organism_registry().len()) == (21_419, 48_000, 24)
            && DEFAULT_UTTERANCE_LIFETIME_TICKS == 1,
        "unexpected source population, clock or speech lifetime",
    )?;
    let initial = runtime.world().canonical_signature_digest()?;
    let plan = placement::Plan::select(runtime.world())?;
    match arm {
        "unchanged" => (),
        "near" => plan.place(&mut runtime, plan.near)?,
        "far" => plan.place(&mut runtime, plan.far)?,
        _ => return Err("unknown peer arm".into()),
    }
    let placed = runtime.world().canonical_signature_digest()?;
    check((initial == placed) == (arm == "unchanged"), "unexpected placement signature")?;
    // Compare even the post-hand residents before dispatch. The restart
    // helper factors out pending GPU time and its checksum. At this boundary
    // the duration is still a saved input, so match it explicitly too.
    let mut residents = Vec::new();
    for (id, digest) in exact_brains(&mut runtime, &work)? {
        let pending = runtime.evidence_activity_snapshot(OrganismId(id))?.next_completed_gpu_time_ns;
        residents.push(json!({"id": id, "resident_blake3": digest, "pending_gpu_ns": pending}));
    }
    validate_runtime(&runtime)?;
    observations.match_world(runtime.world())?;
    check(runtime.world().canonical_signature_digest()? == placed, "capture changed the world")?;
    let proof = json!({
        "seed": observations.seed, "start_tick": observations.tick, "initial_world": initial,
        "receipt_blake3": hash(&source.join("receipt.json"))?, "plan": plan, "residents": residents,
        "activity_policy": runtime.activity_policy_digest(), "profile": runtime.runtime_profile_digest()?,
        "hardware": runtime.hardware_receipt(),
    });
    let baseline = dir.join("initial.json");
    if arm == "unchanged" {
        write_json(&baseline, &proof)?;
    } else {
        check(fs::read(baseline)? == serde_json::to_vec_pretty(&proof)?, "unmatched initial state or sites")?;
    }

    let mut trace = Trace::new(&runtime)?;
    let mut frames = Vec::new();
    let mut receipts = 0;
    let mut digest = blake3::Hasher::new();
    for offset in 0..STEPS {
        if observations.extinct() {
            break;
        }
        let input = trace.before(&runtime)?;
        let mut frame = encounter::Frame::before(runtime.world(), plan.listener, offset == 0)?;
        advance(&mut runtime, &mut observations, Protocol::Ordinary)?;
        trace.after(&runtime, input)?;
        frame.after(&runtime, plan.listener)?;
        frames.push(frame);
        // Each different environment keeps its own measured production pressure.
        let committed = runtime.last_gpu_authority_receipts();
        receipts += committed.len() as u64;
        digest.update(&observations.tick.to_le_bytes());
        digest.update(&(committed.len() as u64).to_le_bytes());
        for decision in runtime.last_throttle_decisions() {
            for word in decision.pressure.sample_digest {
                digest.update(&word.to_le_bytes());
            }
        }
        for receipt in committed {
            for word in receipt.receipt_digest() {
                digest.update(&word.to_le_bytes());
            }
        }
    }
    let speech = trace.report(receipts);
    let cue_mismatches: Vec<_> = frames.iter().filter_map(encounter::Frame::cue_mismatch_tick).collect();
    let prior = runtime.semantic_prior_metrics().ok_or("missing prior status")?;
    check(
        speech["player_tokens_heard"] == 0
            && speech["teacher_tokens_heard"] == 0
            && prior.backend == "off"
            && (prior.requests, prior.delivered_frames, prior.decision_frames_with_prior) == (0, 0, 0),
        "outside speech or prior input",
    )?;
    let report = json!({
        "placed_world": placed, "end_tick": observations.tick, "extinct": observations.extinct(),
        "final_world": runtime.world().canonical_signature_digest()?, "authority_receipts": receipts,
        "pressure_and_authority_blake3": digest.finalize().to_hex().to_string(),
        "prior": {"backend": prior.backend, "requests": prior.requests, "delivered_frames": prior.delivered_frames,
                  "decision_frames_with_prior": prior.decision_frames_with_prior, "failures": prior.failures},
        "recording_consistent": speech["consistent"] == true && cue_mismatches.is_empty(),
        "cue_mismatch_ticks": cue_mismatches,
        "speech": speech, "exchanges": encounter::exchanges(&frames), "frames": frames,
    });
    drain(&mut runtime)?;
    write_json(&dir.join(format!("{arm}.json")), &report)
}

fn child(dir: &Path, arm: &str) -> Result<Value> {
    let mut cmd = Command::new(env::current_exe()?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let run = cmd
        .args(["--ignored", "--exact", CASE, "--test-threads=1", "--nocapture"])
        .env(CHILD, arm)
        .env(DIR, dir)
        .env("ALIFE_SLM_PRIOR", "off")
        .env("ALIFE_SLM_PRIOR_BACKEND", "off")
        .output()?;
    if !run.status.success() {
        return Err(format!("peer arm {arm} failed: {run:?}").into());
    }
    Ok(serde_json::from_slice(&fs::read(dir.join(format!("{arm}.json")))?)?)
}

fn compare(reference: &Value, trial: &Value) -> Result<Value> {
    let a = reference["frames"].as_array().ok_or("missing reference frames")?;
    let b = trial["frames"].as_array().ok_or("missing placement frames")?;
    let first = |role: &str, record: &str, fields: &[&str]| {
        a.iter()
            .zip(b)
            .find(|(x, y)| fields.iter().any(|&k| x[role][record][k] != y[role][record][k]))
            .and_then(|(x, _)| x["tick"].as_u64())
    };
    let action = &[
        "kind",
        "action_id",
        "target",
        "target_position",
        "success",
        "physical",
        "vocal_payload_flags",
        "vocal_succeeded",
    ];
    // A changed call schedule can also change global utterance IDs.
    Ok(json!({
        "shared_ticks": a.len().min(b.len()),
        "first_speaker_call_change": first("speaker", "emitted", &["tokens", "speech_act", "addressee", "confidence"]),
        "first_speaker_action_or_outcome_change": first("speaker", "decision", action),
        "first_listener_action_or_outcome_change": first("listener", "decision", action),
    }))
}

#[test]
#[ignore = "three disposable ordinary GPU restores with one prespecified peer and two hand placements"]
fn r86_peer_hearing() -> Result<()> {
    let source = PathBuf::from(env::var_os(SNAPSHOT).ok_or("missing speech snapshot")?).canonicalize()?;
    check(!env::temp_dir().canonicalize()?.starts_with(&source), "scratch inside snapshot")?;
    if let Ok(arm) = env::var(CHILD) {
        let dir = PathBuf::from(env::var_os(DIR).ok_or("missing peer directory")?).canonicalize()?;
        return sample(&source, &dir, &arm);
    }
    let path = std::path::absolute(PathBuf::from(env::var_os(REPORT).ok_or("missing peer report path")?))?;
    let parent = path.parent().ok_or("missing report directory")?.canonicalize()?;
    check(!parent.starts_with(&source) && !path.try_exists()?, "use a new file outside the snapshot")?;
    let scratch = TemporaryDirectory::new()?;
    let dir = scratch.path();
    let unchanged = child(dir, "unchanged")?;
    let near = child(dir, "near")?;
    let far = child(dir, "far")?;
    let proof: Value = serde_json::from_slice(&fs::read(dir.join("initial.json"))?)?;
    check(proof["receipt_blake3"] == hash(&source.join("receipt.json"))?, "snapshot receipt changed")?;
    let consistent = [&unchanged, &near, &far].iter().all(|arm| arm["recording_consistent"] == true);
    write_json(
        &path,
        &json!({
            "schema": "qualia.voluntary_speech.peer.v1", "germline": crate::CERTIFIED_N2048_CANDIDATE_ID,
            "source": source, "matched_initial": proof, "ticks_requested": STEPS, "pressure_source": "live",
            "recording_consistent": consistent,
            "intervention": "A single hand placement resets listener velocity in near and far. Both animals then move freely.",
            "clock": "An emission at t can reach a sealed decision at t+1. Its outcome and any return hearing are sampled at t+2.",
            "interpretation": "Other senses and live GPU pressure can differ. Timing alone cannot establish comprehension.",
            "near_vs_unchanged": compare(&unchanged, &near)?, "far_vs_unchanged": compare(&unchanged, &far)?,
            "near_vs_far": compare(&far, &near)?,
            "unchanged": unchanged, "near": near, "far": far,
        }),
    )?;
    check(consistent, "peer report contains a cue, motor or lifetime counter discrepancy")
}

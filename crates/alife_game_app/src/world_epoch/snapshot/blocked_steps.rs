//! Ignored World Epoch continuation. Set QUALIA_STEPS_SNAPSHOT to a published
//! ordinary milestone and QUALIA_STEPS_OUTPUT to a new directory. The prefix
//! (QUALIA_STEPS_TRACE_TICKS, default 128) must reproduce a plain native run
//! before QUALIA_STEPS_FOLLOWUP_TICKS (default 2400) of ordinary gameplay.
//! No training, control actions, pressure synthesis or checkpoint publication
//! in the source. Use world-epoch,gpu-tests with no frontend, adding only
//! terrain-blockage-recall for treatment. Each binary has its own plain run.
//! Both semantic prior flags are forced off in every child process.
mod observation;
mod proof;

use super::{check, drain, hash, resume, write_json, GpuLiveBrainRuntime as Runtime, Observations, Protocol, Result};
use crate::world_epoch::{validate_runtime, wait_for_publication};
use crate::{GpuLiveNoProgressReason, GpuLiveTickOutcome, LiveBrainTickSummary};
use alife_core::GpuPressureSample;
use alife_storage::TemporaryDirectory;
use alife_world::HeadlessActionIds as Id;
use observation::Study;
use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const CASE: &str = "world_epoch::snapshot::blocked_steps::r86_blocked_steps";
const CHILD: &str = "QUALIA_STEPS_CHILD";
const SCRATCH: &str = "QUALIA_STEPS_SCRATCH";
const SOURCE: &str = "QUALIA_STEPS_SNAPSHOT";
const OUTPUT: &str = "QUALIA_STEPS_OUTPUT";

fn path(name: &str) -> Result<PathBuf> {
    Ok(std::path::absolute(env::var_os(name).ok_or_else(|| format!("missing {name}"))?)?)
}

fn budget(name: &str, default: u64) -> Result<u64> {
    match env::var(name) {
        Ok(s) => Ok(s.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

// Same progression and observation checks as the ordinary epoch runner.
// Keep the live rows for the world channel receipts, including failed bites.
fn step(rt: &mut Runtime, obs: &mut Observations) -> Result<Vec<LiveBrainTickSummary>> {
    let mut last_log = Instant::now();
    loop {
        match rt.tick_outcome()? {
            GpuLiveTickOutcome::Progressed(rows) => {
                check(rt.world().tick().raw() == obs.tick + 1, "nonconsecutive world tick")?;
                validate_runtime(rt)?;
                obs.observe(rt, &rows)?;
                proof::commits(rt, &rows).map_err(|e| format!("tick {} failed evidence checks ({e})", obs.tick))?;
                return Ok(rows);
            }
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending) => {
                check(rt.world().tick().raw() == obs.tick, "advanced while waiting for publication")?;
                wait_for_publication(&mut last_log, rt)?;
            }
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointFailed) => {
                return Err(rt.persistence_shutdown_diagnostics().into());
            }
        }
    }
}

fn run(source: &Path, out: &Path, arm: &str, prefix: u64, followup: u64) -> Result<()> {
    let features = proof::features()?;
    let prior_flags = proof::prior_flags()?;
    let scratch = path(SCRATCH)?;
    let disposable = TemporaryDirectory::new()?;
    let work = disposable.path().join("work");
    let receipt_path = source.join("receipt.json");
    let receipt_bytes = fs::read(&receipt_path)?;
    let receipt: Value = serde_json::from_slice(&receipt_bytes)?;
    let source_receipt_blake3 = blake3::hash(&receipt_bytes).to_hex().to_string();
    check(receipt["summary"]["post_seal_failures"] == 0, "source has missing or failed post-seal history")?;
    // resume verifies the run, receipt, save and exact residents before
    // copying assets and opening the GPU, working head and fresh archive.
    let (mut rt, mut obs) = resume(source, &work, u64::MAX, Protocol::Ordinary)?;
    validate_runtime(&rt)?;
    check(source_receipt_blake3 == hash(&receipt_path)?, "source receipt changed on restore")?;
    let start = obs.tick;
    let initial_provider = proof::provider(&rt, start)?;
    let initial = rt.world().canonical_signature_digest()?;
    let initial_residents = proof::residents(&mut rt, &work)?;
    let profile = rt.runtime_profile_digest()?;
    let activity_policy = rt.activity_policy_digest();
    let hardware = json!(rt.hardware_receipt());
    let baseline = arm == "baseline";
    let mut study = Study::default();
    let log = scratch.join(format!("{arm}.jsonl"));
    let mut raw = (!baseline).then(|| File::create_new(&log).map(BufWriter::new)).transpose()?;
    let pressure = scratch.join("pressure.jsonl");
    let mut save = baseline.then(|| File::create_new(&pressure).map(BufWriter::new)).transpose()?;
    let mut replay = if baseline {
        None
    } else {
        Some(
            serde_json::Deserializer::from_reader(BufReader::new(File::open(&pressure)?))
                .into_iter::<Vec<GpuPressureSample>>(),
        )
    };
    let mut sequence = blake3::Hasher::new();
    let mut learning = blake3::Hasher::new();
    let mut count = 0u64;
    let mut first_exposure = Value::Null;
    for offset in 0..prefix {
        if obs.extinct() {
            break;
        }
        // Like the independent restart test, let both processes actually
        // consume their restored first sample. Replay measured inputs only
        // after that tick, never across different feature builds.
        if let Some(samples) = replay.as_mut().filter(|_| offset != 0) {
            let recorded = samples.next().ok_or("short native baseline")??;
            if !recorded.is_empty() {
                rt.install_recorded_pressure_replay(recorded)?;
            }
        }
        if baseline {
            step(&mut rt, &mut obs)?;
        } else {
            let before = study.before(&rt);
            let (result, capture) = rt.capture_step_choices(arm == "selector", |rt| step(rt, &mut obs));
            if let Some(receipt) = capture.capacity_failure {
                check(result.is_err() && arm == "selector", "inconsistent selector capacity failure")?;
                // Pressure may already be consumed. The parent starts a new
                // process and disposable restore. No partial prefix is reused.
                return write_json(
                    &out.join("selector-capacity.json"),
                    &json!({
                        "tick":obs.tick,"receipt":receipt, "features":features,"prior_flags":prior_flags,
                        "provider":proof::provider(&rt, start)?, "source_receipt_blake3":source_receipt_blake3,
                    }),
                );
            }
            study.after(&rt, before, &result?, Some(capture.rows), raw.as_mut())?;
        }
        check(rt.recorded_pressure_replay_remaining() == 0, "unused native pressure inputs")?;
        let decisions = rt.last_throttle_decisions();
        if offset == 0 {
            first_exposure = proof::first_exposure(&rt);
        } else if let Some(w) = &mut save {
            serde_json::to_writer(&mut *w, &decisions.iter().map(|d| d.pressure).collect::<Vec<_>>())?;
            w.write_all(b"\n")?;
        }
        let receipts = rt.last_gpu_authority_receipts();
        proof::update_learning_digest(&rt, &mut learning);
        count += receipts.len() as u64;
        sequence.update(&obs.tick.to_le_bytes());
        sequence.update(&(decisions.len() as u64).to_le_bytes());
        sequence.update(&(receipts.len() as u64).to_le_bytes());
        for words in
            decisions.iter().map(|d| d.pressure.sample_digest).chain(receipts.iter().map(|r| r.receipt_digest()))
        {
            for word in words {
                sequence.update(&word.to_le_bytes());
            }
        }
    }
    if let Some(w) = &mut save {
        w.flush()?;
    }
    check(replay.is_none_or(|mut rows| rows.next().is_none()), "unused native baseline ticks")?;
    let end_residents = proof::residents(&mut rt, &work)?;
    check(source_receipt_blake3 == hash(&receipt_path)?, "source receipt changed during prefix")?;
    check(
        profile == rt.runtime_profile_digest()?
            && activity_policy == rt.activity_policy_digest()
            && hardware == json!(rt.hardware_receipt()),
        "runtime or device changed during prefix",
    )?;
    let proof = json!({
        "seed":obs.seed, "start_tick":start, "end_tick":obs.tick, "initial_world":initial,
        "features":features, "prior_flags":prior_flags, "initial_provider":initial_provider,
        "end_provider":proof::provider(&rt, start)?, "initial_residents":initial_residents,
        "end_residents":end_residents, "first_exposure":first_exposure,
        "final_world":rt.world().canonical_signature_digest()?, "pressure_and_authority_blake3":sequence.finalize().to_hex().to_string(),
        "learning_and_context_blake3":learning.finalize().to_hex().to_string(),
        "sealed":count, "profile":profile, "activity_policy":activity_policy,
        "hardware":hardware, "source_receipt_blake3":source_receipt_blake3,
    });
    if baseline {
        return write_json(&out.join("baseline.json"), &proof);
    }
    study.verify_windows(start, obs.tick, &initial_residents, &end_residents)?;
    let reference: Value = serde_json::from_reader(File::open(out.join("baseline.json"))?)?;
    let neutral = proof == reference;
    let mut writer = raw.unwrap();
    writer.flush()?;
    drop(writer);
    std::io::copy(&mut File::open(log)?, &mut File::create_new(out.join("trace.jsonl"))?)?;
    write_json(
        &out.join("prefix.json"),
        &json!({
            "proof":proof, "instrumentation_parity":neutral, "capture":arm, "by_id":study,
        }),
    )?;
    check(neutral, "prefix changed the native trajectory, see baseline.json and prefix.json")?;

    // No diagnostic dispatch or pressure override beyond the verified prefix.
    let cut = obs.tick;
    for _ in 0..followup {
        if obs.extinct() {
            break;
        }
        let before = study.before(&rt);
        let rows = step(&mut rt, &mut obs)?;
        study.after(&rt, before, &rows, None, None)?;
    }
    let final_residents = if obs.tick == cut { end_residents } else { proof::residents(&mut rt, &work)? };
    study.verify_windows(start, obs.tick, &initial_residents, &final_residents)?;
    check(source_receipt_blake3 == hash(&receipt_path)?, "source receipt changed")?;
    check(
        profile == rt.runtime_profile_digest()?
            && activity_policy == rt.activity_policy_digest()
            && hardware == json!(rt.hardware_receipt()),
        "runtime or device changed during followup",
    )?;
    write_json(
        &out.join("result.json"),
        &json!({
            "schema":"qualia.blocked_steps.v2", "source":source, "source_receipt":receipt,
            "features":features, "prior_flags":prior_flags, "final_provider":proof::provider(&rt, start)?,
            "germline":crate::CERTIFIED_N2048_CANDIDATE_ID, "germline_sha256":crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256,
            "source_revision":option_env!("QUALIA_EPOCH_REVISION"),
            "label":env::var("QUALIA_STEPS_LABEL").ok(), "executable_blake3":hash(&env::current_exe()?)?,
            "capture":arm, "instrumentation_parity":neutral, "prefix_proof":proof,
            "comparison":"Pressure and authority parity is within one binary. Compare the restored residents, world, provider, policy, hardware and first exposure between builds.",
            "recall_evidence":"selector.terrain_recall_probe is the unmodified treatment diagnostic. Physical blocked events and generic selector support do not establish memory eligibility or use.",
            "blocked_observations":"Streaks include all blocked targetless forward executions. Multi-channel and entity subsets may overlap. Single-channel no-entity is descriptive only.",
            "selection_evidence": if arm == "selector" {
                "Selector support is the upload input. Margins use captured logits and are omitted when the reconstructed winner differs."
            } else {
                "Native selector details exceeded capacity. Finalized recall, actual winners and sealed decisions are available."
            },
            "actions":{"step_forward":Id::STEP_FORWARD.raw(),"turn_left":Id::TURN_LEFT.raw(),"turn_right":Id::TURN_RIGHT.raw(),
                "approach":Id::APPROACH.raw(),"flee":Id::FLEE.raw(),"no_locomotion":Id::NO_LOCOMOTION.raw(),"eat":Id::EAT.raw()},
            "requested_prefix":prefix, "requested_followup":followup, "followup_start":cut, "end_tick":obs.tick,
            "extinct":obs.extinct(), "final_world":rt.world().canonical_signature_digest()?,
            "final_residents":final_residents, "cumulative_by_id":study,
        }),
    )
}

fn child(scratch: &Path, arm: &str) -> Result<()> {
    let mut cmd = Command::new(env::current_exe()?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let status = cmd
        .env(CHILD, arm)
        .env(SCRATCH, scratch)
        .env("ALIFE_SLM_PRIOR", "off")
        .env("ALIFE_SLM_PRIOR_BACKEND", "off")
        .args(["--ignored", "--exact", CASE, "--test-threads=1", "--nocapture"])
        .status()?;
    if !status.success() {
        return Err(format!("blocked step arm {arm} failed: {status}").into());
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical gameplay GPU and a verified ordinary World Epoch snapshot"]
fn r86_blocked_steps() -> Result<()> {
    proof::features()?;
    let source = fs::canonicalize(path(SOURCE)?)?;
    let out = path(OUTPUT)?;
    let prefix = budget("QUALIA_STEPS_TRACE_TICKS", 128)?;
    let followup = budget("QUALIA_STEPS_FOLLOWUP_TICKS", 2400)?;
    check(prefix > 0, "empty trace")?;
    let parent = fs::canonicalize(out.parent().ok_or("missing result parent")?)?;
    check(
        !parent.starts_with(&source) && !fs::canonicalize(env::temp_dir())?.starts_with(&source),
        "output inside source",
    )?;
    if let Ok(arm) = env::var(CHILD) {
        check(matches!(arm.as_str(), "baseline" | "selector" | "recall"), "invalid arm")?;
        return run(&source, &out, &arm, prefix, followup);
    }
    fs::create_dir(&out)?;
    let scratch = TemporaryDirectory::new()?;
    child(scratch.path(), "baseline")?;
    check(out.join("baseline.json").is_file(), "no baseline")?;
    child(scratch.path(), "selector")?;
    if out.join("selector-capacity.json").is_file() {
        child(scratch.path(), "recall")?;
    }
    check(out.join("result.json").is_file(), "no verified continuation")
}

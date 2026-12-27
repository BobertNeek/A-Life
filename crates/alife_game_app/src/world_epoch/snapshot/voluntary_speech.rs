//! Opt-in GPU observation. Only the separate fresh cue arm supplies input.
//! Same ordinary New Game / exact resume, calendar and checkpoint policy in
//! both comparison arms. Never enable selector diagnostics or request logits.
//! With the world-epoch feature, run the ignored r86_voluntary_speech test.
//! QUALIA_SPEECH_SEED and QUALIA_SPEECH_TICKS default to 21419 and 512.
//! QUALIA_SPEECH_SNAPSHOT may name an ordinary published milestone (its
//! seed wins). QUALIA_SPEECH_REPORT may name a new file outside that snapshot.
mod peer;
mod trace;

use super::{check, drain, resume, write_json, GpuLiveBrainRuntime, Protocol, Result};
use crate::speech_presentation::{
    canonical_vocabulary_bindings, emit_bound_player_speech, resolve_addressed_player_speech,
};
use crate::world_epoch::{advance, create, validate_runtime};
use alife_core::{GpuPressureSample, OrganismId, SpeechTranslationInput, SpeechTranslationRequest, UtteranceId};
use alife_semantic::{BoundedSpeechTranslator, TranslationAssistance};
use alife_storage::TemporaryDirectory;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
    process::Command,
};
use trace::Trace;

const CASE: &str = "world_epoch::snapshot::voluntary_speech::r86_voluntary_speech";
const CHILD: &str = "QUALIA_SPEECH_CHILD";
const SEED: &str = "QUALIA_SPEECH_SEED";
const TICKS: &str = "QUALIA_SPEECH_TICKS";
const SNAPSHOT: &str = "QUALIA_SPEECH_SNAPSHOT";
const REPORT: &str = "QUALIA_SPEECH_REPORT";
const CUE: &str = "Creature 1, look!";

fn number(name: &str, default: u64) -> Result<u64> {
    match env::var(name) {
        Ok(s) => Ok(s.parse()?),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

// Normal bounded input at the selected founder's location. Never request a
// creature action or manufacture a reply. Only hearing is a positive control.
fn player_cue(runtime: &mut GpuLiveBrainRuntime) -> Result<()> {
    let mut bindings = canonical_vocabulary_bindings();
    let (address, text) = resolve_addressed_player_speech(CUE, runtime.world())?;
    check(address == Some(OrganismId(1)), "ambiguous speech control")?;
    let entity = runtime.world().organism_registry().get(OrganismId(1)).ok_or("missing founder")?.world_entity_id();
    let position = runtime.world().entity(entity).ok_or("missing founder body")?.position;
    let mask = runtime.reserved_learned_alias_token_mask();
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(1)?,
        address,
        SpeechTranslationInput::PlayerText { text },
        bindings.clone(),
    )?;
    let mut receipt = BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)?
        .translate_natural_english_with_reserved_mask(&request, mask)?;
    check(
        receipt.novel_tokens.is_empty() && receipt.literal_tokens.len() == 1 && receipt.literal_tokens[0].raw() == 5,
        "unexpected cue tokens",
    )?;
    emit_bound_player_speech(&mut bindings, &mut receipt, address, mask, |tokens| {
        runtime.emit_player_tokens(address, position, tokens)
    })?;
    Ok(())
}

fn sample(arm: &str, output: &Path) -> Result<()> {
    let ticks = number(TICKS, 512)?;
    check(ticks > 0, "speech sample needs a positive tick count")?;
    let scratch = TemporaryDirectory::new()?;
    let work = scratch.path().join("work");
    // The ordinary loader checks the receipt, save and assets and restores
    // them into a fresh archive and asset root. No checkpoint is published
    // over the source. The cue always uses a new, awake founding population.
    let source = env::var_os(SNAPSHOT);
    let (mut runtime, mut observations) = match source.as_deref() {
        Some(path) if arm != "cue" => resume(Path::new(path), &work, u64::MAX, Protocol::Ordinary)?,
        _ => create(number(SEED, 21_419)?, &work)?,
    };
    validate_runtime(&runtime)?;
    let start = observations.tick;
    let initial = runtime.world().canonical_signature_digest()?;
    let mut trace = (arm != "baseline").then(|| Trace::new(&runtime)).transpose()?;
    if arm == "cue" {
        player_cue(&mut runtime)?;
    }

    // GPU durations are external inputs to the production throttle. Keep the
    // untouched run's actual inputs, in dispatch order, for same-adapter
    // replay only. No work decisions, logits or actions are fed back.
    let pressure = output.with_file_name("pressure.jsonl");
    let mut capture = (arm == "baseline").then(|| fs::File::create_new(&pressure).map(BufWriter::new)).transpose()?;
    let mut replay = if arm == "observed" {
        Some(
            serde_json::Deserializer::from_reader(BufReader::new(fs::File::open(&pressure)?))
                .into_iter::<Vec<GpuPressureSample>>(),
        )
    } else {
        None
    };
    let mut digest = blake3::Hasher::new();
    let mut receipts = 0_u64;
    for _ in 0..ticks {
        if observations.extinct() {
            break;
        }
        if let Some(replay) = &mut replay {
            let samples = replay.next().ok_or("baseline stopped early")??;
            if !samples.is_empty() {
                runtime.install_recorded_pressure_replay(samples)?;
            }
        }
        let input = trace.as_mut().map(|t| t.before(&runtime)).transpose()?;
        advance(&mut runtime, &mut observations, Protocol::Ordinary)?;
        check(runtime.recorded_pressure_replay_remaining() == 0, "unconsumed dispatch samples")?;
        let decisions = runtime.last_throttle_decisions();
        if let Some(file) = &mut capture {
            serde_json::to_writer(&mut *file, &decisions.iter().map(|d| d.pressure).collect::<Vec<_>>())?;
            file.write_all(b"\n")?;
        }
        let committed = runtime.last_gpu_authority_receipts();
        digest.update(&observations.tick.to_le_bytes());
        digest.update(&(committed.len() as u64).to_le_bytes());
        for decision in decisions {
            for word in decision.pressure.sample_digest {
                digest.update(&word.to_le_bytes());
            }
        }
        for receipt in committed {
            for word in receipt.receipt_digest() {
                digest.update(&word.to_le_bytes());
            }
        }
        receipts += committed.len() as u64;
        if let (Some(trace), Some(input)) = (&mut trace, input) {
            trace.after(&runtime, input)?;
        }
    }
    if let Some(file) = &mut capture {
        file.flush()?;
    }
    check(replay.is_none_or(|mut samples| samples.next().is_none()), "extra baseline ticks")?;
    let proof = json!({
        "seed": observations.seed, "start_tick": start, "end_tick": observations.tick,
        "initial_world": initial, "final_world": runtime.world().canonical_signature_digest()?,
        "activity_policy": runtime.activity_policy_digest(), "profile": runtime.runtime_profile_digest()?,
        "authority_receipts": receipts, "pressure_and_authority_blake3": digest.finalize().to_hex().to_string(),
    });
    let report = json!({
        "proof": proof, "hardware": runtime.hardware_receipt(),
        "pressure_source": if arm == "observed" { "baseline_replay" } else { "live" },
        "speech": trace.map(|trace| trace.report(receipts)),
    });
    drain(&mut runtime)?;
    write_json(output, &report)
}

// GPU generations are process-local. Start each arm from the same clean
// hardware state and check its artifact even if libtest matched zero tests.
fn child(dir: &Path, arm: &str, seed: u64) -> Result<Value> {
    let output = dir.join(format!("{arm}.json"));
    let mut command = Command::new(env::current_exe()?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let run = command
        .args(["--ignored", "--exact", CASE, "--test-threads=1", "--nocapture"])
        .env(CHILD, arm)
        .env(SEED, seed.to_string())
        .env("QUALIA_SPEECH_CHILD_OUTPUT", &output)
        .output()?;
    if !run.status.success() || !output.is_file() {
        return Err(format!("speech arm {arm} failed: {run:?}").into());
    }
    Ok(serde_json::from_slice(&fs::read(output)?)?)
}

#[test]
#[ignore = "ordinary physical GPU New Game or exact snapshot, with independent baseline and cue control"]
fn r86_voluntary_speech() -> Result<()> {
    if let Ok(arm) = env::var(CHILD) {
        check(matches!(arm.as_str(), "baseline" | "observed" | "cue"), "invalid arm")?;
        return sample(&arm, Path::new(&env::var_os("QUALIA_SPEECH_CHILD_OUTPUT").ok_or("missing child file")?));
    }
    let scratch = TemporaryDirectory::new()?;
    let baseline = child(scratch.path(), "baseline", number(SEED, 21_419)?)?;
    let seed = baseline["proof"]["seed"].as_u64().ok_or("missing seed")?;
    let observed = child(scratch.path(), "observed", seed)?;
    let cue = child(scratch.path(), "cue", seed)?;
    let neutral = baseline["proof"] == observed["proof"] && baseline["hardware"] == observed["hardware"];
    let valid = observed["speech"]["consistent"] == true && cue["speech"]["consistent"] == true;
    let control = cue["speech"]["player_tokens_heard"] == 1
        && cue["speech"]["by_life"]["1"]["player_tokens_heard"] == 1
        && observed["speech"]["player_tokens_heard"] == 0;
    let report = json!({
        "schema": "qualia.voluntary_speech.v1", "germline": crate::CERTIFIED_N2048_CANDIDATE_ID,
        "snapshot": env::var_os(SNAPSHOT).map(std::path::PathBuf::from), "ticks_requested": number(TICKS, 512)?,
        "baseline": baseline, "observed": observed, "fresh_player_cue": cue, "cue_text": CUE,
        "neutral": neutral, "recording_consistent": valid, "player_hearing_control": control,
        "vocalized_with_player_prompt": cue["speech"]["executed_with_player_prompt"] == 1,
    });
    if let Some(path) = env::var_os(REPORT) {
        write_json(Path::new(&path), &report)?;
    } else {
        println!("{report}");
    }
    check(neutral, "observed trajectory differs from the independent baseline")?;
    check(valid, "speech observations disagree with committed evidence")?;
    check(control, "the ordinary directed cue did not reach its listener exactly once")
}

//! Compare live cognition across more than one recall and topology refresh.
//! The first resumed tick uses the saved GPU pressure. Thereafter the child
//! consumes only the parent's measured pressure inputs, never its decisions.
use super::*;
use crate::world_epoch::{advance, create, validate_runtime};
use alife_core::GpuPressureSample;
use std::{env, process::Command};

const CHILD: &str = "QUALIA_TEST_CONTINUATION_DIR";
const CASE: &str = "world_epoch::snapshot::restart::r86_replays_across_refreshes_in_a_new_process";

// Preserve every bit of the native relationship. A JSON Value widens
// f32 to f64, then parsing the child's decimal can move that f64 by one
// unit even if the simulated f32 was identical in both processes.
fn relationship_bits(entry: alife_world::headless::PeerScentFamiliarity) -> (u32, u64, u32) {
    let alife_world::headless::PeerScentFamiliarity { familiarity, last_interaction_tick, encounters } = entry;
    (familiarity.to_bits(), last_interaction_tick.raw(), encounters)
}

#[test]
fn relationship_comparison_preserves_every_bit_after_transport() -> Result<()> {
    let entry = alife_world::headless::PeerScentFamiliarity {
        familiarity: f32::from_bits(0x3db9_fd05),
        last_interaction_tick: alife_core::Tick(31),
        encounters: 31,
    };
    let original = json!(relationship_bits(entry));
    let decoded: Value = serde_json::from_slice(&serde_json::to_vec(&original)?)?;
    assert_eq!(original, decoded);
    for changed in [
        alife_world::headless::PeerScentFamiliarity { familiarity: f32::from_bits(0x3db9_fd06), ..entry },
        alife_world::headless::PeerScentFamiliarity { last_interaction_tick: alife_core::Tick(30), ..entry },
        alife_world::headless::PeerScentFamiliarity { encounters: 30, ..entry },
    ] {
        assert_ne!(decoded, json!(relationship_bits(changed)));
    }
    Ok(())
}

fn observe(runtime: &mut GpuLiveBrainRuntime) -> Result<Value> {
    let before = runtime.world().tick();
    let mut last_log = std::time::Instant::now();
    let rows = loop {
        use crate::{GpuLiveNoProgressReason, GpuLiveTickOutcome};
        match runtime.tick_outcome()? {
            GpuLiveTickOutcome::Progressed(rows) => break rows,
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending) => {
                assert_eq!(runtime.world().tick(), before);
                crate::world_epoch::wait_for_publication(&mut last_log, runtime)?;
            }
            GpuLiveTickOutcome::NoProgress(reason) => return Err(format!("replay stopped: {reason:?}").into()),
        }
    };
    assert_eq!(runtime.world().tick().raw(), before.raw() + 1);
    validate_runtime(runtime)?;
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| r.patch_sealed));
    let authority: Vec<_> = runtime.last_gpu_authority_receipts().iter().map(|r| r.receipt_digest()).collect();
    let updates: Vec<_> = runtime
        .last_learning_receipts()
        .iter()
        .map(|r| (r.fast_weights_changed, r.max_abs_delta.to_bits(), r.output_fast_generation))
        .collect();
    assert_eq!(authority.len(), 4);
    assert_eq!(updates.len(), 4);
    // A fresh process can choose the same action while learning different
    // relationships. Count each resident's actual updates on the tick they
    // occur, without the process-local cumulative sealed-patch counter.
    let timing: Vec<_> =
        rows.iter().map(|r| (r.organism_id, r.memory_updates, r.topology_updates, r.learning_updates)).collect();
    let world = runtime.world();
    let mut residents = world.organism_registry().iter().collect::<Vec<_>>();
    residents.sort_by_key(|r| r.organism_id().raw());
    let mut biology = Vec::new();
    let mut familiarity = Vec::new();
    for resident in &residents {
        let id = resident.organism_id();
        // Include brain content, memory work and each physical subsystem. The
        // original discrepancy left actions intact but changed these records.
        assert_eq!(resident.cognitive_energy_debit(), 0.);
        biology.push((
            id,
            resident.biochemistry(),
            resident.state_graph(),
            resident.cognitive_work(),
            resident.embodiment(),
            resident.sleep_seal(),
            resident.lifecycle(),
        ));
        for other in &residents {
            let peer = other.organism_id();
            familiarity.push((id, peer, world.peer_scent_familiarity(id, peer).map(relationship_bits)));
        }
    }
    Ok(json!({
        "timing": timing,
        "biology": blake3::hash(&serde_json::to_vec(&biology)?).to_hex().to_string(),
        "familiarity": familiarity,
        "tick": runtime.world().tick().raw(),
        "world": runtime.world().canonical_signature_digest()?.words,
        "context": runtime.last_cognitive_context_digests(),
        "authority": authority,
        "learning": updates,
    }))
}

// Compare validated residents including their content-addressed banks.
// The pending hardware duration has not yet affected cognition. Its derived
// checksum is the only other field that may vary between identical captures.
fn resident_digest(mut view: Value) -> Result<String> {
    let replay = view
        .pointer_mut("/gpu_brain/throttle_replay")
        .and_then(Value::as_object_mut)
        .ok_or("missing exact pressure")?;
    replay.remove("next_completed_gpu_time_ns").ok_or("missing next duration")?;
    replay.remove("sequence_digest").ok_or("missing sequence digest")?;
    Ok(blake3::hash(&serde_json::to_vec(&view)?).to_hex().to_string())
}

pub(super) fn exact_brains(runtime: &mut GpuLiveBrainRuntime, assets: &Path) -> Result<Vec<(u64, String)>> {
    let save = runtime.capture_portable_checkpoint()?;
    save.validate_with_asset_root(assets)?;
    let mut result = Vec::new();
    for creature in &save.creatures {
        result.push((creature.organism_id.raw(), resident_digest(serde_json::to_value(creature)?)?));
    }
    result.sort_unstable_by_key(|(id, _)| *id);
    let living: BTreeSet<_> = runtime.world().organism_registry().iter().map(|r| r.organism_id().raw()).collect();
    check(result.iter().map(|(id, _)| *id).eq(living), "checkpoint does not cover exactly the living residents")?;
    Ok(result)
}

#[test]
fn resident_comparison_excludes_only_the_pending_duration_and_its_checksum() -> Result<()> {
    let mut state = json!({"gpu_brain":{"throttle_replay":{
        "next_completed_gpu_time_ns":100, "sequence_digest":[1], "sequence_cursor":7
    }, "bank":"one"}});
    let original = resident_digest(state.clone())?;
    state["gpu_brain"]["throttle_replay"]["next_completed_gpu_time_ns"] = json!(200);
    state["gpu_brain"]["throttle_replay"]["sequence_digest"] = json!([2]);
    assert_eq!(original, resident_digest(state.clone())?);
    state["gpu_brain"]["throttle_replay"]["sequence_cursor"] = json!(8);
    assert_ne!(original, resident_digest(state.clone())?);
    state["gpu_brain"]["throttle_replay"]["sequence_cursor"] = json!(7);
    state["gpu_brain"]["bank"] = json!("two");
    assert_ne!(original, resident_digest(state)?);
    assert!(resident_digest(json!({"gpu_brain":{"throttle_replay":{}}})).is_err());
    Ok(())
}

fn replay(dir: &Path, cut_tick: u64, steps: usize) -> Result<()> {
    let source = dir.join("source");
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(source.join("cut.json"), &source)?;
    let dest = dir.join("reloaded");
    let mut runtime = restore_runtime(&loaded.save, &source, &dest)?;
    assert_eq!(runtime.world().tick().raw(), cut_tick);
    let inputs: Vec<Vec<GpuPressureSample>> = serde_json::from_slice(&fs::read(dir.join("pressure.json"))?)?;
    assert_eq!(inputs.len(), steps - 1);
    let mut actual = vec![observe(&mut runtime)?];
    for samples in inputs {
        assert_eq!(samples.len(), 4);
        runtime.install_recorded_pressure_replay(samples)?;
        actual.push(observe(&mut runtime)?);
        assert_eq!(runtime.recorded_pressure_replay_remaining(), 0);
    }
    let brains = exact_brains(&mut runtime, &dest)?;
    assert_eq!(brains.len(), 4);
    drain(&mut runtime)?;
    write_json(&dir.join("observed.json"), &json!({"ticks":actual, "brains":brains}))
}

#[test]
#[ignore = "requires a production Vulkan GPU and a second test process"]
fn r86_replays_across_refreshes_in_a_new_process() -> Result<()> {
    compare_continuation(CASE, 240910, 13, 24)
}

#[test]
#[ignore = "requires a production Vulkan GPU and a second test process"]
fn r86_replays_relationship_timing_and_biology_after_2048_ticks() -> Result<()> {
    compare_continuation(
        "world_epoch::snapshot::restart::r86_replays_relationship_timing_and_biology_after_2048_ticks",
        21419,
        2048,
        128,
    )
}

fn compare_continuation(case: &str, seed: u64, cut_tick: u64, steps: usize) -> Result<()> {
    if let Some(dir) = env::var_os(CHILD) {
        return replay(Path::new(&dir), cut_tick, steps);
    }
    let scratch = alife_storage::TemporaryDirectory::new()?;
    let dir = scratch.path();
    let source = dir.join("source");
    let (mut runtime, mut observations) = create(seed, &source)?;
    for _ in 0..cut_tick {
        advance(&mut runtime, &mut observations, Protocol::Ordinary)?;
    }
    let cut = runtime.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(source.join("cut.json"), &source, &cut)?;
    let mut expected = Vec::new();
    let mut inputs = Vec::new();
    for step in 0..steps {
        expected.push(observe(&mut runtime)?);
        if step != 0 {
            inputs.push(runtime.last_throttle_decisions().iter().map(|d| d.pressure).collect::<Vec<_>>());
        }
    }
    let brains = exact_brains(&mut runtime, &source)?;
    assert_eq!(brains.len(), 4);
    drain(&mut runtime)?;
    drop(runtime);
    write_json(&dir.join("pressure.json"), &inputs)?;
    let status = Command::new(env::current_exe()?)
        .args(["--ignored", "--exact", case, "--nocapture", "--test-threads=1"])
        .env(CHILD, dir)
        .status()?;
    assert!(status.success(), "fresh GPU process failed: {status}");
    let result: Value = serde_json::from_slice(&fs::read(dir.join("observed.json"))?)?;
    let actual = result["ticks"].as_array().ok_or("missing child ticks")?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in expected.iter().zip(actual) {
        assert_eq!(a, b, "uninterrupted and fresh-process states differ at tick {}", a["tick"]);
    }
    assert_eq!(json!(brains), result["brains"], "exact resident states changed after replay");
    let digest = blake3::hash(&serde_json::to_vec(&expected)?);
    eprintln!("Compared {steps} ticks after {cut_tick} on seed {seed}, including timing, biology, familiarity and final brains. Trace {digest}");
    Ok(())
}

//! Opt-in public Island trial for a promoted breed and its certified control.
//! Shares telemetry and grading with the canonical cohort evaluator.
use super::*;
use crate::founder_promotion::matched::Subject;
use serde_json::{json, Value};

pub fn measure(
    parent: &Path,
    candidate: Option<&Path>,
    seed: u64,
    ticks: u64,
) -> Result<Value, Box<dyn std::error::Error>> {
    if !matches!(seed, 21419 | 53047) || !matches!(ticks, 2 | 18_000) {
        return Err("Expected a public Island seed and either a two-tick smoke or the full horizon".into());
    }
    let mut subject = Subject::open(parent, candidate)?;
    let mut cfg = GenerationalSurvivorConfig::new(subject.path.clone());
    cfg.seed = seed;
    cfg.ticks = ticks;
    cfg.natural_supplies = true;
    cfg.mutations_disabled = true;
    let started = Instant::now();
    let scratch = alife_storage::TemporaryDirectory::new()?;
    let (target, founders) = subject.island(&cfg, scratch.path())?;
    let mut runtime = target.runtime;
    runtime.disable_semantic_prior();
    let hardware = serde_json::to_value(runtime.live_hardware_receipt())?;
    let world = runtime.world();
    let layout: Vec<_> = world.object_snapshots().into_iter().map(|o| (o.id, o.kind, o.position, o.body_yaw)).collect();
    let opening = blake3::hash(&serde_json::to_vec(&layout)?).to_hex().to_string();
    let mut tracker = CohortTracker::new(world);
    // A promoted descendant retains both biological parent genome IDs. Its
    // generation in this trial starts at one, just like the genetic control.
    if tracker.organisms.len() != 4 {
        return Err("Expected exactly four initial subjects".into());
    }
    for life in tracker.organisms.values_mut() {
        life.generation = 1;
    }
    for generation in tracker.genome_generations.values_mut() {
        *generation = 1;
    }

    let mut executed = 0u64;
    while executed < ticks {
        tracker.provision_island(runtime.world_mut(), cfg.natural_supplies)?;
        let deadline = Instant::now() + Duration::from_secs(60);
        let summaries = loop {
            match runtime.survivor_tick_outcome()? {
                GpuLiveTickOutcome::Progressed(rows) => break rows,
                GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)
                    if Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(1))
                }
                GpuLiveTickOutcome::NoProgress(reason) => {
                    return Err(format!("No progress at tick {executed}: {reason:?}").into())
                }
            }
        };
        executed += 1;
        tracker.observe_tick(runtime.world(), &summaries);
        tracker.observe_retirements(|id| runtime.foundation_terminal_biology(id));
        if tracker.is_extinct() || !tracker.runtime_errors.is_empty() {
            break;
        }
    }
    runtime.world().validate_organism_bindings()?;
    let report =
        tracker.finalize(&cfg, &subject.loaded, runtime.world(), hardware, executed, started.elapsed().as_secs_f64());
    subject.check_files()?;
    Ok(json!({"schema":"qualia.breed.island.v1","subjects":founders,"opening_blake3":opening,"report":report}))
}

//! Run with --ignored --nocapture and ALIFE_LOCOMOTION_TRACE set to a new output directory.
use super::*;
use alife_world::HeadlessActionIds as Id;
use serde_json::{json, Value};
use std::{cell::RefCell, io::Write};

#[cfg(all(feature = "world-epoch", feature = "gpu-tests"))]
mod native;

// Mirrors choice_margin_gap and tied_choice_precedes in closed_loop_decode.
// A tie among blocked leaders can still leave a gap to a clear alternative.
fn choice_gap(scores: impl Iterator<Item = (f32, f32)>) -> f32 {
    let (mut best, mut second, mut clear) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (score, support) in scores {
        if score > best {
            second = best;
            best = score;
        } else {
            second = second.max(score);
        }
        if support == 0.0 {
            clear = clear.max(score);
        }
    }
    if !second.is_finite() {
        0.0
    } else if best == second && clear.is_finite() {
        best - clear
    } else {
        best - second
    }
}

fn precedes((score, support, index): (f32, f32, u16), (other, p, i): (f32, f32, u16)) -> bool {
    score > other || (score == other && (support < p || (support == p && index < i)))
}

#[test]
fn blocked_ties_follow_the_decoder() {
    assert_eq!(choice_gap([(4., 1.), (4., 0.75), (1., 0.)].into_iter()), 3.);
    assert_eq!(choice_gap([(4., 1.), (4., 0.75)].into_iter()), 0.);
    assert_eq!(choice_gap([(4., 1.), (3., 0.75), (1., 0.)].into_iter()), 1.);
    assert!(precedes((3., 0., 7), (3., 0.5, 1)));
    assert!(precedes((3., 0.5, 1), (3., 0.5, 7)));
}

thread_local! {
    static ROWS: RefCell<Option<Vec<(WorldEntityId, Value)>>> = const { RefCell::new(None) };
}

pub(super) fn enabled() -> bool {
    ROWS.with_borrow(Option::is_some)
}

pub(super) fn infer(
    runtime: &mut GpuLiveBrainRuntime,
    batch: &[InferenceRow],
    memory_batch: &GpuClosedLoopMemoryBatchInput<'_>,
    inputs: Option<Vec<GpuClosedLoopMemoryTickInput<'_>>>,
) -> Result<Vec<GpuClosedLoopTick>, GameAppShellError> {
    #[cfg(all(feature = "world-epoch", feature = "gpu-tests"))]
    if let Some(detailed) = native::mode() {
        return native::infer(runtime, batch, memory_batch, detailed);
    }
    let Some(inputs) = inputs else {
        return runtime.backend.tick_memory_batch(memory_batch).map_err(|e| {
            GameAppShellError::InvalidProductionFrontend { message: format!("neural execution failed: {e}") }
        });
    };
    let mut ticks = Vec::with_capacity(inputs.len());
    for chunk in inputs.chunks(8) {
        let memory = GpuClosedLoopMemoryBatchInput::try_new(chunk.to_vec())?;
        ticks.extend(runtime.backend.tick_memory_batch_with_selector_diagnostics(&memory, &[0]).map_err(|e| {
            GameAppShellError::InvalidProductionFrontend { message: format!("locomotion trace failed: {e}") }
        })?);
    }
    let world = &runtime.world;
    for ((prepared, _), tick) in batch.iter().zip(&ticks) {
        let frame = &prepared.frame;
        let agent = world.entity(prepared.world_entity_id).unwrap();
        let diag = tick.selector_diagnostic.as_ref().unwrap();
        assert_eq!(diag.frame_digest, frame.frame_digest());
        let mut moves: Vec<_> = diag
            .candidates
            .iter()
            .filter_map(|c| {
                let i = c.candidate_index as usize;
                if frame.candidates()[i].kind != alife_core::ActionKind::Move {
                    return None;
                }
                let raw = c.final_logit?;
                let score = diag.adaptive_exploration.as_ref().map_or(raw, |e| e.score(c, raw));
                let support =
                    diag.adaptive_exploration.as_ref().and_then(|e| e.blockage_support.get(i)).copied().unwrap_or(0.);
                Some((c, raw, score, support))
            })
            .collect();
        moves.sort_by(|a, b| b.2.total_cmp(&a.2));
        let gap = choice_gap(moves.iter().map(|m| (m.2, m.3)));
        let mut candidates = Vec::with_capacity(moves.len());
        let mut best = None;
        for (c, raw, score, p) in moves {
            let final_score = score - 2. * p * gap;
            let i = c.candidate_index;
            if best.is_none_or(|prior| precedes((final_score, p, i), prior)) {
                best = Some((final_score, p, i));
            }
            let point = c.target.position.or_else(|| world.entity(c.target.entity?).map(|o| o.position));
            let bearing = match c.action_id {
                Id::STEP_FORWARD => Some(agent.body_yaw),
                Id::NO_LOCOMOTION | Id::TURN_LEFT | Id::TURN_RIGHT => None,
                _ => point.map(|v| {
                    let sign = if c.action_id == Id::FLEE { -1. } else { 1. };
                    ((v.z - agent.position.z) * sign).atan2((v.x - agent.position.x) * sign)
                }),
            };
            candidates.push(json!({
                "index": i, "action": c.action_id.raw(), "entity": c.target.entity.map(|id| id.raw()),
                "point": point, "bearing": bearing, "raw": raw, "exploration": score - raw,
                "support": p, "score": final_score,
                "identity": diag.adaptive_exploration.as_ref().map(|e| e.candidate_identities[i as usize].digest)
            }));
        }
        let winner = tick.factorized_motor_candidates[0].checked_sub(1).expect("locomotion slot");
        // A global Move can replace the local winner in the final joint bundle.
        if winner != tick.selection.candidate_index {
            assert_eq!(best.map(|(_, _, i)| i), Some(winner), "{candidates:?}");
        }
        let d = frame.homeostasis().drives;
        let row = json!({
            "tick": frame.tick().raw(), "id": frame.organism_id().raw(), "winner": winner, "global": tick.selection.candidate_index,
            "admitted": candidates, "yaw": agent.body_yaw, "position": agent.position, "fear": d.fear, "pain": d.pain,
            "held": world.player_held_object() == Some(agent.id), "carrying": world.object_snapshots().iter().any(|o| o.carried_by == agent.organism_id)
        });
        ROWS.with_borrow_mut(|rows| rows.as_mut().unwrap().push((agent.id, row)));
    }
    Ok(ticks)
}

#[test]
#[ignore = "opt-in physical GPU locomotion trace"]
fn trace_locomotion() {
    let root = PathBuf::from(std::env::var_os("ALIFE_LOCOMOTION_TRACE").unwrap());
    std::fs::create_dir(&root).unwrap();
    let count = std::env::var("ALIFE_TRACE_TICKS").map_or(120, |v| v.parse().unwrap());
    let run = |name: &str, mut runtime: GpuLiveBrainRuntime| {
        let mut out = std::io::BufWriter::new(std::fs::File::create(root.join(format!("{name}.jsonl"))).unwrap());
        for _ in 0..count {
            ROWS.set(Some(Vec::new()));
            let summaries = runtime.tick().unwrap();
            for (id, mut row) in ROWS.take().unwrap() {
                let agent = runtime.world.entity(id).unwrap();
                let exec = summaries
                    .iter()
                    .find(|s| Some(s.organism_id) == agent.organism_id)
                    .unwrap()
                    .motor_execution
                    .as_ref()
                    .unwrap();
                row["after"] = json!(agent.position);
                row["dx"] = json!(f64::from(agent.position.x) - row["position"]["x"].as_f64().unwrap());
                row["dz"] = json!(f64::from(agent.position.z) - row["position"]["z"].as_f64().unwrap());
                row["yaw_after"] = json!(agent.body_yaw);
                row["voluntary"] =
                    json!(exec.channel_receipts.iter().map(|c| c.physical.displacement).collect::<Vec<_>>());
                writeln!(out, "{row}").unwrap();
            }
        }
    };
    if let Ok(save) = std::env::var("ALIFE_TRACE_SAVE") {
        let (manifest, loaded) =
            GpuDurableSaveManifest::open_loaded(save, std::env::var("ALIFE_TRACE_ASSETS").unwrap()).unwrap();
        let backend =
            GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap();
        let (seed, tier) = (loaded.save.deterministic_seed, loaded.save.config.brain_class);
        run("replay", GpuLiveBrainRuntime::restore_loaded_save(backend, manifest, loaded, seed, tier).unwrap());
        return;
    }
    for (tier, founder) in [
        (BrainScaleTier::Nano512, crate::NewGameFounderSelection::BuiltinNano512),
        (BrainScaleTier::Standard2048, crate::NewGameFounderSelection::BuiltinStandard2048),
    ] {
        let seed = 240825;
        let mut config = RuntimeConfig::deterministic_default(seed, tier);
        config.features.gpu_backend_enabled = true;
        let name = format!("{tier:?}");
        let asset_root = root.join(&name);
        std::fs::create_dir(&asset_root).unwrap();
        let launch = crate::create_canonical_new_game_runtime_with_founder(
            crate::CanonicalNewGameLaunchRequest {
                world_seed: seed,
                population: 6,
                disable_age_death: false,
                save_path: asset_root.join("initial.json"),
                asset_root,
                config,
                assets: AssetManifest::empty(),
            },
            founder,
        )
        .unwrap();
        run(&name, launch.runtime);
    }
}

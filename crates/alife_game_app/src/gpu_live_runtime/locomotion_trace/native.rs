//! Test-only observation of the single, unmodified gameplay batch. No per-row
//! second dispatch, replayed action, or query into a different memory bank.
use super::{
    choice_gap, precedes, GameAppShellError, GpuClosedLoopMemoryBatchInput, GpuClosedLoopTick, GpuLiveBrainRuntime, Id,
    InferenceRow,
};
use alife_core::{ActionKind, PerceptionFrame};
use alife_gpu_backend::{
    GpuRuntimeSelectorDiagnosticEnableFailure, GpuRuntimeSelectorDiagnosticError,
    GpuRuntimeSelectorDiagnosticFailureClass, GpuSelectorDiagnosticReceipt,
};
use serde_json::{json, Value};
use std::{cell::RefCell, collections::BTreeMap};

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

#[derive(Default)]
pub(crate) struct Capture {
    detailed: bool,
    environment: bool,
    pub(crate) rows: BTreeMap<u64, Value>,
    pub(crate) capacity_failure: Option<Value>,
}

pub(super) fn mode() -> Option<bool> {
    CAPTURE.with_borrow(|c| c.as_ref().map(|c| c.detailed))
}

impl GpuLiveBrainRuntime {
    pub(crate) fn capture_step_choices<T>(&mut self, detailed: bool, run: impl FnOnce(&mut Self) -> T) -> (T, Capture) {
        assert!(mode().is_none());
        CAPTURE.set(Some(Capture { detailed, ..Capture::default() }));
        let result = run(self);
        (result, CAPTURE.take().unwrap())
    }

    // Observe a single production dispatch with readback of pre- and post-context
    // candidate scores. This is used only by the ignored environmental trial.
    pub(crate) fn capture_environment_choices<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> (T, Capture) {
        self.capture_step_choices(true, |rt| {
            CAPTURE.with_borrow_mut(|c| c.as_mut().unwrap().environment = true);
            run(rt)
        })
    }
}

// Reconstruct scores for the global choice and movement slot separately.
// Return the GPU's actual winner even if the host arithmetic disagrees or the
// global choice supersedes a slot. Never present that difference as a margin.
fn ranking(diag: &GpuSelectorDiagnosticReceipt, frame: &PerceptionFrame, moves: bool, winner: Option<u16>) -> Value {
    let mut rows = Vec::new();
    for c in &diag.candidates {
        let i = usize::from(c.candidate_index);
        if moves && frame.candidates()[i].kind != ActionKind::Move {
            continue;
        }
        let Some(logit) = c.final_logit else { continue };
        let exploration = diag.adaptive_exploration.as_ref();
        let base = exploration.map_or(logit, |e| e.score(c, logit));
        let p = exploration.and_then(|e| e.blockage_support.get(i)).copied().unwrap_or(0.);
        rows.push((base, p, c.candidate_index));
    }
    let gap = choice_gap(rows.iter().map(|&(base, p, _)| (base, p)));
    for (score, p, _) in &mut rows {
        *score -= 2. * *p * gap;
    }
    rows.sort_by(|&a, &b| {
        if precedes(a, b) {
            std::cmp::Ordering::Less
        } else if precedes(b, a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    let best = rows.first().map(|r| r.2);
    let margin = rows.get(1).filter(|_| winner == best).map(|runner| rows[0].0 - runner.0);
    let candidates: Vec<_> = rows
        .iter()
        .filter_map(|&(score, p, i)| {
            let c = &diag.candidates[usize::from(i)];
            // Include all moves, both body turns and the best two global alternatives.
            if !moves
                && !matches!(c.action_id, Id::TURN_LEFT | Id::TURN_RIGHT | Id::STEP_FORWARD)
                && !rows.iter().take(2).any(|r| r.2 == i)
                && Some(i) != winner
            {
                return None;
            }
            Some(json!({"i":i, "action":c.action_id.raw(), "target":c.target.entity.map(|id| id.raw()),
            "logit":c.final_logit, "memory_delta":c.memory_context_delta,
            "support":p, "adjusted":score}))
        })
        .collect();
    json!({"winner":winner, "reconstructed_best":best, "winning_margin":margin,
           "pre_penalty_gap":gap, "admitted":rows.len(), "scores":candidates})
}

#[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
fn terrain_request(frame: &PerceptionFrame, probe: &Value) -> Option<alife_gpu_backend::GpuSelectorMemoryRequest> {
    let candidate_index = u16::try_from(probe.get("candidate_index")?.as_u64()?).ok()?;
    let candidate = frame.candidates().get(usize::from(candidate_index))?;
    if candidate.candidate_index != candidate_index || candidate.action_id != Id::STEP_FORWARD {
        return None;
    }
    let request = alife_gpu_backend::GpuSelectorMemoryRequest {
        frame_digest: frame.frame_digest(),
        candidate_index,
        weighted_family_before: serde_json::from_value(probe.get("weighted_family_before")?.clone()).ok()?,
        weighted_family_after: serde_json::from_value(probe.get("weighted_family_after")?.clone()).ok()?,
    };
    let eligible = probe.get("eligible")?.as_bool()?;
    let changed = probe.get("input_changed")?.as_bool()?;
    if changed != (request.weighted_family_before != request.weighted_family_after) || (changed && !eligible) {
        return None;
    }
    Some(request)
}

// Keep all candidates, including invalid ones. Exploration is reconstructed
// from the same selector receipt. Neither score is fed back into selection.
// The observed motor bundle is authoritative even when host ranking disagrees.
fn environment_scores(d: &GpuSelectorDiagnosticReceipt, frame: &PerceptionFrame, tick: &GpuClosedLoopTick) -> Value {
    assert_eq!(frame.candidates().len(), d.candidates.len());
    let scores: Vec<_> = d
        .candidates
        .iter()
        .zip(frame.candidates())
        .enumerate()
        .map(|(i, (c, offer))| {
            assert_eq!(usize::from(c.candidate_index), i);
            assert_eq!(c.action_id, offer.action_id);
            assert_eq!(c.target.entity, offer.target.entity);
            let e = d.adaptive_exploration.as_ref();
            let score = |v| e.map_or(v, |exploration| exploration.score(c, v));
            let p = e.and_then(|x| x.blockage_support.get(i)).copied().unwrap_or(0.0);
            // Preserve f32 exactly so ties and sub-ULP margins are reproducible.
            json!([
                i,
                c.action_id.raw(),
                c.target.entity.map(|id| id.raw()),
                format!("{:?}", offer.kind),
                c.pre_context_logit.map(f32::to_bits),
                c.final_logit.map(f32::to_bits),
                c.pre_context_logit.map(score).map(f32::to_bits),
                c.final_logit.map(score).map(f32::to_bits),
                p.to_bits()
            ])
        })
        .collect();
    json!({"tick":frame.tick().raw(),"id":frame.organism_id().raw(),"frame":d.frame_digest,
        "generation":d.dispatch_generation,"phenotype":d.phenotype_hash,"global":d.chosen_candidate_index,
        "slots":tick.factorized_motor_candidates.map(|i| i.checked_sub(1)),"scores":scores})
}

pub(super) fn infer(
    runtime: &mut GpuLiveBrainRuntime,
    batch: &[InferenceRow],
    memory_batch: &GpuClosedLoopMemoryBatchInput<'_>,
    detailed: bool,
) -> Result<Vec<GpuClosedLoopTick>, GameAppShellError> {
    #[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
    let mut terrain =
        batch.iter().map(|(row, _)| (row.memory_recall.terrain_recall_probe(), Value::Null)).collect::<Vec<_>>();
    let ticks =
        if detailed {
            let logits_only = CAPTURE.with_borrow(|c| c.as_ref().unwrap().environment);
            #[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
            let result = {
                let requests =
                    batch.iter().zip(&terrain).map(|((row, _), (host, _))| terrain_request(&row.frame, host)).collect();
                let captured = if logits_only {
                    runtime.backend.tick_memory_batch_with_selector_logits(memory_batch, Some(requests))
                } else {
                    runtime.backend.tick_memory_batch_with_selector_memory_probe(memory_batch, &[0], requests)
                };
                captured.map(|(ticks, probes)| {
                    for ((host, gpu), probe) in terrain.iter_mut().zip(probes) {
                        if let Some(probe) = probe {
                            *gpu = json!(probe);
                            // A valid readback on a control frame is useful for
                            // replay parity, but is not a treatment exposure.
                            (*gpu)["exposed"] = json!(probe
                                .after_matches_gpu
                                .then(|| host["eligible"] == true && host["input_changed"] == true));
                        }
                    }
                    ticks
                })
            };
            #[cfg(any(not(feature = "terrain-blockage-recall"), feature = "bevy-app"))]
            let result = if logits_only {
                runtime.backend.tick_memory_batch_with_selector_logits(memory_batch, None).map(|(ticks, _)| ticks)
            } else {
                runtime.backend.tick_memory_batch_with_selector_diagnostics(memory_batch, &[0])
            };
            result.map_err(|e| {
                let capacity = GpuRuntimeSelectorDiagnosticFailureClass::CapacityExceeded;
                let unavailable = match &e {
                    GpuRuntimeSelectorDiagnosticError::Enable(GpuRuntimeSelectorDiagnosticEnableFailure::Receipt(
                        r,
                    )) if r.class == capacity => Some(json!(r)),
                    GpuRuntimeSelectorDiagnosticError::LaterStage(r) if r.class == capacity => Some(json!(r)),
                    _ => None,
                };
                if let Some(receipt) = unavailable {
                    CAPTURE.with_borrow_mut(|c| {
                        c.as_mut().unwrap().capacity_failure = Some(receipt);
                    });
                }
                GameAppShellError::InvalidProductionFrontend { message: format!("native selector trace: {e}") }
            })?
        } else {
            runtime.backend.tick_memory_batch(memory_batch).map_err(|e| {
                GameAppShellError::InvalidProductionFrontend { message: format!("native step trace: {e}") }
            })?
        };
    assert_eq!(batch.len(), ticks.len());
    #[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
    let mut terrain = terrain.into_iter();
    for ((prepared, _), tick) in batch.iter().zip(&ticks) {
        let frame = &prepared.frame;
        let id = frame.organism_id().raw();
        assert_eq!(tick.frame_digest, frame.frame_digest());
        assert_eq!(tick.handle.organism_id().raw(), id);
        let global = tick.selection.candidate_index;
        let slot = tick.factorized_motor_candidates[0].checked_sub(1);
        let diag = tick.selector_diagnostic.as_ref();
        assert_eq!(diag.is_some(), detailed);
        if let Some(d) = diag {
            assert_eq!(d.frame_digest, tick.frame_digest);
            assert_eq!(d.chosen_candidate_index, global);
        }
        let recall = &prepared.memory_recall;
        // Observe the finalized recall actually dispatched, even when forward
        // was absent. The intermittent path does not populate executed_actions.
        // Neither that array nor the selector's generic blockage support says
        // whether a terrain memory changed the learned inputs.
        #[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
        let (terrain_recall_probe, terrain_gpu_probe) = terrain.next().expect("one observation per inference row");
        #[cfg(any(not(feature = "terrain-blockage-recall"), feature = "bevy-app"))]
        let terrain_recall_probe = Value::Null;
        let forward = frame.candidates().iter().find(|c| c.action_id == Id::STEP_FORWARD).map(|c| {
            let i = usize::from(c.candidate_index);
            let query = recall.candidate_keys()[i].query();
            assert_eq!(query.action_id(), Id::STEP_FORWARD);
            let support = recall.blockage_support().map(|values| values[i]);
            let upload =
                diag.and_then(|d| d.adaptive_exploration.as_ref()).and_then(|e| e.blockage_support.get(i).copied());
            // The selector receipt carries the uploaded input, not a new
            // readback of internal shader state. Preserve any disagreement.
            json!({
                "i":i, "target":c.target, "tracked":query.tracked_object_id().map(|id|id.raw()),
                "support":support, "selector_support":upload,
                "upload_matches":upload.map(|p|p==support.unwrap_or(0.)),
                "scalar":recall.context().candidates[i],
            })
        });
        let mut row = json!({
            "tick": frame.tick().raw(), "id":id, "frame":tick.frame_digest, "batch":batch.len(),
            "global":global, "global_logit":tick.selection.logit, "move_slot":slot,
            "slot_action":slot.map(|i|frame.candidates()[usize::from(i)].action_id.raw()),
            "all_candidate_execution_work":recall.receipt().execution_evidence_work, "forward":forward,
            "terrain_recall_probe":terrain_recall_probe,
            "all":diag.map(|d| ranking(d, frame, false, Some(global))),
            "moves":diag.map(|d| ranking(d, frame, true, slot)),
        });
        if CAPTURE.with_borrow(|c| c.as_ref().is_some_and(|x| x.environment)) {
            row["environment"] = environment_scores(diag.unwrap(), frame, tick);
        }
        #[cfg(all(feature = "terrain-blockage-recall", not(feature = "bevy-app")))]
        {
            row["terrain_gpu_probe"] = terrain_gpu_probe;
        }
        CAPTURE.with_borrow_mut(|c| assert!(c.as_mut().unwrap().rows.insert(id, row).is_none()));
    }
    Ok(ticks)
}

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

pub(super) fn infer(
    runtime: &mut GpuLiveBrainRuntime,
    batch: &[InferenceRow],
    memory_batch: &GpuClosedLoopMemoryBatchInput<'_>,
    detailed: bool,
) -> Result<Vec<GpuClosedLoopTick>, GameAppShellError> {
    let ticks =
        if detailed {
            // One sparse detail request enables all admitted logits. If it will
            // not fit, discard this process, never subdivide or retry a live tick.
            runtime.backend.tick_memory_batch_with_selector_diagnostics(memory_batch, &[0]).map_err(|e| {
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
        let terrain_recall_probe = recall.terrain_recall_probe();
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
        let row = json!({
            "tick": frame.tick().raw(), "id":id, "frame":tick.frame_digest, "batch":batch.len(),
            "global":global, "global_logit":tick.selection.logit, "move_slot":slot,
            "slot_action":slot.map(|i|frame.candidates()[usize::from(i)].action_id.raw()),
            "all_candidate_execution_work":recall.receipt().execution_evidence_work, "forward":forward,
            "terrain_recall_probe":terrain_recall_probe,
            "all":diag.map(|d| ranking(d, frame, false, Some(global))),
            "moves":diag.map(|d| ranking(d, frame, true, slot)),
        });
        CAPTURE.with_borrow_mut(|c| assert!(c.as_mut().unwrap().rows.insert(id, row).is_none()));
    }
    Ok(ticks)
}

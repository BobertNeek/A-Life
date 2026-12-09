//! Policy-local immutable replay snapshots; allocation admission is never cached.
use super::{FoundationReplayBudget, PpoTrainingWindow, ScaffoldContractError};
use alife_training::TrainingError;
use std::{borrow::Borrow, mem::size_of, sync::Arc};

const MAX_WINDOWS: usize = 8;
const MAX_CHARGED_BYTES: u64 = 512 * 1024 * 1024;

// A miss keeps the already-admitted owned loader result. Only hits share the
// cache's compact, immutable copy; callers may explicitly copy-on-write it.
// Boxing Owned would add an unguarded allocation on disabled/refused retention.
#[allow(clippy::large_enum_variant)]
pub(super) enum PpoWindowHandle {
    Owned(PpoTrainingWindow),
    Shared(Arc<PpoTrainingWindow>),
}
impl Borrow<PpoTrainingWindow> for PpoWindowHandle {
    fn borrow(&self) -> &PpoTrainingWindow {
        match self {
            Self::Owned(window) => window,
            Self::Shared(window) => window,
        }
    }
}

pub(super) struct PpoWindowSnapshotCache {
    windows: Vec<Option<(Arc<PpoTrainingWindow>, u64)>>,
    charged_bytes: u64,
    byte_limit: u64,
}

impl PpoWindowSnapshotCache {
    pub(super) fn new(window_count: usize) -> Self {
        Self {
            windows: vec![
                None;
                if window_count <= MAX_WINDOWS {
                    window_count
                } else {
                    0
                }
            ],
            charged_bytes: 0,
            byte_limit: MAX_CHARGED_BYTES,
        }
    }

    pub(super) fn get(
        &self,
        index: usize,
        budget: FoundationReplayBudget,
    ) -> Result<Option<PpoWindowHandle>, TrainingError> {
        self.get_with_admission(index, |charge| {
            budget.check_additional(charge).map_err(|error| {
                eprintln!("PPO replay snapshot exceeds measured host allowance: {error}");
                TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
            })
        })
    }

    fn get_with_admission(
        &self,
        index: usize,
        admit: impl FnOnce(u64) -> Result<(), TrainingError>,
    ) -> Result<Option<PpoWindowHandle>, TrainingError> {
        let Some(Some((window, charge))) = self.windows.get(index) else {
            return Ok(None);
        };
        // Keep the existing full reservation on every hit. Replay packing still
        // allocates fresh buffers later; sharing is not a new admission shortcut.
        admit(*charge)?;
        Ok(Some(PpoWindowHandle::Shared(Arc::clone(window))))
    }

    pub(super) fn retain(
        &mut self,
        index: usize,
        window: &PpoTrainingWindow,
        budget: FoundationReplayBudget,
    ) {
        self.retain_with_admission(index, window, |charge| {
            budget.check_additional(charge).is_ok()
        });
    }

    fn retain_with_admission(
        &mut self,
        index: usize,
        window: &PpoTrainingWindow,
        admit: impl FnOnce(u64) -> bool,
    ) -> bool {
        self.retain_with_freezer(index, window, admit, |window| Arc::new(window.clone()))
    }

    fn retain_with_freezer(
        &mut self,
        index: usize,
        window: &PpoTrainingWindow,
        admit: impl FnOnce(u64) -> bool,
        freeze: impl FnOnce(&PpoTrainingWindow) -> Arc<PpoTrainingWindow>,
    ) -> bool {
        let Some(slot) = self.windows.get_mut(index) else {
            return false;
        };
        let Some(charge) = window_clone_charge(window) else {
            return false;
        };
        let old_charge = slot.as_ref().map_or(0, |(_, charge)| *charge);
        let Some(next_charge) = self
            .charged_bytes
            .checked_sub(old_charge)
            .and_then(|bytes| bytes.checked_add(charge))
            .filter(|bytes| *bytes <= self.byte_limit)
        else {
            return false;
        };
        // Retention is optional. Do not fail already-admitted uncached work if
        // there is insufficient headroom for this additional owned copy.
        if !admit(charge) {
            return false;
        }
        // Keep the original compact deep copy: charging lengths is valid for
        // that clone, not necessarily for the loader's spare capacities. The
        // unchanged doubled charge + padding also covers the Arc control block.
        *slot = Some((freeze(window), charge));
        self.charged_bytes = next_charge;
        true
    }
}

// The initial compact clone allocates from owned lengths, not compressed bytes. Count
// every nested allocation, then double with small padding for allocator overhead.
// This is a conservative retention charge, not an RSS measurement; the measured
// process guard remains required on each access, including shared cache hits.
fn window_clone_charge(window: &PpoTrainingWindow) -> Option<u64> {
    fn add<T>(bytes: &mut u64, len: usize) -> Option<()> {
        *bytes = bytes.checked_add((len as u64).checked_mul(size_of::<T>() as u64)?)?;
        Some(())
    }
    let mut bytes = size_of::<PpoTrainingWindow>() as u64;
    let sequence = &window.sequence;
    add::<f32>(&mut bytes, sequence.initial.activations.len())?;
    add::<f32>(&mut bytes, sequence.initial.activity_ema.len())?;
    add::<f32>(&mut bytes, sequence.initial.metabolic_load.len())?;
    let branches = sequence.initial.dendrites.branches();
    add::<alife_core::DendriticBranch>(&mut bytes, branches.len())?;
    for branch in branches {
        add::<alife_core::DendriticInputRef>(&mut bytes, branch.inputs.len())?;
    }
    add::<alife_training::TrainingReplayTick>(&mut bytes, sequence.ticks.len())?;
    for tick in &sequence.ticks {
        add::<f32>(&mut bytes, tick.encoded_inputs.len())?;
        add::<bool>(&mut bytes, tick.enabled_routes.len())?;
        add::<f32>(&mut bytes, tick.effective_weight_offsets.len())?;
        add::<alife_training::TrainingFrozenSynapse>(&mut bytes, tick.structural_synapses.len())?;
        add::<alife_training::TrainingReplayCandidate>(&mut bytes, tick.candidates.len())?;
    }
    add::<alife_training::PpoTransition>(&mut bytes, window.batch.transitions().len())?;
    for transition in window.batch.transitions() {
        add::<Option<u8>>(&mut bytes, transition.action.forced_slots.len())?;
    }
    add::<f32>(&mut bytes, window.batch.advantages().len())?;
    add::<f32>(&mut bytes, window.batch.returns().len())?;
    if let Some((targets, _)) = &window.auxiliary {
        add::<alife_training::ImitationTarget>(&mut bytes, targets.len())?;
    }
    add::<Option<alife_training::ReplaySpeechTarget>>(&mut bytes, window.speech_targets.len())?;
    bytes.checked_mul(2)?.checked_add(4096)
}

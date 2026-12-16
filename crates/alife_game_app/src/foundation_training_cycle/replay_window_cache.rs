//! Policy-local immutable replay snapshots; allocation admission is never cached.
use super::{FoundationReplayBudget, PpoTrainingWindow, ScaffoldContractError};
use alife_training::TrainingError;
use std::{borrow::Borrow, mem::size_of, sync::Arc};

const MAX_WINDOWS: usize = 8;
const MAX_CHARGED_BYTES: u64 = 512 * 1024 * 1024;

#[allow(clippy::large_enum_variant)]
pub(super) enum PpoWindowHandle {
    Owned(PpoTrainingWindow),
    Shared(Arc<PpoTrainingWindow>),
}
impl Borrow<PpoTrainingWindow> for PpoWindowHandle {
    fn borrow(&self) -> &PpoTrainingWindow {
        match self {
            Self::Owned(w) => w,
            Self::Shared(w) => w,
        }
    }
}

pub(super) struct PpoWindowSnapshotCache {
    windows: Vec<Option<(Arc<PpoTrainingWindow>, u64)>>,
    charged: u64,
}
impl PpoWindowSnapshotCache {
    pub(super) fn new(n: usize) -> Self {
        Self { windows: vec![None; if n <= MAX_WINDOWS { n } else { 0 }], charged: 0 }
    }
    pub(super) fn get(&self, i: usize, b: FoundationReplayBudget) -> Result<Option<PpoWindowHandle>, TrainingError> {
        let Some(Some((w, charge))) = self.windows.get(i) else { return Ok(None) };
        b.check_additional(*charge).map_err(|e| {
            eprintln!("PPO replay snapshot exceeds measured host allowance: {e}");
            TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
        })?;
        Ok(Some(PpoWindowHandle::Shared(Arc::clone(w))))
    }
    pub(super) fn retain(&mut self, i: usize, w: &PpoTrainingWindow, b: FoundationReplayBudget) {
        let (Some(slot), Some(charge)) = (self.windows.get_mut(i), window_clone_charge(w)) else { return };
        let old = slot.as_ref().map_or(0, |(_, c)| *c);
        let Some(next) =
            self.charged.checked_sub(old).and_then(|x| x.checked_add(charge)).filter(|&x| x <= MAX_CHARGED_BYTES)
        else {
            return;
        };
        if b.check_additional(charge).is_ok() {
            *slot = Some((Arc::new(w.clone()), charge));
            self.charged = next;
        }
    }
}

fn window_clone_charge(w: &PpoTrainingWindow) -> Option<u64> {
    fn add<T>(b: &mut u64, n: usize) -> Option<()> {
        *b = b.checked_add((n as u64).checked_mul(size_of::<T>() as u64)?)?;
        Some(())
    }
    let (mut b, init) = (size_of::<PpoTrainingWindow>() as u64, &w.sequence.initial);
    for n in [
        init.activations.len(),
        init.activity_ema.len(),
        init.metabolic_load.len(),
        w.batch.advantages().len(),
        w.batch.returns().len(),
    ] {
        add::<f32>(&mut b, n)?;
    }
    let brs = init.dendrites.branches();
    add::<alife_core::DendriticBranch>(&mut b, brs.len())?;
    for br in brs {
        add::<alife_core::DendriticInputRef>(&mut b, br.inputs.len())?;
    }
    add::<alife_training::TrainingReplayTick>(&mut b, w.sequence.ticks.len())?;
    for t in &w.sequence.ticks {
        add::<f32>(&mut b, t.encoded_inputs.len() + t.effective_weight_offsets.len())?;
        add::<bool>(&mut b, t.enabled_routes.len())?;
        add::<alife_training::TrainingFrozenSynapse>(&mut b, t.structural_synapses.len())?;
        add::<alife_training::TrainingReplayCandidate>(&mut b, t.candidates.len())?;
    }
    add::<alife_training::PpoTransition>(&mut b, w.batch.transitions().len())?;
    for tr in w.batch.transitions() {
        add::<Option<u8>>(&mut b, tr.action.forced_slots.len())?;
    }
    if let Some((targets, _)) = &w.auxiliary {
        add::<alife_training::ImitationTarget>(&mut b, targets.len())?;
    }
    add::<Option<alife_training::ReplaySpeechTarget>>(&mut b, w.speech_targets.len())?;
    b.checked_mul(2)?.checked_add(4096)
}

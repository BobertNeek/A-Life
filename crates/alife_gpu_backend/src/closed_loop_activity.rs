//! Backend derivation of executed GPU neural work from a validated route schedule.

use alife_core::{
    BrainExecutionBudget, BrainPhenotype, BrainWorkCounters, ContractError, NeuralThrottleDecision, UpdateCadence,
};
use bytemuck::{Pod, Zeroable};

use crate::GpuBrainSlot;

pub const GPU_ACTIVITY_DISPATCH_HEADER_WORDS: usize = 24;
const GPU_ACTIVITY_ROUTE_MASK_WORDS: usize = 8;
const ERR_SEQ: ContractError = ContractError::BrainActivitySequenceMismatch;
const ERR_POL: ContractError = ContractError::BrainActivityPolicyMismatch;

/// Exact per-row neural schedule accepted by the recurrent WGSL pass.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuActivityDispatchHeader {
    schema_version: u32,
    policy_version: u32,
    class_id: u32,
    slot: u32,
    slot_generation: u32,
    brain_slot_index: u32,
    microsteps: u32,
    enabled_route_count: u32,
    enabled_route_mask: [u32; GPU_ACTIVITY_ROUTE_MASK_WORDS],
    route_schedule_digest: [u32; 8],
}

impl GpuActivityDispatchHeader {
    pub fn try_from_decision(
        decision: &NeuralThrottleDecision,
        phenotype: &BrainPhenotype,
        execution: &BrainExecutionBudget,
        slot: &GpuBrainSlot,
    ) -> alife_core::ContractResult<Self> {
        decision.validate_for(phenotype, execution)?;
        decision.validate_runtime_binding(slot.record().slot, slot.record().slot_generation)?;
        bail_if!(
            u32::from(decision.class_id_raw) != slot.record().class_id
                || slot.brain_slot_index() != slot.record().slot
                || decision.microsteps == 0,
            ERR_SEQ
        );
        Self::try_from_valid_decision(decision, slot)
    }

    pub fn validate_for(
        &self,
        decision: &NeuralThrottleDecision,
        phenotype: &BrainPhenotype,
        execution: &BrainExecutionBudget,
        slot: &GpuBrainSlot,
    ) -> alife_core::ContractResult<()> {
        decision.validate_for(phenotype, execution)?;
        decision.validate_runtime_binding(slot.record().slot, slot.record().slot_generation)?;
        alife_core::reject_if(*self != Self::try_from_valid_decision(decision, slot)?, ERR_SEQ)
    }

    fn try_from_valid_decision(
        decision: &NeuralThrottleDecision,
        slot: &GpuBrainSlot,
    ) -> alife_core::ContractResult<Self> {
        let mut enabled_route_mask = [0_u32; GPU_ACTIVITY_ROUTE_MASK_WORDS];
        for &route_id in &decision.enabled_route_ids {
            let route = usize::from(route_id);
            bail_if!(route >= GPU_ACTIVITY_ROUTE_MASK_WORDS * u32::BITS as usize, ERR_POL);
            enabled_route_mask[route / 32] |= 1_u32 << (route % 32);
        }
        Ok(Self {
            schema_version: u32::from(decision.schema_version),
            policy_version: u32::from(decision.policy_version),
            class_id: u32::from(decision.class_id_raw),
            slot: decision.handle_slot,
            slot_generation: decision.handle_generation,
            brain_slot_index: slot.brain_slot_index(),
            microsteps: u32::from(decision.microsteps),
            enabled_route_count: u32::try_from(decision.enabled_route_ids.len()).map_err(|_| ERR_POL)?,
            enabled_route_mask,
            route_schedule_digest: decision.route_schedule_digest_words(),
        })
    }

    pub fn words(&self) -> &[u32; GPU_ACTIVITY_DISPATCH_HEADER_WORDS] {
        bytemuck::cast_ref(self)
    }
    pub const fn microsteps(&self) -> u8 {
        self.microsteps as u8
    }
    alife_core::copy_getters! { class_id: u32, slot: u32, slot_generation: u32, brain_slot_index: u32 }
    pub const fn enabled_route_count(&self) -> usize {
        self.enabled_route_count as usize
    }
    pub const fn route_schedule_digest_words(&self) -> [u32; 8] {
        self.route_schedule_digest
    }

    pub(crate) fn scheduled_work_checksum(&self, scheduled_tile_visits: u32, scheduled_synapse_ops: u32) -> u32 {
        self.route_schedule_digest
            .into_iter()
            .chain([scheduled_tile_visits, scheduled_synapse_ops])
            .fold(0x811c_9dc5_u32, |c, w| (c ^ w).wrapping_mul(16_777_619))
    }

    pub fn route_is_enabled(&self, route_id: u16) -> bool {
        let route = usize::from(route_id);
        route < GPU_ACTIVITY_ROUTE_MASK_WORDS * 32 && self.enabled_route_mask[route / 32] & (1_u32 << (route % 32)) != 0
    }
}

pub fn derive_executed_work(
    phenotype: &BrainPhenotype,
    microsteps: u8,
    enabled_route_ids: &[u16],
    candidate_count: u32,
    memory_context_count: u32,
) -> alife_core::ContractResult<BrainWorkCounters> {
    bail_if!(
        microsteps == 0
            || enabled_route_ids.is_empty()
            || !enabled_route_ids.windows(2).all(|p| p[0] < p[1])
            || enabled_route_ids.iter().any(|&id| !phenotype.projections().iter().any(|p| p.route_index() == id)),
        ERR_SEQ
    );
    let (mut tile_visits, mut synapse_ops) = (0_u64, 0_u64);
    for step in 0..u32::from(microsteps) {
        for p in phenotype.projections().iter().filter(|p| enabled_route_ids.binary_search(&p.route_index()).is_ok()) {
            if !cadence_fires(p.update_cadence(), step) {
                continue;
            }
            tile_visits = tile_visits.checked_add(u64::from(p.active_tile_count())).ok_or(ERR_POL)?;
            let recurrent = phenotype.budgets().routes[usize::from(p.route_index())].recurrent_synapses;
            synapse_ops = synapse_ops.checked_add(u64::from(recurrent)).ok_or(ERR_POL)?;
        }
    }
    let neuron_updates = u64::from(phenotype.neuron_count()).checked_mul(u64::from(microsteps)).ok_or(ERR_POL)?;
    Ok(BrainWorkCounters {
        microsteps: u32::from(microsteps),
        neuron_updates,
        tile_visits,
        synapse_ops,
        decoder_candidate_ops: u64::from(candidate_count),
        memory_context_ops: u64::from(memory_context_count),
    })
}

const fn cadence_fires(cadence: UpdateCadence, microstep: u32) -> bool {
    match cadence {
        UpdateCadence::Hot60Hz => true,
        UpdateCadence::Hot15To60Hz | UpdateCadence::Hot10To30Hz => microstep.is_multiple_of(2),
        UpdateCadence::Hot5To15Hz | UpdateCadence::Hot1To5Hz => microstep == 0,
        UpdateCadence::SleepOrOffline | UpdateCadence::Disabled => false,
    }
}

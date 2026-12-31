//! Portable fixed-point neural-work, GPU-pressure, and throttle receipts.
//!
//! Records the GPU scheduler's inputs and completed work for deterministic replay.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::{
    reject_if, BiologicalPriority, BrainCapacityClass, BrainClassId, BrainExecutionBudget, BrainPhenotype,
    CanonicalDigestBuilder, CompiledProjection, ContractError,
    ContractError::{BrainActivityPolicyMismatch, BrainActivitySequenceMismatch},
    ContractResult, LobeKind, ProjectionType,
};

pub const BRAIN_ACTIVITY_SCHEMA_VERSION: u16 = 1;
pub const BRAIN_ACTIVITY_POLICY_VERSION: u16 = 1;
pub const BRAIN_ACTIVITY_POLICY_V2_VERSION: u16 = 2;
pub const BRAIN_ATP_Q16_MAX: u32 = 65_535;
pub const BRAIN_ATP_BASAL_DEBIT_Q16: u32 = 655;
pub const BRAIN_ATP_SLEEP_RECOVERY_Q16: u32 = 2_621;

const POLICY_DOMAIN: &[u8] = b"alife.brain.activity.policy.v1";
const PRESSURE_DOMAIN: &[u8] = b"alife.brain.activity.pressure.v1";
const DECISION_DOMAIN: &[u8] = b"alife.brain.activity.decision.v1";
const WORK_RECEIPT_DOMAIN: &[u8] = b"alife.brain.activity.work_receipt.v1";

const ROUTE_DIGEST_SEEDS: [u32; 8] =
    [0x811c_9dc5, 0x9e37_79b9, 0x243f_6a88, 0xb7e1_5163, 0xa409_3822, 0x299f_31d0, 0x082e_fa98, 0xec4e_6c89];
const ROUTE_DIGEST_SALTS: [u32; 8] =
    [0x0000_0000, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f, 0x1656_67b1, 0xd3a2_646c, 0xfd70_46c5, 0xb55a_4f09];
const ROUTE_DIGEST_PRIME: u32 = 16_777_619;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainWorkCounters {
    pub microsteps: u32,
    pub neuron_updates: u64,
    pub tile_visits: u64,
    pub synapse_ops: u64,
    pub decoder_candidate_ops: u64,
    pub memory_context_ops: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainAtpCostModel {
    pub schema_version: u16,
    pub q_fraction_bits: u8,
    pub rounding_mode_raw: u8,
    pub neuron_update_q24: u64,
    pub tile_visit_q24: u64,
    pub synapse_op_q24: u64,
    pub decoder_candidate_op_q24: u64,
    pub memory_context_op_q24: u64,
}

impl BrainAtpCostModel {
    pub const fn production_v1() -> Self {
        Self {
            schema_version: BRAIN_ACTIVITY_SCHEMA_VERSION,
            q_fraction_bits: 24,
            rounding_mode_raw: 1,
            neuron_update_q24: 32,
            tile_visit_q24: 256,
            synapse_op_q24: 4,
            decoder_candidate_op_q24: 128,
            memory_context_op_q24: 64,
        }
    }
    pub const fn production_v2() -> Self {
        Self {
            schema_version: BRAIN_ACTIVITY_SCHEMA_VERSION,
            q_fraction_bits: 24,
            rounding_mode_raw: 1,
            neuron_update_q24: 0,
            tile_visit_q24: 0,
            synapse_op_q24: 0,
            decoder_candidate_op_q24: 0,
            memory_context_op_q24: 0,
        }
    }
    pub const fn production_current() -> Self {
        Self::production_v2()
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        reject_if(*self != Self::production_v1() && *self != Self::production_v2(), BrainActivityPolicyMismatch)
    }
    pub fn neural_cost_q24(&self, counters: &BrainWorkCounters) -> ContractResult<u64> {
        self.validate_contract()?;
        let terms = [
            (counters.neuron_updates, self.neuron_update_q24),
            (counters.tile_visits, self.tile_visit_q24),
            (counters.synapse_ops, self.synapse_op_q24),
            (counters.decoder_candidate_ops, self.decoder_candidate_op_q24),
            (counters.memory_context_ops, self.memory_context_op_q24),
        ];
        terms
            .iter()
            .try_fold(0_u128, |sum, (c, r)| sum.checked_add(u128::from(*c).checked_mul(u128::from(*r))?))
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(BrainActivityPolicyMismatch)
    }
    pub fn q24_to_atp_q16_round_half_up(&self, cost_q24: u64) -> ContractResult<u32> {
        self.validate_contract()?;
        let rounded = cost_q24.checked_add(0x80).ok_or(BrainActivityPolicyMismatch)? >> 8;
        u32::try_from(rounded).map_err(|_| BrainActivityPolicyMismatch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainActivityPolicyV1 {
    pub schema_version: u16,
    pub policy_version: u16,
    pub cost: BrainAtpCostModel,
    pub gpu_time_threshold_ns: [u64; 3],
    pub queue_depth_thresholds: [u32; 3],
    pub logical_heap_pressure_thresholds_q16: [u32; 3],
    pub atp_remaining_thresholds_q16_desc: [u32; 3],
    pub policy_digest: [u64; 4],
}

impl BrainActivityPolicyV1 {
    pub fn production_v1() -> Self {
        static PRODUCTION_V1: OnceLock<BrainActivityPolicyV1> = OnceLock::new();
        *PRODUCTION_V1.get_or_init(|| {
            let mut p = Self {
                schema_version: BRAIN_ACTIVITY_SCHEMA_VERSION,
                policy_version: BRAIN_ACTIVITY_POLICY_VERSION,
                cost: BrainAtpCostModel::production_v1(),
                gpu_time_threshold_ns: [2_000_000, 4_000_000, 8_000_000],
                queue_depth_thresholds: [1, 2, 4],
                logical_heap_pressure_thresholds_q16: [32_768, 49_152, 58_982],
                atp_remaining_thresholds_q16_desc: [49_152, 32_768, 16_384],
                policy_digest: [0; 4],
            };
            p.policy_digest = p.recompute_digest();
            p
        })
    }
    pub fn production_v2() -> Self {
        static PRODUCTION_V2: OnceLock<BrainActivityPolicyV1> = OnceLock::new();
        *PRODUCTION_V2.get_or_init(|| {
            let mut p = Self {
                schema_version: BRAIN_ACTIVITY_SCHEMA_VERSION,
                policy_version: BRAIN_ACTIVITY_POLICY_V2_VERSION,
                cost: BrainAtpCostModel::production_v2(),
                gpu_time_threshold_ns: [u64::MAX; 3],
                queue_depth_thresholds: [u32::MAX; 3],
                logical_heap_pressure_thresholds_q16: [u32::MAX; 3],
                // Preserve R83's calibrated 4->3 microstep transition at 0.75 ATP.
                atp_remaining_thresholds_q16_desc: [49_152, 0, 0],
                policy_digest: [0; 4],
            };
            p.policy_digest = p.recompute_digest();
            p
        })
    }
    pub fn production_current() -> Self {
        Self::production_v2()
    }
    pub fn for_version_and_digest(version: u16, digest: [u64; 4]) -> ContractResult<Self> {
        for p in [Self::production_v2(), Self::production_v1()] {
            if version == p.policy_version && digest == p.policy_digest {
                return Ok(p);
            }
        }
        Err(BrainActivityPolicyMismatch)
    }
    pub const fn no_hardware_throttling(&self) -> bool {
        self.policy_version == BRAIN_ACTIVITY_POLICY_V2_VERSION
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        reject_if(*self != Self::production_v1() && *self != Self::production_v2(), BrainActivityPolicyMismatch)
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(POLICY_DOMAIN);
        d.write_u16s(&[self.schema_version, self.policy_version, self.cost.schema_version]);
        d.write_u8s(&[self.cost.q_fraction_bits, self.cost.rounding_mode_raw]);
        d.write_u64s(&[
            self.cost.neuron_update_q24,
            self.cost.tile_visit_q24,
            self.cost.synapse_op_q24,
            self.cost.decoder_candidate_op_q24,
            self.cost.memory_context_op_q24,
        ]);
        d.write_u64s(&self.gpu_time_threshold_ns);
        d.write_u32s(&self.queue_depth_thresholds);
        d.write_u32s(&self.logical_heap_pressure_thresholds_q16);
        d.write_u32s(&self.atp_remaining_thresholds_q16_desc);
        d.finish256()
    }
    fn pressure_buckets(&self, gpu_ns: u64, queue_depth: u32, heap_q16: u32, atp_q16: u32) -> (u16, u8, u8, u8) {
        let atp = descending_atp_bucket(atp_q16, self.atp_remaining_thresholds_q16_desc);
        if self.no_hardware_throttling() {
            (0, 0, 0, atp)
        } else {
            (
                u16::from(threshold_bucket(gpu_ns, self.gpu_time_threshold_ns)),
                threshold_bucket(queue_depth, self.queue_depth_thresholds),
                threshold_bucket(heap_q16, self.logical_heap_pressure_thresholds_q16),
                atp,
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrainDispatchIdentity {
    pub organism_id_raw: u64,
    pub tick: u64,
    pub class_id_raw: u16,
    pub handle_slot: u32,
    pub handle_generation: u32,
    pub sequence_cursor: u64,
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
}

impl BrainDispatchIdentity {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            self.organism_id_raw == 0
                || self.class_id_raw == 0
                || self.handle_generation == 0
                || self.sequence_cursor == 0
                || self.dispatch_generation == 0
                || self.frame_digest == [0; 4],
            BrainActivitySequenceMismatch,
        )
    }
    fn write_common(&self, d: &mut CanonicalDigestBuilder) {
        d.write_u64s(&[self.organism_id_raw, self.tick]);
        d.write_u16(self.class_id_raw);
        d.write_u32s(&[self.handle_slot, self.handle_generation]);
        d.write_u64s(&[self.sequence_cursor, self.dispatch_generation]);
        d.write_u64s(&self.frame_digest);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPressureSampleInput {
    pub identity: BrainDispatchIdentity,
    pub source_dispatch_generation: u64,
    pub source_frame_digest: [u64; 4],
    pub completed_gpu_time_ns: u64,
    pub queue_depth: u32,
    pub logical_heap_used: u64,
    pub logical_heap_capacity: u64,
    pub brain_atp_remaining_q16: u32,
    pub brain_atp_capacity_q16: u32,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NeuralThrottleLevel {
    Full = 0,
    Reduced = 1,
    EssentialOnly = 2,
}

impl NeuralThrottleLevel {
    fn from_buckets((time, queue, heap, atp): (u16, u8, u8, u8)) -> Self {
        match time.max(u16::from(queue.max(heap).max(atp))) {
            0 => Self::Full,
            1 => Self::Reduced,
            _ => Self::EssentialOnly,
        }
    }
    pub const fn raw(self) -> u8 {
        self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPressureSample {
    pub schema_version: u16,
    pub policy_version: u16,
    pub organism_id_raw: u64,
    pub tick: u64,
    pub class_id_raw: u16,
    pub handle_slot: u32,
    pub handle_generation: u32,
    pub sequence_cursor: u64,
    pub source_dispatch_generation: u64,
    pub source_frame_digest: [u64; 4],
    pub completed_gpu_time_ns: u64,
    pub queue_depth: u32,
    pub logical_heap_pressure_q16: u32,
    pub brain_atp_fraction_q16: u32,
    pub completed_gpu_time_bucket: u16,
    pub queue_depth_bucket: u8,
    pub neural_heap_pressure_bucket: u8,
    pub brain_atp_bucket: u8,
    pub sample_digest: [u64; 4],
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
}

impl GpuPressureSample {
    pub fn try_new(policy: &BrainActivityPolicyV1, input: GpuPressureSampleInput) -> ContractResult<Self> {
        policy.validate_contract()?;
        input.identity.validate_contract()?;
        bail_if!(
            input.logical_heap_capacity == 0
                || input.brain_atp_capacity_q16 == 0
                || input.logical_heap_used > input.logical_heap_capacity
                || input.brain_atp_remaining_q16 > input.brain_atp_capacity_q16
                || input.source_dispatch_generation >= input.identity.dispatch_generation
                || (input.source_dispatch_generation == 0) != (input.source_frame_digest == [0; 4]),
            BrainActivitySequenceMismatch,
        );
        let logical_heap_pressure_q16 = q16_fraction(input.logical_heap_used, input.logical_heap_capacity)?;
        let brain_atp_fraction_q16 =
            q16_fraction(u64::from(input.brain_atp_remaining_q16), u64::from(input.brain_atp_capacity_q16))?;
        let (completed_gpu_time_bucket, queue_depth_bucket, neural_heap_pressure_bucket, brain_atp_bucket) = policy
            .pressure_buckets(
                input.completed_gpu_time_ns,
                input.queue_depth,
                logical_heap_pressure_q16,
                brain_atp_fraction_q16,
            );
        let mut sample = Self {
            schema_version: policy.schema_version,
            policy_version: policy.policy_version,
            organism_id_raw: input.identity.organism_id_raw,
            tick: input.identity.tick,
            class_id_raw: input.identity.class_id_raw,
            handle_slot: input.identity.handle_slot,
            handle_generation: input.identity.handle_generation,
            sequence_cursor: input.identity.sequence_cursor,
            source_dispatch_generation: input.source_dispatch_generation,
            source_frame_digest: input.source_frame_digest,
            completed_gpu_time_ns: input.completed_gpu_time_ns,
            queue_depth: input.queue_depth,
            logical_heap_pressure_q16,
            brain_atp_fraction_q16,
            completed_gpu_time_bucket,
            queue_depth_bucket,
            neural_heap_pressure_bucket,
            brain_atp_bucket,
            sample_digest: [0; 4],
            dispatch_generation: input.identity.dispatch_generation,
            frame_digest: input.identity.frame_digest,
        };
        sample.sample_digest = sample.recompute_digest();
        sample.validate_for(policy)?;
        Ok(sample)
    }
    pub fn dispatch_identity(self) -> BrainDispatchIdentity {
        BrainDispatchIdentity {
            organism_id_raw: self.organism_id_raw,
            tick: self.tick,
            class_id_raw: self.class_id_raw,
            handle_slot: self.handle_slot,
            handle_generation: self.handle_generation,
            sequence_cursor: self.sequence_cursor,
            dispatch_generation: self.dispatch_generation,
            frame_digest: self.frame_digest,
        }
    }
    pub fn throttle_level(self) -> NeuralThrottleLevel {
        NeuralThrottleLevel::from_buckets((
            self.completed_gpu_time_bucket,
            self.queue_depth_bucket,
            self.neural_heap_pressure_bucket,
            self.brain_atp_bucket,
        ))
    }
    pub fn validate_for(&self, policy: &BrainActivityPolicyV1) -> ContractResult<()> {
        policy.validate_contract()?;
        self.dispatch_identity().validate_contract()?;
        let source_binding_valid = self.source_dispatch_generation < self.dispatch_generation
            && ((self.source_dispatch_generation == 0) == (self.source_frame_digest == [0; 4]));
        let (exp_time, exp_queue, exp_heap, exp_atp) = policy.pressure_buckets(
            self.completed_gpu_time_ns,
            self.queue_depth,
            self.logical_heap_pressure_q16,
            self.brain_atp_fraction_q16,
        );
        reject_if(
            self.schema_version != policy.schema_version
                || self.policy_version != policy.policy_version
                || self.logical_heap_pressure_q16 > BRAIN_ATP_Q16_MAX
                || self.brain_atp_fraction_q16 > BRAIN_ATP_Q16_MAX
                || self.completed_gpu_time_bucket != exp_time
                || self.queue_depth_bucket != exp_queue
                || self.neural_heap_pressure_bucket != exp_heap
                || self.brain_atp_bucket != exp_atp
                || !source_binding_valid
                || self.sample_digest == [0; 4]
                || self.sample_digest != self.recompute_digest(),
            BrainActivitySequenceMismatch,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(PRESSURE_DOMAIN);
        d.write_u16s(&[self.schema_version, self.policy_version]);
        self.dispatch_identity().write_common(&mut d);
        d.write_u64(self.source_dispatch_generation);
        d.write_u64s(&self.source_frame_digest);
        d.write_u64(self.completed_gpu_time_ns);
        d.write_u32s(&[self.queue_depth, self.logical_heap_pressure_q16, self.brain_atp_fraction_q16]);
        d.write_u16(self.completed_gpu_time_bucket);
        d.write_u8s(&[self.queue_depth_bucket, self.neural_heap_pressure_bucket, self.brain_atp_bucket]);
        d.finish256()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralThrottleDecision {
    pub schema_version: u16,
    pub policy_version: u16,
    pub organism_id_raw: u64,
    pub tick: u64,
    pub class_id_raw: u16,
    pub handle_slot: u32,
    pub handle_generation: u32,
    pub sequence_cursor: u64,
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
    pub level: NeuralThrottleLevel,
    pub pressure: GpuPressureSample,
    pub microsteps: u8,
    pub enabled_route_ids: Vec<u16>,
    pub pressure_digest: [u64; 4],
    pub route_schedule_digest: [u64; 4],
    pub policy_digest: [u64; 4],
    pub decision_digest: [u64; 4],
}

impl NeuralThrottleDecision {
    pub fn derive(
        policy: &BrainActivityPolicyV1,
        phenotype: &BrainPhenotype,
        execution: &BrainExecutionBudget,
        identity: BrainDispatchIdentity,
        pressure: GpuPressureSample,
    ) -> ContractResult<Self> {
        Self::derive_with_ponder(policy, phenotype, execution, identity, pressure, None)
    }
    pub fn derive_with_ponder(
        policy: &BrainActivityPolicyV1,
        phenotype: &BrainPhenotype,
        execution: &BrainExecutionBudget,
        identity: BrainDispatchIdentity,
        pressure: GpuPressureSample,
        ponder_microsteps: Option<u8>,
    ) -> ContractResult<Self> {
        policy.validate_contract()?;
        pressure.validate_for(policy)?;
        bail_if!(
            identity != pressure.dispatch_identity() || identity.class_id_raw != phenotype.brain_class_id().raw(),
            BrainActivitySequenceMismatch,
        );
        Self::derive_unchecked(policy, phenotype, execution, identity, pressure, ponder_microsteps)
    }
    pub const fn route_is_mandatory(route: &CompiledProjection) -> bool {
        matches!(
            route.source_lobe(),
            LobeKind::PerceptualIntegration | LobeKind::SocialCommunication | LobeKind::FlexibleReserve
        ) || matches!(route.target_lobe(), LobeKind::FlexibleReserve | LobeKind::ActionPlanning)
            || matches!(
                route.projection_type(),
                ProjectionType::MotorProposal | ProjectionType::Homeostatic | ProjectionType::LateralInhibition
            )
    }
    pub const fn route_schedule_digest_words(&self) -> [u32; 8] {
        let d = self.route_schedule_digest;
        [
            d[0] as u32,
            (d[0] >> 32) as u32,
            d[1] as u32,
            (d[1] >> 32) as u32,
            d[2] as u32,
            (d[2] >> 32) as u32,
            d[3] as u32,
            (d[3] >> 32) as u32,
        ]
    }
    fn dispatch_identity(&self) -> BrainDispatchIdentity {
        BrainDispatchIdentity {
            organism_id_raw: self.organism_id_raw,
            tick: self.tick,
            class_id_raw: self.class_id_raw,
            handle_slot: self.handle_slot,
            handle_generation: self.handle_generation,
            sequence_cursor: self.sequence_cursor,
            dispatch_generation: self.dispatch_generation,
            frame_digest: self.frame_digest,
        }
    }
    pub fn validate_for(&self, phenotype: &BrainPhenotype, execution: &BrainExecutionBudget) -> ContractResult<()> {
        let policy = BrainActivityPolicyV1::for_version_and_digest(self.policy_version, self.policy_digest)?;
        self.pressure.validate_for(&policy)?;
        let identity = self.dispatch_identity();
        identity.validate_contract()?;
        let requested_ponder = (self.level == NeuralThrottleLevel::Full
            && self.microsteps > phenotype.microstep_count()
            && self.microsteps <= crate::VNEXT_MAX_MICROSTEPS)
            .then_some(self.microsteps);
        let expected =
            Self::derive_unchecked(&policy, phenotype, execution, identity, self.pressure, requested_ponder)?;
        reject_if(
            self.schema_version != policy.schema_version
                || self.policy_version != policy.policy_version
                || self.class_id_raw != phenotype.brain_class_id().raw()
                || self.pressure.dispatch_identity() != identity
                || self.pressure_digest != self.pressure.sample_digest
                || self.policy_digest != policy.policy_digest
                || self.level != expected.level
                || self.microsteps != expected.microsteps
                || self.enabled_route_ids != expected.enabled_route_ids
                || self.route_schedule_digest != expected.route_schedule_digest
                || self.decision_digest == [0; 4]
                || self.decision_digest != self.recompute_digest(),
            BrainActivitySequenceMismatch,
        )
    }
    fn derive_unchecked(
        policy: &BrainActivityPolicyV1,
        phenotype: &BrainPhenotype,
        execution: &BrainExecutionBudget,
        identity: BrainDispatchIdentity,
        pressure: GpuPressureSample,
        ponder_microsteps: Option<u8>,
    ) -> ContractResult<Self> {
        let level = pressure.throttle_level();
        let (min_microsteps, max_microsteps) = execution.microstep_range();
        let configured = phenotype.microstep_count();
        bail_if!(!(min_microsteps..=max_microsteps).contains(&configured), BrainActivityPolicyMismatch);
        let microsteps = match level {
            NeuralThrottleLevel::Full => match ponder_microsteps {
                Some(ponder) if ponder > configured => {
                    bail_if!(ponder > crate::VNEXT_MAX_MICROSTEPS, BrainActivityPolicyMismatch);
                    ponder
                }
                _ => configured,
            },
            NeuralThrottleLevel::Reduced => configured.saturating_sub(1).max(min_microsteps),
            NeuralThrottleLevel::EssentialOnly => min_microsteps,
        };
        let mut enabled_route_ids = Vec::with_capacity(phenotype.projections().len());
        for route in phenotype.projections() {
            let mandatory = Self::route_is_mandatory(route);
            bail_if!(mandatory && route.priority() == BiologicalPriority::NonEssential, BrainActivityPolicyMismatch,);
            let enabled = match level {
                NeuralThrottleLevel::Full => true,
                NeuralThrottleLevel::Reduced => route.priority() != BiologicalPriority::NonEssential,
                NeuralThrottleLevel::EssentialOnly => route.priority() == BiologicalPriority::Essential || mandatory,
            };
            if enabled {
                enabled_route_ids.push(route.route_index());
            }
        }
        enabled_route_ids.sort_unstable();
        enabled_route_ids.dedup();
        bail_if!(enabled_route_ids.is_empty(), BrainActivityPolicyMismatch);
        let route_schedule_digest = route_schedule_digest(phenotype, microsteps, &enabled_route_ids);
        let mut decision = Self {
            schema_version: policy.schema_version,
            policy_version: policy.policy_version,
            organism_id_raw: identity.organism_id_raw,
            tick: identity.tick,
            class_id_raw: identity.class_id_raw,
            handle_slot: identity.handle_slot,
            handle_generation: identity.handle_generation,
            sequence_cursor: identity.sequence_cursor,
            dispatch_generation: identity.dispatch_generation,
            frame_digest: identity.frame_digest,
            level,
            pressure,
            microsteps,
            enabled_route_ids,
            pressure_digest: pressure.sample_digest,
            route_schedule_digest,
            policy_digest: policy.policy_digest,
            decision_digest: [0; 4],
        };
        decision.decision_digest = decision.recompute_digest();
        bail_if!(decision.decision_digest == [0; 4], BrainActivitySequenceMismatch);
        Ok(decision)
    }
    pub fn validate_runtime_binding(&self, handle_slot: u32, handle_generation: u32) -> ContractResult<()> {
        reject_if(
            self.handle_slot != handle_slot || self.handle_generation != handle_generation,
            ContractError::BrainOwnershipMismatch,
        )
    }
    pub fn rebind_weight_only_policy_authority(
        &self,
        work: &BrainWorkReceipt,
        policy: &BrainActivityPolicyV1,
        previous: &BrainPhenotype,
        next: &BrainPhenotype,
        execution: &BrainExecutionBudget,
    ) -> ContractResult<(Self, BrainWorkReceipt)> {
        crate::validate_weight_only_policy_successor(previous, next)?;
        policy.validate_contract()?;
        let record_policy = BrainActivityPolicyV1::for_version_and_digest(self.policy_version, self.policy_digest)?;
        bail_if!(record_policy.policy_version > policy.policy_version, BrainActivityPolicyMismatch);
        self.validate_for(previous, execution)?;
        work.validate_for(&record_policy, self)?;
        let mut rebound = self.clone();
        rebound.route_schedule_digest = route_schedule_digest(next, self.microsteps, &self.enabled_route_ids);
        rebound.decision_digest = rebound.recompute_digest();
        rebound.validate_for(next, execution)?;
        let mut rebound_work = work.clone();
        rebound_work.route_schedule_digest = rebound.route_schedule_digest;
        rebound_work.receipt_digest = rebound_work.recompute_digest();
        rebound_work.validate_for(&record_policy, &rebound)?;
        Ok((rebound, rebound_work))
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(DECISION_DOMAIN);
        d.write_u16s(&[self.schema_version, self.policy_version]);
        self.dispatch_identity().write_common(&mut d);
        d.write_u8s(&[self.level.raw(), self.microsteps]);
        d.write_seq(&self.enabled_route_ids, |d, &route| d.write_u16(route));
        d.write_u64s(&self.pressure_digest);
        d.write_u64s(&self.route_schedule_digest);
        d.write_u64s(&self.policy_digest);
        d.finish256()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainWorkReceipt {
    pub schema_version: u16,
    pub class_id_raw: u16,
    pub organism_id_raw: u64,
    pub tick: u64,
    pub handle_slot: u32,
    pub handle_generation: u32,
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
    pub sequence_cursor: u64,
    pub counters: BrainWorkCounters,
    pub route_schedule_digest: [u64; 4],
    pub neural_cost_q24: u64,
    pub atp_before_q16: u32,
    pub atp_debit_q16: u32,
    pub atp_after_q16: u32,
    pub receipt_digest: [u64; 4],
}

impl BrainWorkReceipt {
    pub fn try_new(
        policy: &BrainActivityPolicyV1,
        decision: &NeuralThrottleDecision,
        counters: BrainWorkCounters,
        atp_before_q16: u32,
    ) -> ContractResult<Self> {
        policy.validate_contract()?;
        bail_if!(
            counters.microsteps != u32::from(decision.microsteps) || atp_before_q16 > BRAIN_ATP_Q16_MAX,
            BrainActivitySequenceMismatch,
        );
        let neural_cost_q24 = policy.cost.neural_cost_q24(&counters)?;
        let atp_debit_q16 = policy.cost.q24_to_atp_q16_round_half_up(neural_cost_q24)?;
        let atp_after_q16 = atp_before_q16.checked_sub(atp_debit_q16).ok_or(ContractError::BrainAtpExhausted)?;
        let mut receipt = Self {
            schema_version: policy.schema_version,
            class_id_raw: decision.class_id_raw,
            organism_id_raw: decision.organism_id_raw,
            tick: decision.tick,
            handle_slot: decision.handle_slot,
            handle_generation: decision.handle_generation,
            dispatch_generation: decision.dispatch_generation,
            frame_digest: decision.frame_digest,
            sequence_cursor: decision.sequence_cursor,
            counters,
            route_schedule_digest: decision.route_schedule_digest,
            neural_cost_q24,
            atp_before_q16,
            atp_debit_q16,
            atp_after_q16,
            receipt_digest: [0; 4],
        };
        receipt.receipt_digest = receipt.recompute_digest();
        receipt.validate_for(policy, decision)?;
        Ok(receipt)
    }
    pub fn validate_for(
        &self,
        policy: &BrainActivityPolicyV1,
        decision: &NeuralThrottleDecision,
    ) -> ContractResult<()> {
        policy.validate_contract()?;
        let expected_cost = policy.cost.neural_cost_q24(&self.counters)?;
        let expected_debit = policy.cost.q24_to_atp_q16_round_half_up(expected_cost)?;
        reject_if(
            self.schema_version != policy.schema_version
                || self.class_id_raw != decision.class_id_raw
                || self.organism_id_raw != decision.organism_id_raw
                || self.tick != decision.tick
                || self.handle_slot != decision.handle_slot
                || self.handle_generation != decision.handle_generation
                || self.dispatch_generation != decision.dispatch_generation
                || self.frame_digest != decision.frame_digest
                || self.sequence_cursor != decision.sequence_cursor
                || self.counters.microsteps != u32::from(decision.microsteps)
                || self.route_schedule_digest != decision.route_schedule_digest
                || self.neural_cost_q24 != expected_cost
                || self.atp_debit_q16 != expected_debit
                || self.atp_before_q16.checked_sub(expected_debit) != Some(self.atp_after_q16)
                || self.receipt_digest == [0; 4]
                || self.receipt_digest != self.recompute_digest(),
            BrainActivitySequenceMismatch,
        )
    }
    pub fn validate_runtime_binding(&self, handle_slot: u32, handle_generation: u32) -> ContractResult<()> {
        reject_if(
            self.handle_slot != handle_slot || self.handle_generation != handle_generation,
            ContractError::BrainOwnershipMismatch,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(WORK_RECEIPT_DOMAIN);
        d.write_u16s(&[self.schema_version, self.class_id_raw]);
        d.write_u64s(&[self.organism_id_raw, self.tick]);
        d.write_u32s(&[self.handle_slot, self.handle_generation]);
        d.write_u64(self.dispatch_generation);
        d.write_u64s(&self.frame_digest);
        d.write_u64(self.sequence_cursor);
        d.write_u32(self.counters.microsteps);
        d.write_u64s(&[
            self.counters.neuron_updates,
            self.counters.tile_visits,
            self.counters.synapse_ops,
            self.counters.decoder_candidate_ops,
            self.counters.memory_context_ops,
        ]);
        d.write_u64s(&self.route_schedule_digest);
        d.write_u64(self.neural_cost_q24);
        d.write_u32s(&[self.atp_before_q16, self.atp_debit_q16, self.atp_after_q16]);
        d.finish256()
    }
}

fn route_schedule_digest(phenotype: &BrainPhenotype, microsteps: u8, enabled_route_ids: &[u16]) -> [u64; 4] {
    let mut d = ROUTE_DIGEST_SEEDS;
    for word in phenotype.phenotype_hash().0.into_iter().flat_map(|w| [w as u32, (w >> 32) as u32]) {
        mix_route_digest_word(&mut d, word);
    }
    mix_route_digest_word(&mut d, u32::from(microsteps));
    mix_route_digest_word(&mut d, u32::try_from(enabled_route_ids.len()).unwrap_or(u32::MAX));
    for &route in enabled_route_ids {
        mix_route_digest_word(&mut d, u32::from(route));
    }
    [
        u64::from(d[0]) | (u64::from(d[1]) << 32),
        u64::from(d[2]) | (u64::from(d[3]) << 32),
        u64::from(d[4]) | (u64::from(d[5]) << 32),
        u64::from(d[6]) | (u64::from(d[7]) << 32),
    ]
}

fn mix_route_digest_word(digest: &mut [u32; 8], word: u32) {
    for (lane, value) in digest.iter_mut().enumerate() {
        *value = (value.wrapping_add(ROUTE_DIGEST_SALTS[lane]) ^ word).wrapping_mul(ROUTE_DIGEST_PRIME);
    }
}

fn q16_fraction(numerator: u64, denominator: u64) -> ContractResult<u32> {
    bail_if!(denominator == 0 || numerator > denominator, BrainActivityPolicyMismatch);
    let scaled = u128::from(numerator).checked_shl(16).ok_or(BrainActivityPolicyMismatch)? / u128::from(denominator);
    u32::try_from(scaled.min(u128::from(BRAIN_ATP_Q16_MAX))).map_err(|_| BrainActivityPolicyMismatch)
}

fn threshold_bucket<T: Ord>(v: T, t: [T; 3]) -> u8 {
    t.iter().take_while(|x| &v >= *x).count() as u8
}

fn descending_atp_bucket(v: u32, t: [u32; 3]) -> u8 {
    t.iter().take_while(|&&x| v < x).count() as u8
}

const THROTTLE_CHECKPOINT_DOMAIN: &[u8] = b"alife.gpu.throttle-checkpoint.v1";
pub const PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION: u16 = 1;
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableThrottleCheckpoint {
    pub schema_version: u16,
    pub policy_version: u16,
    pub organism_id_raw: u64,
    pub tick: u64,
    pub class_id_raw: u16,
    pub sequence_cursor: u64,
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
    pub source_dispatch_generation: u64,
    pub source_frame_digest: [u64; 4],
    pub completed_gpu_time_ns: u64,
    pub queue_depth: u32,
    pub logical_heap_pressure_q16: u32,
    pub brain_atp_fraction_q16: u32,
    pub level: NeuralThrottleLevel,
    pub microsteps: u8,
    pub enabled_route_ids: Vec<u16>,
    pub route_schedule_digest: [u64; 4],
    pub work: BrainWorkCounters,
    pub neural_cost_q24: u64,
    pub atp_before_q16: u32,
    pub atp_debit_q16: u32,
    pub atp_after_q16: u32,
    pub policy_digest: [u64; 4],
    pub portable_digest: [u64; 4],
}

impl PortableThrottleCheckpoint {
    pub fn seal(mut self) -> ContractResult<Self> {
        self.portable_digest = self.recompute_digest();
        self.validate()?;
        Ok(self)
    }
    pub fn validate(&self) -> ContractResult<()> {
        let policy = BrainActivityPolicyV1::for_version_and_digest(self.policy_version, self.policy_digest)?;
        policy.validate_contract()?;
        let expected_cost = policy.cost.neural_cost_q24(&self.work)?;
        let expected_debit = policy.cost.q24_to_atp_q16_round_half_up(expected_cost)?;
        let expected_level = NeuralThrottleLevel::from_buckets(policy.pressure_buckets(
            self.completed_gpu_time_ns,
            self.queue_depth,
            self.logical_heap_pressure_q16,
            self.brain_atp_fraction_q16,
        ));
        reject_if(
            self.schema_version != PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION
                || self.policy_version != policy.policy_version
                || self.policy_digest != policy.policy_digest
                || self.organism_id_raw == 0
                || BrainCapacityClass::production_for_id(BrainClassId(self.class_id_raw)).is_err()
                || self.sequence_cursor == 0
                || self.dispatch_generation == 0
                || self.frame_digest == [0; 4]
                || self.source_dispatch_generation >= self.dispatch_generation
                || ((self.source_dispatch_generation == 0) != (self.source_frame_digest == [0; 4]))
                || self.logical_heap_pressure_q16 > BRAIN_ATP_Q16_MAX
                || self.brain_atp_fraction_q16 > BRAIN_ATP_Q16_MAX
                || self.level != expected_level
                || self.microsteps == 0
                || self.work.microsteps != u32::from(self.microsteps)
                || self.enabled_route_ids.is_empty()
                || !self.enabled_route_ids.windows(2).all(|p| p[0] < p[1])
                || self.route_schedule_digest == [0; 4]
                || self.neural_cost_q24 != expected_cost
                || self.atp_debit_q16 != expected_debit
                || self.atp_before_q16.checked_sub(expected_debit) != Some(self.atp_after_q16)
                || self.portable_digest == [0; 4]
                || self.portable_digest != self.recompute_digest(),
            BrainActivitySequenceMismatch,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(THROTTLE_CHECKPOINT_DOMAIN);
        d.write_u16s(&[self.schema_version, self.policy_version]);
        d.write_u64s(&[self.organism_id_raw, self.tick]);
        d.write_u16(self.class_id_raw);
        d.write_u64s(&[self.sequence_cursor, self.dispatch_generation]);
        d.write_u64s(&self.frame_digest);
        d.write_u64(self.source_dispatch_generation);
        d.write_u64s(&self.source_frame_digest);
        d.write_u64(self.completed_gpu_time_ns);
        d.write_u32s(&[self.queue_depth, self.logical_heap_pressure_q16, self.brain_atp_fraction_q16]);
        d.write_u8s(&[self.level.raw(), self.microsteps]);
        d.write_seq(&self.enabled_route_ids, |d, &route| d.write_u16(route));
        d.write_u64s(&self.route_schedule_digest);
        d.write_u32(self.work.microsteps);
        d.write_u64s(&[
            self.work.neuron_updates,
            self.work.tile_visits,
            self.work.synapse_ops,
            self.work.decoder_candidate_ops,
            self.work.memory_context_ops,
            self.neural_cost_q24,
        ]);
        d.write_u32s(&[self.atp_before_q16, self.atp_debit_q16, self.atp_after_q16]);
        d.write_u64s(&self.policy_digest);
        d.finish256()
    }
}

//! GPU eligibility transaction ABI and bounded public receipts.

use alife_core::{
    validate_outcome_credit_schema, ActionId, CandidateActionFamily, CandidateFeatureDigest, CanonicalDigestBuilder,
    ContractError, ContractResult, ExperienceSequenceId, OrganismId, OutcomeCreditPacket, PerceptionFrameDigest,
    PhenotypeHash, SchemaVersions, Tick,
};
use bytemuck::{Pod, Zeroable};

use crate::{join_pair, join_u32x4, join_u32x8, join_u64, read_pod_words, split_u64, split_u64x2, split_u64x4};

pub const GPU_LEARNING_HEADER_WORDS: usize = 20;
pub const GPU_PENDING_ELIGIBILITY_WORDS: usize = 36;
pub const GPU_OUTCOME_CREDIT_WORDS: usize = 44;
pub const GPU_FAST_PLASTICITY_COMMIT_WORDS: usize = 16;
pub const GPU_FAST_PLASTICITY_COMMIT_BYTES: usize = GPU_FAST_PLASTICITY_COMMIT_WORDS * 4;
const GPU_FAST_PLASTICITY_GUARD_REJECTED_STATUS: u32 = 512;
pub const GPU_CLOSED_LOOP_TICK_READBACK_BYTES: usize =
    std::mem::size_of::<crate::GpuSelectionRecord>() + std::mem::size_of::<crate::GpuSpeechPayloadRecord>();
pub const GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES: usize =
    if GPU_FAST_PLASTICITY_COMMIT_BYTES > GPU_CLOSED_LOOP_TICK_READBACK_BYTES {
        GPU_FAST_PLASTICITY_COMMIT_BYTES
    } else {
        GPU_CLOSED_LOOP_TICK_READBACK_BYTES
    };
pub const CLOSED_LOOP_ELIGIBILITY_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_eligibility.wgsl")
);

const PENDING_RECEIPT_DOMAIN: &[u8] = b"alife.gpu.pending-eligibility-receipt.v1";
const DISCARD_RECEIPT_DOMAIN: &[u8] = b"alife.gpu.pending-eligibility-discard.v1";
const AUTHORITY_RECEIPT_DOMAIN: &[u8] = b"alife.gpu.authority-receipt.v1";
pub const GPU_AUTHORITY_RECEIPT_SCHEMA_VERSION: u16 = 1;

macro_rules! learning_pod {
    ($(#[$meta:meta])* $vis:vis float $name:ident { $($field:ident : $ty:ty),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(C, align(16))]
        #[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
        $vis struct $name { $(pub $field: $ty),+ }
        impl $name {
            pub(crate) fn words(&self) -> &[u32] { bytemuck::cast_slice(std::slice::from_ref(self)) }
        }
    };
    ($(#[$meta:meta])* pub(crate) $name:ident { $($field:ident : $ty:ty),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(C, align(16))]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
        pub(crate) struct $name { $(pub $field: $ty),+ }
        impl $name {
            pub(crate) fn from_words(words: &[u32]) -> Result<Self, crate::GpuClosedLoopError> { read_pod_words(words) }
        }
    };
    ($(#[$meta:meta])* pub $name:ident { $($field:ident : $ty:ty),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(C, align(16))]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
        pub struct $name { $(pub $field: $ty),+ }
        impl $name {
            pub fn from_words(words: &[u32]) -> Result<Self, crate::GpuClosedLoopError> { read_pod_words(words) }
            pub fn words(&self) -> &[u32] { bytemuck::cast_slice(std::slice::from_ref(self)) }
        }
    };
}

learning_pod!(
    /// Exact post-outcome credit row consumed by the production plasticity WGSL.
    pub float GpuOutcomeCreditRecord {
        schema_version: u32, selected_candidate_and_family: u32, organism_id: [u32; 2], phenotype_hash: [u32; 8],
        sequence_id: [u32; 2], originating_tick: [u32; 2], outcome_tick: [u32; 2], selected_action: u32,
        active_activation_side: u32, candidate_feature_digest: [u32; 4], frame_digest: [u32; 8],
        dispatch_generation: [u32; 2], prediction_residual: f32, pain: f32, homeostatic_improvement: f32,
        frustration: f32, novelty: f32, social_consequence: f32, biochemical_appetitive: f32,
        biochemical_aversive: f32, reserved: [u32; 2]
    }
);

impl TryFrom<&OutcomeCreditPacket> for GpuOutcomeCreditRecord {
    type Error = ContractError;

    fn try_from(packet: &OutcomeCreditPacket) -> Result<Self, Self::Error> {
        bail_if!(
            packet.policy_backend() != alife_core::PolicyBackend::NeuralClosedLoopGpu,
            ContractError::LearningEvidenceMismatch
        );
        validate_outcome_credit_schema(packet)?;
        packet.organism_id().validate()?;
        packet.sequence_id().validate()?;
        packet.selected_action().validate()?;
        let family = CandidateActionFamily::try_from_raw(packet.selected_family().raw())?;
        let c = *packet.modulator().lanes();
        bail_if!(c.iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
        bail_if!(
            c.iter().any(|v| !(-1.0..=1.0).contains(v))
                || packet.active_activation_side() > 1
                || packet.dispatch_generation() == 0
                || packet.outcome_tick().raw() <= packet.originating_tick().raw()
                || packet.phenotype_hash() == PhenotypeHash([0; 4])
                || packet.frame_digest() == PerceptionFrameDigest([0; 4])
                || packet.candidate_feature_digest() == CandidateFeatureDigest([0; 2]),
            ContractError::LearningEvidenceMismatch
        );
        Ok(Self {
            schema_version: u32::from(packet.schema_version()),
            selected_candidate_and_family: pack_candidate_index_and_family(packet.selected_candidate(), family),
            organism_id: split_u64(packet.organism_id().raw()),
            phenotype_hash: split_u64x4(packet.phenotype_hash().0),
            sequence_id: split_u64(packet.sequence_id().raw()),
            originating_tick: split_u64(packet.originating_tick().raw()),
            outcome_tick: split_u64(packet.outcome_tick().raw()),
            selected_action: packet.selected_action().raw(),
            active_activation_side: u32::from(packet.active_activation_side()),
            candidate_feature_digest: split_u64x2(packet.candidate_feature_digest().0),
            frame_digest: split_u64x4(packet.frame_digest().0),
            dispatch_generation: split_u64(packet.dispatch_generation()),
            prediction_residual: c[0],
            pain: c[1],
            homeostatic_improvement: c[2],
            frustration: c[3],
            novelty: c[4],
            social_consequence: c[5],
            biochemical_appetitive: c[6],
            biochemical_aversive: c[7],
            reserved: [0; 2],
        })
    }
}

// Compact GPU-side commit proof spanning slot diagnostic and selection rows.
learning_pod!(pub(crate) GpuFastPlasticityCommitRecord {
    schema_version: u32, slot: u32, slot_generation: u32, status: u32, input_fast_generation: [u32; 2],
    output_fast_generation: [u32; 2], output_eligibility_generation: [u32; 2], replay_generation: [u32; 2],
    transaction_generation: [u32; 2], fast_weights_changed: u32, max_abs_delta_bits: u32
});

impl GpuFastPlasticityCommitRecord {
    pub(crate) const fn input_fast_generation(&self) -> u64 {
        join_pair(self.input_fast_generation)
    }
    pub(crate) const fn output_fast_generation(&self) -> u64 {
        join_pair(self.output_fast_generation)
    }
    pub(crate) const fn output_eligibility_generation(&self) -> u64 {
        join_pair(self.output_eligibility_generation)
    }
    pub(crate) const fn replay_generation(&self) -> u64 {
        join_pair(self.replay_generation)
    }
    pub(crate) const fn transaction_generation(&self) -> u64 {
        join_pair(self.transaction_generation)
    }
    pub(crate) const fn max_abs_delta(&self) -> f32 {
        f32::from_bits(self.max_abs_delta_bits)
    }
    pub(crate) const fn guard_rejection_payload(&self) -> Option<[u64; 4]> {
        if self.status != GPU_FAST_PLASTICITY_GUARD_REJECTED_STATUS {
            return None;
        }
        Some([
            self.output_fast_generation[0] as u64,
            self.output_fast_generation[1] as u64,
            self.output_eligibility_generation[0] as u64,
            self.output_eligibility_generation[1] as u64,
        ])
    }
}

/// Host-visible proof of one committed GPU waking-learning transaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuLearningReceipt {
    pub handle: crate::GpuBrainHandle,
    pub sequence_id: ExperienceSequenceId,
    pub dispatch_generation: u64,
    pub active_activation_side: u8,
    pub input_fast_generation: u64,
    pub output_fast_generation: u64,
    pub output_eligibility_generation: u64,
    pub replay_journal_generation: u64,
    pub transaction_generation: u64,
    pub fast_weights_changed: u32,
    pub max_abs_delta: f32,
    pub hardware_receipt_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuAuthorityCommitEvidenceV1 {
    LearningCommitted {
        input_fast_generation: u64,
        output_fast_generation: u64,
        output_eligibility_generation: u64,
        replay_journal_generation: u64,
        transaction_generation: u64,
        hardware_receipt_generation: u64,
    },
    #[cfg(feature = "hot-weight-workbench")]
    LearningDiscarded {
        transaction_generation: u64,
        hardware_receipt_generation: u64,
        pending_receipt_digest: [u64; 4],
    },
    LearningRetained {
        active_eligibility_generation: u64,
        staging_eligibility_generation: u64,
        transaction_generation: u64,
        hardware_receipt_generation: u64,
        pending_receipt_digest: [u64; 4],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuAuthorityReceiptV1 {
    schema_version: u16,
    class_id_raw: u32,
    slot: u32,
    slot_generation: u32,
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    sequence_id: ExperienceSequenceId,
    originating_tick: Tick,
    outcome_tick: Tick,
    dispatch_generation: u64,
    active_activation_side: u8,
    patch_digest: [u64; 4],
    evidence: GpuAuthorityCommitEvidenceV1,
    receipt_digest: [u64; 4],
}

impl GpuAuthorityReceiptV1 {
    #[expect(
        clippy::too_many_arguments,
        reason = "authority receipt binds pending eligibility, commit generations, and sealed outcome identity separately"
    )]
    pub(crate) fn from_backend_validated(
        handle: crate::GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        current_transaction_generation: u64,
        hardware_receipt_generation: u64,
        sequence_id: ExperienceSequenceId,
        outcome_tick: Tick,
        patch_digest: [u64; 4],
    ) -> ContractResult<Self> {
        let id = pending.identity();
        let evidence = match learning {
            Some(l) => GpuAuthorityCommitEvidenceV1::LearningCommitted {
                input_fast_generation: l.input_fast_generation,
                output_fast_generation: l.output_fast_generation,
                output_eligibility_generation: l.output_eligibility_generation,
                replay_journal_generation: l.replay_journal_generation,
                transaction_generation: l.transaction_generation,
                hardware_receipt_generation: l.hardware_receipt_generation,
            },
            None => GpuAuthorityCommitEvidenceV1::LearningRetained {
                active_eligibility_generation: id.active_eligibility_generation(),
                staging_eligibility_generation: id.staging_eligibility_generation(),
                transaction_generation: current_transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest: pending.receipt_digest(),
            },
        };
        Self::from_evidence(handle, pending, sequence_id, outcome_tick, patch_digest, evidence)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn from_backend_discard_validated(
        handle: crate::GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        transaction_generation: u64,
        hardware_receipt_generation: u64,
        sequence_id: ExperienceSequenceId,
        outcome_tick: Tick,
        patch_digest: [u64; 4],
    ) -> ContractResult<Self> {
        Self::from_evidence(
            handle,
            pending,
            sequence_id,
            outcome_tick,
            patch_digest,
            GpuAuthorityCommitEvidenceV1::LearningDiscarded {
                transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest: pending.receipt_digest(),
            },
        )
    }

    fn from_evidence(
        handle: crate::GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        sequence_id: ExperienceSequenceId,
        outcome_tick: Tick,
        patch_digest: [u64; 4],
        evidence: GpuAuthorityCommitEvidenceV1,
    ) -> ContractResult<Self> {
        let id = pending.identity();
        let mut receipt = Self {
            schema_version: GPU_AUTHORITY_RECEIPT_SCHEMA_VERSION,
            class_id_raw: u32::from(handle.class_id().raw()),
            slot: handle.slot(),
            slot_generation: handle.generation(),
            organism_id: handle.organism_id(),
            phenotype_hash: handle.phenotype_hash(),
            sequence_id,
            originating_tick: id.originating_tick(),
            outcome_tick,
            dispatch_generation: id.dispatch_generation(),
            active_activation_side: id.active_activation_side(),
            patch_digest,
            evidence,
            receipt_digest: [0; 4],
        };
        receipt.receipt_digest = receipt.recompute_digest();
        receipt.validate()?;
        Ok(receipt)
    }

    alife_core::copy_getters! {
        schema_version: u16,
        receipt_digest: [u64; 4],
        evidence: GpuAuthorityCommitEvidenceV1,
    }

    pub fn validate(&self) -> ContractResult<()> {
        let ok = match self.evidence {
            GpuAuthorityCommitEvidenceV1::LearningCommitted {
                input_fast_generation,
                output_fast_generation,
                output_eligibility_generation,
                replay_journal_generation,
                transaction_generation,
                hardware_receipt_generation,
            } => {
                input_fast_generation > 0
                    && input_fast_generation.checked_add(1) == Some(output_fast_generation)
                    && output_eligibility_generation > 0
                    && replay_journal_generation > 0
                    && transaction_generation > 0
                    && hardware_receipt_generation > 0
            }
            GpuAuthorityCommitEvidenceV1::LearningRetained {
                active_eligibility_generation,
                staging_eligibility_generation,
                transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest,
            } => {
                active_eligibility_generation > 0
                    && active_eligibility_generation.checked_add(1) == Some(staging_eligibility_generation)
                    && transaction_generation > 0
                    && hardware_receipt_generation > 0
                    && pending_receipt_digest != [0; 4]
            }
            #[cfg(feature = "hot-weight-workbench")]
            GpuAuthorityCommitEvidenceV1::LearningDiscarded {
                transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest,
            } => transaction_generation > 0 && hardware_receipt_generation > 0 && pending_receipt_digest != [0; 4],
        };
        alife_core::reject_if(
            !ok || self.schema_version != GPU_AUTHORITY_RECEIPT_SCHEMA_VERSION
                || self.class_id_raw == 0
                || self.slot_generation == 0
                || self.organism_id.raw() == 0
                || self.phenotype_hash == PhenotypeHash([0; 4])
                || self.sequence_id.raw() == 0
                || self.outcome_tick.raw() <= self.originating_tick.raw()
                || self.dispatch_generation == 0
                || self.active_activation_side > 1
                || self.patch_digest == [0; 4]
                || self.receipt_digest == [0; 4]
                || self.receipt_digest != self.recompute_digest(),
            ContractError::LearningEvidenceMismatch,
        )
    }

    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(AUTHORITY_RECEIPT_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32s(&[self.class_id_raw, self.slot, self.slot_generation]);
        d.write_u64(self.organism_id.raw());
        d.write_u64s(&self.phenotype_hash.0);
        d.write_u64s(&[
            self.sequence_id.raw(),
            self.originating_tick.raw(),
            self.outcome_tick.raw(),
            self.dispatch_generation,
        ]);
        d.write_u8(self.active_activation_side);
        d.write_u64s(&self.patch_digest);
        match self.evidence {
            GpuAuthorityCommitEvidenceV1::LearningCommitted {
                input_fast_generation,
                output_fast_generation,
                output_eligibility_generation,
                replay_journal_generation,
                transaction_generation,
                hardware_receipt_generation,
            } => {
                d.write_u8(1);
                d.write_u64s(&[
                    input_fast_generation,
                    output_fast_generation,
                    output_eligibility_generation,
                    replay_journal_generation,
                    transaction_generation,
                    hardware_receipt_generation,
                ]);
            }
            #[cfg(feature = "hot-weight-workbench")]
            GpuAuthorityCommitEvidenceV1::LearningDiscarded {
                transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest,
            } => {
                d.write_u8(3);
                d.write_u64s(&[transaction_generation, hardware_receipt_generation]);
                d.write_u64s(&pending_receipt_digest);
            }
            GpuAuthorityCommitEvidenceV1::LearningRetained {
                active_eligibility_generation,
                staging_eligibility_generation,
                transaction_generation,
                hardware_receipt_generation,
                pending_receipt_digest,
            } => {
                d.write_u8(2);
                d.write_u64s(&[
                    active_eligibility_generation,
                    staging_eligibility_generation,
                    transaction_generation,
                    hardware_receipt_generation,
                ]);
                d.write_u64s(&pending_receipt_digest);
            }
        }
        d.finish256()
    }
}

learning_pod!(pub GpuLearningHeader {
    schema_version: u32, class_id: u32, slot: u32, slot_generation: u32, brain_slot_index: u32,
    active_activation_side: u32, dispatch_generation_lo: u32, dispatch_generation_hi: u32, candidate_count: u32,
    candidate_offset: u32, decoder_learning_input_offset: u32, selection_offset: u32, outcome_offset: u32,
    recurrent_synapse_count: u32, decoder_synapse_count: u32, decoder_input_stride: u32,
    pending_eligibility_offset: u32, scheduled_tile_visits: u32, scheduled_synapse_ops: u32, scheduled_work_checksum: u32
});
impl GpuLearningHeader {
    pub const fn dispatch_generation(&self) -> u64 {
        join_u64(self.dispatch_generation_lo, self.dispatch_generation_hi)
    }
}

learning_pod!(pub GpuPendingEligibilityRecord {
    schema_version: u32, slot: u32, slot_generation: u32, active_activation_side: u32,
    phenotype_hash: [u32; 8], organism_id: [u32; 2], dispatch_generation: [u32; 2], originating_tick: [u32; 2],
    frame_digest: [u32; 8], candidate_index_and_family: u32, action_id: u32, candidate_feature_digest: [u32; 4],
    active_eligibility_generation: [u32; 2], staging_eligibility_generation: [u32; 2]
});

learning_pod!(pub GpuEligibilityDiscardRecord {
    schema_version: u32, slot: u32, slot_generation: u32, status: u32, active_eligibility_bank: u32,
    reserved: u32, active_eligibility_generation: [u32; 2], discarded_staging_generation: [u32; 2],
    transaction_generation: [u32; 2]
});

impl GpuEligibilityDiscardRecord {
    pub const fn active_eligibility_generation(&self) -> u64 {
        join_pair(self.active_eligibility_generation)
    }
    pub const fn discarded_staging_generation(&self) -> u64 {
        join_pair(self.discarded_staging_generation)
    }
    pub const fn transaction_generation(&self) -> u64 {
        join_pair(self.transaction_generation)
    }
}

impl GpuPendingEligibilityRecord {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn template(
        slot: u32,
        slot_generation: u32,
        active_activation_side: u8,
        phenotype_hash: PhenotypeHash,
        organism_id: OrganismId,
        dispatch_generation: u64,
        originating_tick: Tick,
        frame_digest: PerceptionFrameDigest,
        active_eligibility_generation: u64,
        staging_eligibility_generation: u64,
    ) -> ContractResult<Self> {
        organism_id.validate()?;
        bail_if!(
            slot_generation == 0
                || active_activation_side > 1
                || dispatch_generation == 0
                || active_eligibility_generation == 0
                || active_eligibility_generation.checked_add(1) != Some(staging_eligibility_generation)
                || phenotype_hash == PhenotypeHash([0; 4])
                || frame_digest == PerceptionFrameDigest([0; 4]),
            ContractError::InvalidDecisionEvidence
        );
        Ok(Self {
            schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
            slot,
            slot_generation,
            active_activation_side: u32::from(active_activation_side),
            phenotype_hash: split_u64x4(phenotype_hash.0),
            organism_id: split_u64(organism_id.raw()),
            dispatch_generation: split_u64(dispatch_generation),
            originating_tick: split_u64(originating_tick.raw()),
            frame_digest: split_u64x4(frame_digest.0),
            candidate_index_and_family: u32::MAX,
            action_id: 0,
            candidate_feature_digest: [0; 4],
            active_eligibility_generation: split_u64(active_eligibility_generation),
            staging_eligibility_generation: split_u64(staging_eligibility_generation),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingEligibilityIdentity {
    handle_generation: u32,
    phenotype_hash: PhenotypeHash,
    pub(crate) checkpoint: alife_core::checkpoint::PendingEligibilityCheckpoint,
}

impl PendingEligibilityIdentity {
    alife_core::copy_getters! { handle_generation: u32, phenotype_hash: PhenotypeHash }

    fn write_canonical(&self, d: &mut CanonicalDigestBuilder) {
        d.write_u32(self.handle_generation);
        d.write_u64s(&self.phenotype_hash.0);
        self.checkpoint.write_canonical(d);
    }
}

impl std::ops::Deref for PendingEligibilityIdentity {
    type Target = alife_core::checkpoint::PendingEligibilityCheckpoint;
    fn deref(&self) -> &Self::Target {
        &self.checkpoint
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingEligibilityReceipt {
    identity: PendingEligibilityIdentity,
    receipt_digest: [u64; 4],
}

impl PendingEligibilityReceipt {
    fn from_identity(identity: PendingEligibilityIdentity) -> Self {
        let mut d = CanonicalDigestBuilder::new(PENDING_RECEIPT_DOMAIN);
        identity.write_canonical(&mut d);
        Self { identity, receipt_digest: d.finish256() }
    }

    pub(crate) fn with_joint_selection(
        mut self,
        joint: Option<alife_core::JointActionSelectionV1>,
    ) -> ContractResult<Self> {
        self.identity.checkpoint = self.identity.checkpoint.with_joint_selection(joint)?;
        Ok(Self::from_identity(self.identity))
    }

    pub const fn identity(&self) -> &PendingEligibilityIdentity {
        &self.identity
    }
    pub const fn receipt_digest(&self) -> [u64; 4] {
        self.receipt_digest
    }

    pub(crate) fn from_gpu_record(
        r: GpuPendingEligibilityRecord,
        expected_slot: u32,
        expected_organism: OrganismId,
        expected_phenotype: PhenotypeHash,
    ) -> ContractResult<Self> {
        let err = ContractError::InvalidDecisionEvidence;
        let phenotype_hash = PhenotypeHash(join_u32x8(r.phenotype_hash));
        let organism_id = OrganismId(join_pair(r.organism_id));
        let dispatch_generation = join_pair(r.dispatch_generation);
        let originating_tick = Tick::new(join_pair(r.originating_tick));
        let frame_digest = PerceptionFrameDigest(join_u32x8(r.frame_digest));
        let candidate_index = u16::try_from(r.candidate_index_and_family & 0xffff).map_err(|_| err)?;
        let action_family = CandidateActionFamily::try_from_raw(((r.candidate_index_and_family >> 16) & 0xff) as u8)?;
        let action_id = ActionId(r.action_id);
        action_id.validate()?;
        let candidate_feature_digest = CandidateFeatureDigest(join_u32x4(r.candidate_feature_digest));
        let active_eligibility_generation = join_pair(r.active_eligibility_generation);
        let staging_eligibility_generation = join_pair(r.staging_eligibility_generation);
        let active_activation_side = u8::try_from(r.active_activation_side).map_err(|_| err)?;
        bail_if!(
            r.schema_version != u32::from(SchemaVersions::CURRENT.learning.raw())
                || r.slot != expected_slot
                || r.slot_generation == 0
                || active_activation_side > 1
                || organism_id != expected_organism
                || phenotype_hash != expected_phenotype
                || dispatch_generation == 0
                || frame_digest == PerceptionFrameDigest([0; 4])
                || (r.candidate_index_and_family >> 24) != 0
                || candidate_feature_digest == CandidateFeatureDigest([0; 2])
                || active_eligibility_generation == 0
                || active_eligibility_generation.checked_add(1) != Some(staging_eligibility_generation),
            err
        );
        Ok(Self::from_identity(PendingEligibilityIdentity {
            handle_generation: r.slot_generation,
            phenotype_hash,
            checkpoint: alife_core::checkpoint::PendingEligibilityCheckpoint {
                joint_selection: None,
                dispatch_generation,
                originating_tick,
                frame_digest,
                active_activation_side,
                candidate_index,
                action_id,
                action_family,
                candidate_feature_digest,
                active_eligibility_generation,
                staging_eligibility_generation,
            },
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingEligibilityDiscardReceipt {
    pub identity: PendingEligibilityIdentity,
    pub discarded_staging_generation: u64,
    pub hardware_receipt_generation: u64,
    pub receipt_digest: [u64; 4],
}

impl PendingEligibilityDiscardReceipt {
    pub(crate) fn new(identity: PendingEligibilityIdentity, hardware_receipt_generation: u64) -> Self {
        let mut d = CanonicalDigestBuilder::new(DISCARD_RECEIPT_DOMAIN);
        identity.write_canonical(&mut d);
        d.write_u64s(&[identity.staging_eligibility_generation, hardware_receipt_generation]);
        Self {
            identity,
            discarded_staging_generation: identity.staging_eligibility_generation,
            hardware_receipt_generation,
            receipt_digest: d.finish256(),
        }
    }
}

pub const fn pack_candidate_index_and_family(candidate_index: u16, family: CandidateActionFamily) -> u32 {
    candidate_index as u32 | ((family.raw() as u32) << 16)
}
pub(crate) fn phenotype_hash_from_gpu_words(v: [u32; 8]) -> PhenotypeHash {
    PhenotypeHash(join_u32x8(v))
}

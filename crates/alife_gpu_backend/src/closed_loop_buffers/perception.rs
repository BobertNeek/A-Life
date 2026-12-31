use alife_core::{CandidateObservationRef, PerceptionFrame, CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES};

use super::{
    GpuBrainSlot, GpuBrainSlotRecord, GpuCandidateRecord, GpuClosedLoopError, GpuPerceptionHeader,
    GPU_CLOSED_LOOP_LAYOUT_VERSION,
};
use crate::closed_loop_memory::GpuPerceptionFrameBinding;
use crate::{add_u32, split_u64, to_u32, GpuResult};

const FIXED_FRAME_LANES: u32 = 77;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuOffsetDomain {
    Local,
    Rebased { dispatch_base: u32, frame_base: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPerceptionUpload {
    pub header: GpuPerceptionHeader,
    pub candidates: Vec<GpuCandidateRecord>,
    pub frame_payload_words: Vec<u32>,
    pub frame_binding: GpuPerceptionFrameBinding,
    offset_domain: GpuOffsetDomain,
}

impl GpuPerceptionUpload {
    pub fn validate_candidate_count(count: usize) -> GpuResult<()> {
        alife_core::reject_if(count == 0 || count > MAX_ACTION_CANDIDATES, GpuClosedLoopError::CapacityExceeded)
    }

    pub fn try_from_frame(
        frame: &PerceptionFrame,
        slot: &GpuBrainSlot,
        active_activation_side: u32,
    ) -> GpuResult<Self> {
        Self::validate_candidate_count(frame.candidates().len())?;
        bail_if!(active_activation_side > 1, GpuClosedLoopError::MalformedUpload);
        frame.validate().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        bail_if!(
            u32::from(frame.sensor_profile().raw()) != slot.sensor_profile_raw()
                || frame.grounded_orientation_repertoire() != slot.grounded_orientation_repertoire(),
            GpuClosedLoopError::MalformedUpload
        );
        let record = slot.record();
        record.validate_slice_a()?;
        let stride = usize::try_from(slot.decoder_input_stride()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        bail_if!(!(CANDIDATE_FEATURE_COUNT..=64).contains(&stride), GpuClosedLoopError::LayoutMismatch);
        let [tick_lo, tick_hi] = split_u64(frame.tick().raw());
        let header = GpuPerceptionHeader {
            // Dynamic dispatches inherit the slot's GPU layout ABI version.
            schema_version: record.schema_version,
            class_id: record.class_id,
            slot: record.slot,
            slot_generation: record.slot_generation,
            neuron_count: record.neuron_count,
            candidate_count: frame.candidates().len() as u32,
            microstep_count: record.microstep_count,
            active_activation_side,
            tick_lo,
            tick_hi,
            sensory_offset: 0,
            candidate_offset: 16,
            brain_slot_index: slot.brain_slot_index(),
            dispatch_generation_lo: 0,
            dispatch_generation_hi: 0,
            reserved: 0,
        };
        let candidates = frame
            .candidates()
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Ok(GpuCandidateRecord {
                    action_id: c.action_id.raw(),
                    kind: c.kind.raw() as u32,
                    family: c.family.raw() as u32,
                    candidate_index: i as u32,
                    feature_offset: FIXED_FRAME_LANES + to_u32(i * stride)?,
                    observation_slot_or_max: match c.observation {
                        CandidateObservationRef::None => u32::MAX,
                        CandidateObservationRef::ObjectSlot(slot) => slot as u32,
                    },
                    confidence_q16: (c.sensor_confidence.raw() * 65535.0).round() as u32,
                    effort_q16: (c.required_effort.raw() * 65535.0).round() as u32,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut frame_payload_words =
            Vec::with_capacity(FIXED_FRAME_LANES as usize + 256 + frame.candidates().len() * stride);
        frame_payload_words.extend(frame.sensory().channels.as_flat_array().map(f32::to_bits));
        let b = frame.body().neural_projection(frame.sensor_profile());
        frame_payload_words.extend(
            [
                b.pose.translation.x,
                b.pose.translation.y,
                b.pose.translation.z,
                b.pose.rotation.x,
                b.pose.rotation.y,
                b.pose.rotation.z,
                b.pose.rotation.w,
                b.velocity.linear.x,
                b.velocity.linear.y,
                b.velocity.linear.z,
                b.velocity.angular.x,
                b.velocity.angular.y,
                b.velocity.angular.z,
            ]
            .map(f32::to_bits),
        );
        frame_payload_words.extend(frame.homeostasis().drives.to_array().map(f32::to_bits));
        frame_payload_words.extend(frame.homeostasis().hormones.to_array().map(f32::to_bits));
        for c in frame.candidates() {
            frame_payload_words.extend(c.features.0.map(f32::to_bits));
            frame_payload_words.resize(frame_payload_words.len() + stride - CANDIDATE_FEATURE_COUNT, 0);
        }
        // Context banks follow candidate lanes, preserving the 77-lane sensory/body ABI.
        frame_payload_words.extend(frame.sensory().language_prior_neural_lanes().map(f32::to_bits));
        if frame.sensor_profile() == alife_core::SensorProfile::GroundedTerrainObjectPortsV2 {
            let object_lanes = alife_core::visible_object_neural::visible_object_neural_lanes(
                frame.sensor_profile(),
                frame.grounded_object_slots(),
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            frame_payload_words.extend(object_lanes.map(f32::to_bits));
        }
        bail_if!(
            frame_payload_words.len() < FIXED_FRAME_LANES as usize
                || frame_payload_words.iter().any(|bits| !f32::from_bits(*bits).is_finite()),
            GpuClosedLoopError::NonFinitePayload
        );
        Ok(Self {
            header,
            candidates,
            frame_payload_words,
            frame_binding: GpuPerceptionFrameBinding {
                perception_header_index: 0,
                slot: record.slot,
                slot_generation: record.slot_generation,
                tick: frame.tick(),
                candidate_count: frame.candidates().len() as u16,
                base_frame_digest: frame.base_digest(),
                context_digest: frame.context().canonical_digest(),
                final_frame_digest: frame.frame_digest(),
            },
            offset_domain: GpuOffsetDomain::Local,
        })
    }

    pub fn validate_against(&self, frame: &PerceptionFrame, slot: &GpuBrainSlot) -> GpuResult<()> {
        self.header.validate_layout_for_slot(slot.record())?;
        bail_if!(
            self.header.active_activation_side > 1 || self.header.reserved != 0,
            GpuClosedLoopError::MalformedUpload
        );
        let mut expected = Self::try_from_frame(frame, slot, self.header.active_activation_side)?;
        if let GpuOffsetDomain::Rebased { dispatch_base, frame_base } = self.offset_domain {
            expected.rebase(dispatch_base, frame_base)?;
        }
        alife_core::reject_if(self != &expected, GpuClosedLoopError::MalformedUpload)
    }

    /// Rebase local dispatch and frame offsets exactly once when appending to shared heaps.
    pub fn rebase(&mut self, dispatch_word_base: u32, frame_word_base: u32) -> GpuResult<()> {
        bail_if!(self.offset_domain != GpuOffsetDomain::Local, GpuClosedLoopError::InvalidOffsetDomain);
        let candidate_offset = add_u32(self.header.candidate_offset, dispatch_word_base)?;
        let sensory_offset = add_u32(self.header.sensory_offset, frame_word_base)?;
        // Validate every addition before mutation, preserving atomic rejection without allocating.
        for row in &self.candidates {
            add_u32(row.feature_offset, frame_word_base)?;
        }
        self.header.candidate_offset = candidate_offset;
        self.header.sensory_offset = sensory_offset;
        for row in &mut self.candidates {
            row.feature_offset += frame_word_base;
        }
        self.frame_binding.perception_header_index = dispatch_word_base;
        self.offset_domain =
            GpuOffsetDomain::Rebased { dispatch_base: dispatch_word_base, frame_base: frame_word_base };
        Ok(())
    }

    pub const fn offset_domain(&self) -> GpuOffsetDomain {
        self.offset_domain
    }
}

impl GpuPerceptionHeader {
    pub fn validate_layout_for_slot(&self, slot: &GpuBrainSlotRecord) -> GpuResult<()> {
        alife_core::reject_if(
            self.schema_version != GPU_CLOSED_LOOP_LAYOUT_VERSION
                || slot.schema_version != GPU_CLOSED_LOOP_LAYOUT_VERSION,
            GpuClosedLoopError::LayoutMismatch,
        )
    }
}

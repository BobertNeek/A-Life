//! World-issued observation availability, separate from measured feature values.
//! No public constructor/deserialize path: issued only with an actual World frame.
use super::*;
use alife_core::{PerceptionFrameDigest, TrackedObjectId};

#[derive(Clone, Debug, PartialEq)]
pub struct GroundedSourceAvailabilityV1 {
    source: TrackedObjectId,
    known_groups: u8,
    gain_bits: [u32; 3],
}
impl GroundedSourceAvailabilityV1 {
    pub fn source(&self) -> TrackedObjectId {
        self.source
    }
    /// RGB/material/shape/chemical/temperature bits. Unknown is not neutral.
    pub fn known_groups(&self) -> u8 {
        self.known_groups
    }
    pub fn sensor_gain_bits(&self) -> [u32; 3] {
        self.gain_bits
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GroundedAvailabilityFrameV1 {
    owner: OrganismId,
    tick: Tick,
    frame_digest: PerceptionFrameDigest,
    sources: Vec<GroundedSourceAvailabilityV1>,
}
impl GroundedAvailabilityFrameV1 {
    pub fn owner(&self) -> OrganismId {
        self.owner
    }
    pub fn tick(&self) -> Tick {
        self.tick
    }
    pub fn sources(&self) -> &[GroundedSourceAvailabilityV1] {
        &self.sources
    }
    pub fn matches_frame(&self, frame: &PerceptionFrame) -> bool {
        frame.validate().is_ok()
            && frame.frame_digest() == self.frame_digest
            && frame.organism_id() == self.owner
            && frame.tick() == self.tick
    }
}

impl HeadlessWorld {
    /// Read the ordinary current World view, with calibrated availability attached.
    /// This may update ordinary identity tracking, but does not advance physics or
    /// biology. The old frame API and all its serialized values remain unchanged.
    pub fn perception_frame_with_availability_v1(
        &mut self,
        organism_id: OrganismId,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> Result<(PerceptionFrame, GroundedAvailabilityFrameV1), ScaffoldContractError> {
        if !profile.has_terrain_vision() || homeostasis.tick != self.tick {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let tick = self.tick;
        let mut sources = Vec::new();
        let (draft, _) = self.perception_frame_draft_with_availability_sink(
            organism_id,
            tick,
            profile,
            homeostasis,
            None,
            Some(&mut sources),
        )?;
        let frame = draft.finalize(PerceptionContextBlock::empty())?;
        let receipt = GroundedAvailabilityFrameV1 {
            owner: organism_id,
            tick,
            frame_digest: frame.frame_digest(),
            sources,
        };
        Ok((frame, receipt))
    }
}

// Only called from World's actual assembly, with the very snapshot used to
// extract this calibrated frame. Public extractor callers cannot obtain a receipt.
pub(super) fn capture_calibrated_sources(
    sink: &mut Vec<GroundedSourceAvailabilityV1>,
    snapshot: &PhysicalObservationSnapshot,
    grounded: &crate::GroundedSensingFrame,
    embodiment: Option<&EmbodimentState>,
) -> Result<(), ScaffoldContractError> {
    let gain = |cap| embodiment.map_or(1.0, |body| body.sensor_gain(cap));
    let gains = [
        gain(SensorCapability::Vision),
        gain(SensorCapability::Chemical),
        gain(SensorCapability::Touch),
    ];
    for (slot, transport) in grounded.slots().iter().zip(grounded.transports()) {
        let raw = snapshot
            .visible
            .iter()
            .find(|o| o.transport_entity == transport.transport_entity)
            .ok_or(ScaffoldContractError::InvalidPerceptionFrame)?;
        let expected = if raw.contact { gains[2].min(1.0) } else { 0.0 };
        if slot.contact.to_bits() != expected.to_bits() {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let known_groups = (if gains[0] > 0.0 { 7 } else { 0 })
            | (if raw.contact && gains[1] > 0.0 { 8 } else { 0 })
            | (if raw.contact { 16 } else { 0 });
        sink.push(GroundedSourceAvailabilityV1 {
            source: slot.tracked_object_id,
            known_groups,
            gain_bits: gains.map(f32::to_bits),
        });
    }
    Ok(())
}

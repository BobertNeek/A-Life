//! Production semantic-free physical observation extraction for grounded slots.

use std::collections::BTreeSet;

use alife_core::{
    BodySnapshot, Confidence, ContextStreams, GroundedObjectSlotV1, NormalizedScalar, OrganismId, PeripheralSummary,
    Pose, SalienceComponents, ScaffoldContractError, SensorProfile, SensoryChannels, SensorySnapshot,
    StableFocusIdentity, Tick, TrackedObjectId, Validate, Vec3f, Velocity, WorldEntityId, MAX_GROUNDED_OBJECT_SLOTS,
    MAX_PERIPHERAL_SUMMARIES,
};
use serde::{Deserialize, Serialize};

use crate::{PhysicalTrackingKey, PhysicalTrackingProvenance, StablePhysicalDescriptor, TrackedObjectRegistry};

pub const GROUNDED_VISION_RADIUS: f32 = 8.0;
pub(crate) const PRESSURE_PLATE_SHAPE: [f32; 3] = [0.9, 0.08, 0.9];
/// Frozen world-axis divisor for existing profiles. Do not convert to per-tick units here.
pub const GROUNDED_VELOCITY_CEILING: f32 = 4.0;

/// Converts only grounded sensory facts into cheap peripheral cues. It never
/// assigns desirability, reward, legality, or an action score.
pub fn grounded_peripheral_summaries(
    slots: &[GroundedObjectSlotV1],
) -> Result<Vec<PeripheralSummary>, ScaffoldContractError> {
    if slots.len() > MAX_PERIPHERAL_SUMMARIES {
        return Err(ScaffoldContractError::InvalidPerceptionFrame);
    }
    let mut summaries = Vec::with_capacity(slots.len());
    for slot in slots {
        slot.validate_contract()?;
        let motion = (slot.relative_velocity[0] * slot.relative_velocity[0]
            + slot.relative_velocity[1] * slot.relative_velocity[1]
            + slot.relative_velocity[2] * slot.relative_velocity[2])
            .sqrt()
            .clamp(0.0, 1.0);
        let proximity = (1.0 - slot.distance).clamp(0.0, 1.0);
        let intensity = motion.max(slot.contact).max(proximity * 0.25);
        let novelty = (motion + slot.contact).mul_add(0.5, proximity * 0.25).clamp(0.0, 1.0);
        let uncertainty = (1.0 - slot.confidence.raw()).clamp(0.0, 1.0);
        let summary = PeripheralSummary {
            identity: StableFocusIdentity::TrackedObject(slot.tracked_object_id),
            salience: SalienceComponents {
                peripheral_intensity: NormalizedScalar::new(intensity)?,
                novelty: NormalizedScalar::new(novelty)?,
                uncertainty: NormalizedScalar::new(uncertainty)?,
                ..SalienceComponents::default()
            },
            confidence: slot.confidence,
        };
        summary.validate_contract()?;
        summaries.push(summary);
    }
    Ok(summaries)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroundedPhysicalProperties {
    /// World-space linear displacement over one simulation interval (metres per tick).
    pub velocity: Vec3f,
    pub color: [f32; 3],
    pub material: [f32; 3],
    pub shape: [f32; 3],
    pub chemical: [f32; 3],
    pub surface_temperature: f32,
    pub terrain: [f32; 2],
}

impl GroundedPhysicalProperties {
    pub fn deterministic_default(spawn_sequence: u64) -> Self {
        let first = splitmix64(spawn_sequence ^ 0x7151_C4A1_5EED_0001);
        let second = splitmix64(first ^ 0x91A7_EA2E_0000_0002);
        Self {
            velocity: Vec3f::ZERO,
            color: [unit_byte(first, 0), unit_byte(first, 8), unit_byte(first, 16)],
            material: [unit_byte(first, 24), unit_byte(first, 32), unit_byte(first, 40)],
            shape: [unit_byte(first, 48), unit_byte(first, 56), unit_byte(second, 0)],
            chemical: [signed_byte(second, 8), signed_byte(second, 16), signed_byte(second, 24)],
            surface_temperature: signed_byte(second, 32),
            terrain: [unit_byte(second, 40), unit_byte(second, 48)],
        }
    }

    /// Give newly spawned objects a stable, physical chemical cue across
    /// different spawn orders. Other channels retain per-object variation.
    /// The brain receives this chemistry, never the world object's kind.
    pub fn deterministic_for_kind(kind: crate::WorldObjectKind, spawn_sequence: u64) -> Self {
        let mut properties = Self::deterministic_default(spawn_sequence);
        let variation = properties.chemical[0].abs() * 0.2;
        properties.chemical[0] = match kind {
            crate::WorldObjectKind::Food => 0.75 + variation,
            crate::WorldObjectKind::Hazard => -0.75 - variation,
            crate::WorldObjectKind::Obstacle | crate::WorldObjectKind::PressurePlate => properties.chemical[0] * 0.2,
            crate::WorldObjectKind::Agent => 0.35 + properties.chemical[0] * 0.1,
            crate::WorldObjectKind::Token => -0.35 + properties.chemical[0] * 0.1,
            crate::WorldObjectKind::Ball | crate::WorldObjectKind::ActivityToy => 0.0,
        };
        // The second odor component separates food (+) from freshwater (-).
        // Keep ordinary scenery and peers neutral so their summed odors cannot mask a meal.
        properties.chemical[1] = match kind {
            crate::WorldObjectKind::Food => 0.25 + 0.4 * properties.chemical[1].abs(),
            _ => 0.0,
        };
        if matches!(kind, crate::WorldObjectKind::Ball | crate::WorldObjectKind::ActivityToy) {
            properties.color = [0.1 + properties.color[0] * 0.1, 0.35, 0.9];
            properties.material = [0.2, 0.8, 0.2];
            properties.shape = if kind == crate::WorldObjectKind::Ball { [0.8; 3] } else { [0.9, 0.65, 0.6] };
            properties.chemical = [0.0; 3];
        }
        if kind == crate::WorldObjectKind::PressurePlate {
            properties.color = [0.54, 0.48, 0.30];
            properties.material = [0.12, 0.20, 0.75];
            properties.shape = PRESSURE_PLATE_SHAPE;
        }
        properties
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.velocity.validate()?;
        if !unit_values_valid(&self.color)
            || !unit_values_valid(&self.material)
            || !unit_values_valid(&self.shape)
            || !signed_values_valid(&self.chemical)
            || !signed_value_valid(self.surface_temperature)
            || !unit_values_valid(&self.terrain)
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
    }
}

impl TryFrom<GroundedPhysicalProperties> for StablePhysicalDescriptor {
    type Error = ScaffoldContractError;
    fn try_from(value: GroundedPhysicalProperties) -> Result<Self, Self::Error> {
        value.validate_contract()?;
        let descriptor = Self([
            value.color[0],
            value.color[1],
            value.color[2],
            value.material[0],
            value.material[1],
            value.material[2],
            value.shape[0],
            value.shape[1],
            value.shape[2],
            value.chemical[0],
            value.chemical[1],
            value.chemical[2],
            value.surface_temperature,
            value.terrain[0],
            value.terrain[1],
        ]);
        descriptor.validate_contract()?;
        Ok(descriptor)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalObservationSnapshot {
    pub observer: OrganismId,
    pub tick: Tick,
    pub observer_pose: Pose,
    pub observer_velocity: Velocity,
    pub visible: Vec<PhysicalObservedObject>,
}

impl PhysicalObservationSnapshot {
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.observer.validate()?;
        self.observer_pose.validate()?;
        self.observer_velocity.validate()?;
        if self.visible.len() > MAX_GROUNDED_OBJECT_SLOTS {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        let mut transport_ids = BTreeSet::new();
        let mut tracking_keys = BTreeSet::new();
        for object in &self.visible {
            object.validate_contract()?;
            if !transport_ids.insert(object.transport_entity.raw()) || !tracking_keys.insert(object.tracking_key) {
                return Err(ScaffoldContractError::InvalidPerceptionFrame);
            }
            let relative = subtract(object.position, self.observer_pose.translation);
            if length(relative) > GROUNDED_VISION_RADIUS {
                return Err(ScaffoldContractError::InvalidPerceptionFrame);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalObservedObject {
    pub transport_entity: WorldEntityId,
    pub tracking_provenance: PhysicalTrackingProvenance,
    pub tracking_key: PhysicalTrackingKey,
    pub position: Vec3f,
    pub properties: GroundedPhysicalProperties,
    pub contact: bool,
    pub confidence: Confidence,
}

impl PhysicalObservedObject {
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.transport_entity.validate()?;
        self.tracking_provenance.validate_contract()?;
        if self.tracking_key != self.tracking_provenance.canonical_key() {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.position.validate()?;
        self.properties.validate_contract()?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundedObjectTransport {
    pub slot_index: u16,
    pub transport_entity: WorldEntityId,
    pub target_position: Vec3f,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroundedSensingFrame {
    pub(crate) gaze_motion: bool,
    sensory: SensorySnapshot,
    body: BodySnapshot,
    slots: Vec<GroundedObjectSlotV1>,
    transports: Vec<GroundedObjectTransport>,
}

impl GroundedSensingFrame {
    /// Calibrate the observed view after identity tracking, so a body's changing
    /// sensitivity does not change the physical descriptor used for identity.
    pub(crate) fn calibrate(
        &mut self,
        embodiment: Option<&alife_core::EmbodimentState>,
    ) -> Result<(), ScaffoldContractError> {
        let gain = |capability| embodiment.map_or(1.0, |body| body.sensor_gain(capability));
        for slot in &mut self.slots {
            slot.confidence =
                Confidence::new((slot.confidence.raw() * gain(alife_core::SensorCapability::Vision)).clamp(0.0, 1.0))?;
            for chemical in &mut slot.chemical {
                // Source-specific chemistry is a contact/taste observation.
                // Distant smell is the anonymous bilateral field, not chemical GPS.
                *chemical = (*chemical * slot.contact * gain(alife_core::SensorCapability::Chemical)).clamp(-1.0, 1.0);
            }
            slot.temperature *= slot.contact;
            slot.contact = (slot.contact * gain(alife_core::SensorCapability::Touch)).clamp(0.0, 1.0);
            if let Some(body) = embodiment {
                for value in &mut slot.proprioception {
                    *value = (*value * body.proprioceptive_gain()).clamp(0.0, 1.0);
                }
            }
        }
        Ok(())
    }
    pub fn sensory(&self) -> &SensorySnapshot {
        &self.sensory
    }
    pub const fn body(&self) -> BodySnapshot {
        self.body
    }
    pub fn slots(&self) -> &[GroundedObjectSlotV1] {
        &self.slots
    }
    pub fn transports(&self) -> &[GroundedObjectTransport] {
        &self.transports
    }
    pub fn into_parts(
        self,
    ) -> (SensorySnapshot, BodySnapshot, Vec<GroundedObjectSlotV1>, Vec<GroundedObjectTransport>) {
        (self.sensory, self.body, self.slots, self.transports)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroundedSensorExtractor;

impl GroundedSensorExtractor {
    /// Preserve the original standalone world-frame slot contract.
    pub fn extract(
        snapshot: &PhysicalObservationSnapshot,
        tracker: &mut TrackedObjectRegistry,
    ) -> Result<GroundedSensingFrame, ScaffoldContractError> {
        Self::extract_for_profile(snapshot, tracker, SensorProfile::GroundedObjectSlotsV1)
    }
    pub fn extract_for_profile(
        snapshot: &PhysicalObservationSnapshot,
        tracker: &mut TrackedObjectRegistry,
        profile: SensorProfile,
    ) -> Result<GroundedSensingFrame, ScaffoldContractError> {
        let (frame, staged) = Self::extract_staged(snapshot, tracker, profile)?;
        if let Some(candidate) = staged {
            tracker.commit_staged_observer(snapshot.observer, candidate);
        }
        Ok(frame)
    }
    pub(crate) fn extract_staged(
        snapshot: &PhysicalObservationSnapshot,
        tracker: &TrackedObjectRegistry,
        profile: SensorProfile,
    ) -> Result<(GroundedSensingFrame, Option<crate::tracked_objects::OrganismTrackedObjects>), ScaffoldContractError>
    {
        if profile == SensorProfile::PrivilegedAffordanceV1 {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        snapshot.validate_contract()?;
        if tracker.world_seed()
            != snapshot.visible.first().map_or(tracker.world_seed(), |object| object.tracking_provenance.world_seed)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut observed = snapshot.visible.to_vec();
        observed.sort_by_key(|object| object.tracking_key);
        let prepared = observed
            .into_iter()
            .map(|object| {
                let descriptor = StablePhysicalDescriptor::try_from(object.properties)?;
                Ok((object, descriptor))
            })
            .collect::<Result<Vec<_>, ScaffoldContractError>>()?;
        let (tracked_ids, staged_tracker) = tracker.stage_observe_batch(
            snapshot.observer,
            prepared.iter().map(|(object, descriptor)| (object.tracking_provenance, *descriptor, snapshot.tick)),
        )?;
        let mut tracked = Vec::with_capacity(prepared.len());
        for ((object, _), tracked_object_id) in prepared.into_iter().zip(tracked_ids) {
            let relative = subtract(object.position, snapshot.observer_pose.translation);
            tracked.push(TrackedVisibleObject { object, tracked_object_id, distance: length(relative), relative });
        }
        tracked.sort_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.tracked_object_id.raw().cmp(&right.tracked_object_id.raw()))
        });
        let linear_ceiling = if profile.uses_gaze_motion() {
            alife_core::perception::TERRAIN_MOTION_CEILING_PER_TICK
        } else {
            GROUNDED_VELOCITY_CEILING
        };
        let linear_speed = length(snapshot.observer_velocity.linear) / linear_ceiling;
        // Angular motion has a separate unit. Headless observers currently report zero.
        let angular_speed = length(snapshot.observer_velocity.angular) / GROUNDED_VELOCITY_CEILING;
        let yaw = 2.0 * snapshot.observer_pose.rotation.y.atan2(snapshot.observer_pose.rotation.w);
        let (sine, cosine) = yaw.sin_cos();
        let mut slots = Vec::with_capacity(tracked.len());
        let mut transports = Vec::with_capacity(tracked.len());
        for (slot_index, tracked) in tracked.into_iter().enumerate() {
            // Game space is Y-up. The observer pose is the sensing pose, so
            // bearings rotate with its gaze while V1 identity poses are intact.
            let planar = tracked.relative.x.hypot(tracked.relative.z);
            let forward = tracked.relative.x * cosine + tracked.relative.z * sine;
            let left = tracked.relative.z * cosine - tracked.relative.x * sine;
            let bearing = if planar > f32::EPSILON {
                // Rotation can overshoot the normalized range by an f32 ULP.
                // Bound the sensor output without relaxing frame validation.
                [(left / planar).clamp(-1.0, 1.0), (forward / planar).clamp(-1.0, 1.0)]
            } else {
                [0.0, 1.0]
            };
            let relative_velocity = subtract(tracked.object.properties.velocity, snapshot.observer_velocity.linear);
            let relative_velocity = if profile.uses_gaze_motion() {
                let v = alife_core::perception::normalized_gaze_velocity(relative_velocity, (sine, cosine));
                [v.x, v.y, v.z]
            } else {
                [
                    (relative_velocity.x / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                    (relative_velocity.y / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                    (relative_velocity.z / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                ]
            };
            let slot_index = u16::try_from(slot_index).map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
            let slot = GroundedObjectSlotV1 {
                slot_index,
                tracked_object_id: tracked.tracked_object_id,
                bearing,
                distance: (tracked.distance / GROUNDED_VISION_RADIUS).clamp(0.0, 1.0),
                relative_velocity,
                color: tracked.object.properties.color,
                material: tracked.object.properties.material,
                shape: tracked.object.properties.shape,
                chemical: tracked.object.properties.chemical,
                contact: f32::from(tracked.object.contact),
                proprioception: [linear_speed.clamp(0.0, 1.0), angular_speed.clamp(0.0, 1.0)],
                temperature: tracked.object.properties.surface_temperature,
                terrain: tracked.object.properties.terrain,
                confidence: tracked.object.confidence,
            };
            slot.validate_contract()?;
            transports.push(GroundedObjectTransport {
                slot_index,
                transport_entity: tracked.object.transport_entity,
                target_position: tracked.object.position,
            });
            slots.push(slot);
        }
        let sensory = SensorySnapshot::new(
            snapshot.observer,
            snapshot.tick,
            snapshot.observer_pose.translation,
            SensoryChannels::ZERO,
            ContextStreams::default(),
        )?;
        Ok((
            GroundedSensingFrame {
                gaze_motion: profile.uses_gaze_motion(),
                sensory,
                body: BodySnapshot { pose: snapshot.observer_pose, velocity: snapshot.observer_velocity },
                slots,
                transports,
            },
            staged_tracker,
        ))
    }
}

#[derive(Debug, Clone, Copy)]
struct TrackedVisibleObject {
    object: PhysicalObservedObject,
    tracked_object_id: TrackedObjectId,
    distance: f32,
    relative: Vec3f,
}

fn signed_value_valid(value: f32) -> bool {
    value.is_finite() && (-1.0..=1.0).contains(&value)
}

fn unit_value_valid(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn signed_values_valid<const N: usize>(values: &[f32; N]) -> bool {
    values.iter().copied().all(signed_value_valid)
}

fn unit_values_valid<const N: usize>(values: &[f32; N]) -> bool {
    values.iter().copied().all(unit_value_valid)
}

fn subtract(left: Vec3f, right: Vec3f) -> Vec3f {
    Vec3f::new(left.x - right.x, left.y - right.y, left.z - right.z)
}

fn length(value: Vec3f) -> f32 {
    (value.x * value.x + value.y * value.y + value.z * value.z).sqrt()
}

fn unit_byte(value: u64, shift: u32) -> f32 {
    ((value >> shift) as u8) as f32 / 255.0
}

fn signed_byte(value: u64, shift: u32) -> f32 {
    unit_byte(value, shift) * 2.0 - 1.0
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

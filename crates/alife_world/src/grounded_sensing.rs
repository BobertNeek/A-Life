//! Production semantic-free physical observation extraction for grounded slots.

use std::collections::BTreeSet;

use alife_core::{
    BodySnapshot, Confidence, ContextStreams, ContractError, ContractResult, GroundedObjectSlotV1, NormalizedScalar,
    OrganismId, PeripheralSummary, Pose, SalienceComponents, SensorProfile, SensoryChannels, SensorySnapshot,
    StableFocusIdentity, Tick, Validate, Vec3f, Velocity, WorldEntityId, MAX_GROUNDED_OBJECT_SLOTS,
    MAX_PERIPHERAL_SUMMARIES,
};
use serde::{Deserialize, Serialize};

use crate::{PhysicalTrackingKey, PhysicalTrackingProvenance, StablePhysicalDescriptor, TrackedObjectRegistry};

pub const GROUNDED_VISION_RADIUS: f32 = 8.0;
pub(crate) const PRESSURE_PLATE_SHAPE: [f32; 3] = [0.9, 0.08, 0.9];
pub const GROUNDED_VELOCITY_CEILING: f32 = 4.0;

pub fn grounded_peripheral_summaries(slots: &[GroundedObjectSlotV1]) -> ContractResult<Vec<PeripheralSummary>> {
    bail_if!(slots.len() > MAX_PERIPHERAL_SUMMARIES, ContractError::InvalidPerceptionFrame);
    slots
        .iter()
        .map(|slot| {
            slot.validate_contract()?;
            let [vx, vy, vz] = slot.relative_velocity;
            let motion = (vx * vx + vy * vy + vz * vz).sqrt().clamp(0.0, 1.0);
            let proximity = (1.0 - slot.distance).clamp(0.0, 1.0);
            let summary = PeripheralSummary {
                identity: StableFocusIdentity::TrackedObject(slot.tracked_object_id),
                salience: SalienceComponents {
                    peripheral_intensity: NormalizedScalar::new(motion.max(slot.contact).max(proximity * 0.25))?,
                    novelty: NormalizedScalar::new(
                        (motion + slot.contact).mul_add(0.5, proximity * 0.25).clamp(0.0, 1.0),
                    )?,
                    uncertainty: NormalizedScalar::new((1.0 - slot.confidence.raw()).clamp(0.0, 1.0))?,
                    ..SalienceComponents::default()
                },
                confidence: slot.confidence,
            };
            summary.validate_contract()?;
            Ok(summary)
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroundedPhysicalProperties {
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

    pub fn deterministic_for_kind(kind: crate::WorldObjectKind, spawn_sequence: u64) -> Self {
        use crate::WorldObjectKind as K;
        let mut p = Self::deterministic_default(spawn_sequence);
        let variation = p.chemical[0].abs() * 0.2;
        p.chemical[0] = match kind {
            K::Food => 0.75 + variation,
            K::Hazard => -0.75 - variation,
            K::Obstacle | K::PressurePlate => p.chemical[0] * 0.2,
            K::Agent => 0.35 + p.chemical[0] * 0.1,
            K::Token => -0.35 + p.chemical[0] * 0.1,
            K::Ball | K::ActivityToy => 0.0,
        };
        p.chemical[1] = if kind == K::Food { 0.25 + 0.4 * p.chemical[1].abs() } else { 0.0 };
        if matches!(kind, K::Ball | K::ActivityToy) {
            p.color = [0.1 + p.color[0] * 0.1, 0.35, 0.9];
            p.material = [0.2, 0.8, 0.2];
            p.shape = if kind == K::Ball { [0.8; 3] } else { [0.9, 0.65, 0.6] };
            p.chemical = [0.0; 3];
        } else if kind == K::PressurePlate {
            p.color = [0.54, 0.48, 0.30];
            p.material = [0.12, 0.20, 0.75];
            p.shape = PRESSURE_PLATE_SHAPE;
        }
        p
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.velocity.validate()?;
        let in_unit = |s: &[f32]| s.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v));
        let in_signed = |s: &[f32]| s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v));
        alife_core::reject_if(
            !in_unit(&self.color)
                || !in_unit(&self.material)
                || !in_unit(&self.shape)
                || !in_signed(&self.chemical)
                || !in_signed(&[self.surface_temperature])
                || !in_unit(&self.terrain),
            ContractError::ScalarOutOfRange,
        )
    }
}

impl TryFrom<GroundedPhysicalProperties> for StablePhysicalDescriptor {
    type Error = ContractError;
    fn try_from(v: GroundedPhysicalProperties) -> Result<Self, Self::Error> {
        v.validate_contract()?;
        let descriptor = Self([
            v.color[0],
            v.color[1],
            v.color[2],
            v.material[0],
            v.material[1],
            v.material[2],
            v.shape[0],
            v.shape[1],
            v.shape[2],
            v.chemical[0],
            v.chemical[1],
            v.chemical[2],
            v.surface_temperature,
            v.terrain[0],
            v.terrain[1],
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
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.observer.validate()?;
        self.observer_pose.validate()?;
        self.observer_velocity.validate()?;
        bail_if!(self.visible.len() > MAX_GROUNDED_OBJECT_SLOTS, ContractError::InvalidPerceptionFrame);
        let (mut transport_ids, mut tracking_keys) = (BTreeSet::new(), BTreeSet::new());
        for o in &self.visible {
            o.validate_contract()?;
            bail_if!(
                !transport_ids.insert(o.transport_entity.raw())
                    || !tracking_keys.insert(o.tracking_key)
                    || length(subtract(o.position, self.observer_pose.translation)) > GROUNDED_VISION_RADIUS,
                ContractError::InvalidPerceptionFrame
            );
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
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.transport_entity.validate()?;
        self.tracking_provenance.validate_contract()?;
        bail_if!(self.tracking_key != self.tracking_provenance.canonical_key(), ContractError::InvalidId);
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
    pub(crate) fn calibrate(&mut self, embodiment: Option<&alife_core::EmbodimentState>) -> ContractResult<()> {
        let gain = |cap| embodiment.map_or(1.0, |body| body.sensor_gain(cap));
        for slot in &mut self.slots {
            slot.confidence =
                Confidence::new((slot.confidence.raw() * gain(alife_core::SensorCapability::Vision)).clamp(0.0, 1.0))?;
            for c in &mut slot.chemical {
                *c = (*c * slot.contact * gain(alife_core::SensorCapability::Chemical)).clamp(-1.0, 1.0);
            }
            slot.temperature *= slot.contact;
            slot.contact = (slot.contact * gain(alife_core::SensorCapability::Touch)).clamp(0.0, 1.0);
            if let Some(body) = embodiment {
                for v in &mut slot.proprioception {
                    *v = (*v * body.proprioceptive_gain()).clamp(0.0, 1.0);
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
    slice_getters! { slots: &[GroundedObjectSlotV1], transports: &[GroundedObjectTransport] }
    pub fn into_parts(
        self,
    ) -> (SensorySnapshot, BodySnapshot, Vec<GroundedObjectSlotV1>, Vec<GroundedObjectTransport>) {
        (self.sensory, self.body, self.slots, self.transports)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroundedSensorExtractor;

impl GroundedSensorExtractor {
    pub fn extract(
        snapshot: &PhysicalObservationSnapshot,
        tracker: &mut TrackedObjectRegistry,
    ) -> ContractResult<GroundedSensingFrame> {
        Self::extract_for_profile(snapshot, tracker, SensorProfile::GroundedObjectSlotsV1)
    }
    pub fn extract_for_profile(
        snapshot: &PhysicalObservationSnapshot,
        tracker: &mut TrackedObjectRegistry,
        profile: SensorProfile,
    ) -> ContractResult<GroundedSensingFrame> {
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
    ) -> ContractResult<(GroundedSensingFrame, Option<crate::tracked_objects::OrganismTrackedObjects>)> {
        bail_if!(profile == SensorProfile::PrivilegedAffordanceV1, ContractError::SensorProfileMismatch);
        snapshot.validate_contract()?;
        bail_if!(
            tracker.world_seed()
                != snapshot.visible.first().map_or(tracker.world_seed(), |o| o.tracking_provenance.world_seed),
            ContractError::InvalidId
        );
        let mut observed = snapshot.visible.to_vec();
        observed.sort_by_key(|o| o.tracking_key);
        let prepared: Vec<_> = observed
            .into_iter()
            .map(|o| Ok((o, StablePhysicalDescriptor::try_from(o.properties)?)))
            .collect::<Result<_, ContractError>>()?;
        let (tracked_ids, staged_tracker) = tracker.stage_observe_batch(
            snapshot.observer,
            prepared.iter().map(|(o, desc)| (o.tracking_provenance, *desc, snapshot.tick)),
        )?;
        let mut tracked: Vec<_> = prepared
            .into_iter()
            .zip(tracked_ids)
            .map(|((object, _), tracked_object_id)| {
                let relative = subtract(object.position, snapshot.observer_pose.translation);
                (object, tracked_object_id, length(relative), relative)
            })
            .collect();
        tracked.sort_by(|l, r| l.2.total_cmp(&r.2).then_with(|| l.1.raw().cmp(&r.1.raw())));
        let linear_ceiling = if profile.uses_gaze_motion() {
            alife_core::perception::TERRAIN_MOTION_CEILING_PER_TICK
        } else {
            GROUNDED_VELOCITY_CEILING
        };
        let linear_speed = (length(snapshot.observer_velocity.linear) / linear_ceiling).clamp(0.0, 1.0);
        let angular_speed = (length(snapshot.observer_velocity.angular) / GROUNDED_VELOCITY_CEILING).clamp(0.0, 1.0);
        let (sine, cosine) =
            (2.0 * snapshot.observer_pose.rotation.y.atan2(snapshot.observer_pose.rotation.w)).sin_cos();
        let (mut slots, mut transports) = (Vec::with_capacity(tracked.len()), Vec::with_capacity(tracked.len()));
        for (idx, (object, tracked_object_id, dist, relative)) in tracked.into_iter().enumerate() {
            let planar = relative.x.hypot(relative.z);
            let bearing = if planar > f32::EPSILON {
                [
                    ((relative.z * cosine - relative.x * sine) / planar).clamp(-1.0, 1.0),
                    ((relative.x * cosine + relative.z * sine) / planar).clamp(-1.0, 1.0),
                ]
            } else {
                [0.0, 1.0]
            };
            let rv = subtract(object.properties.velocity, snapshot.observer_velocity.linear);
            let relative_velocity = if profile.uses_gaze_motion() {
                let v = alife_core::perception::normalized_gaze_velocity(rv, (sine, cosine));
                [v.x, v.y, v.z]
            } else {
                [
                    (rv.x / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                    (rv.y / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                    (rv.z / GROUNDED_VELOCITY_CEILING).clamp(-1.0, 1.0),
                ]
            };
            let slot_index = u16::try_from(idx).map_err(|_| ContractError::InvalidPerceptionFrame)?;
            let slot = GroundedObjectSlotV1 {
                slot_index,
                tracked_object_id,
                bearing,
                distance: (dist / GROUNDED_VISION_RADIUS).clamp(0.0, 1.0),
                relative_velocity,
                color: object.properties.color,
                material: object.properties.material,
                shape: object.properties.shape,
                chemical: object.properties.chemical,
                contact: f32::from(object.contact),
                proprioception: [linear_speed, angular_speed],
                temperature: object.properties.surface_temperature,
                terrain: object.properties.terrain,
                confidence: object.confidence,
            };
            slot.validate_contract()?;
            transports.push(GroundedObjectTransport {
                slot_index,
                transport_entity: object.transport_entity,
                target_position: object.position,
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

fn subtract(l: Vec3f, r: Vec3f) -> Vec3f {
    Vec3f::new(l.x - r.x, l.y - r.y, l.z - r.z)
}
fn length(v: Vec3f) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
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

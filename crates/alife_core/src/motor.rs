//! Bounded factorized motor commands.

use serde::{Deserialize, Serialize};

use crate::{
    ActionId, ActionTarget, CanonicalDigestBuilder, Confidence, ContractError::InvalidActionDecision, ContractResult,
    DurationTicks, ExperienceSequenceId, Intensity, NormalizedScalar, OrganismId, Tick, Validate, Vec3f,
};

pub const MOTOR_COMMAND_SCHEMA_VERSION: u16 = 1;
pub const MAX_MOTOR_CHANNELS: usize = 6;
pub const MAX_MOTOR_PAYLOAD_VALUES: usize = 32;
pub const MAX_COORDINATION_GROUPS: usize = 8;

pub type TargetBinding = ActionTarget;
pub type EgocentricDirection = Vec3f;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorChannel {
    Locomotion,
    Orientation,
    Manipulation,
    Vocal,
    Posture,
    SpeciesSpecific(u8),
}

impl MotorChannel {
    pub(crate) fn canonical_key(self) -> u16 {
        match self {
            Self::Locomotion => 0,
            Self::Orientation => 1,
            Self::Manipulation => 2,
            Self::Vocal => 3,
            Self::Posture => 4,
            Self::SpeciesSpecific(id) => 0x100 + u16::from(id),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedMotorPayload {
    pub values: Vec<u32>,
}

impl BoundedMotorPayload {
    pub fn new(values: Vec<u32>) -> ContractResult<Self> {
        Self { values }.validated()
    }
}

impl Validate for BoundedMotorPayload {
    fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(self.values.len() > MAX_MOTOR_PAYLOAD_VALUES, InvalidActionDecision)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelCommand {
    pub channel: MotorChannel,
    pub primitive: ActionId,
    pub target: Option<TargetBinding>,
    pub direction: EgocentricDirection,
    pub intensity: Intensity,
    pub duration_ticks: DurationTicks,
    pub stand_off_distance: f32,
    pub payload: BoundedMotorPayload,
    pub confidence: Confidence,
    pub coordination_group: u8,
}

impl ChannelCommand {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channel: MotorChannel,
        primitive: ActionId,
        target: Option<TargetBinding>,
        direction: EgocentricDirection,
        intensity: Intensity,
        duration_ticks: DurationTicks,
        stand_off_distance: f32,
        confidence: Confidence,
        coordination_group: u8,
    ) -> ContractResult<Self> {
        Self {
            channel,
            primitive,
            target,
            direction,
            intensity,
            duration_ticks,
            stand_off_distance,
            payload: BoundedMotorPayload::default(),
            confidence,
            coordination_group,
        }
        .validated()
    }
}

impl Validate for ChannelCommand {
    fn validate_contract(&self) -> ContractResult<()> {
        self.primitive.validate()?;
        if let Some(target) = self.target {
            target.validate()?;
        }
        self.direction.validate()?;
        Intensity::new(self.intensity.raw())?;
        Confidence::new(self.confidence.raw())?;
        bail_if!(
            self.duration_ticks.raw() == 0 || !self.stand_off_distance.is_finite() || self.stand_off_distance < 0.0,
            InvalidActionDecision
        );
        self.payload.validate_contract()
    }
}

fn check_unique_keys(mut keys: Vec<u16>) -> ContractResult<()> {
    keys.sort_unstable();
    crate::reject_if(keys.windows(2).any(|p| p[0] == p[1]), InvalidActionDecision)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordinationGroup {
    pub group_id: u8,
    pub channels: Vec<MotorChannel>,
}

impl Validate for CoordinationGroup {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.channels.is_empty() || self.channels.len() > MAX_MOTOR_CHANNELS, InvalidActionDecision);
        check_unique_keys(self.channels.iter().map(|c| c.canonical_key()).collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct BoundedCoordinationSummary {
    pub groups: Vec<CoordinationGroup>,
}

impl Validate for BoundedCoordinationSummary {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.groups.len() > MAX_COORDINATION_GROUPS, InvalidActionDecision);
        for group in &self.groups {
            group.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotorCommandBundle {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub tick: Tick,
    pub channels: Vec<ChannelCommand>,
    pub coordination: BoundedCoordinationSummary,
}

impl MotorCommandBundle {
    pub fn new(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        tick: Tick,
        channels: Vec<ChannelCommand>,
    ) -> ContractResult<Self> {
        Self {
            schema_version: MOTOR_COMMAND_SCHEMA_VERSION,
            organism_id,
            sequence_id,
            tick,
            channels,
            coordination: BoundedCoordinationSummary::default(),
        }
        .validated()
    }
    pub fn with_coordination(mut self, coordination: BoundedCoordinationSummary) -> ContractResult<Self> {
        self.coordination = coordination;
        self.validated()
    }
    pub fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        let mut b = CanonicalDigestBuilder::new(b"ALIFE-V11-MOTOR-BUNDLE");
        b.write_u16(self.schema_version);
        b.write_u64s(&[self.organism_id.raw(), self.sequence_id.raw(), self.tick.raw()]);
        b.write_sequence_len(self.channels.len());
        for cmd in &self.channels {
            b.write_u16(cmd.channel.canonical_key());
            b.write_u32(cmd.primitive.raw());
            b.write_opt(cmd.target, |b, t| {
                b.write_opt(t.entity, |b, e| {
                    b.write_u64(e.raw());
                    Ok(())
                })?;
                b.write_opt(t.position, |b, p| b.write_f32s(&p.to_array()))
            })?;
            b.write_f32s(&cmd.direction.to_array())?;
            b.write_f32(cmd.intensity.raw())?;
            b.write_u32(cmd.duration_ticks.raw());
            b.write_f32(cmd.stand_off_distance)?;
            b.write_u32_seq(&cmd.payload.values);
            b.write_f32(cmd.confidence.raw())?;
            b.write_u8(cmd.coordination_group);
        }
        b.write_sequence_len(self.coordination.groups.len());
        for group in &self.coordination.groups {
            b.write_u8(group.group_id);
            b.write_sequence_len(group.channels.len());
            for ch in &group.channels {
                b.write_u16(ch.canonical_key());
            }
        }
        Ok(b.finish256())
    }
}

impl Validate for MotorCommandBundle {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != MOTOR_COMMAND_SCHEMA_VERSION || self.channels.len() > MAX_MOTOR_CHANNELS,
            InvalidActionDecision
        );
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        let mut keys = Vec::with_capacity(self.channels.len());
        for cmd in &self.channels {
            cmd.validate_contract()?;
            keys.push(cmd.channel.canonical_key());
        }
        check_unique_keys(keys)?;
        self.coordination.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasuredChannelObservation {
    pub channel: MotorChannel,
    pub executed: bool,
    pub measured_intensity: NormalizedScalar,
    pub displacement: Vec3f,
}

impl MeasuredChannelObservation {
    pub fn new(
        channel: MotorChannel,
        executed: bool,
        measured_intensity: NormalizedScalar,
        displacement: Vec3f,
    ) -> ContractResult<Self> {
        Self { channel, executed, measured_intensity, displacement }.validated()
    }
}

impl Validate for MeasuredChannelObservation {
    fn validate_contract(&self) -> ContractResult<()> {
        NormalizedScalar::new(self.measured_intensity.raw())?;
        self.displacement.validate()?;
        Ok(())
    }
}

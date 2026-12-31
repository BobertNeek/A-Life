//! Structured action commands.

use serde::{Deserialize, Serialize};

use crate::{
    ensure_current_version, validate_optional_target, ActionId, Confidence, DurationTicks, Intensity, OrganismId,
    ScaffoldContractError, SchemaKind, SchemaVersions, Validate, Vec3f, WorldEntityId,
};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionKind {
    Idle = 0,
    Hold = 1,
    Rest = 2,
    Inspect = 3,
    Move = 4,
    Interact = 5,
    Vocalize = 6,
    Write = 7,
    Gesture = 8,
    Look = 9,
}

impl ActionKind {
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> Result<Self, ScaffoldContractError> {
        match raw {
            0 => Ok(Self::Idle),
            1 => Ok(Self::Hold),
            2 => Ok(Self::Rest),
            3 => Ok(Self::Inspect),
            4 => Ok(Self::Move),
            5 => Ok(Self::Interact),
            6 => Ok(Self::Vocalize),
            7 => Ok(Self::Write),
            8 => Ok(Self::Gesture),
            9 => Ok(Self::Look),
            _ => Err(ScaffoldContractError::InvalidActionCandidate),
        }
    }
    pub const fn canonical_id(self) -> ActionId {
        match self {
            Self::Idle => ActionId(1),
            Self::Hold => ActionId(2),
            Self::Rest => ActionId(3),
            Self::Inspect => ActionId(4),
            Self::Move => ActionId(100),
            Self::Interact => ActionId(200),
            Self::Gesture => ActionId(300),
            Self::Vocalize => ActionId(400),
            Self::Write => ActionId(500),
            Self::Look => ActionId(600),
        }
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ActionArbitrationTraceRef(pub u64);

impl ActionArbitrationTraceRef {
    pub const INVALID: Self = Self(0);
    pub const fn new(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self(raw))
        }
    }
    pub const fn raw(self) -> u64 {
        self.0
    }
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
    pub fn validate(self) -> Result<Self, ScaffoldContractError> {
        if self.is_valid() {
            Ok(self)
        } else {
            Err(ScaffoldContractError::InvalidId)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TeacherLessonResponseChannel {
    Speech,
    Writing,
    Gesture,
    Demonstration,
    Feedback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeacherLessonMetadata {
    pub teacher_entity: Option<WorldEntityId>,
    pub lesson_id: u64,
    pub response_channel: TeacherLessonResponseChannel,
}

impl TeacherLessonMetadata {
    pub fn validate(self) -> Result<Self, ScaffoldContractError> {
        validate_optional_target(self.teacher_entity)?;
        if self.lesson_id == 0 {
            Err(ScaffoldContractError::InvalidId)
        } else {
            Ok(self)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotorPayloadKind {
    Speech,
    Writing,
    Vocal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotorPayloadRef {
    pub kind: MotorPayloadKind,
    pub payload_id: u64,
    pub schema_version: u16,
}

impl MotorPayloadRef {
    pub fn validate(self) -> Result<Self, ScaffoldContractError> {
        if self.payload_id == 0 {
            return Err(ScaffoldContractError::InvalidId);
        }
        if self.schema_version == 0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActionTarget {
    pub entity: Option<WorldEntityId>,
    pub position: Option<Vec3f>,
}

impl ActionTarget {
    pub const NONE: Self = Self { entity: None, position: None };
    pub const fn new(entity: Option<WorldEntityId>, position: Option<Vec3f>) -> Self {
        Self { entity, position }
    }
    pub fn validate(self) -> Result<Self, ScaffoldContractError> {
        validate_optional_target(self.entity)?;
        if let Some(position) = self.position {
            position.validate()?;
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActionCommand {
    pub abi_version: u16,
    pub organism_id: OrganismId,
    pub action_id: ActionId,
    pub kind: ActionKind,
    pub target_entity: Option<WorldEntityId>,
    pub target_position: Option<Vec3f>,
    pub intensity: Intensity,
    pub duration_ticks: DurationTicks,
    pub confidence: Confidence,
    pub source_mask: u32,
    pub teacher_lesson: Option<TeacherLessonMetadata>,
    pub motor_payload: Option<MotorPayloadRef>,
    pub arbitration_trace: Option<ActionArbitrationTraceRef>,
}

impl ActionCommand {
    pub const ABI_VERSION: u16 = SchemaVersions::CURRENT.action_abi.0;
    pub fn new(
        organism_id: OrganismId,
        kind: ActionKind,
        target_entity: Option<WorldEntityId>,
        confidence: Confidence,
        duration_ticks: DurationTicks,
    ) -> Result<Self, ScaffoldContractError> {
        Self::structured(
            organism_id,
            kind.canonical_id(),
            kind,
            ActionTarget::new(target_entity, None),
            Intensity::new(1.0)?,
            duration_ticks,
            confidence,
            0,
            None,
            None,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn structured(
        organism_id: OrganismId,
        action_id: ActionId,
        kind: ActionKind,
        target: ActionTarget,
        intensity: Intensity,
        duration_ticks: DurationTicks,
        confidence: Confidence,
        source_mask: u32,
        teacher_lesson: Option<TeacherLessonMetadata>,
        motor_payload: Option<MotorPayloadRef>,
        arbitration_trace: Option<ActionArbitrationTraceRef>,
    ) -> Result<Self, ScaffoldContractError> {
        let command = Self {
            abi_version: Self::ABI_VERSION,
            organism_id,
            action_id,
            kind,
            target_entity: target.entity,
            target_position: target.position,
            intensity,
            duration_ticks,
            confidence,
            source_mask,
            teacher_lesson,
            motor_payload,
            arbitration_trace,
        };
        command.validate_contract()?;
        Ok(command)
    }
}

impl Validate for ActionCommand {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        ensure_current_version(SchemaKind::ActionAbi, self.abi_version)?;
        self.organism_id.validate()?;
        self.action_id.validate()?;
        ActionTarget::new(self.target_entity, self.target_position).validate()?;
        Intensity::new(self.intensity.raw())?;
        if self.duration_ticks.raw() == 0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Confidence::new(self.confidence.raw())?;
        if let Some(teacher_lesson) = self.teacher_lesson {
            teacher_lesson.validate()?;
        }
        if let Some(motor_payload) = self.motor_payload {
            motor_payload.validate()?;
        }
        if let Some(arbitration_trace) = self.arbitration_trace {
            arbitration_trace.validate()?;
        }
        Ok(())
    }
}

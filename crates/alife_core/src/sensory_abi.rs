//! Engine-neutral sensory ABI, context streams, and perception references.

use core::ops::{BitOr, BitOrAssign};

use serde::{Deserialize, Serialize};

use crate::{
    ensure_current_version, validate_optional_target, ConceptCellId, Confidence, ContractError, ContractResult,
    GaussianClusterId, NormalizedScalar, OrganismId, SchemaKind, SchemaVersions, SignedValence, Tick, Validate, Vec3f,
    WorldEntityId,
};

pub const SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT: usize = 16;
pub const SENSORY_AUDITORY_CHANNEL_COUNT: usize = 8;
pub const SENSORY_SMELL_CHANNEL_COUNT: usize = 8;
pub const SENSORY_TACTILE_CHANNEL_COUNT: usize = 8;
pub const SENSORY_PAIN_NOVELTY_CHANNEL_COUNT: usize = 2;
pub const SENSORY_ABI_CHANNEL_COUNT: usize = SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT
    + SENSORY_AUDITORY_CHANNEL_COUNT
    + SENSORY_SMELL_CHANNEL_COUNT
    + SENSORY_TACTILE_CHANNEL_COUNT
    + SENSORY_PAIN_NOVELTY_CHANNEL_COUNT;

pub const MAX_HEARD_TOKENS: usize = 16;
pub const MAX_SOCIAL_AGENTS: usize = 8;
pub const MAX_OPTIONAL_ENVIRONMENT_STREAMS: usize = 8;

const MIN_ATMOSPHERIC_TEMPERATURE_CELSIUS: f32 = -100.0;
const MAX_ATMOSPHERIC_TEMPERATURE_CELSIUS: f32 = 150.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SensoryAbiVersion(pub u16);

impl SensoryAbiVersion {
    pub const CURRENT: Self = Self(SchemaVersions::CURRENT.sensory_abi.0);
    pub const fn raw(self) -> u16 {
        self.0
    }
}

impl Default for SensoryAbiVersion {
    fn default() -> Self {
        Self::CURRENT
    }
}

macro_rules! define_u32_bitflags {
    ($name:ident { $($const_name:ident = $expr:expr,)+ }) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub struct $name(pub u32);

        impl $name {
            pub const NONE: Self = Self(0);
            $(pub const $const_name: Self = Self($expr);)+
            pub const fn raw(self) -> u32 { self.0 }
            pub const fn contains(self, other: Self) -> bool { (self.0 & other.0) == other.0 }
        }
        impl Default for $name {
            fn default() -> Self { Self::NONE }
        }
        impl BitOr for $name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self::Output { Self(self.0 | rhs.0) }
        }
        impl BitOrAssign for $name {
            fn bitor_assign(&mut self, rhs: Self) { self.0 |= rhs.0; }
        }
    };
}

define_u32_bitflags!(AffordanceBits {
    FOOD = 1 << 0,
    WATER = 1 << 1,
    HAZARD = 1 << 2,
    MATE = 1 << 3,
    SOCIAL_AGENT = 1 << 4,
    SHELTER = 1 << 5,
    TOOL = 1 << 6,
    GLYPH_OR_WRITING = 1 << 7,
    TEACHER_OBJECT = 1 << 8,
    RESOURCE = 1 << 9,
});

define_u32_bitflags!(ContextFeatureFlags {
    GAUSSIAN_CLUSTERS = 1 << 0,
    EGOCENTRIC_BIN_HASH = 1 << 1,
    SEMANTIC_CODES = 1 << 2,
    INTERNAL_SLM_MODULATION = 1 << 3,
    TEACHER_PERCEPTION_MARKER = 1 << 4,
    SCHOOL_PERCEPTION_MARKER = 1 << 5,
});

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensoryChannels {
    pub visual_affordance: [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
    pub auditory_acoustic: [f32; SENSORY_AUDITORY_CHANNEL_COUNT],
    pub smell_chemistry: [f32; SENSORY_SMELL_CHANNEL_COUNT],
    pub tactile_contact: [f32; SENSORY_TACTILE_CHANNEL_COUNT],
    pub pain_signal: NormalizedScalar,
    pub novelty_signal: NormalizedScalar,
    pub nearby_affordances: AffordanceBits,
}

impl SensoryChannels {
    pub const ZERO: Self = Self {
        visual_affordance: [0.0; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
        auditory_acoustic: [0.0; SENSORY_AUDITORY_CHANNEL_COUNT],
        smell_chemistry: [0.0; SENSORY_SMELL_CHANNEL_COUNT],
        tactile_contact: [0.0; SENSORY_TACTILE_CHANNEL_COUNT],
        pain_signal: NormalizedScalar(0.0),
        novelty_signal: NormalizedScalar(0.0),
        nearby_affordances: AffordanceBits::NONE,
    };
    pub fn try_from_groups(
        visual_affordance: [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
        auditory_acoustic: [f32; SENSORY_AUDITORY_CHANNEL_COUNT],
        smell_chemistry: [f32; SENSORY_SMELL_CHANNEL_COUNT],
        tactile_contact: [f32; SENSORY_TACTILE_CHANNEL_COUNT],
        pain_signal: NormalizedScalar,
        novelty_signal: NormalizedScalar,
        nearby_affordances: AffordanceBits,
    ) -> ContractResult<Self> {
        Self {
            visual_affordance,
            auditory_acoustic,
            smell_chemistry,
            tactile_contact,
            pain_signal,
            novelty_signal,
            nearby_affordances,
        }
        .validated()
    }
    pub fn as_flat_array(&self) -> [f32; SENSORY_ABI_CHANNEL_COUNT] {
        let mut out = [0.0; SENSORY_ABI_CHANNEL_COUNT];
        let mut offset = 0;
        for slice in [
            self.visual_affordance.as_slice(),
            self.auditory_acoustic.as_slice(),
            self.smell_chemistry.as_slice(),
            self.tactile_contact.as_slice(),
        ] {
            out[offset..offset + slice.len()].copy_from_slice(slice);
            offset += slice.len();
        }
        out[offset] = self.pain_signal.raw();
        out[offset + 1] = self.novelty_signal.raw();
        out
    }
}

impl Default for SensoryChannels {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Validate for SensoryChannels {
    fn validate_contract(&self) -> ContractResult<()> {
        for slice in [
            self.visual_affordance.as_slice(),
            self.auditory_acoustic.as_slice(),
            self.smell_chemistry.as_slice(),
            self.tactile_contact.as_slice(),
        ] {
            for &v in slice {
                validate_range(v, 0.0, 1.0)?;
            }
        }
        validate_range(self.pain_signal.raw(), 0.0, 1.0)?;
        validate_range(self.novelty_signal.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentStreamEntry {
    pub stream_id: u16,
    pub value: NormalizedScalar,
    pub confidence: Confidence,
}

impl Validate for EnvironmentStreamEntry {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.stream_id == 0, ContractError::InvalidId);
        validate_range(self.value.raw(), 0.0, 1.0)?;
        validate_range(self.confidence.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SocialProximityEntry {
    pub agent_id: OrganismId,
    pub proximity: NormalizedScalar,
    pub confidence: Confidence,
}

impl Validate for SocialProximityEntry {
    fn validate_contract(&self) -> ContractResult<()> {
        self.agent_id.validate()?;
        validate_range(self.proximity.raw(), 0.0, 1.0)?;
        validate_range(self.confidence.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContextStreams {
    pub abi_version: SensoryAbiVersion,
    pub atmospheric_temperature_celsius: f32,
    pub ambient_light: NormalizedScalar,
    pub energy_intake_trend: SignedValence,
    pub blood_sugar_trend: SignedValence,
    pub vocal_tokens: [Option<HeardToken>; MAX_HEARD_TOKENS],
    pub social_proximity: [Option<SocialProximityEntry>; MAX_SOCIAL_AGENTS],
    pub optional_environment: [Option<EnvironmentStreamEntry>; MAX_OPTIONAL_ENVIRONMENT_STREAMS],
}

impl Default for ContextStreams {
    fn default() -> Self {
        Self {
            abi_version: SensoryAbiVersion::CURRENT,
            atmospheric_temperature_celsius: 20.0,
            ambient_light: NormalizedScalar(0.0),
            energy_intake_trend: SignedValence(0.0),
            blood_sugar_trend: SignedValence(0.0),
            vocal_tokens: [None; MAX_HEARD_TOKENS],
            social_proximity: [None; MAX_SOCIAL_AGENTS],
            optional_environment: [None; MAX_OPTIONAL_ENVIRONMENT_STREAMS],
        }
    }
}

impl Validate for ContextStreams {
    fn validate_contract(&self) -> ContractResult<()> {
        ensure_current_version(SchemaKind::SensoryAbi, self.abi_version.raw())?;
        validate_range(
            self.atmospheric_temperature_celsius,
            MIN_ATMOSPHERIC_TEMPERATURE_CELSIUS,
            MAX_ATMOSPHERIC_TEMPERATURE_CELSIUS,
        )?;
        validate_range(self.ambient_light.raw(), 0.0, 1.0)?;
        validate_range(self.energy_intake_trend.raw(), -1.0, 1.0)?;
        validate_range(self.blood_sugar_trend.raw(), -1.0, 1.0)?;
        validate_option_slice(&self.vocal_tokens)?;
        validate_option_slice(&self.social_proximity)?;
        validate_option_slice(&self.optional_environment)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TeacherPerceptionChannel {
    Hearing = 0,
    Vision = 1,
    Writing = 2,
    Gesture = 3,
    Object = 4,
}

impl TeacherPerceptionChannel {
    pub const ALL: [Self; 5] = [Self::Hearing, Self::Vision, Self::Writing, Self::Gesture, Self::Object];
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> ContractResult<Self> {
        Self::ALL.get(usize::from(raw)).copied().ok_or(ContractError::InvalidPerceptionFrame)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeardToken {
    pub utterance_id: crate::UtteranceId,
    pub sequence_position: u8,
    pub source_kind: crate::UtteranceSourceKind,
    pub speaker_id: Option<OrganismId>,
    pub addressee: Option<OrganismId>,
    pub source_entity: Option<WorldEntityId>,
    pub token_id: u32,
    pub source_position: Vec3f,
    pub confidence: Confidence,
    pub teacher_channel: Option<TeacherPerceptionChannel>,
}

impl Validate for HeardToken {
    fn validate_contract(&self) -> ContractResult<()> {
        if let Some(id) = self.speaker_id {
            id.validate()?;
        }
        if let Some(id) = self.addressee {
            id.validate()?;
        }
        validate_optional_target(self.source_entity)?;
        bail_if!(
            self.token_id == 0
                || self.token_id >= u32::from(crate::LanguageCodebookV1::CODE_COUNT)
                || self.sequence_position >= crate::LanguageCodebookV1::MAX_HEARD_TOKENS,
            ContractError::InvalidId,
        );
        self.source_position.validate()?;
        validate_range(self.confidence.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VocalizedToken {
    pub token_id: u32,
    pub confidence: Confidence,
}

impl Validate for VocalizedToken {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.token_id == 0, ContractError::InvalidId);
        validate_range(self.confidence.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LanguageContextSnapshot {
    pub heard_tokens: [Option<HeardToken>; MAX_HEARD_TOKENS],
    pub vocalized_token: Option<VocalizedToken>,
    pub word_confidence: Confidence,
    pub teacher_channel_marker: Option<TeacherPerceptionChannel>,
}

impl Default for LanguageContextSnapshot {
    fn default() -> Self {
        Self {
            heard_tokens: [None; MAX_HEARD_TOKENS],
            vocalized_token: None,
            word_confidence: Confidence(0.0),
            teacher_channel_marker: None,
        }
    }
}

impl Validate for LanguageContextSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_option_slice(&self.heard_tokens)?;
        if let Some(token) = self.vocalized_token {
            token.validate_contract()?;
        }
        validate_range(self.word_confidence.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SocialAgentSnapshot {
    pub agent_id: OrganismId,
    pub body_entity: Option<WorldEntityId>,
    pub relative_position: Vec3f,
    pub gaze_direction: Vec3f,
    pub orientation_forward: Vec3f,
    pub affinity: SignedValence,
    pub proximity: NormalizedScalar,
}

impl Validate for SocialAgentSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        self.agent_id.validate()?;
        validate_optional_target(self.body_entity)?;
        self.relative_position.validate()?;
        self.gaze_direction.validate()?;
        self.orientation_forward.validate()?;
        validate_range(self.affinity.raw(), -1.0, 1.0)?;
        validate_range(self.proximity.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SocialContextSnapshot {
    pub nearest_agents: [Option<SocialAgentSnapshot>; MAX_SOCIAL_AGENTS],
}

impl Default for SocialContextSnapshot {
    fn default() -> Self {
        Self { nearest_agents: [None; MAX_SOCIAL_AGENTS] }
    }
}

impl Validate for SocialContextSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_option_slice(&self.nearest_agents)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianSalienceEntry {
    pub cluster_id: GaussianClusterId,
    pub salience: NormalizedScalar,
    pub distance_meters: f32,
}

impl Validate for GaussianSalienceEntry {
    fn validate_contract(&self) -> ContractResult<()> {
        self.cluster_id.validate()?;
        validate_range(self.salience.raw(), 0.0, 1.0)?;
        validate_range(self.distance_meters, 0.0, f32::INFINITY)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianContextRef {
    pub egocentric_bin_hash: u64,
    pub feature_flags: ContextFeatureFlags,
    pub confidence: Confidence,
    pub clusters: Vec<GaussianSalienceEntry>,
}

impl Validate for GaussianContextRef {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_range(self.confidence.raw(), 0.0, 1.0)?;
        self.clusters.iter().try_for_each(Validate::validate_contract)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressedSemanticCode {
    pub codebook_id: u16,
    pub code: u32,
    pub salience: NormalizedScalar,
}

impl Validate for CompressedSemanticCode {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.codebook_id == 0, ContractError::InvalidId);
        validate_range(self.salience.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticSalienceEntry {
    pub concept_id: ConceptCellId,
    pub salience: NormalizedScalar,
}

impl Validate for SemanticSalienceEntry {
    fn validate_contract(&self) -> ContractResult<()> {
        self.concept_id.validate()?;
        validate_range(self.salience.raw(), 0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticContextRef {
    pub feature_flags: ContextFeatureFlags,
    pub confidence: Confidence,
    pub compressed_codes: Vec<CompressedSemanticCode>,
    pub salience: Vec<SemanticSalienceEntry>,
}

impl Validate for SemanticContextRef {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_range(self.confidence.raw(), 0.0, 1.0)?;
        self.compressed_codes.iter().try_for_each(Validate::validate_contract)?;
        self.salience.iter().try_for_each(Validate::validate_contract)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorySnapshot {
    pub abi_version: SensoryAbiVersion,
    pub organism_id: OrganismId,
    pub tick: Tick,
    pub observer_position: Vec3f,
    pub channels: SensoryChannels,
    pub context_streams: ContextStreams,
    pub social_context: SocialContextSnapshot,
    pub language_context: LanguageContextSnapshot,
    pub semantic_context: Option<SemanticContextRef>,
    pub gaussian_context: Option<GaussianContextRef>,
}

impl SensorySnapshot {
    /// Position-sensitive language code bits for the compiler-owned context ports.
    /// The second bank is a private hint and cannot create sensory object slots.
    pub fn language_prior_neural_lanes(&self) -> [f32; 256] {
        let mut lanes = [0.0; 256];
        for (slot, heard) in self.language_context.heard_tokens.iter().enumerate().take(16) {
            if let Some(heard) = heard {
                for bit in 0..8 {
                    let g = heard.confidence.raw();
                    lanes[slot * 8 + bit] = if heard.token_id & (1 << bit) != 0 { g } else { -g };
                }
            }
        }
        if let Some(prior) = &self.semantic_context {
            for (slot, code) in prior
                .compressed_codes
                .iter()
                .filter(|c| c.codebook_id == 1 && c.code > 0 && c.code < 256)
                .take(16)
                .enumerate()
            {
                let g = prior.confidence.raw().min(crate::SEMANTIC_PRIOR_MAX_GAIN) * code.salience.raw();
                for bit in 0..8 {
                    lanes[128 + slot * 8 + bit] = if code.code & (1 << bit) != 0 { g } else { -g };
                }
            }
        }
        lanes
    }
    pub fn new(
        organism_id: OrganismId,
        tick: Tick,
        observer_position: Vec3f,
        channels: SensoryChannels,
        context_streams: ContextStreams,
    ) -> ContractResult<Self> {
        Self {
            abi_version: SensoryAbiVersion::CURRENT,
            organism_id,
            tick,
            observer_position,
            channels,
            context_streams,
            social_context: SocialContextSnapshot::default(),
            language_context: LanguageContextSnapshot::default(),
            semantic_context: None,
            gaussian_context: None,
        }
        .validated()
    }
}

impl Validate for SensorySnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        ensure_current_version(SchemaKind::SensoryAbi, self.abi_version.raw())?;
        self.organism_id.validate()?;
        self.observer_position.validate()?;
        self.channels.validate_contract()?;
        self.context_streams.validate_contract()?;
        self.social_context.validate_contract()?;
        self.language_context.validate_contract()?;
        if let Some(ctx) = &self.semantic_context {
            ctx.validate_contract()?;
        }
        if let Some(ctx) = &self.gaussian_context {
            ctx.validate_contract()?;
        }
        Ok(())
    }
}

fn validate_option_slice<T: Validate>(values: &[Option<T>]) -> ContractResult<()> {
    values.iter().flatten().try_for_each(Validate::validate_contract)
}

fn validate_range(value: f32, min: f32, max: f32) -> ContractResult<()> {
    bail_if!(!value.is_finite(), ContractError::NonFiniteFloat);
    crate::reject_if(!(min..=max).contains(&value), ContractError::ScalarOutOfRange)
}

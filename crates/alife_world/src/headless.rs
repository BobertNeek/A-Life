//! Deterministic world simulation shared by graphical and headless hosts.
//!
//! Owns physical state, perception, action legality, and organism biology.

mod autonomous_critters;
mod awake_translation;
mod contact_withdrawal;
mod grounded_path;
mod orchard;
mod rolling_toys;
mod translation_endpoint;
pub use awake_translation::{AwakeTranslationIntervalReceipt, TranslationTimeMetric, VoluntaryTimeProvenance};

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use alife_core::experience::ChannelPhysicalOutcome;
use alife_core::{
    ActionCommand, ActionId, ActionKind, AffordanceBits, BiochemistryState, BodyEventDelta, BodySnapshot,
    CanonicalDigestBuilder, ChannelCommand, Confidence, ContextStreams, ContractError, ContractResult, DriveDelta,
    EffectorCapability, EmbodimentState, EndocrineDelta, HeardToken, HomeostaticDelta, HomeostaticSnapshot, Intensity,
    JointPhysicalOutcome, LanguageContextSnapshot, LanguageTokenId, MeasuredChannelObservation, MotorChannel,
    MotorCommandBundle, NeuralEmissionFrame, NormalizedScalar, OrganismId, PassiveBodyUpkeepPolicy,
    PerceptionContextBlock, PerceptionFrame, PerceptionFrameDraft, PhysicalActionOutcome, PhysicalContactKind,
    PlayerUtterance, Pose, Quatf, ReferenceActionExecution, ReferenceActionFailure, ReferenceOutcomeObservation,
    SensorCapability, SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot,
    SignedValence, SocialAgentSnapshot, SocialProximityEntry, SpeechActKind, SpeechMotorPayload,
    TeacherPerceptionChannel, Tick, UtteranceId, UtteranceSourceKind, Validate, Vec3f, Velocity, WorldEntityId,
    MAX_HEARD_TOKENS, MAX_SOCIAL_AGENTS, SENSORY_AUDITORY_CHANNEL_COUNT, SENSORY_SMELL_CHANNEL_COUNT,
    SENSORY_TACTILE_CHANNEL_COUNT, SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT,
};

use crate::candidate_enumerator::{
    enumerate_grounded_candidates, enumerate_grounded_candidates_with_orientation_v3, enumerate_privileged_candidates,
    GroundedCandidateBinding, HEADLESS_VISION_RADIUS,
};
use crate::ecology::{
    deterministic_zone_position, EcologyMetrics, EcologySensorySummary, EcologyState, EcologyStepReport, EcologyZoneId,
    ResourceLifecycle, TerrainZone, TerrainZoneKind,
};
use crate::habitat::{
    HabitatActor, HabitatAuthority, HabitatAuthorityError, HabitatBreedingKind, HabitatBreedingRequest,
};
use crate::organism::{OrganismRegistryError, WorldOrganismRecord, WorldOrganismRegistry};
use crate::{
    AudibleUtterance, GroundedPhysicalProperties, GroundedSensorExtractor, PhysicalObservationSnapshot,
    PhysicalObservedObject, PhysicalTrackingKey, PhysicalTrackingProvenance, SpatialSpeechBus, TrackedObjectRegistry,
    DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM, PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION,
};

const DEFAULT_ENTITY_ID_START: u64 = 1;
const DEFAULT_ORGANISM_ID_START: u64 = 1;
const DEFAULT_HEARING_RADIUS: f32 = 6.0;
pub(crate) const HEADLESS_CONTACT_RADIUS: f32 = 0.75;
const EAT_RADIUS: f32 = 1.25;
const CARRY_GRIP_DISTANCE: f32 = 0.5;
pub use alife_core::WORLD_TICKS_PER_SECOND;
const WALK_SPEED_UNITS_PER_SECOND: f32 = 2.0;
const MOVE_STEP: f32 = WALK_SPEED_UNITS_PER_SECOND / WORLD_TICKS_PER_SECOND as f32;
const PEER_TOUCH_PER_INTERVAL: f32 = 0.25 / WORLD_TICKS_PER_SECOND as f32;
const HEAD_SWIVEL_LIMIT: f32 = 70.0_f32.to_radians();
const BODY_TURN_STEP: f32 = 20.0_f32.to_radians();
const FLEE_RETREAT_MIN_SCALE: f32 = 0.5;
const HEAD_SWIVEL_STEP: f32 = 20.0_f32.to_radians();
const VISION_HALF_ANGLE: f32 = 110.0_f32.to_radians();
const VISION_EYE_HEIGHT: f32 = 1.0;
const VISION_RAY_PITCH: f32 = -0.18;
const VISION_LOWER_RAY_PITCHES: [f32; 7] = [-0.35, -0.6, -1.0, -1.7, -3.0, -5.5, -10.0];
const MAX_VISIBLE_ENTITIES: usize = 16;
const MAX_NONVISUAL_QUERY_CELLS: u64 = 4_096;
const NONVISUAL_SMALL_WORLD_OBJECTS: usize = 16;
const NONVISUAL_CANDIDATE_DENSITY_DIVISOR: usize = 16;
const VOCAL_TOKEN_ID_BASE: u32 = 400_000;
pub const SPONTANEOUS_SPEECH_COOLDOWN_TICKS: u64 = 32;
pub const PEER_REPLY_SPEECH_COOLDOWN_TICKS: u64 = 16;
const PROMPTED_SPEECH_COOLDOWN_TICKS: u64 = 8;
const HEADLESS_WORLD_SIGNATURE_DOMAIN: &[u8] = b"alife.headless-world.signature.v8";
pub const HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION: u16 = 8;

fn map_organism_registry_error(error: OrganismRegistryError) -> ContractError {
    match error {
        OrganismRegistryError::InvalidRecord(error) => error,
        _ => ContractError::InvalidId,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HeadlessWorldSignatureDigest {
    pub schema_version: u16,
    pub words: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadlessActionIds;

impl HeadlessActionIds {
    pub const APPROACH: ActionId = ActionId(101);
    pub const FLEE: ActionId = ActionId(102);
    pub const NO_LOCOMOTION: ActionId = ActionId(103);
    pub const NO_POSTURE: ActionId = ActionId(104);
    pub const STEP_FORWARD: ActionId = ActionId(105);
    pub const EAT: ActionId = ActionId(210);
    pub const GRAB: ActionId = ActionId(211);
    pub const NO_MANIPULATION: ActionId = ActionId(212);
    pub const PLAY: ActionId = ActionId(213);
    pub const LOOK_LEFT: ActionId = ActionId(601);
    pub const LOOK_RIGHT: ActionId = ActionId(602);
    pub const LOOK_CENTER: ActionId = ActionId(603);
    pub const TURN_LEFT: ActionId = ActionId(604);
    pub const TURN_RIGHT: ActionId = ActionId(605);
    pub const HOLD_GAZE: ActionId = ActionId(606);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum WorldObjectKind {
    Agent,
    Food,
    Hazard,
    Obstacle,
    Token,
    Ball,
    ActivityToy,
    PressurePlate,
}

fn food_repair_is_zero(value: &f32) -> bool {
    *value == 0.0
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorldObject {
    pub schema_version: u16,
    pub id: WorldEntityId,
    pub label: String,
    pub kind: WorldObjectKind,
    pub organism_id: Option<OrganismId>,
    pub position: Vec3f,
    /// World-owned body heading in the horizontal X/Z plane.
    pub body_yaw: f32,
    /// Gaze offset from body heading, chosen through Orientation commands.
    pub head_yaw: f32,
    /// Optical opacity is independent of movement blocking.
    pub optical_opacity: f32,
    pub radius: f32,
    pub nutrition: f32,
    pub hazard_pain: f32,
    #[serde(default, skip_serializing_if = "food_repair_is_zero")]
    pub ingested_repair_v1: f32,
    pub token_id: Option<u32>,
    pub social_affinity: f32,
    pub teacher_channel: Option<TeacherPerceptionChannel>,
    pub consumed: bool,
    pub carried_by: Option<OrganismId>,
    /// Temporary possession acquired while preparing a hands-on activity.
    /// Historical provenance only; legacy false values do not veto a safe swap.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub activity_hold: bool,
    /// Bounded actuator non-progress state; contains no route or hidden pose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_steering: Option<LocalSteeringState>,
    pub grounded_physical: GroundedPhysicalProperties,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspection_panel: Option<InspectionPanel>,
    pub tracking_provenance: PhysicalTrackingProvenance,
    pub tracking_key: PhysicalTrackingKey,
}

impl WorldObject {
    /// The same raw sensing pose feeds the current frame and post-action
    /// successor. Projection into neural coordinates happens exactly once.
    pub fn grounded_observer_body(&self, terrain_vision: bool) -> BodySnapshot {
        let gaze_yaw = self.body_yaw + self.head_yaw;
        BodySnapshot {
            pose: Pose {
                translation: self.position,
                rotation: if terrain_vision {
                    Quatf::new(0.0, (gaze_yaw * 0.5).sin(), 0.0, (gaze_yaw * 0.5).cos())
                } else {
                    Quatf::IDENTITY
                },
            },
            velocity: Velocity { linear: self.grounded_physical.velocity, angular: Vec3f::ZERO },
        }
    }

    fn blocks_sight(&self) -> bool {
        // Peers are visible targets. Their contact spheres would otherwise
        // hide the rest of the group and food from a hatchling in a crowd.
        !self.consumed && self.kind != WorldObjectKind::Agent && self.optical_opacity > 0.0
    }
    fn sight_bounds(&self, world: &HeadlessWorld) -> SightBounds {
        use crate::island_dressing::IslandCareKind;
        // A nest's footprint is much wider than its rim is tall.
        let flat_shape = match self.kind {
            WorldObjectKind::PressurePlate => Some(crate::grounded_sensing::PRESSURE_PLATE_SHAPE),
            WorldObjectKind::Token
                if world.island_care(self.id).is_some_and(|care| care.kind == IslandCareKind::Nest) =>
            {
                Some(ISLAND_NEST_SHAPE)
            }
            _ => None,
        };
        SightBounds {
            id: self.id,
            position: self.position,
            radius: self.radius,
            shape: match flat_shape {
                Some([width, height, _]) => SightShape::Flat { half_height: self.radius * height / width },
                // Keep solid barriers, peers and transparent targets on the existing sample-point rule.
                None if self.kind == WorldObjectKind::Obstacle || !self.blocks_sight() => SightShape::SampledSphere,
                None => SightShape::RoundObject,
            },
        }
    }
    pub const fn is_consumed(&self) -> bool {
        self.consumed
    }
    fn affordances(&self) -> AffordanceBits {
        match self.kind {
            WorldObjectKind::Agent => AffordanceBits::SOCIAL_AGENT,
            WorldObjectKind::Food => AffordanceBits::FOOD,
            WorldObjectKind::Hazard => AffordanceBits::HAZARD,
            WorldObjectKind::Obstacle | WorldObjectKind::PressurePlate => AffordanceBits::RESOURCE,
            WorldObjectKind::Ball | WorldObjectKind::ActivityToy => AffordanceBits::RESOURCE,
            WorldObjectKind::Token => {
                let mut affordances = AffordanceBits::GLYPH_OR_WRITING;
                if self.teacher_channel.is_some() {
                    affordances |= AffordanceBits::TEACHER_OBJECT;
                }
                affordances
            }
        }
    }
    fn blocks_position(&self, position: Vec3f) -> bool {
        self.kind == WorldObjectKind::Obstacle && !self.consumed && distance(self.position, position) <= self.radius
    }
    fn blocks_segment(&self, start: Vec3f, end: Vec3f) -> bool {
        self.blocks_position(closest_point_on_segment(self.position, start, end))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisibleWorldEntity {
    pub id: WorldEntityId,
    pub kind: WorldObjectKind,
    pub relative_position: Vec3f,
    pub distance: f32,
    pub affordances: AffordanceBits,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessSensoryReport {
    pub core_snapshot: SensorySnapshot,
    pub visible_entities: Vec<VisibleWorldEntity>,
    pub contact_entities: Vec<WorldEntityId>,
    pub touched_entities: Vec<WorldEntityId>,
    pub ecology: EcologySensorySummary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessActionResult {
    pub command: ActionCommand,
    pub phase: ActionPhase,
    pub execution: ReferenceActionExecution,
    /// Learning observation only. Registered biology is advanced from
    /// `body_event` through the world organism registry.
    pub observation: ReferenceOutcomeObservation,
    pub body_event: BodyEventDelta,
    pub touched_entities: Vec<WorldEntityId>,
    /// Measured grip changes; these do not change the selected motor primitive.
    pub grip_transfers: Vec<GripTransfer>,
    pub emitted_utterance: Option<AudibleUtterance>,
    /// Ephemeral diagnostic cause for a failed `Eat` execution; never
    /// persisted, hashed, or fed back to cognition.
    pub eat_failure: Option<EatFailureReason>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessActionBiologyReceipt {
    pub organism_id: OrganismId,
    pub world_entity_id: WorldEntityId,
    pub outcome_tick: Tick,
    pub action_result: HeadlessActionResult,
    pub biology_before: BiochemistryState,
    pub biology_after: BiochemistryState,
}

/// Player-care dose kind: Pet/Praise positive, Scold/Slap negative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayerCareKind {
    #[serde(alias = "Touch")]
    Pet,
    Praise,
    Scold,
    Slap,
}

impl PlayerCareKind {
    pub fn is_negative(self) -> bool {
        matches!(self, Self::Scold | Self::Slap)
    }
}

/// Bitmask of applied player-care kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlayerCareKindSet {
    bits: u8,
}

impl PlayerCareKindSet {
    const ALL: [PlayerCareKind; 4] =
        [PlayerCareKind::Pet, PlayerCareKind::Praise, PlayerCareKind::Scold, PlayerCareKind::Slap];
    const fn bit(kind: PlayerCareKind) -> u8 {
        match kind {
            PlayerCareKind::Pet => 1,
            PlayerCareKind::Praise => 2,
            PlayerCareKind::Scold => 4,
            PlayerCareKind::Slap => 8,
        }
    }
    pub fn empty() -> Self {
        Self::default()
    }
    pub fn single(kind: PlayerCareKind) -> Self {
        Self { bits: Self::bit(kind) }
    }
    pub fn insert(&mut self, kind: PlayerCareKind) {
        self.bits |= Self::bit(kind);
    }
    pub fn contains(self, kind: PlayerCareKind) -> bool {
        self.bits & Self::bit(kind) != 0
    }
    pub fn is_empty(self) -> bool {
        self.bits == 0
    }
    pub fn from_dose(d: BodyEventDelta) -> Self {
        let mut s = Self::empty();
        if d.player_reward > 0.0 {
            s.insert(PlayerCareKind::Praise);
        }
        if d.social_contact > 0.0 {
            s.insert(PlayerCareKind::Pet);
        }
        if d.social_disapproval_v1 > 0.0 {
            s.insert(PlayerCareKind::Scold);
        }
        if d.damage > 0.0 {
            s.insert(PlayerCareKind::Slap);
        }
        s
    }
    pub fn iter(self) -> impl Iterator<Item = PlayerCareKind> {
        Self::ALL.into_iter().filter(move |&k| self.contains(k))
    }
    pub fn is_negative(self) -> bool {
        self.bits & (4 | 8) != 0
    }
    pub fn display_kind(self) -> Option<PlayerCareKind> {
        [PlayerCareKind::Slap, PlayerCareKind::Scold, PlayerCareKind::Pet, PlayerCareKind::Praise]
            .into_iter()
            .find(|&k| self.contains(k))
    }
}

impl Serialize for PlayerCareKindSet {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> Deserialize<'de> for PlayerCareKindSet {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Seq(Vec<PlayerCareKind>),
            Single(String),
        }
        match Wire::deserialize(deserializer)? {
            Wire::Seq(kinds) => {
                let mut set = Self::empty();
                for kind in kinds {
                    set.insert(kind);
                }
                Ok(set)
            }
            Wire::Single(name) => match name.as_str() {
                "Pet" | "Touch" => Ok(Self::single(PlayerCareKind::Pet)),
                "Praise" => Ok(Self::single(PlayerCareKind::Praise)),
                "Scold" => Ok(Self::single(PlayerCareKind::Scold)),
                "Slap" => Ok(Self::single(PlayerCareKind::Slap)),
                "PetAndPraise" | "TouchAndPraise" => Ok(Self { bits: 1 | 2 }),
                _ => Err(serde::de::Error::custom(format!("unknown player-care kind: {name}"))),
            },
        }
    }
}

/// Record that a queued player-care dose was applied to a creature's biology.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerCareReceipt {
    #[serde(alias = "kind")]
    pub kinds: PlayerCareKindSet,
    pub applied_tick: Tick,
    pub praise_signal_before: f32,
    pub praise_signal_after: f32,
    pub loneliness_before: f32,
    pub loneliness_after: f32,
}

impl PlayerCareReceipt {
    pub fn display_kind(self) -> Option<PlayerCareKind> {
        self.kinds.display_kind()
    }
}

/// World-side player familiarity history in `[-1, 1]`, decaying toward 0 at `at_tick`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerFamiliarity {
    pub value: f32,
    pub last_interaction_tick: Tick,
    pub interactions: u32,
}

impl PlayerFamiliarity {
    pub const HALF_LIFE_TICKS: u64 = 72_000;

    pub fn at_tick(self, now: Tick) -> Self {
        let elapsed = now.raw().saturating_sub(self.last_interaction_tick.raw());
        let retention = 0.5f32.powf(elapsed as f32 / Self::HALF_LIFE_TICKS as f32);
        Self { value: (self.value * retention).clamp(-1.0, 1.0), ..self }
    }

    pub fn band(self) -> PlayerFamiliarityBand {
        if self.value >= 0.5 {
            PlayerFamiliarityBand::Trusting
        } else if self.value >= 0.15 {
            PlayerFamiliarityBand::Familiar
        } else if self.value > -0.15 {
            PlayerFamiliarityBand::Stranger
        } else if self.value > -0.5 {
            PlayerFamiliarityBand::Uneasy
        } else {
            PlayerFamiliarityBand::Wary
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayerFamiliarityBand {
    Trusting,
    Familiar,
    Stranger,
    Uneasy,
    Wary,
}

impl PlayerFamiliarityBand {
    pub fn label(self) -> &'static str {
        match self {
            Self::Trusting => "trusting",
            Self::Familiar => "familiar",
            Self::Stranger => "stranger",
            Self::Uneasy => "uneasy",
            Self::Wary => "wary",
        }
    }
}

pub const KIN_SCENT_RADIUS: f32 = 5.0;
pub const RIVAL_DISLIKE_THRESHOLD: f32 = 0.45;
pub const KIN_SOOTHE_THRESHOLD: f32 = 0.65;
pub const PEER_FAMILIARITY_GAIN_PER_TICK: f32 = 0.004;
pub const RIVAL_MAX_CORTISOL_CUE_PER_TICK: f32 = 0.06;
pub const KIN_MAX_SOOTHE_CONTACT_PER_TICK: f32 = 0.025;

/// Learned peer-to-peer scent familiarity from shared peaceful proximity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeerScentFamiliarity {
    pub familiarity: f32,
    pub last_interaction_tick: Tick,
    pub encounters: u32,
}

impl PeerScentFamiliarity {
    pub const HALF_LIFE_TICKS: u64 = PlayerFamiliarity::HALF_LIFE_TICKS;

    pub fn at_tick(self, now: Tick) -> Self {
        let elapsed = now.raw().saturating_sub(self.last_interaction_tick.raw());
        let retention = 0.5_f32.powf(elapsed as f32 / Self::HALF_LIFE_TICKS as f32);
        Self { familiarity: (self.familiarity * retention).clamp(0.0, 1.0), ..self }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeerScentFamiliarityRecord {
    pub observer: OrganismId,
    pub peer: OrganismId,
    pub state: PeerScentFamiliarity,
}

const FAMILIARITY_PET_DELTA: f32 = 0.06;
const FAMILIARITY_PRAISE_DELTA: f32 = 0.04;
const FAMILIARITY_SCOLD_DELTA: f32 = -0.10;
const FAMILIARITY_SLAP_DELTA: f32 = -0.15;

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessMotorChannelReceipt {
    pub command: ChannelCommand,
    pub phase: ActionPhase,
    pub grip_transfers: Vec<GripTransfer>,
    pub play_stimulation: f32,
    pub investigation: f32,
    pub observation: Option<MeasuredChannelObservation>,
    pub physical: PhysicalActionOutcome,
    pub eat_failure: Option<EatFailureReason>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessMotorTransactionReceipt {
    pub bundle: MotorCommandBundle,
    pub outcome_tick: Tick,
    pub succeeded: bool,
    pub joint: JointPhysicalOutcome,
    pub channel_receipts: Vec<HeadlessMotorChannelReceipt>,
    pub grip_transfers: Vec<GripTransfer>,
    pub body_event: BodyEventDelta,
    pub biology_before: BiochemistryState,
    pub biology_after: BiochemistryState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawalDirectionBasis {
    LocalizedContact,
    AcuteDamageHeadingFallback,
}

/// Bounded, nonpersistent physical reflex evidence for the body-only candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactWithdrawalReceipt {
    pub direction_basis: WithdrawalDirectionBasis,
    pub sources: Vec<WorldEntityId>,
    pub displacement: Vec3f,
    pub blocked: bool,
    pub energy_cost: f32,
}

impl ContactWithdrawalReceipt {
    /// Maximum external contact sources admitted by one physical response.
    pub const MAX_SOURCES: usize = 256;
}

/// Body-only evidence has no voluntary command or policy-credit identity.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyOnlyContactResponse {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub outcome_tick: Tick,
    pub withdrawal: Option<ContactWithdrawalReceipt>,
    pub requested_sleep_recovery: f32,
    pub sleep_recovery_interrupted: bool,
    pub applied_body_event: BodyEventDelta,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyOnlyContactIntervalReceipt {
    pub schema_version: u16,
    pub outcome_tick: Tick,
    pub responses: Vec<BodyOnlyContactResponse>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum HeadlessMotorTransactionError {
    Contract(ContractError),
    UnsupportedChannel(MotorChannel),
}

impl From<ContractError> for HeadlessMotorTransactionError {
    fn from(error: ContractError) -> Self {
        Self::Contract(error)
    }
}

#[derive(Debug, Clone, Copy)]
struct SpawnSpec<'a> {
    label: &'a str,
    kind: WorldObjectKind,
    organism_id: Option<OrganismId>,
    position: Vec3f,
    nutrition: f32,
    hazard_pain: f32,
    token_id: Option<u32>,
    social_affinity: f32,
    teacher_channel: Option<TeacherPerceptionChannel>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldEditorSpawnSpec {
    pub label: String,
    pub kind: WorldObjectKind,
    pub organism_id: Option<OrganismId>,
    pub position: Vec3f,
    pub nutrition: f32,
    pub hazard_pain: f32,
    pub radius: f32,
    pub token_id: Option<u32>,
}

impl WorldEditorSpawnSpec {
    pub fn simple(label: impl Into<String>, kind: WorldObjectKind, position: Vec3f, radius: f32) -> Self {
        Self {
            label: label.into(),
            kind,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius,
            token_id: None,
        }
    }
}

/// A physical taste sample, retained through the next sensory tick only.
/// Stores sampled chemistry rather than a reference to food that may disappear.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IngestionObservation {
    pub ingested_at: Tick,
    pub taste: f32,
}

impl IngestionObservation {
    pub(crate) fn active_at(self, tick: Tick) -> bool {
        tick.raw().checked_sub(self.ingested_at.raw()).is_some_and(|age| age <= 1)
    }
    pub(crate) fn validate_at(self, tick: Tick) -> ContractResult<()> {
        alife_core::reject_if(
            !self.taste.is_finite() || !(-1.0..=1.0).contains(&self.taste) || !self.active_at(tick),
            ContractError::InvalidPerceptionFrame,
        )
    }
}

#[derive(Debug, Clone)]
pub struct HeadlessWorld {
    seed: u64,
    disable_age_death: bool,
    guided_evolution_v1: Option<GuidedEvolutionStats>,
    terrain: Option<crate::WorldTerrain>,
    island_climate: Option<crate::IslandClimate>,
    island_life: Option<IslandLife>,
    tick: Tick,
    next_entity_id: u64,
    next_organism_id: u64,
    next_spawn_sequence: u64,
    next_utterance_id: u64,
    objects: BTreeMap<u64, WorldObject>,
    labels: BTreeMap<String, WorldEntityId>,
    last_touched_entities: Vec<WorldEntityId>,
    last_action_result: Option<HeadlessActionResult>,
    ingestion_observations: BTreeMap<u64, IngestionObservation>,
    ecology: EcologyState,
    speech: SpatialSpeechBus,
    delivered_utterance_ticks: BTreeMap<(u64, UtteranceId), Tick>,
    last_creature_utterance_ticks: BTreeMap<u64, Tick>,
    last_peer_reply_ticks: BTreeMap<u64, Tick>,
    peer_pushes: BTreeMap<u64, PeerPush>,
    pending_player_care: BTreeMap<u64, BodyEventDelta>,
    last_player_care: BTreeMap<u64, PlayerCareReceipt>,
    last_familiarity: BTreeMap<u64, PlayerFamiliarity>,
    peer_scent_familiarity: BTreeMap<(u64, u64), PeerScentFamiliarity>,
    player_hold: Option<player_hand::PlayerHold>,
    last_player_gift: Option<WorldEntityId>,
    player_lead: Option<leading::PlayerLead>,
    toy_rolls: BTreeMap<u64, [f32; 2]>,
    pressure_gates: BTreeMap<u64, PressureGate>,
    last_chime_strike: Option<(Tick, WorldEntityId)>,
    tracked_objects: TrackedObjectRegistry,
    habitats: HabitatAuthority,
    organism_registry: WorldOrganismRegistry,
    #[cfg(test)]
    injected_post_action_failure: bool,
    #[cfg(test)]
    injected_tick_late_failure_after_first_organism: bool,
}

/// Lightweight per-organism rollback delta replacing full `HeadlessWorld::clone()`
/// on hot motor-bundle and registered-command entrypoints.
struct SingleOrganismRollback {
    organism_id: OrganismId,
    record: Option<WorldOrganismRecord>,
    objects: Vec<(u64, WorldObject)>,
    last_touched_entities: Vec<WorldEntityId>,
    last_action_result: Option<HeadlessActionResult>,
    next_utterance_id: u64,
    last_chime_strike: Option<(Tick, WorldEntityId)>,
    ingestion_observation: Option<IngestionObservation>,
    last_utterance_tick: Option<Tick>,
    last_peer_reply_tick: Option<Tick>,
    peer_push: Option<PeerPush>,
    pending_player_care: Option<BodyEventDelta>,
    last_player_care: Option<PlayerCareReceipt>,
    last_familiarity: Option<PlayerFamiliarity>,
    toy_rolls: Option<BTreeMap<u64, [f32; 2]>>,
    pressure_gates: Option<BTreeMap<u64, PressureGate>>,
    speech: Option<SpatialSpeechBus>,
    island_life: Option<IslandLife>,
    ecology_metrics: EcologyMetrics,
    ecology_resources: Vec<(usize, ResourceLifecycle)>,
}

impl SingleOrganismRollback {
    fn capture(
        world: &HeadlessWorld,
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
        extra_targets: &[WorldEntityId],
        touches_vocal: bool,
    ) -> Self {
        let mut objects = Vec::with_capacity(2 + extra_targets.len());
        let mut push_obj = |raw: u64| {
            if !objects.iter().any(|(id, _)| *id == raw) {
                if let Some(obj) = world.objects.get(&raw) {
                    objects.push((raw, obj.clone()));
                }
            }
        };
        push_obj(world_entity_id.raw());
        for &target in extra_targets {
            push_obj(target.raw());
        }
        for (&raw, obj) in &world.objects {
            if obj.carried_by == Some(organism_id) {
                push_obj(raw);
            }
        }
        let ecology_resources = world
            .ecology
            .resources
            .iter()
            .enumerate()
            .filter(|(_, r)| objects.iter().any(|(id, _)| *id == r.object_id.raw()))
            .map(|(i, r)| (i, r.clone()))
            .collect();
        let org = organism_id.raw();
        Self {
            organism_id,
            record: world.organism_registry.get(organism_id).cloned(),
            objects,
            last_touched_entities: world.last_touched_entities.clone(),
            last_action_result: world.last_action_result.clone(),
            next_utterance_id: world.next_utterance_id,
            last_chime_strike: world.last_chime_strike,
            ingestion_observation: world.ingestion_observations.get(&org).copied(),
            last_utterance_tick: world.last_creature_utterance_ticks.get(&org).copied(),
            last_peer_reply_tick: world.last_peer_reply_ticks.get(&org).copied(),
            peer_push: world.peer_pushes.get(&org).copied(),
            pending_player_care: world.pending_player_care.get(&org).copied(),
            last_player_care: world.last_player_care.get(&org).copied(),
            last_familiarity: world.last_familiarity.get(&org).copied(),
            toy_rolls: (!world.toy_rolls.is_empty()).then(|| world.toy_rolls.clone()),
            pressure_gates: (!world.pressure_gates.is_empty()).then(|| world.pressure_gates.clone()),
            speech: touches_vocal.then(|| world.speech.clone()),
            island_life: world.island_life.clone(),
            ecology_metrics: world.ecology.metrics.clone(),
            ecology_resources,
        }
    }
    fn restore(self, world: &mut HeadlessWorld) {
        if let Some(record) = self.record {
            let _ = world.organism_registry.replace_existing_validated(record);
        }
        for (raw, obj) in self.objects {
            world.objects.insert(raw, obj);
        }
        world.last_touched_entities = self.last_touched_entities;
        world.last_action_result = self.last_action_result;
        world.next_utterance_id = self.next_utterance_id;
        world.last_chime_strike = self.last_chime_strike;
        let org = self.organism_id.raw();
        restore_opt(&mut world.ingestion_observations, org, self.ingestion_observation);
        restore_opt(&mut world.last_creature_utterance_ticks, org, self.last_utterance_tick);
        restore_opt(&mut world.last_peer_reply_ticks, org, self.last_peer_reply_tick);
        restore_opt(&mut world.peer_pushes, org, self.peer_push);
        restore_opt(&mut world.pending_player_care, org, self.pending_player_care);
        restore_opt(&mut world.last_player_care, org, self.last_player_care);
        restore_opt(&mut world.last_familiarity, org, self.last_familiarity);
        world.toy_rolls = self.toy_rolls.unwrap_or_default();
        world.pressure_gates = self.pressure_gates.unwrap_or_default();
        if let Some(speech) = self.speech {
            world.speech = speech;
        }
        world.island_life = self.island_life;
        world.ecology.metrics = self.ecology_metrics;
        for (idx, resource) in self.ecology_resources {
            if let Some(slot) = world.ecology.resources.get_mut(idx) {
                *slot = resource;
            }
        }
    }
}

fn restore_opt<V>(map: &mut BTreeMap<u64, V>, key: u64, value: Option<V>) {
    match value {
        Some(v) => {
            map.insert(key, v);
        }
        None => {
            map.remove(&key);
        }
    }
}

mod island_dressing;
mod island_life;
pub use island_dressing::{
    IslandCare, IslandDressingState, IslandEgg, IslandMemorialArchive, Piece, Shape, StoredItem, Village, Wildlife,
    WildlifeKind, WildlifeMode, DEFAULT_ISLAND_HATCH_LIMIT, FLORA, ISLAND_EMBERSTONE_CHEMICAL, ISLAND_EMBERSTONE_COLOR,
    ISLAND_EMBERSTONE_MATERIAL, ISLAND_EMBERSTONE_SHAPE, ISLAND_EMBERSTONE_TEMPERATURE, ISLAND_HEARTH_CHEMICAL,
    ISLAND_HEARTH_COLOR, ISLAND_HEARTH_MATERIAL, ISLAND_HEARTH_SHAPE, ISLAND_HEARTH_TEMPERATURE, ISLAND_LANTERN_COLOR,
    ISLAND_LANTERN_MATERIAL, ISLAND_LANTERN_SHAPE, ISLAND_LANTERN_TEMPERATURE, ISLAND_NEST_COLOR, ISLAND_NEST_MATERIAL,
    ISLAND_NEST_SHAPE, ISLAND_NEST_TEMPERATURE, MAX_ISLAND_HATCH_LIMIT, STRUCTURES,
};
pub use island_life::{island_shelter_at, FoodStage, IslandFood, IslandLife, IslandShelter, IslandVitals};

mod eat_diagnostics;
pub use eat_diagnostics::EatFailureReason;
mod hands;
pub use hands::{ActionPhase, GripTransfer, GripTransferKind, EAT_INTERACTION_PROTOCOL};
mod pressure_gates;
pub use pressure_gates::{PressureGate, PressureGateActivation};
mod inspection_panel;
pub use inspection_panel::{InspectionPanel, InspectionReveal};
pub(crate) mod food_consequences;
pub use food_consequences::FoodConsequence;
mod gestation;
pub use gestation::GuidedEvolutionStats;
mod local_steering;
mod mating_reach;
pub use local_steering::LocalSteeringState;
mod leading;
mod naming;
pub(crate) mod player_hand;
pub use naming::{RenameAgentError, MAX_AGENT_NAME_CHARS};

/// A world-validated embodied endpoint for learner-visible teacher signals.
/// The raw teacher speech/cue mutators are private so production callers must
/// bind every emission to an extant physical teacher entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundedTeacherActor {
    teacher_entity: WorldEntityId,
}

impl GroundedTeacherActor {
    pub const fn teacher_entity(self) -> WorldEntityId {
        self.teacher_entity
    }
    pub fn speak(
        self,
        world: &mut HeadlessWorld,
        addressee: Option<OrganismId>,
        tokens: Vec<LanguageTokenId>,
        teacher_channel: TeacherPerceptionChannel,
    ) -> ContractResult<AudibleUtterance> {
        let source_position = world.validate_grounded_teacher(self.teacher_entity)?.position;
        world.emit_teacher_tokens_from_actor(addressee, source_position, tokens, teacher_channel)
    }
    pub fn emit_perceptual_cue(
        self,
        world: &mut HeadlessWorld,
        label: &str,
        signal_id: u32,
        channel: TeacherPerceptionChannel,
        grounded_target: Option<WorldEntityId>,
    ) -> ContractResult<WorldEntityId> {
        bail_if!(signal_id == 0, ContractError::InvalidId);
        world.validate_grounded_teacher(self.teacher_entity)?;
        let anchor = grounded_target.unwrap_or(self.teacher_entity);
        let position = world.objects.get(&anchor.raw()).ok_or(ContractError::InvalidId)?.position;
        world.insert_object(SpawnSpec {
            label,
            kind: WorldObjectKind::Token,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: Some(signal_id),
            social_affinity: 0.0,
            teacher_channel: Some(channel),
        })
    }
}

/// Summed per-organism elapsed task nanoseconds for grounded perception stages.
/// Equals host wall time on a single serial thread; when workers overlap,
/// summed task durations can exceed the enclosing grounded-perception wall time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeadlessPerceptionTiming {
    pub visibility_ns: u64,
    pub candidates_ns: u64,
    pub terrain_vision_ns: u64,
}

impl HeadlessPerceptionTiming {
    fn add(total: &mut u64, started: std::time::Instant) {
        *total = total.saturating_add(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn accumulate(&mut self, other: &Self) {
        self.visibility_ns = self.visibility_ns.saturating_add(other.visibility_ns);
        self.candidates_ns = self.candidates_ns.saturating_add(other.candidates_ns);
        self.terrain_vision_ns = self.terrain_vision_ns.saturating_add(other.terrain_vision_ns);
    }
}

#[derive(Debug, Clone, Copy)]
enum SightShape {
    RoundObject,
    SampledSphere,
    Flat { half_height: f32 },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SightBounds {
    id: WorldEntityId,
    position: Vec3f,
    radius: f32,
    shape: SightShape,
}

impl SightBounds {
    fn sample_height(self) -> f32 {
        match self.shape {
            SightShape::Flat { half_height } => half_height,
            _ => self.radius * 0.5,
        }
    }
    fn hit(self, origin: Vec3f, direction: Vec3f, nearest: f32) -> Option<f32> {
        let p = self.position;
        let r = self.radius;
        if let SightShape::Flat { half_height: h } = self.shape {
            sight_box_hit(origin, direction, [p.x - r, p.z - r, p.x + r, p.z + r, p.y, p.y + 2.0 * h], nearest)
        } else {
            let center = Vec3f::new(p.x, p.y + self.sample_height(), p.z);
            sight_sphere_hit(origin, direction, center, r, nearest)
        }
    }

    fn occluding_hit(self, origin: Vec3f, direction: Vec3f, nearest: f32, target: Option<&Self>) -> Option<f32> {
        let hit = self.hit(origin, direction, nearest)?;
        // On a ray ending at the target center, a competing hit after entry into
        // the target is inside both spheres. Compare the same intersections even
        // for exact ties. Discard this hit *before* reducing the ray length so
        // a wall or terrain farther along the ray can still block the sample.
        if matches!(self.shape, SightShape::RoundObject)
            && target
                .is_some_and(|t| matches!(t.shape, SightShape::RoundObject) && t.hit(origin, direction, hit).is_some())
        {
            return None;
        }
        Some(hit)
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct IslandThermalIndex {
    pub(super) emberstones: Vec<Vec3f>,
    pub(super) brambles: Vec<([f32; 2], f32)>,
    pub(super) shade_obstacles: Vec<[f32; 2]>,
}

impl IslandThermalIndex {
    fn index_object(&mut self, object: &WorldObject) {
        if object.label.starts_with("island-landmark-volcanic_emberstone-") {
            self.emberstones.push(object.position);
        } else if object.label.starts_with("island-landmark-bramble_thicket-") {
            self.brambles.push(([object.position.x, object.position.z], object.radius + 0.6));
        }
        if object.kind == WorldObjectKind::Obstacle && object.radius <= 0.44 {
            self.shade_obstacles.push([object.position.x, object.position.z]);
        }
    }
}

type CellKey = (i32, i32, i32);
type SightIndex<'a> = (&'a SpatialCellMap<SightBounds>, f32, Option<&'a [u64]>);
type SpatialCell<T> = (CellKey, Vec<T>);

#[derive(Debug, Clone)]
pub(super) struct SpatialCellMap<T> {
    slots: Vec<Option<SpatialCell<T>>>,
    len: usize,
}

impl<T> Default for SpatialCellMap<T> {
    fn default() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }
}

impl<T> SpatialCellMap<T> {
    pub(super) fn with_capacity(expected_cells: usize) -> Self {
        if expected_cells == 0 {
            return Self::default();
        }
        let cap = (expected_cells.saturating_mul(2)).next_power_of_two().max(16);
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        Self { slots, len: 0 }
    }

    #[inline]
    fn hash_cell(cell: CellKey) -> usize {
        let h = (cell.0 as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cell.1 as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (cell.2 as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 32)) as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = Vec::with_capacity(new_cap);
        next.resize_with(new_cap, || None);
        for (key, val) in self.slots.drain(..).flatten() {
            let mut idx = Self::hash_cell(key) & mask;
            while next[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            next[idx] = Some((key, val));
        }
        self.slots = next;
    }

    #[inline]
    pub(super) fn push(&mut self, key: CellKey, value: T) {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash_cell(key) & mask;
        loop {
            match &mut self.slots[idx] {
                Some((existing_key, vec)) if *existing_key == key => {
                    vec.push(value);
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((key, vec![value]));
                    self.len += 1;
                    return;
                }
            }
        }
    }

    #[inline]
    pub(super) fn get(&self, key: &CellKey) -> Option<&[T]> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash_cell(*key) & mask;
        loop {
            match &self.slots[idx] {
                Some((existing_key, vec)) if existing_key == key => return Some(vec.as_slice()),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn for_each_in_aabb(&self, min: Vec3f, max: Vec3f, max_cells: i64, mut f: impl FnMut(&T)) -> bool {
        let Some((min_c, max_c)) = perception_cell_box(min, max, max_cells) else {
            return false;
        };
        for cx in min_c.0..=max_c.0 {
            for cy in min_c.1..=max_c.1 {
                for cz in min_c.2..=max_c.2 {
                    if let Some(items) = self.get(&(cx, cy, cz)) {
                        for item in items {
                            f(item);
                        }
                    }
                }
            }
        }
        true
    }
}

/// Immutable lookup built once for one same-snapshot perception batch.
/// Canonical world sensing assembles the observations from these physical bounds.
#[derive(Debug, Clone)]
pub struct HeadlessPerceptionBatchIndex {
    world_seed: u64,
    world_tick: Tick,
    object_count: usize,
    cells: SpatialCellMap<u64>,
    opaque_cells: SpatialCellMap<SightBounds>,
    max_opaque_reach: f32,
    organism_entities: BTreeMap<u64, u64>,
    obstacle_entities: Vec<u64>,
    obstacle_cells: SpatialCellMap<u64>,
    max_obstacle_radius: f32,
    max_contact_radius: f32,
    carried_entities: BTreeMap<u64, Vec<u64>>,
    nonvisual_requires_full_scan: bool,
    pubescent_mates: Vec<(OrganismId, Vec3f)>,
    mate_cells: SpatialCellMap<usize>,
    thermal_index: IslandThermalIndex,
}

/// Read-only staged perception draft produced off-world and committed back in
/// deterministic roster order. Preserves exact tracked-object and utterance state.
#[derive(Debug, Clone)]
pub struct StagedPerceptionDraft {
    pub organism_id: OrganismId,
    pub draft: PerceptionFrameDraft,
    pub candidate_binding: Option<GroundedCandidateBinding>,
    tracked_update: Option<crate::tracked_objects::OrganismTrackedObjects>,
    delivered_utterances: Vec<(UtteranceId, Tick)>,
}

pub(super) struct ObserverSightCache {
    eye: Vec3f,
    max_vertical_reach: f32,
    opaques: Vec<SightBounds>,
    boxes: Vec<[f32; 6]>,
}

// Shaping and care placement happen outside the exclusive motor batch.
// Only keep fixture membership and geometry here. Actions can change the
// physical objects between sweeps, including their grip and position.
#[derive(Debug, Clone)]
struct MotorMasonry {
    kilns: Vec<(u64, f32)>,
    hearths: Vec<(u64, Piece)>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct HeadlessMotorCache {
    masonry: std::sync::OnceLock<MotorMasonry>,
    pub(super) initial_object_count: usize,
    pub(super) obstacles: Vec<u64>,
    pub(super) static_obstacle_cells: SpatialCellMap<u64>,
    pub(super) max_obstacle_radius: f32,
    pub(super) hazards: Vec<u64>,
    pub(super) agents: Vec<u64>,
    pub(super) opaque: Vec<u64>,
    pub(super) static_opaque_cells: SpatialCellMap<SightBounds>,
    pub(super) max_static_opaque_reach: f32,
    pub(super) dynamic_opaque_ids: Vec<u64>,
    pub(super) static_object_cells: SpatialCellMap<u64>,
    pub(super) max_static_object_radius: f32,
    pub(super) dynamic_object_ids: Vec<u64>,
    pub(super) carried: Vec<(u64, u64)>,
    pub(super) scented_peers: Vec<(OrganismId, WorldEntityId, [f32; alife_core::KIN_SCENT_CHANNELS])>,
    pub(super) thermal_index: IslandThermalIndex,
}

impl HeadlessMotorCache {
    pub(super) fn local_obstacles<'a>(
        &self,
        center: Vec3f,
        reach: f32,
        world: &'a HeadlessWorld,
    ) -> Vec<&'a WorldObject> {
        let mut out = Vec::new();
        if self.max_obstacle_radius.is_finite() && reach.is_finite() {
            let pad = reach + self.max_obstacle_radius + 1e-3;
            let min = Vec3f::new(center.x - pad, center.y - pad, center.z - pad);
            let max = Vec3f::new(center.x + pad, center.y + pad, center.z + pad);
            if self.static_obstacle_cells.for_each_in_aabb(min, max, 125, |id| {
                if let Some(o) = world.objects.get(id).filter(|o| !o.consumed && o.kind == WorldObjectKind::Obstacle) {
                    out.push(o);
                }
            }) {
                return out;
            }
        }
        for id in &self.obstacles {
            if let Some(o) = world.objects.get(id).filter(|o| !o.consumed && o.kind == WorldObjectKind::Obstacle) {
                out.push(o);
            }
        }
        out
    }
    fn sync_carried_entity(&mut self, entity: WorldEntityId, objects: &BTreeMap<u64, WorldObject>) {
        let raw = entity.raw();
        self.carried.retain(|&(_, object_raw)| object_raw != raw);
        if let Some(object) = objects.get(&raw) {
            if !object.consumed {
                if let Some(carrier) = object.carried_by {
                    let pos = self.carried.partition_point(|&(_, object_raw)| object_raw < raw);
                    self.carried.insert(pos, (carrier.raw(), raw));
                }
            }
        }
    }
    pub(super) fn has_carried(&self, carrier: OrganismId) -> bool {
        self.carried.iter().any(|&(carrier_raw, _)| carrier_raw == carrier.raw())
    }
    pub(super) fn carried_ids_for(&self, carrier: OrganismId) -> impl Iterator<Item = u64> + '_ {
        let raw = carrier.raw();
        self.carried.iter().filter_map(move |&(carrier_raw, object_raw)| (carrier_raw == raw).then_some(object_raw))
    }
}

/// Holds a validated cohort for the ordered motor portion of one staged tick.
/// Its mutation methods preserve organism-to-entity bindings. The caller owns rollback.
#[doc(hidden)]
pub struct HeadlessMotorBatch<'a> {
    world: &'a mut HeadlessWorld,
    cache: HeadlessMotorCache,
}

impl std::ops::Deref for HeadlessMotorBatch<'_> {
    type Target = HeadlessWorld;
    fn deref(&self) -> &Self::Target {
        self.world
    }
}

impl HeadlessMotorBatch<'_> {
    pub fn apply_with_perceived_novelty(
        &mut self,
        bundle: &MotorCommandBundle,
        entity: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.world.apply_motor_with_perceived_novelty_cached(
            bundle,
            entity,
            neural,
            novelty,
            object_novelty,
            true,
            false,
            Some(&mut self.cache),
        )
    }

    /// Applies motor bundle and biology step while deferring the intermediate
    /// `BiochemistryState` JSON digest until the immediate follow-up
    /// `commit_cognitive_work_and_prediction_pulse` finishes in the same tick.
    pub fn apply_with_perceived_novelty_deferred_digest(
        &mut self,
        bundle: &MotorCommandBundle,
        entity: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.world.apply_motor_with_perceived_novelty_cached(
            bundle,
            entity,
            neural,
            novelty,
            object_novelty,
            true,
            true,
            Some(&mut self.cache),
        )
    }
    #[expect(clippy::too_many_arguments)]
    pub fn commit_cognitive_work_and_prediction_pulse(
        &mut self,
        organism_id: OrganismId,
        receipt: alife_core::cognitive_work::CognitiveWorkReceipt,
        policy: alife_core::cognitive_work::CognitiveWorkCostPolicy,
        source_sequence_id: alife_core::ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> Result<f32, crate::OrganismRegistryError> {
        self.world.organism_registry.commit_cognitive_work_and_prediction_pulse(
            organism_id,
            receipt,
            policy,
            source_sequence_id,
            graph_epoch,
            activity,
            confidence,
        )
    }
    pub fn commit_precomputed_cognitive_work_and_prediction_pulse(
        &mut self,
        organism_id: OrganismId,
        receipt: alife_core::cognitive_work::CognitiveWorkReceipt,
        applied_debit: f32,
        biochemistry: alife_core::BiochemistryState,
        content_digest: [u64; 4],
    ) -> Result<(), crate::OrganismRegistryError> {
        self.world.organism_registry.commit_precomputed_cognitive_work_and_prediction_pulse(
            organism_id,
            receipt,
            applied_debit,
            biochemistry,
            content_digest,
        )
    }
    pub fn replace_organism_record_exact(&mut self, replacement: WorldOrganismRecord) -> ContractResult<()> {
        self.world.replace_organism_record_exact(replacement)
    }
}

// Pushing a peer requires the same reach as using a hand on an object.
const HEADLESS_MATING_RADIUS: f32 = EAT_RADIUS;
const MATE_SCENT_RADIUS: f32 = 24.0;

/// A directed activation of a peer. Continuous pressure is a single gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerPush {
    target: OrganismId,
    tick: Tick,
    attempted: bool,
}

impl PeerPush {
    pub(crate) fn validate(&self, actor: u64, now: Tick) -> ContractResult<()> {
        OrganismId(actor).validate()?;
        self.target.validate()?;
        alife_core::reject_if(
            actor == self.target.raw() || self.tick.raw() > now.raw() || now.raw() - self.tick.raw() > 1,
            ContractError::InvalidId,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct MateEncounter {
    maternal_id: OrganismId,
    paternal_id: OrganismId,
    in_contact: bool,
    scent: f32,
}

impl MateEncounter {
    fn stimulate(&self, event: &mut BodyEventDelta, own: &WorldOrganismRecord, other: &WorldOrganismRecord) {
        let response = own.phenotype().reproduction.mate_response(
            own.phenotype(),
            other.phenotype(),
            other.biochemistry().body.health,
        );
        if self.in_contact {
            event.mating_opportunity = event.mating_opportunity.max(response);
        }
        event.mate_scent = event.mate_scent.max(self.scent * response);
    }
}

#[derive(Debug)]
struct MatingOpportunityReport {
    alive_organism_ids: Vec<OrganismId>,
    eligible_pairs: Vec<MateEncounter>,
    mate_events: BTreeMap<u64, BodyEventDelta>,
}

impl HeadlessWorld {
    pub const fn age_death_disabled(&self) -> bool {
        self.disable_age_death
    }

    pub fn set_age_death_disabled_for_new_game(&mut self, disabled: bool) -> ContractResult<()> {
        bail_if!(self.tick != Tick::ZERO, ContractError::NonMonotonicTick);
        self.disable_age_death = disabled;
        Ok(())
    }
    pub fn terrain_binding(&self) -> Option<crate::TerrainBinding> {
        self.terrain.as_ref().map(crate::WorldTerrain::binding)
    }
    pub fn terrain(&self) -> Option<&crate::WorldTerrain> {
        self.terrain.as_ref()
    }

    pub fn attach_terrain_in_place(&mut self, terrain: crate::WorldTerrain) -> ContractResult<()> {
        let surface = terrain.surface();
        let compatible = |p: Vec3f, r: f32| {
            !surface.obstacle_at(p.x, p.z, r)
                && [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)]
                    .iter()
                    .all(|(dx, dz)| surface.height(p.x + dx, p.z + dz) == Some(0.0))
        };
        bail_if!(
            self.terrain.is_some()
                || !self.pressure_gates.is_empty()
                || terrain.water_level().is_some()
                || self.objects.values().any(|o| !compatible(o.position, o.radius)
                    || (o.kind == WorldObjectKind::Agent && !terrain.walkable(o.position.x, o.position.z)))
                || self.ecology.zones.iter().any(|z| !compatible(z.center, z.radius)),
            ContractError::InvalidId
        );
        self.terrain = Some(terrain);
        Ok(())
    }

    /// Check an unladen route against the same terrain and obstacle sweeps as
    /// locomotion. This witness never moves an object or submits a command.
    pub fn grounded_unladen_endpoint(&self, start: Vec3f, end: Vec3f) -> Option<Vec3f> {
        self.grounded_witness_endpoint(start, end, self.locomotion_body_radius())
    }

    /// Conservative route proof for a prop held at any body yaw, without changing custody.
    pub fn grounded_carry_endpoint(&self, start: Vec3f, end: Vec3f, prop_radius: f32) -> Option<Vec3f> {
        if !prop_radius.is_finite() || prop_radius <= 0.0 {
            return None;
        }
        self.grounded_witness_endpoint(start, end, self.locomotion_body_radius().max(CARRY_GRIP_DISTANCE + prop_radius))
    }
    fn grounded_witness_endpoint(&self, start: Vec3f, end: Vec3f, radius: f32) -> Option<Vec3f> {
        let terrain = self.terrain.as_ref()?;
        let mut limits = terrain.limits();
        limits.body_radius = radius;
        let resolved = terrain.surface().resolve_move_with(start, end, limits)?;
        let segments = terrain.surface().grounded_sweep_segments(start, resolved)?;
        let point = |p: [f64; 3]| Vec3f::new(p[0] as f32, p[1] as f32, p[2] as f32);
        if segments
            .iter()
            .any(|s| self.first_motion_blocker_with_radius(point(s.start), point(s.end), radius).is_some())
        {
            return None;
        }
        Some(resolved)
    }

    pub fn start_with_adult_founders(&mut self) -> ContractResult<()> {
        bail_if!(self.tick != Tick::ZERO, ContractError::InvalidId);
        let mut state = self.save_state();
        let records = state.organism_records.as_mut().ok_or(ContractError::InvalidId)?;
        let now = records
            .iter()
            .map(|r| u64::from(r.phenotype().development.maturation_duration_ticks))
            .max()
            .ok_or(ContractError::InvalidId)?;
        for record in records {
            let phenotype = record.phenotype().clone();
            let age = u64::from(phenotype.development.maturation_duration_ticks);
            let biology = alife_core::BiochemistryState::new_with_age(&phenotype, Tick(now), Tick(age))?;
            let appearance = record.birth_appearance;
            *record = WorldOrganismRecord::new(
                record.organism_id(),
                record.world_entity_id(),
                record.genome().clone(),
                phenotype,
                biology,
                Tick(now - age),
            )
            .map_err(map_organism_registry_error)?;
            record.birth_appearance = appearance;
        }
        state.tick = Tick(now);
        if let Some(life) = &mut state.island_life {
            life.rebase_starting_food(state.tick);
        }
        if let Some(climate) = state.island_climate {
            let day = crate::ISLAND_DAY_TICKS;
            let offset = (u64::from(climate.start_offset) + day - now % day) % day;
            state.island_climate = Some(crate::IslandClimate::at(self.seed, state.tick, offset as u32));
        }
        *self = Self::from_save_state(&state)?;
        Ok(())
    }

    /// Place a newly created world on the playable island.
    pub fn enable_island_for_new_game(&mut self) -> ContractResult<()> {
        self.enable_terrain_for_new_game(crate::island_terrain(), Vec3f::new(80.0, 0.0, 250.0))
    }
    pub fn enable_island_v2_for_new_game(&mut self) -> ContractResult<()> {
        self.enable_island_v2_at_for_new_game(0)
    }

    pub fn enable_island_v2_at_for_new_game(&mut self, start_offset: u32) -> ContractResult<()> {
        bail_if!(u64::from(start_offset) >= crate::ISLAND_DAY_TICKS, ContractError::InvalidId);
        let mut candidate = self.clone();
        let terrain = crate::island_v2_terrain();
        let zones = crate::island_climate::zones(&terrain)?;
        for label in ["hazard-01", "obstacle-01", "obstacle-02"] {
            if let Some(id) = candidate.entity_id(label) {
                candidate.editor_remove_object(id)?;
            }
        }
        let mut origin = crate::NURSERY_CENTER;
        if let Some(founder) = candidate.entity_id("founder-01").and_then(|id| candidate.entity(id)) {
            origin.x -= founder.position.x;
            origin.z -= founder.position.y;
        }
        candidate.enable_terrain_for_new_game(terrain, origin)?;
        candidate.ecology.config.max_zones = candidate.ecology.config.max_zones.max(zones.len());
        candidate.ecology.config.max_world_objects =
            candidate.ecology.config.max_world_objects.max(1600 + island_life::NURSERY_FRUIT_COUNT);
        candidate.ecology.zones = zones;
        candidate.ecology.validate()?;
        candidate.rebuild_ecology_metrics();
        candidate.island_climate = Some(crate::IslandClimate::at(candidate.seed, candidate.tick, start_offset));
        candidate.start_island_life()?;
        *self = candidate;
        Ok(())
    }
    pub fn island_climate(&self) -> Option<crate::IslandClimate> {
        self.island_climate
    }
    pub fn island_water_at(&self, x: f32, z: f32) -> Option<crate::IslandWater> {
        let climate = self.island_climate?;
        let terrain = self.terrain.as_ref()?;
        crate::island_climate::water_at(terrain, x, z).or_else(|| {
            (climate.weather == crate::IslandWeather::Rain && crate::sanctuary::rain_puddle(x, z))
                .then_some(crate::IslandWater::Fresh)
        })
    }
    pub fn island_microclimate_at(&self, x: f32, z: f32) -> Option<&crate::ZoneMicroclimate> {
        self.island_climate?;
        let distance = |zone: &TerrainZone| crate::island_climate::horizontal_distance(zone.center, x, z);
        if crate::island_climate::water_at(self.terrain.as_ref()?, x, z) == Some(crate::IslandWater::Fresh) {
            if let Some(zone) = self
                .ecology
                .zones
                .iter()
                .filter(|zone| {
                    zone.microclimate.as_ref().is_some_and(|climate| climate.water == Some(crate::IslandWater::Fresh))
                        && distance(zone) <= zone.radius
                })
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            {
                return zone.microclimate.as_ref();
            }
            return self.ecology.zone(EcologyZoneId(4))?.microclimate.as_ref();
        }
        self.ecology
            .zones
            .iter()
            .filter(|zone| distance(zone) <= zone.radius)
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))?
            .microclimate
            .as_ref()
    }
    fn advance_island_climate(&mut self) {
        let start = self.island_climate.map_or(0, |climate| climate.start_offset);
        let climate = crate::IslandClimate::at(self.seed, self.tick, start);
        self.island_climate = Some(climate);
        if climate.weather == crate::IslandWeather::Rain {
            for bed in &mut self.ecology.orchard_beds {
                bed.watered = true;
            }
        }
    }

    pub fn enable_terrain_for_new_game(&mut self, terrain: crate::WorldTerrain, origin: Vec3f) -> ContractResult<()> {
        origin.validate()?;
        bail_if!(
            self.tick != Tick::ZERO || self.terrain.is_some() || !self.pressure_gates.is_empty(),
            ContractError::InvalidId
        );
        let surface = terrain.surface();
        let place = |p: Vec3f| -> ContractResult<Vec3f> {
            let x = origin.x + p.x;
            let z = origin.z + p.y;
            for ring in 0..25 {
                for direction in 0..8 {
                    let angle = direction as f32 * std::f32::consts::TAU / 8.0;
                    let x = x + angle.cos() * ring as f32 * 0.4;
                    let z = z + angle.sin() * ring as f32 * 0.4;
                    if terrain.walkable(x, z) {
                        return Ok(Vec3f::new(x, surface.height(x, z).unwrap(), z));
                    }
                }
            }
            Err(ContractError::InvalidId)
        };
        let positions = self
            .objects
            .iter()
            .map(|(id, o)| Ok((*id, place(o.position)?)))
            .collect::<Result<Vec<_>, ContractError>>()?;
        let zone_positions = self.ecology.zones.iter().map(|zone| place(zone.center)).collect::<Result<Vec<_>, _>>()?;
        for (id, p) in positions {
            self.objects.get_mut(&id).unwrap().position = p;
        }
        for (zone, p) in self.ecology.zones.iter_mut().zip(zone_positions) {
            zone.center = p;
        }
        self.terrain = Some(terrain);
        let carriers =
            self.objects.values().filter_map(|object| object.carried_by.map(OrganismId::raw)).collect::<BTreeSet<_>>();
        for carrier in carriers {
            self.sync_carried_pose(OrganismId(carrier))?;
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            disable_age_death: false,
            guided_evolution_v1: None,
            terrain: None,
            island_climate: None,
            island_life: None,
            tick: Tick::ZERO,
            next_entity_id: DEFAULT_ENTITY_ID_START,
            next_organism_id: DEFAULT_ORGANISM_ID_START,
            next_spawn_sequence: 1,
            next_utterance_id: 1,
            objects: BTreeMap::new(),
            labels: BTreeMap::new(),
            last_touched_entities: Vec::new(),
            last_action_result: None,
            ingestion_observations: BTreeMap::new(),
            ecology: EcologyState::default(),
            speech: SpatialSpeechBus::default(),
            delivered_utterance_ticks: BTreeMap::new(),
            last_creature_utterance_ticks: BTreeMap::new(),
            last_peer_reply_ticks: BTreeMap::new(),
            peer_pushes: BTreeMap::new(),
            pending_player_care: BTreeMap::new(),
            last_player_care: BTreeMap::new(),
            last_familiarity: BTreeMap::new(),
            peer_scent_familiarity: BTreeMap::new(),
            player_hold: None,
            last_player_gift: None,
            player_lead: None,
            toy_rolls: BTreeMap::new(),
            pressure_gates: BTreeMap::new(),
            last_chime_strike: None,
            tracked_objects: TrackedObjectRegistry::new(seed, DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM)
                .expect("the canonical tracked-object capacity is valid"),
            habitats: HabitatAuthority::default(),
            organism_registry: WorldOrganismRegistry::default(),
            #[cfg(test)]
            injected_post_action_failure: false,
            #[cfg(test)]
            injected_tick_late_failure_after_first_organism: false,
        }
    }
    pub fn grounded_teacher_actor(&self, teacher_entity: WorldEntityId) -> ContractResult<GroundedTeacherActor> {
        self.validate_grounded_teacher(teacher_entity)?;
        Ok(GroundedTeacherActor { teacher_entity })
    }
    fn validate_grounded_teacher(&self, teacher_entity: WorldEntityId) -> ContractResult<&WorldObject> {
        teacher_entity.validate()?;
        let object = self.objects.get(&teacher_entity.raw()).ok_or(ContractError::InvalidId)?;
        bail_if!(object.kind != WorldObjectKind::Agent || object.organism_id.is_none(), ContractError::InvalidId);
        Ok(object)
    }
    copy_getters!(seed: u64, tick: Tick);

    pub fn queue_player_interaction_v1(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: crate::PlayerInteractionV1,
    ) -> ContractResult<crate::PlayerInteractionQueueOutcomeV1> {
        let social = kind.is_social();
        source.validate()?;
        let record = self.organism_registry.get(organism).ok_or(ContractError::InvalidId)?;
        let body = self.objects.get(&record.world_entity_id().raw()).ok_or(ContractError::InvalidId)?;
        let dist = distance(source, body.position);
        let reach = if social { DEFAULT_HEARING_RADIUS } else { HEADLESS_CONTACT_RADIUS };
        bail_if!(
            !record.lifecycle().is_alive()
                || dist > reach
                || (!social && !self.physical_contact_reachable(source, body.position)),
            ContractError::InvalidActionDecision
        );
        if !kind.is_damaging() && record.biochemistry().body.sleeping {
            return Ok(crate::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
        }
        if social {
            let hearing_gain = record.embodiment().sensor_gain(SensorCapability::Hearing).clamp(0.0, 1.0);
            let received_social =
                (hearing_gain * (1.0 - dist / DEFAULT_HEARING_RADIUS).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            if received_social == 0.0 {
                return Ok(crate::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
            }
            let event = self.pending_player_care.entry(organism.raw()).or_insert_with(BodyEventDelta::zero);
            match kind {
                crate::PlayerInteractionV1::Praise => event.player_reward = received_social,
                crate::PlayerInteractionV1::Scold => event.social_disapproval_v1 = received_social,
                _ => unreachable!(),
            }
            return Ok(crate::PlayerInteractionQueueOutcomeV1::Queued);
        }
        if kind == crate::PlayerInteractionV1::Pet {
            let touch_gain = record.embodiment().sensor_gain(SensorCapability::Touch).clamp(0.0, 1.0);
            if touch_gain == 0.0 {
                return Ok(crate::PlayerInteractionQueueOutcomeV1::NoReceivedDose);
            }
            self.pending_player_care.entry(organism.raw()).or_insert_with(BodyEventDelta::zero).social_contact =
                (0.25 * touch_gain).clamp(0.0, 1.0);
            return Ok(crate::PlayerInteractionQueueOutcomeV1::Queued);
        }
        kind.apply(self.pending_player_care.entry(organism.raw()).or_insert_with(BodyEventDelta::zero));
        Ok(crate::PlayerInteractionQueueOutcomeV1::Queued)
    }

    pub fn last_player_care(&self, organism: OrganismId) -> Option<PlayerCareReceipt> {
        self.last_player_care.get(&organism.raw()).copied()
    }
    pub fn last_player_familiarity(&self, organism: OrganismId) -> Option<PlayerFamiliarity> {
        self.last_familiarity.get(&organism.raw()).copied()
    }
    pub fn last_player_gift(&self) -> Option<WorldEntityId> {
        self.last_player_gift
    }
    pub(crate) fn record_last_player_gift(&mut self, id: WorldEntityId) {
        self.last_player_gift = Some(id);
    }
    pub fn peer_scent_familiarity(&self, observer: OrganismId, peer: OrganismId) -> Option<PeerScentFamiliarity> {
        self.peer_scent_familiarity.get(&(observer.raw(), peer.raw())).copied()
    }
    pub fn effective_peer_scent_affinity(&self, observer: OrganismId, peer: OrganismId, now: Tick) -> Option<f32> {
        if observer == peer {
            return None;
        }
        let own_scent = self.organism_registry.get(observer)?.phenotype().kin_scent?;
        let peer_scent = self.organism_registry.get(peer)?.phenotype().kin_scent?;
        let genetic = alife_core::KinScentLoci::similarity(own_scent, peer_scent);
        let learned = self
            .peer_scent_familiarity
            .get(&(observer.raw(), peer.raw()))
            .copied()
            .map_or(0.0, |record| record.at_tick(now).familiarity);
        Some((genetic + 0.85 * learned).clamp(0.0, 1.0))
    }

    fn collect_scented_peers(&self) -> Vec<(OrganismId, WorldEntityId, [f32; alife_core::KIN_SCENT_CHANNELS])> {
        self.organism_registry
            .iter()
            .filter(|r| r.lifecycle().is_alive())
            .filter_map(|r| r.phenotype().kin_scent.map(|scent| (r.organism_id(), r.world_entity_id(), scent)))
            .collect()
    }

    /// Ambient biochemical cue from nearby kin or unfamiliar rival peers.
    fn kin_scent_ambient_event(
        &self,
        organism_id: OrganismId,
        now: Tick,
        scented_peers: Option<&[(OrganismId, WorldEntityId, [f32; alife_core::KIN_SCENT_CHANNELS])]>,
    ) -> BodyEventDelta {
        if scented_peers.is_some_and(|peers| peers.len() <= 1) {
            return BodyEventDelta::zero();
        }
        let Some(own) = self.organism_registry.get(organism_id) else {
            return BodyEventDelta::zero();
        };
        let (true, Some(own_scent)) = (own.lifecycle().is_alive(), own.phenotype().kin_scent) else {
            return BodyEventDelta::zero();
        };
        let Some(own_pos) = self.objects.get(&own.world_entity_id().raw()).map(|o| o.position) else {
            return BodyEventDelta::zero();
        };
        let mut rival_cue = 0.0_f32;
        let mut soothe = 0.0_f32;
        let mut consider =
            |peer_id: OrganismId, peer_entity: WorldEntityId, peer_scent: [f32; alife_core::KIN_SCENT_CHANNELS]| {
                if peer_id == organism_id {
                    return;
                }
                let Some(peer_pos) = self.objects.get(&peer_entity.raw()).map(|o| o.position) else {
                    return;
                };
                if (peer_pos.x - own_pos.x).abs() > KIN_SCENT_RADIUS
                    || (peer_pos.z - own_pos.z).abs() > KIN_SCENT_RADIUS
                    || (peer_pos.y - own_pos.y).abs() > KIN_SCENT_RADIUS
                {
                    return;
                }
                let sep = distance(own_pos, peer_pos);
                if sep > KIN_SCENT_RADIUS {
                    return;
                }
                let proximity = (1.0 - sep / KIN_SCENT_RADIUS).clamp(0.0, 1.0);
                let genetic = alife_core::KinScentLoci::similarity(own_scent, peer_scent);
                let learned = self
                    .peer_scent_familiarity
                    .get(&(organism_id.raw(), peer_id.raw()))
                    .copied()
                    .map_or(0.0, |rec| rec.at_tick(now).familiarity);
                let eff = (genetic + 0.85 * learned).clamp(0.0, 1.0);
                if eff < RIVAL_DISLIKE_THRESHOLD {
                    let cue = (((RIVAL_DISLIKE_THRESHOLD - eff) / RIVAL_DISLIKE_THRESHOLD)
                        * proximity
                        * RIVAL_MAX_CORTISOL_CUE_PER_TICK)
                        .clamp(0.0, RIVAL_MAX_CORTISOL_CUE_PER_TICK);
                    rival_cue = rival_cue.max(cue);
                } else if eff >= KIN_SOOTHE_THRESHOLD {
                    let dose = (((eff - KIN_SOOTHE_THRESHOLD) / (1.0 - KIN_SOOTHE_THRESHOLD))
                        * proximity
                        * KIN_MAX_SOOTHE_CONTACT_PER_TICK)
                        .clamp(0.0, KIN_MAX_SOOTHE_CONTACT_PER_TICK);
                    soothe = soothe.max(dose);
                }
            };
        if let Some(peers) = scented_peers {
            for &(peer_id, peer_entity, peer_scent) in peers {
                consider(peer_id, peer_entity, peer_scent);
            }
        } else {
            for other in self.organism_registry.iter() {
                if other.lifecycle().is_alive() {
                    if let Some(peer_scent) = other.phenotype().kin_scent {
                        consider(other.organism_id(), other.world_entity_id(), peer_scent);
                    }
                }
            }
        }
        BodyEventDelta { social_disapproval_v1: rival_cue, social_contact: soothe, ..BodyEventDelta::zero() }
    }

    fn advance_peer_scent_familiarity(&mut self, now: Tick) {
        let mut scented: Vec<(OrganismId, Vec3f)> = self
            .organism_registry
            .iter()
            .filter(|r| r.lifecycle().is_alive() && r.phenotype().kin_scent.is_some())
            .filter_map(|r| self.objects.get(&r.world_entity_id().raw()).map(|o| (r.organism_id(), o.position)))
            .collect();
        if scented.len() < 2 {
            return;
        }
        scented.sort_unstable_by_key(|(id, _)| id.raw());
        let mut record_pair = |a_id: OrganismId, a_pos: Vec3f, b_id: OrganismId, b_pos: Vec3f| {
            if (a_pos.x - b_pos.x).abs() > KIN_SCENT_RADIUS
                || (a_pos.z - b_pos.z).abs() > KIN_SCENT_RADIUS
                || (a_pos.y - b_pos.y).abs() > KIN_SCENT_RADIUS
            {
                return;
            }
            let sep = distance(a_pos, b_pos);
            if sep > KIN_SCENT_RADIUS {
                return;
            }
            let proximity = (1.0 - sep / KIN_SCENT_RADIUS).clamp(0.0, 1.0);
            let gain = PEER_FAMILIARITY_GAIN_PER_TICK * (0.4 + 0.6 * proximity);
            for (obs, peer) in [(a_id.raw(), b_id.raw()), (b_id.raw(), a_id.raw())] {
                let prev = self
                    .peer_scent_familiarity
                    .get(&(obs, peer))
                    .copied()
                    .map_or(0.0, |rec| rec.at_tick(now).familiarity);
                let encounters =
                    self.peer_scent_familiarity.get(&(obs, peer)).map_or(0, |rec| rec.encounters).saturating_add(1);
                self.peer_scent_familiarity.insert(
                    (obs, peer),
                    PeerScentFamiliarity {
                        familiarity: (prev + gain).clamp(0.0, 1.0),
                        last_interaction_tick: now,
                        encounters,
                    },
                );
            }
        };
        if scented.len() > 16 && scented.iter().all(|(_, p)| p.x.abs() < 1e7 && p.z.abs() < 1e7) {
            let mut grid = SpatialCellMap::<usize>::with_capacity(scented.len());
            for (idx, &(_, pos)) in scented.iter().enumerate() {
                grid.push(grid_cell_2d(pos, KIN_SCENT_RADIUS), idx);
            }
            for (i, &(a_id, a_pos)) in scented.iter().enumerate() {
                let (cx, _, cz) = grid_cell_2d(a_pos, KIN_SCENT_RADIUS);
                for nx in (cx - 1)..=(cx + 1) {
                    for nz in (cz - 1)..=(cz + 1) {
                        if let Some(indices) = grid.get(&(nx, 0, nz)) {
                            for &j in indices {
                                if j > i {
                                    let (b_id, b_pos) = scented[j];
                                    record_pair(a_id, a_pos, b_id, b_pos);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for i in 0..scented.len() {
                let (a_id, a_pos) = scented[i];
                for &(b_id, b_pos) in &scented[(i + 1)..] {
                    record_pair(a_id, a_pos, b_id, b_pos);
                }
            }
        }
    }

    fn record_player_care_receipt(
        &mut self,
        organism: OrganismId,
        applied: BodyEventDelta,
        tick: Tick,
        before: &BiochemistryState,
        after: &BiochemistryState,
    ) {
        let kinds = PlayerCareKindSet::from_dose(applied);
        if kinds.is_empty() {
            return;
        }
        self.last_player_care.insert(
            organism.raw(),
            PlayerCareReceipt {
                kinds,
                applied_tick: tick,
                praise_signal_before: before.homeostasis.hormones.extension[0],
                praise_signal_after: after.homeostasis.hormones.extension[0],
                loneliness_before: before.homeostasis.drives.loneliness,
                loneliness_after: after.homeostasis.drives.loneliness,
            },
        );
        let delta = kinds
            .iter()
            .map(|kind| match kind {
                PlayerCareKind::Pet => FAMILIARITY_PET_DELTA,
                PlayerCareKind::Praise => FAMILIARITY_PRAISE_DELTA,
                PlayerCareKind::Scold => FAMILIARITY_SCOLD_DELTA,
                PlayerCareKind::Slap => FAMILIARITY_SLAP_DELTA,
            })
            .sum::<f32>();
        let record = self.last_familiarity.entry(organism.raw()).or_insert(PlayerFamiliarity {
            value: 0.0,
            last_interaction_tick: tick,
            interactions: 0,
        });
        let current = record.at_tick(tick).value;
        record.value = (current + delta).clamp(-1.0, 1.0);
        record.last_interaction_tick = tick;
        record.interactions = record.interactions.saturating_add(1);
    }
    pub fn habitat_authority(&self) -> &HabitatAuthority {
        &self.habitats
    }
    pub fn replace_habitat_authority(&mut self, authority: HabitatAuthority) -> Result<(), HabitatAuthorityError> {
        let known_creatures = if self.organism_registry.is_empty() {
            authority.memberships().iter().map(|membership| membership.organism_id).collect::<Vec<_>>()
        } else {
            self.organism_registry.iter().map(WorldOrganismRecord::organism_id).collect::<Vec<_>>()
        };
        authority.validate_at_tick(&known_creatures, self.tick)?;
        self.habitats = authority;
        Ok(())
    }
    pub fn try_advance_tick(&mut self) -> ContractResult<Tick> {
        self.try_advance_tick_with_body_events(&BTreeMap::new())
    }

    fn tick_needs_rollback_guard_for_events(&self, body_events: &BTreeMap<u64, BodyEventDelta>) -> bool {
        let next_tick = Tick::new(self.tick.raw().saturating_add(1));
        let due_birth = self.organism_registry.iter().any(|record| {
            record.lifecycle().is_alive() && record.pregnancy().is_some_and(|p| p.due_at.raw() <= next_tick.raw())
        });
        let due_egg_hatch = self.has_due_island_egg_hatch(next_tick, body_events);
        #[cfg(test)]
        let test_fault = self.injected_tick_late_failure_after_first_organism;
        #[cfg(not(test))]
        let test_fault = false;
        due_birth || due_egg_hatch || test_fault
    }

    fn with_tick_rollback_guard<T>(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        f: impl FnOnce(&mut Self) -> ContractResult<T>,
    ) -> ContractResult<T> {
        if self.tick_needs_rollback_guard_for_events(body_events) {
            let mut candidate = self.clone();
            let out = f(&mut candidate)?;
            *self = candidate;
            return Ok(out);
        }
        f(self)
    }

    pub fn try_advance_tick_with_body_events(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> ContractResult<Tick> {
        self.with_tick_rollback_guard(body_events, |w| w.try_advance_tick_with_body_events_in_staged_tick(body_events))
    }

    #[doc(hidden)]
    pub fn try_advance_tick_with_body_events_in_staged_tick(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> ContractResult<Tick> {
        self.advance_body_events_with_contact_mode(body_events, None, None, None)
    }

    pub fn try_advance_tick_with_body_contact_candidate(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> ContractResult<BodyOnlyContactIntervalReceipt> {
        self.with_tick_rollback_guard(body_events, |w| {
            w.try_advance_tick_with_body_contact_candidate_in_staged_tick(body_events)
        })
    }

    #[doc(hidden)]
    pub fn try_advance_tick_with_body_contact_candidate_in_staged_tick(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> ContractResult<BodyOnlyContactIntervalReceipt> {
        let mut responses = Vec::new();
        let outcome_tick = self.advance_body_events_with_contact_mode(body_events, None, Some(&mut responses), None)?;
        Ok(BodyOnlyContactIntervalReceipt { schema_version: 1, outcome_tick, responses })
    }

    #[doc(hidden)]
    pub fn advance_selected_body_contacts(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        contact_organisms: &BTreeSet<u64>,
        ecology_ns: Option<&mut u64>,
    ) -> ContractResult<BodyOnlyContactIntervalReceipt> {
        for &raw in contact_organisms {
            let id = OrganismId(raw);
            id.validate()?;
            let record = self.organism_registry.get(id).ok_or(ContractError::InvalidId)?;
            bail_if!(!record.lifecycle().is_alive(), ContractError::InvalidId);
        }
        let mut responses = Vec::new();
        let outcome_tick = self.advance_body_events_with_contact_mode(
            body_events,
            Some(contact_organisms),
            Some(&mut responses),
            ecology_ns,
        )?;
        Ok(BodyOnlyContactIntervalReceipt { schema_version: 1, outcome_tick, responses })
    }
    fn advance_body_events_with_contact_mode(
        &mut self,
        body_events: &BTreeMap<u64, BodyEventDelta>,
        contact_organisms: Option<&BTreeSet<u64>>,
        mut contact_responses: Option<&mut Vec<BodyOnlyContactResponse>>,
        ecology_ns: Option<&mut u64>,
    ) -> ContractResult<Tick> {
        let candidate = self;
        let current_tick = candidate.tick;
        let next_tick = Tick::new(current_tick.raw().checked_add(1).ok_or(ContractError::InvalidId)?);
        candidate.validate_organism_bindings()?;
        for (organism_raw, event) in body_events {
            let organism_id = OrganismId(*organism_raw);
            organism_id.validate()?;
            event.validate_contract()?;
            let record = candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
            bail_if!(!record.lifecycle().is_alive(), ContractError::InvalidId);
        }
        let MatingOpportunityReport { alive_organism_ids, eligible_pairs, mate_events } =
            candidate.collect_mating_opportunities(next_tick)?;
        let scented_peers = candidate.collect_scented_peers();
        // Pre-validate every living organism's tick alignment before any mutation
        // so tick entrypoints do not require cloning the entire world.
        for &organism_id in &alive_organism_ids {
            let biology_tick =
                candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.biochemistry().tick;
            if biology_tick == current_tick {
                continue;
            }
            if biology_tick == next_tick
                && !body_events.get(&organism_id.raw()).is_some_and(|event| *event != BodyEventDelta::zero())
            {
                continue;
            }
            return Err(ContractError::NonMonotonicTick);
        }
        #[cfg(test)]
        let mut advanced_organism = false;
        for organism_id in alive_organism_ids.iter().copied() {
            let biology_tick =
                candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.biochemistry().tick;
            match biology_tick {
                tick if tick == current_tick => {
                    let ambient_event =
                        mate_events.get(&organism_id.raw()).copied().unwrap_or_else(BodyEventDelta::zero);
                    let entity =
                        candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.world_entity_id();
                    let position = candidate.objects[&entity.raw()].position;
                    let (hazard_contact, peer_touch) = candidate.body_contacts_at(entity, position);
                    let ambient_event = BodyEventDelta { social_contact: peer_touch_dose(peer_touch), ..ambient_event };
                    let kin_event = candidate.kin_scent_ambient_event(organism_id, next_tick, Some(&scented_peers));
                    let ambient_event = combine_body_event(ambient_event, kin_event);
                    let body_event = combine_body_event(
                        ambient_event,
                        body_events.get(&organism_id.raw()).copied().unwrap_or_else(BodyEventDelta::zero),
                    );
                    let sleeping_before = candidate
                        .organism_registry
                        .get(organism_id)
                        .ok_or(ContractError::InvalidId)?
                        .biochemistry()
                        .body
                        .sleeping;
                    let unreceptive = sleeping_before
                        || body_event.sleep_recovery > 0.0
                        || contact_organisms.is_some_and(|ids| ids.contains(&organism_id.raw()));
                    let queued_care =
                        candidate.pending_player_care.remove(&organism_id.raw()).unwrap_or_else(BodyEventDelta::zero);
                    let applied_care = if unreceptive {
                        BodyEventDelta { damage: queued_care.damage, ..BodyEventDelta::zero() }
                    } else {
                        queued_care
                    };
                    let body_event = combine_body_event(body_event, applied_care);
                    let unlocalized_damage = body_event.damage;
                    let mut body_event = hazard_contact
                        .map_or(body_event, |(_, pain)| merge_hazard_contact_body_event(body_event, pain));
                    let mut contact_response = None;
                    let mut withdrew = false;
                    if contact_responses.is_some()
                        && contact_organisms.is_none_or(|ids| ids.contains(&organism_id.raw()))
                    {
                        let (event, response) = candidate.apply_body_only_contact_response(
                            organism_id,
                            entity,
                            next_tick,
                            body_event,
                            unlocalized_damage,
                        )?;
                        withdrew = response
                            .as_ref()
                            .and_then(|r| r.withdrawal.as_ref())
                            .is_some_and(|w| w.displacement != Vec3f::ZERO);
                        body_event = event;
                        contact_response = response;
                    }
                    if contact_response.is_none() {
                        candidate.commit_current_interval_velocity(organism_id, Vec3f::ZERO)?;
                    }
                    let final_position = candidate.objects[&entity.raw()].position;
                    let stationary_and_quiet = !withdrew && body_event.damage == 0.0;
                    let island = candidate.island_body_interval_with_sync(
                        organism_id,
                        final_position,
                        body_event,
                        stationary_and_quiet,
                    );
                    let mut island_event = island.body_event;
                    if contact_responses.is_some()
                        && contact_organisms.is_none_or(|ids| ids.contains(&organism_id.raw()))
                        && island_event.damage > 0.0
                        && island_event.sleep_recovery > 0.0
                    {
                        let requested = island_event.sleep_recovery;
                        island_event.sleep_recovery = 0.0;
                        if let Some(response) = contact_response.as_mut() {
                            response.sleep_recovery_interrupted = true;
                        } else {
                            contact_response = Some(BodyOnlyContactResponse {
                                schema_version: 1,
                                organism_id,
                                outcome_tick: next_tick,
                                withdrawal: None,
                                requested_sleep_recovery: requested,
                                sleep_recovery_interrupted: true,
                                applied_body_event: island_event,
                            });
                        }
                    }
                    let body_event = island_event;
                    let relief = alife_core::ThermalBalanceCandidate {
                        passive_relief: island.thermal_passive_relief.clamp(0.0, 1.0),
                        suppress_sleep_thermal_relief: false,
                        passive_organ_repair: island.passive_organ_repair.clamp(0.0, 1.0),
                    };
                    if let (Some(responses), Some(mut response)) = (contact_responses.as_deref_mut(), contact_response)
                    {
                        response.applied_body_event = body_event;
                        responses.push(response);
                    }
                    let care_biology_before =
                        *candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
                    candidate.advance_biology_inner(organism_id, next_tick, body_event, None, relief, false)?;
                    let care_biology_after =
                        *candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
                    candidate.record_player_care_receipt(
                        organism_id,
                        applied_care,
                        next_tick,
                        &care_biology_before,
                        &care_biology_after,
                    );
                    #[cfg(test)]
                    {
                        advanced_organism = true;
                    }
                }
                tick if tick == next_tick => {
                    if body_events.get(&organism_id.raw()).is_some_and(|event| *event != BodyEventDelta::zero()) {
                        return Err(ContractError::NonMonotonicTick);
                    }
                    if let Some(mate_event) = mate_events.get(&organism_id.raw()) {
                        if mate_event.mating_opportunity > 0.0 {
                            let phenotype = candidate
                                .organism_registry
                                .get(organism_id)
                                .ok_or(ContractError::InvalidId)?
                                .phenotype()
                                .clone();
                            candidate
                                .organism_registry
                                .with_biology_mut(organism_id, |bio| {
                                    bio.observe_same_tick_mating_opportunity(mate_event.mating_opportunity, &phenotype)
                                        .map_err(OrganismRegistryError::InvalidRecord)
                                })
                                .map_err(map_organism_registry_error)?;
                        }
                    }
                }
                _ => return Err(ContractError::NonMonotonicTick),
            }
            #[cfg(test)]
            if advanced_organism && candidate.injected_tick_late_failure_after_first_organism {
                return Err(ContractError::InvalidDecisionEvidence);
            }
        }
        // All interval exposure observes the same pre-boundary living peers.
        // Retire terminal bodies only after every due biology update, using the
        // already collected IDs without another snapshot or contact traversal.
        for organism_id in alive_organism_ids {
            let terminal = {
                let record = candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
                PassiveBodyUpkeepPolicy::body_has_failed(&record.biochemistry().body)
            };
            if terminal {
                let entity_id =
                    candidate.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.world_entity_id();
                candidate.organism_registry.mark_dead(organism_id, next_tick).map_err(map_organism_registry_error)?;
                if candidate.player_held_object() == Some(entity_id) {
                    candidate.release_player_hold()?;
                }
                candidate.clear_lead_if_creature(entity_id);
                candidate.detach_carried_objects(organism_id);
                candidate.ingestion_observations.remove(&organism_id.raw());
                candidate.pending_player_care.remove(&organism_id.raw());
                candidate.peer_pushes.retain(|actor, push| *actor != organism_id.raw() && push.target != organism_id);
                candidate.clear_dead_island_wildlife_victim(organism_id);
            }
        }
        let living_capacity =
            candidate.ecology.config.max_world_objects.saturating_sub(candidate.ecology.config.max_resource_records);
        let alive_count = candidate.organism_registry.iter().filter(|record| record.lifecycle().is_alive()).count();
        // Only a creature's directed push this tick can initiate courtship.
        // A pair gets one fertility trial per press, even when both push.
        candidate.peer_pushes.retain(|_, push| push.tick == current_tick);
        let mut conception_pairs = Vec::new();
        let mut used_parents = BTreeSet::new();
        if alive_count < living_capacity {
            for pair in eligible_pairs {
                if used_parents.contains(&pair.maternal_id.raw()) || used_parents.contains(&pair.paternal_id.raw()) {
                    continue;
                }
                let directions = [(pair.maternal_id, pair.paternal_id), (pair.paternal_id, pair.maternal_id)];
                if !directions.iter().any(|(actor, target)| {
                    candidate.peer_pushes.get(&actor.raw()).is_some_and(|p| p.target == *target && !p.attempted)
                }) {
                    continue;
                }
                let Some(pair) = candidate.eligible_mating_pair(pair.maternal_id, pair.paternal_id, next_tick)? else {
                    continue;
                };
                let maternal = candidate.organism_registry.get(pair.maternal_id).ok_or(ContractError::InvalidId)?;
                let paternal = candidate.organism_registry.get(pair.paternal_id).ok_or(ContractError::InvalidId)?;
                let maternal_age = maternal.age_at(next_tick)?;
                let paternal_age = paternal.age_at(next_tick)?;
                let trial = conception_trial(candidate.seed, pair.maternal_id, pair.paternal_id, next_tick);
                let fertility =
                    (maternal.phenotype().reproduction.fertility * paternal.phenotype().reproduction.fertility).sqrt();
                if maternal.lifecycle().is_alive()
                    && paternal.lifecycle().is_alive()
                    && maternal.biochemistry().is_reproduction_ready_at(next_tick, maternal_age, maternal.phenotype())
                    && paternal.biochemistry().is_reproduction_ready_at(next_tick, paternal_age, paternal.phenotype())
                {
                    for (actor, target) in directions {
                        if let Some(push) = candidate.peer_pushes.get_mut(&actor.raw()).filter(|p| p.target == target) {
                            push.attempted = true;
                        }
                    }
                    if trial >= fertility {
                        continue;
                    }
                    used_parents.insert(pair.maternal_id.raw());
                    used_parents.insert(pair.paternal_id.raw());
                    conception_pairs.push(pair);
                }
            }
        }
        // All existing organisms now hold next-tick biology. Advance the
        // staged world's causal clock before admitting a next-tick newborn or
        // its habitat membership. The transaction still publishes atomically.
        candidate.tick = next_tick;
        if candidate.island_climate.is_some() {
            candidate.advance_island_climate();
            candidate.advance_island_food()?;
        }
        candidate.advance_peer_scent_familiarity(next_tick);
        candidate.prune_ingestion_observations();
        for pair in conception_pairs {
            match candidate.conceive(pair.maternal_id, pair.paternal_id) {
                Ok(())
                | Err(
                    ContractError::InvalidGeneticBounds
                    | ContractError::IncompatibleGeneticClass
                    | ContractError::MutationOverflow,
                ) => {}
                Err(error) => return Err(error),
            }
        }
        candidate.deliver_due_pregnancies(living_capacity.saturating_sub(alive_count))?;
        let ecology_started = ecology_ns.as_ref().map(|_| std::time::Instant::now());
        candidate.advance_autonomous_critters()?;
        candidate.advance_toy_rolls();
        candidate.advance_player_lead();
        candidate.advance_pressure_gates();
        if candidate.island_climate.is_some() {
            candidate.advance_island_dressing()?;
        }
        candidate.speech.retire_expired(candidate.tick);
        candidate.delivered_utterance_ticks.retain(|&(_, uid), _| candidate.speech.contains_utterance(uid));
        let _ = candidate.advance_ecology();
        if let (Some(started), Some(total)) = (ecology_started, ecology_ns) {
            *total = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        Ok(next_tick)
    }
    fn collect_mating_opportunities(&self, next_tick: Tick) -> ContractResult<MatingOpportunityReport> {
        let alive_organism_ids = self.alive_organism_ids();
        let mut eligible_pairs = Vec::new();
        let mut mate_events = BTreeMap::new();
        let mut candidates_list: Vec<(OrganismId, Vec3f)> = Vec::new();
        for &id in &alive_organism_ids {
            let record = self.organism_registry.get(id).ok_or(ContractError::InvalidId)?;
            if !record.biochemistry().development.puberty_reached
                || record.pregnancy().is_some()
                || self.habitats.membership(id).is_none()
            {
                continue;
            }
            let pos = self.objects.get(&record.world_entity_id().raw()).ok_or(ContractError::InvalidId)?.position;
            candidates_list.push((id, pos));
        }
        let mut record_pair = |first_id: OrganismId,
                               first_pos: Vec3f,
                               second_id: OrganismId,
                               second_pos: Vec3f,
                               reach_cache: &std::cell::OnceCell<_>|
         -> ContractResult<()> {
            if (first_pos.x - second_pos.x).abs() > MATE_SCENT_RADIUS
                || (first_pos.z - second_pos.z).abs() > MATE_SCENT_RADIUS
                || (first_pos.y - second_pos.y).abs() > MATE_SCENT_RADIUS
            {
                return Ok(());
            }
            let Some(pair) = self.mate_encounter_with_reach(first_id, second_id, next_tick, |start, end| {
                self.mating_segment_clear(start, start, end, None, reach_cache)
            })?
            else {
                return Ok(());
            };
            let first = self.organism_registry.get(pair.maternal_id).ok_or(ContractError::InvalidId)?;
            let second = self.organism_registry.get(pair.paternal_id).ok_or(ContractError::InvalidId)?;
            for (own, other) in [(first, second), (second, first)] {
                let event = mate_events.entry(own.organism_id().raw()).or_insert_with(BodyEventDelta::zero);
                pair.stimulate(event, own, other);
            }
            if pair.in_contact {
                eligible_pairs.push(pair);
            }
            Ok(())
        };
        if candidates_list.len() > 16 && candidates_list.iter().all(|(_, p)| p.x.abs() < 1e7 && p.z.abs() < 1e7) {
            let mut grid = SpatialCellMap::<usize>::with_capacity(candidates_list.len());
            for (idx, &(_, pos)) in candidates_list.iter().enumerate() {
                grid.push(grid_cell_2d(pos, MATE_SCENT_RADIUS), idx);
            }
            let mut neighbors = Vec::new();
            for (i, &(first_id, first_pos)) in candidates_list.iter().enumerate() {
                let reach_cache = std::cell::OnceCell::new();
                neighbors.clear();
                let (cx, _, cz) = grid_cell_2d(first_pos, MATE_SCENT_RADIUS);
                for nx in (cx - 1)..=(cx + 1) {
                    for nz in (cz - 1)..=(cz + 1) {
                        if let Some(indices) = grid.get(&(nx, 0, nz)) {
                            for &j in indices {
                                if j > i {
                                    neighbors.push(j);
                                }
                            }
                        }
                    }
                }
                neighbors.sort_unstable();
                for &j in &neighbors {
                    let (second_id, second_pos) = candidates_list[j];
                    record_pair(first_id, first_pos, second_id, second_pos, &reach_cache)?;
                }
            }
        } else {
            for (i, &(first_id, first_pos)) in candidates_list.iter().enumerate() {
                let reach_cache = std::cell::OnceCell::new();
                for &(second_id, second_pos) in &candidates_list[(i + 1)..] {
                    record_pair(first_id, first_pos, second_id, second_pos, &reach_cache)?;
                }
            }
        }
        Ok(MatingOpportunityReport { alive_organism_ids, eligible_pairs, mate_events })
    }
    fn alive_organism_ids(&self) -> Vec<OrganismId> {
        let mut alive_organism_ids = self
            .organism_registry
            .iter()
            .filter(|record| record.lifecycle().is_alive())
            .map(|record| record.organism_id())
            .collect::<Vec<_>>();
        alive_organism_ids.sort_unstable_by_key(|organism_id| organism_id.raw());
        alive_organism_ids
    }
    fn inherited_word_gain(&self, organism: OrganismId, token: u32) -> f32 {
        self.organism_registry.get(organism).map_or(1.0, |record| {
            if record.phenotype().predisposition.starter_tokens.iter().any(|code| u32::from(code.raw()) == token) {
                1.0
            } else {
                0.85
            }
        })
    }
    fn eligible_mating_pair(
        &self,
        maternal_id: OrganismId,
        paternal_id: OrganismId,
        next_tick: Tick,
    ) -> ContractResult<Option<MateEncounter>> {
        Ok(self
            .mate_encounter_with_reach(maternal_id, paternal_id, next_tick, |start, end| {
                self.solid_segment_clear(start, end)
            })?
            .filter(|pair| pair.in_contact))
    }
    fn mate_encounter_with_reach(
        &self,
        first_id: OrganismId,
        second_id: OrganismId,
        next_tick: Tick,
        mut reachable: impl FnMut(Vec3f, Vec3f) -> bool,
    ) -> ContractResult<Option<MateEncounter>> {
        if first_id == second_id {
            return Ok(None);
        }
        let first = self.organism_registry.get(first_id).ok_or(ContractError::InvalidId)?;
        let first_object = self.objects.get(&first.world_entity_id().raw()).ok_or(ContractError::InvalidId)?;
        let second = self.organism_registry.get(second_id).ok_or(ContractError::InvalidId)?;
        let second_object = self.objects.get(&second.world_entity_id().raw()).ok_or(ContractError::InvalidId)?;
        let separation = distance(first_object.position, second_object.position);
        if separation > MATE_SCENT_RADIUS {
            return Ok(None);
        }
        let in_contact = separation <= HEADLESS_MATING_RADIUS;
        let Some((mother, father)) = gestation::parents(first, second) else {
            return Ok(None);
        };
        let first_expressed_brain_class = first.genome().expressed_brain_class()?;
        let second_expressed_brain_class = second.genome().expressed_brain_class()?;
        if !first.genome().compatible_n2048_foundation_assets(second.genome())
            || first.genome().foundation.compatibility_family_id != second.genome().foundation.compatibility_family_id
            || first.genome().foundation.brain_class_id != second.genome().foundation.brain_class_id
            || first_expressed_brain_class != second_expressed_brain_class
            || first_expressed_brain_class != first.genome().foundation.brain_class_id
            || second_expressed_brain_class != second.genome().foundation.brain_class_id
        {
            return Ok(None);
        }
        let Some(first_membership) = self.habitats.membership(first_id) else {
            // Habitat membership gates reproduction, but it is not a
            // prerequisite for an otherwise valid world organism.
            return Ok(None);
        };
        let habitat_id = first_membership.habitat_id;
        if self
            .habitats
            .authorize_breeding(HabitatBreedingRequest {
                habitat_id,
                first_parent: first_id,
                second_parent: second_id,
                kind: HabitatBreedingKind::CreatureChosen,
                actor: HabitatActor::Organism(first_id),
                tick: next_tick,
            })
            .is_err()
        {
            return Ok(None);
        }
        // Nearby adults can detect each other without looking, but the cue
        // and physical contact both stop at solid barriers.
        if !reachable(first_object.position, second_object.position) {
            return Ok(None);
        }
        Ok(Some(MateEncounter {
            maternal_id: mother,
            paternal_id: father,
            in_contact,
            scent: 1.0 - separation / MATE_SCENT_RADIUS,
        }))
    }
    #[cfg(test)]
    fn mating_response(&self, organism_id: OrganismId, next_tick: Tick) -> ContractResult<f32> {
        Ok(self.mate_event_cached(organism_id, next_tick, None)?.mating_opportunity)
    }
    fn mate_event_cached(
        &self,
        organism_id: OrganismId,
        next_tick: Tick,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> ContractResult<BodyEventDelta> {
        let mut event = BodyEventDelta::zero();
        self.visit_mates(organism_id, next_tick, motor_cache, None, |pair, own, other, _| {
            pair.stimulate(&mut event, own, other);
        })?;
        Ok(event)
    }
    fn visit_mates(
        &self,
        organism_id: OrganismId,
        next_tick: Tick,
        motor_cache: Option<&HeadlessMotorCache>,
        perception_index: Option<&HeadlessPerceptionBatchIndex>,
        mut visit: impl FnMut(MateEncounter, &WorldOrganismRecord, &WorldOrganismRecord, Vec3f),
    ) -> ContractResult<()> {
        let own = self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
        if !own.biochemistry().development.puberty_reached || self.habitats.membership(organism_id).is_none() {
            return Ok(());
        }
        let own_pos = self.objects.get(&own.world_entity_id().raw()).ok_or(ContractError::InvalidId)?.position;
        let candidates = std::cell::OnceCell::new();
        let mut evaluate_partner = |partner_id: OrganismId| -> ContractResult<()> {
            if partner_id.raw() == organism_id.raw() {
                return Ok(());
            }
            let Some(other) = self.organism_registry.get(partner_id) else {
                return Ok(());
            };
            if !other.lifecycle().is_alive() || !other.biochemistry().development.puberty_reached {
                return Ok(());
            }
            let Some(other_obj) = self.objects.get(&other.world_entity_id().raw()) else {
                return Ok(());
            };
            if (other_obj.position.x - own_pos.x).abs() > MATE_SCENT_RADIUS
                || (other_obj.position.z - own_pos.z).abs() > MATE_SCENT_RADIUS
                || (other_obj.position.y - own_pos.y).abs() > MATE_SCENT_RADIUS
            {
                return Ok(());
            }
            let (first_id, second_id) = if organism_id.raw() < partner_id.raw() {
                (organism_id, partner_id)
            } else {
                (partner_id, organism_id)
            };
            if let Some(pair) = self.mate_encounter_with_reach(first_id, second_id, next_tick, |start, end| {
                let center = if first_id == organism_id { start } else { end };
                self.mating_segment_clear(center, start, end, None, &candidates)
            })? {
                visit(pair, own, other, other_obj.position);
            }
            Ok(())
        };
        if let Some(index) = perception_index {
            if !index.mate_cells.is_empty() && own_pos.x.abs() < 1e7 && own_pos.z.abs() < 1e7 {
                let (cx, _, cz) = grid_cell_2d(own_pos, MATE_SCENT_RADIUS);
                let mut indices = Vec::new();
                for nx in (cx - 1)..=(cx + 1) {
                    for nz in (cz - 1)..=(cz + 1) {
                        if let Some(cell) = index.mate_cells.get(&(nx, 0, nz)) {
                            indices.extend_from_slice(cell);
                        }
                    }
                }
                indices.sort_unstable();
                for idx in indices {
                    evaluate_partner(index.pubescent_mates[idx].0)?;
                }
            } else {
                for &(partner_id, pos) in &index.pubescent_mates {
                    if (pos.x - own_pos.x).abs() <= MATE_SCENT_RADIUS
                        && (pos.z - own_pos.z).abs() <= MATE_SCENT_RADIUS
                        && (pos.y - own_pos.y).abs() <= MATE_SCENT_RADIUS
                    {
                        evaluate_partner(partner_id)?;
                    }
                }
            }
        } else if let Some(cache) = motor_cache {
            for &agent_raw in &cache.agents {
                let Some(object) = self.objects.get(&agent_raw) else {
                    continue;
                };
                if object.consumed
                    || (object.position.x - own_pos.x).abs() > MATE_SCENT_RADIUS
                    || (object.position.z - own_pos.z).abs() > MATE_SCENT_RADIUS
                    || (object.position.y - own_pos.y).abs() > MATE_SCENT_RADIUS
                {
                    continue;
                }
                if let Some(partner_id) = object.organism_id {
                    evaluate_partner(partner_id)?;
                }
            }
        } else {
            for partner_id in self.alive_organism_ids() {
                evaluate_partner(partner_id)?;
            }
        }
        Ok(())
    }
    pub fn advance_tick(&mut self) -> Tick {
        self.try_advance_tick().expect("authoritative world tick scheduling failed")
    }
    #[cfg(test)]
    fn inject_tick_late_failure_after_first_organism_for_test(&mut self) {
        self.injected_tick_late_failure_after_first_organism = true;
    }
    pub fn emit_player_utterance(&mut self, utterance: PlayerUtterance) -> ContractResult<()> {
        let next_utterance_id = utterance.utterance_id.raw().checked_add(1).ok_or(ContractError::InvalidId)?;
        let audible = AudibleUtterance::from_player(utterance, self.tick)?;
        self.speech.emit(audible)?;
        self.next_utterance_id = self.next_utterance_id.max(next_utterance_id);
        Ok(())
    }
    pub fn emit_player_tokens(
        &mut self,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<alife_core::LanguageTokenId>,
    ) -> ContractResult<AudibleUtterance> {
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let next_utterance_id = self.next_utterance_id.checked_add(1).ok_or(ContractError::InvalidId)?;
        let audible = AudibleUtterance::from_player(
            PlayerUtterance::try_new(utterance_id, addressee, source_position, tokens)?,
            self.tick,
        )?;
        self.speech.emit(audible.clone())?;
        self.next_utterance_id = next_utterance_id;
        Ok(audible)
    }
    pub fn audible_utterances(&self) -> Vec<AudibleUtterance> {
        self.speech.snapshot()
    }
    pub fn emit_creature_utterance(
        &mut self,
        utterance_id: UtteranceId,
        speaker_id: OrganismId,
        addressee: Option<OrganismId>,
        payload: SpeechMotorPayload,
    ) -> ContractResult<AudibleUtterance> {
        let position = self.agent_for(speaker_id)?.position;
        let utterance =
            AudibleUtterance::from_creature(utterance_id, speaker_id, addressee, position, payload, self.tick)?;
        let next_utterance_id = utterance_id.raw().checked_add(1).ok_or(ContractError::InvalidId)?;
        self.speech.emit(utterance.clone())?;
        self.next_utterance_id = self.next_utterance_id.max(next_utterance_id);
        Ok(utterance)
    }
    fn emit_teacher_tokens_from_actor(
        &mut self,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<alife_core::LanguageTokenId>,
        teacher_channel: TeacherPerceptionChannel,
    ) -> ContractResult<AudibleUtterance> {
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let next_utterance_id = self.next_utterance_id.checked_add(1).ok_or(ContractError::InvalidId)?;
        let utterance = AudibleUtterance::from_teacher(
            utterance_id,
            addressee,
            source_position,
            tokens,
            teacher_channel,
            self.tick,
        )?;
        self.speech.emit(utterance.clone())?;
        self.next_utterance_id = next_utterance_id;
        Ok(utterance)
    }
    pub fn ecology(&self) -> &EcologyState {
        &self.ecology
    }
    pub fn ecology_metrics(&self) -> EcologyMetrics {
        self.ecology.metrics()
    }
    pub fn add_terrain_zone(&mut self, zone: TerrainZone) -> ContractResult<()> {
        self.ecology.add_zone(zone)?;
        self.rebuild_ecology_metrics();
        Ok(())
    }
    pub fn track_resource_lifecycle(
        &mut self,
        object_id: WorldEntityId,
        home_zone: EcologyZoneId,
        regrow_after_ticks: u32,
        decay_after_ticks: u32,
    ) -> ContractResult<()> {
        let Some(object) = self.objects.get(&object_id.raw()) else {
            return Err(ContractError::InvalidId);
        };
        if object.kind != WorldObjectKind::Food || self.ecology.zone(home_zone).is_none() {
            return Err(ContractError::InvalidId);
        }
        self.ecology.add_resource(ResourceLifecycle {
            object_id,
            home_zone,
            base_nutrition: object.nutrition,
            regrow_after_ticks,
            decay_after_ticks,
            consumed_at_tick: object.consumed.then_some(self.tick),
            last_regrown_tick: None,
            low_salience_marker: object.consumed,
        })?;
        self.rebuild_ecology_metrics();
        Ok(())
    }
    pub fn entity_id(&self, label: &str) -> Option<WorldEntityId> {
        self.labels.get(label).copied()
    }
    pub fn entity(&self, id: WorldEntityId) -> Option<&WorldObject> {
        self.objects.get(&id.raw())
    }
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    pub fn canonical_signature_digest(&self) -> ContractResult<HeadlessWorldSignatureDigest> {
        let mut digest = CanonicalDigestBuilder::new(HEADLESS_WORLD_SIGNATURE_DOMAIN);
        let mut scratch = Vec::with_capacity(512);
        macro_rules! digest_json {
            ($val:expr) => {{
                scratch.clear();
                serde_json::to_writer(&mut scratch, $val).map_err(|_| ContractError::InvalidId)?;
                digest.write_bytes(&scratch);
            }};
        }
        macro_rules! digest_tagged_json {
            ($tag:expr, $val:expr) => {{
                digest.write_bytes($tag);
                digest_json!($val);
            }};
        }
        digest.write_u16(HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION);
        digest.write_u64s(&[
            self.seed,
            self.tick.raw(),
            self.next_entity_id,
            self.next_organism_id,
            self.next_spawn_sequence,
            self.next_utterance_id,
        ]);
        digest.write_opt_with(self.terrain.as_ref(), |d, terrain| {
            d.write_u16(terrain.binding().version);
            d.write_u64(terrain.binding().digest);
            let l = terrain.limits();
            d.write_u32s(&[l.body_radius.to_bits(), l.max_slope.to_bits(), l.max_wading_depth.to_bits()]);
        });
        digest.write_sequence_len(self.objects.len());
        if let Some(hold) = &self.player_hold {
            digest_tagged_json!(b"player-hold-v1", hold);
        }
        if let Some(gift) = self.last_player_gift {
            digest.write_bytes(b"last-player-gift-v1");
            digest.write_u64(gift.raw());
        }
        if !self.toy_rolls.is_empty() {
            digest.write_bytes(b"rolling-toys-v1");
            digest.write_ordered_map(&self.toy_rolls, |d, (&id, &[x, z])| {
                d.write_u64(id);
                d.write_u32s(&[x.to_bits(), z.to_bits()]);
            });
        }
        if !self.pressure_gates.is_empty() {
            digest_tagged_json!(b"pressure-gates-v1", &self.pressure_gates);
        }
        for object in self.objects.values() {
            write_world_object_signature(&mut digest, object)?;
        }
        self.organism_registry.write_canonical_signature(&mut digest)?;
        digest_json!(&self.ecology);
        digest_json!(&self.habitats);
        digest_json!(&self.speech.snapshot());
        digest.write_seq(&self.last_touched_entities, |d, id| d.write_u64(id.raw()));
        digest.write_ordered_map(&self.last_creature_utterance_ticks, |d, (&id, t)| d.write_u64s(&[id, t.raw()]));
        if !self.delivered_utterance_ticks.is_empty() {
            digest.write_bytes(b"utterance-deliveries-v1");
            digest.write_ordered_map(&self.delivered_utterance_ticks, |d, (&(l, u), t)| {
                d.write_u64s(&[l, u.raw(), t.raw()])
            });
        }
        if !self.last_peer_reply_ticks.is_empty() {
            digest.write_bytes(b"peer-replies-v1");
            digest.write_ordered_map(&self.last_peer_reply_ticks, |d, (&s, t)| d.write_u64s(&[s, t.raw()]));
        }
        if !self.ingestion_observations.is_empty() {
            digest_tagged_json!(b"ingestion-observations-v1", &self.ingestion_observations);
        }
        if !self.peer_pushes.is_empty() {
            digest.write_bytes(b"peer-push-v1");
            digest.write_ordered_map(&self.peer_pushes, |d, (&a, p)| {
                d.write_u64s(&[a, p.target.raw(), p.tick.raw(), u64::from(p.attempted)]);
            });
        }
        if !self.pending_player_care.is_empty() {
            digest_tagged_json!(b"player-care-v1", &self.pending_player_care);
        }
        if !self.last_player_care.is_empty() {
            digest_tagged_json!(b"player-care-receipt-v1", &self.last_player_care);
        }
        if !self.last_familiarity.is_empty() {
            digest_tagged_json!(b"player-familiarity-v1", &self.last_familiarity);
        }
        if !self.peer_scent_familiarity.is_empty() {
            digest.write_bytes(b"peer-scent-familiarity-v1");
            digest.write_ordered_map(&self.peer_scent_familiarity, |d, (&(o, p), s)| {
                d.write_u64s(&[o, p]);
                write_f32_bits(d, s.familiarity);
                d.write_u64s(&[s.last_interaction_tick.raw(), u64::from(s.encounters)]);
            });
        }
        let organisms = self.organism_entity_ids();
        digest.write_sequence_len(organisms.len());
        for (organism_id, _) in organisms {
            let tracked = self.tracked_objects.save_state(organism_id)?;
            digest_json!(&tracked);
        }
        if self.disable_age_death {
            digest.write_bytes(b"alife.world.disable-age-death.v1");
        }
        if let Some(stats) = &self.guided_evolution_v1 {
            digest_tagged_json!(b"alife.world.guided-evolution.v1", stats);
        }
        if let Some(climate) = self.island_climate {
            digest_tagged_json!(b"alife.world.island-climate.v1", &climate);
        }
        if let Some(life) = &self.island_life {
            digest_tagged_json!(b"alife.world.island-life.v1", life);
        }
        Ok(HeadlessWorldSignatureDigest {
            schema_version: HEADLESS_WORLD_SIGNATURE_SCHEMA_VERSION,
            words: digest.finish256(),
        })
    }
    pub fn stable_signature(&self) -> Vec<String> {
        self.objects
            .values()
            .map(|object| {
                format!(
                    "{}:{:?}:{}:{:.3}:{:.3}:{:.3}:{:.3}:{:.3}:{:?}:{:.3}:{:?}:{}:{:?}:{}:{}:{:?}",
                    object.id.raw(),
                    object.kind,
                    object.label,
                    object.position.x,
                    object.position.y,
                    object.position.z,
                    object.nutrition,
                    object.hazard_pain,
                    object.token_id,
                    object.social_affinity,
                    object.teacher_channel,
                    object.consumed,
                    object.carried_by,
                    grounded_identity_signature(object),
                    object.activity_hold,
                    object.local_steering,
                )
            })
            .collect()
    }
    pub fn object_snapshots(&self) -> Vec<WorldObject> {
        self.objects.values().cloned().collect()
    }

    /// Borrow the world's objects in stable entity order without preparing a frame.
    pub fn object_snapshot_map(&self) -> &BTreeMap<u64, WorldObject> {
        &self.objects
    }

    /// Intentional recipe changes also define tracked resource regrowth.
    /// Consumption and decay do not pass through this construction boundary.
    pub(crate) fn set_food_recipe_nutrition(&mut self, id: WorldEntityId, nutrition: f32) -> ContractResult<()> {
        let object = self.objects.get_mut(&id.raw()).ok_or(ContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Food || !nutrition.is_finite() || !(0.0..=1.0).contains(&nutrition) {
            return Err(ContractError::InvalidActionDecision);
        }
        object.nutrition = nutrition;
        if let Some(resource) = self.ecology.resource_by_object_mut(id) {
            resource.base_nutrition = nutrition;
        }
        Ok(())
    }
    pub fn build_perception_batch_index(&self) -> ContractResult<HeadlessPerceptionBatchIndex> {
        let expected_cells = (self.objects.len() / 2).max(16);
        let mut cells = SpatialCellMap::<u64>::with_capacity(expected_cells);
        let mut opaque_cells = SpatialCellMap::<SightBounds>::with_capacity(expected_cells / 2);
        let mut max_opaque_reach = 0.0_f32;
        let mut organism_entities = BTreeMap::new();
        let mut obstacle_entities = Vec::new();
        let mut obstacle_cells = SpatialCellMap::<u64>::with_capacity(expected_cells / 2);
        let mut max_obstacle_radius = 0.0_f32;
        let mut max_contact_radius = HEADLESS_CONTACT_RADIUS;
        let mut carried_entities = BTreeMap::<u64, Vec<u64>>::new();
        let collect_nonvisual_metadata = self.objects.len() > NONVISUAL_SMALL_WORLD_OBJECTS;
        let mut nonvisual_requires_full_scan = !collect_nonvisual_metadata;
        let mut thermal_index = IslandThermalIndex::default();
        for object in self.objects.values() {
            object.position.validate()?;
            thermal_index.index_object(object);
            let cell = perception_cell(object.position);
            if object.kind == WorldObjectKind::Obstacle && !object.consumed {
                obstacle_entities.push(object.id.raw());
                obstacle_cells.push(cell, object.id.raw());
                max_obstacle_radius =
                    if object.radius.is_finite() { max_obstacle_radius.max(object.radius) } else { f32::INFINITY };
            }
            if object.blocks_sight() {
                let bounds = object.sight_bounds(self);
                let reach = object.radius.max(2.0 * bounds.sample_height() + object.radius);
                max_opaque_reach = if reach.is_finite() { max_opaque_reach.max(reach) } else { f32::INFINITY };
                opaque_cells.push(cell, bounds);
            }
            cells.push(cell, object.id.raw());
            if collect_nonvisual_metadata && !object.consumed {
                max_contact_radius = max_contact_radius
                    .max(self.body_tactile_contact_radius(object))
                    .max(self.visible_slot_contact_radius(object));
                nonvisual_requires_full_scan |= !object.radius.is_finite()
                    || object.grounded_physical.chemical[..2].iter().any(|value| !value.is_finite());
                if let Some(owner) = object.carried_by {
                    carried_entities.entry(owner.raw()).or_default().push(object.id.raw());
                }
            }
            if let Some(organism_id) = object.organism_id {
                if organism_entities.insert(organism_id.raw(), object.id.raw()).is_some() {
                    return Err(ContractError::InvalidId);
                }
            }
        }
        let mut pubescent_mates = Vec::new();
        for record in self.organism_registry.iter() {
            if record.lifecycle().is_alive()
                && record.biochemistry().development.puberty_reached
                && self.habitats.membership(record.organism_id()).is_some()
            {
                if let Some(obj) = self.objects.get(&record.world_entity_id().raw()) {
                    pubescent_mates.push((record.organism_id(), obj.position));
                }
            }
        }
        pubescent_mates.sort_unstable_by_key(|(id, _)| id.raw());
        let mut mate_cells = SpatialCellMap::default();
        if pubescent_mates.len() > 16 && pubescent_mates.iter().all(|(_, p)| p.x.abs() < 1e7 && p.z.abs() < 1e7) {
            mate_cells = SpatialCellMap::with_capacity(pubescent_mates.len());
            for (idx, &(_, pos)) in pubescent_mates.iter().enumerate() {
                mate_cells.push(grid_cell_2d(pos, MATE_SCENT_RADIUS), idx);
            }
        }
        Ok(HeadlessPerceptionBatchIndex {
            world_seed: self.seed,
            world_tick: self.tick,
            object_count: self.objects.len(),
            cells,
            opaque_cells,
            max_opaque_reach,
            organism_entities,
            obstacle_entities,
            obstacle_cells,
            max_obstacle_radius,
            max_contact_radius,
            carried_entities,
            nonvisual_requires_full_scan,
            pubescent_mates,
            mate_cells,
            thermal_index,
        })
    }
    pub fn tracked_objects(&self) -> &TrackedObjectRegistry {
        &self.tracked_objects
    }
    pub fn restore_tracked_object_states(
        &mut self,
        states: impl IntoIterator<Item = crate::TrackedObjectRegistrySaveState>,
    ) -> ContractResult<()> {
        let restored =
            TrackedObjectRegistry::from_save_states(self.seed, self.tracked_objects.per_organism_capacity(), states)?;
        self.tracked_objects = restored;
        Ok(())
    }
    pub fn set_grounded_physical_properties(
        &mut self,
        id: WorldEntityId,
        properties: GroundedPhysicalProperties,
    ) -> ContractResult<()> {
        id.validate()?;
        properties.validate_contract()?;
        let object = self.objects.get_mut(&id.raw()).ok_or(ContractError::InvalidId)?;
        if let Some(panel) = object.inspection_panel {
            panel.validate(object.kind, properties.material)?;
        }
        object.grounded_physical = properties;
        Ok(())
    }
    pub fn organism_entity_ids(&self) -> Vec<(OrganismId, WorldEntityId)> {
        self.objects.values().filter_map(|object| object.organism_id.map(|organism| (organism, object.id))).collect()
    }

    pub const fn next_organism_id(&self) -> OrganismId {
        OrganismId(self.next_organism_id)
    }
    pub fn organism_registry(&self) -> &WorldOrganismRegistry {
        &self.organism_registry
    }
    /// Borrow an existing organism record mutably in place without cloning.
    pub fn organism_record_mut(&mut self, organism_id: OrganismId) -> Option<&mut WorldOrganismRecord> {
        self.organism_registry.get_mut(organism_id)
    }
    fn ensure_agent_binding(
        &self,
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
        check_label: bool,
    ) -> ContractResult<&WorldObject> {
        let object = self.objects.get(&world_entity_id.raw()).ok_or(ContractError::InvalidId)?;
        bail_if!(
            object.id != world_entity_id
                || object.kind != WorldObjectKind::Agent
                || object.organism_id != Some(organism_id)
                || (check_label && self.labels.get(&object.label) != Some(&world_entity_id)),
            ContractError::InvalidId
        );
        Ok(object)
    }
    pub fn register_organism_record(&mut self, record: WorldOrganismRecord) -> ContractResult<()> {
        record.validate_contract()?;
        let registered_next_organism_id = record.organism_id().raw().checked_add(1).ok_or(ContractError::InvalidId)?;
        self.organism_registry.validate_contract().map_err(map_organism_registry_error)?;
        bail_if!(
            self.organism_registry.get(record.organism_id()).is_some()
                || self.organism_registry.get_by_world_entity_id(record.world_entity_id()).is_some(),
            ContractError::InvalidId
        );
        self.ensure_agent_binding(record.organism_id(), record.world_entity_id(), false)?;
        self.organism_registry.insert(record).map_err(map_organism_registry_error)?;
        self.next_organism_id = self.next_organism_id.max(registered_next_organism_id);
        Ok(())
    }
    fn link_manifest(
        &mut self,
        f: impl FnOnce(&mut WorldOrganismRegistry) -> Result<(), OrganismRegistryError>,
    ) -> ContractResult<()> {
        let mut candidate = self.clone();
        candidate.validate_organism_bindings()?;
        f(&mut candidate.organism_registry).map_err(map_organism_registry_error)?;
        candidate.validate_organism_bindings()?;
        *self = candidate;
        Ok(())
    }
    pub fn link_life_manifest(
        &mut self,
        organism_id: OrganismId,
        digest: alife_core::Blake3Digest,
    ) -> ContractResult<()> {
        self.link_manifest(|r| r.link_life_manifest(organism_id, digest))
    }
    pub fn link_birth_manifest(
        &mut self,
        organism_id: OrganismId,
        digest: alife_core::Blake3Digest,
    ) -> ContractResult<()> {
        self.link_manifest(|r| r.link_birth_manifest(organism_id, digest))
    }
    pub fn retire_dead_organism(
        &mut self,
        organism_id: OrganismId,
    ) -> ContractResult<(WorldOrganismRecord, WorldObject)> {
        let mut candidate = self.clone();
        candidate.validate_organism_bindings()?;
        let record = candidate.organism_registry.get(organism_id).cloned().ok_or(ContractError::InvalidId)?;
        let object = candidate.ensure_agent_binding(organism_id, record.world_entity_id(), true)?.clone();
        let final_record = candidate.organism_registry.remove_dead(organism_id).map_err(map_organism_registry_error)?;
        let final_object = candidate.remove_agent_entity(object.id)?;
        candidate.habitats.retire_creature(organism_id);
        if candidate.last_action_result.as_ref().is_some_and(|result| {
            result.command.organism_id == organism_id || result.command.target_entity == Some(object.id)
        }) {
            candidate.last_action_result = None;
        }
        candidate.peer_pushes.retain(|actor, push| *actor != organism_id.raw() && push.target != organism_id);
        candidate.pending_player_care.remove(&organism_id.raw());
        candidate.last_player_care.remove(&organism_id.raw());
        candidate.last_familiarity.remove(&organism_id.raw());
        candidate
            .peer_scent_familiarity
            .retain(|&(obs, peer), _| obs != organism_id.raw() && peer != organism_id.raw());
        candidate.last_creature_utterance_ticks.remove(&organism_id.raw());
        candidate.last_peer_reply_ticks.remove(&organism_id.raw());
        candidate.delivered_utterance_ticks.retain(|&(listener, _), _| listener != organism_id.raw());
        if candidate.island_dressing_state().is_some_and(|state| state.memorials.contains(&organism_id.raw())) {
            let memorial = IslandMemorialArchive {
                name: final_object.label.clone(),
                death_tick: final_record.lifecycle().death_tick().ok_or(ContractError::InvalidId)?,
                life_manifest_digest: final_record.archive().life_manifest_digest().ok_or(ContractError::InvalidId)?,
            };
            candidate.dressing_mut().memorial_archives.insert(organism_id.raw(), memorial);
        }
        candidate.retire_island_organism(organism_id);
        candidate.validate_organism_bindings()?;
        *self = candidate;
        Ok((final_record, final_object))
    }
    fn prune_ingestion_observations(&mut self) {
        self.ingestion_observations.retain(|id, observation| {
            observation.active_at(self.tick)
                && self.organism_registry.get(OrganismId(*id)).is_none_or(|record| record.lifecycle().is_alive())
        });
    }
    fn validate_ingestion_observations(&self) -> ContractResult<()> {
        for (id, observation) in &self.ingestion_observations {
            observation.validate_at(self.tick)?;
            self.agent_entity_id(OrganismId(*id))?;
            if self.organism_registry.get(OrganismId(*id)).is_some_and(|record| !record.lifecycle().is_alive()) {
                return Err(ContractError::InvalidId);
            }
        }
        Ok(())
    }
    pub fn replace_organism_registry_exact<I>(&mut self, records: I) -> ContractResult<()>
    where
        I: IntoIterator<Item = WorldOrganismRecord>,
    {
        let registry = WorldOrganismRegistry::from_exact_records(records).map_err(map_organism_registry_error)?;
        let replacement_next_organism_id = registry
            .iter()
            .map(|record| record.organism_id().raw())
            .max()
            .map(|organism_id| organism_id.checked_add(1).ok_or(ContractError::InvalidId))
            .transpose()?;
        let mut replacement = self.clone();
        replacement.organism_registry = registry;
        replacement.prune_ingestion_observations();
        replacement.prune_invalid_lead();
        if let Some(next_organism_id) = replacement_next_organism_id {
            replacement.next_organism_id = replacement.next_organism_id.max(next_organism_id);
        }
        replacement.validate_complete_organism_bindings(false)?;
        *self = replacement;
        Ok(())
    }

    /// Supply same-tick evidence for a harness without rebuilding the organism
    /// or changing its chemical graph. The next biology step derives a fresh
    /// snapshot from that graph, including during sleep.
    pub fn apply_homeostasis_for_evidence(
        &mut self,
        organism_id: OrganismId,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<()> {
        homeostasis.validate_contract()?;
        bail_if!(homeostasis.tick != self.tick, ContractError::NonMonotonicTick);
        self.organism_registry
            .with_biology_mut(organism_id, |bio| {
                bail_if!(homeostasis.tick != bio.tick, ContractError::NonMonotonicTick.into());
                bio.homeostasis = homeostasis;
                Ok(())
            })
            .map_err(map_organism_registry_error)
    }

    /// Harness/training chemical override helper. Mutates the organism's
    /// biochemistry transactionally and reseals its authoritative state digest.
    pub fn apply_organism_chemical_overrides(
        &mut self,
        organism_id: OrganismId,
        overrides: &alife_core::ChemicalOverrides,
    ) -> ContractResult<()> {
        overrides.validate_contract()?;
        if overrides.is_empty() {
            return Ok(());
        }
        let phenotype = self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.phenotype().clone();
        self.organism_registry
            .with_biology_mut(organism_id, |bio| {
                bio.apply_chemical_overrides(&phenotype, overrides).map_err(OrganismRegistryError::InvalidRecord)
            })
            .map_err(map_organism_registry_error)
    }
    pub fn replace_organism_record_exact(&mut self, replacement: WorldOrganismRecord) -> ContractResult<()> {
        replacement.validate_contract()?;
        let organism_id = replacement.organism_id();
        let world_entity_id = replacement.world_entity_id();
        let current = self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
        bail_if!(current.world_entity_id() != world_entity_id, ContractError::InvalidId);
        self.ensure_agent_binding(organism_id, world_entity_id, true)?;
        self.organism_registry.replace_existing_validated(replacement).map_err(map_organism_registry_error)?;
        self.prune_ingestion_observations();
        Ok(())
    }
    pub fn seal_cognitive_subsystems_in_place(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        brain_digest: [u64; 4],
        memory_digest: [u64; 4],
    ) -> ContractResult<()> {
        let world_entity_id =
            self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?.world_entity_id();
        self.ensure_agent_binding(organism_id, world_entity_id, true)?;
        self.organism_registry.seal_cognitive_subsystems(organism_id, tick, brain_digest, memory_digest)?;
        Ok(())
    }
    fn validate_complete_organism_bindings(&self, allow_external_actors: bool) -> ContractResult<()> {
        self.validate_organism_bindings()?;
        let mut agent_ids = BTreeSet::new();
        for object in self.objects.values() {
            if object.kind != WorldObjectKind::Agent {
                continue;
            }
            let organism_id = object.organism_id.ok_or(ContractError::InvalidId)?;
            organism_id.validate()?;
            bail_if!(!agent_ids.insert(organism_id.raw()), ContractError::InvalidId);
        }
        alife_core::reject_if(
            !allow_external_actors && agent_ids.len() != self.organism_registry.len(),
            ContractError::InvalidId,
        )
    }

    pub fn validate_organism_bindings(&self) -> ContractResult<()> {
        self.organism_registry.validate_contract().map_err(map_organism_registry_error)?;
        for record in self.organism_registry.iter() {
            self.ensure_agent_binding(record.organism_id(), record.world_entity_id(), false)?;
        }
        Ok(())
    }
    fn validate_single_organism_binding(
        &self,
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
    ) -> ContractResult<()> {
        let record = self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
        record.validate_contract()?;
        bail_if!(record.world_entity_id() != world_entity_id, ContractError::InvalidId);
        self.ensure_agent_binding(organism_id, world_entity_id, false)?;
        Ok(())
    }
    pub fn spawn_social_agent(
        &mut self,
        label: &str,
        organism_id: OrganismId,
        position: Vec3f,
        affinity: f32,
    ) -> ContractResult<WorldEntityId> {
        organism_id.validate()?;
        self.insert_object(SpawnSpec {
            label,
            kind: WorldObjectKind::Agent,
            organism_id: Some(organism_id),
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: affinity,
            teacher_channel: None,
        })
    }
    pub fn remove_agent_entity(&mut self, id: WorldEntityId) -> ContractResult<WorldObject> {
        id.validate()?;
        let object = self.objects.get(&id.raw()).cloned().ok_or(ContractError::InvalidId)?;
        bail_if!(
            object.kind != WorldObjectKind::Agent || self.organism_registry.get_by_world_entity_id(id).is_some(),
            ContractError::InvalidId
        );
        self.objects.remove(&id.raw());
        if self.player_held_object() == Some(id) {
            self.player_hold = None;
        }
        self.clear_lead_if_creature(id);
        self.labels.remove(&object.label);
        self.last_touched_entities.retain(|touched| *touched != id);
        if self.last_action_result.as_ref().is_some_and(|result| result.touched_entities.contains(&id)) {
            self.last_action_result = None;
        }
        if let Some(organism_id) = object.organism_id {
            self.detach_carried_objects(organism_id);
            self.ingestion_observations.remove(&organism_id.raw());
        }
        Ok(object)
    }
    pub fn editor_spawn_object(&mut self, spec: WorldEditorSpawnSpec) -> ContractResult<WorldEntityId> {
        bail_if!(
            (matches!(spec.kind, WorldObjectKind::Agent) != spec.organism_id.is_some())
                || (matches!(spec.kind, WorldObjectKind::Token) && spec.token_id.is_none()),
            ContractError::InvalidId
        );
        bail_if!(!spec.radius.is_finite() || spec.radius <= 0.0, ContractError::ScalarOutOfRange);
        let id = self.insert_object(SpawnSpec {
            label: &spec.label,
            kind: spec.kind,
            organism_id: spec.organism_id,
            position: spec.position,
            nutrition: spec.nutrition,
            hazard_pain: spec.hazard_pain,
            token_id: spec.token_id,
            social_affinity: 0.0,
            teacher_channel: None,
        })?;
        if let Some(object) = self.objects.get_mut(&id.raw()) {
            object.radius = spec.radius.max(0.1);
        }
        self.rebuild_ecology_metrics();
        Ok(id)
    }
    pub fn editor_remove_object(&mut self, id: WorldEntityId) -> ContractResult<WorldObject> {
        id.validate()?;
        bail_if!(
            self.ecology.resources.iter().any(|r| r.object_id == id)
                || self.objects.get(&id.raw()).is_some_and(|o| {
                    o.kind == WorldObjectKind::Agent && self.organism_registry.get_by_world_entity_id(id).is_some()
                }),
            ContractError::InvalidId
        );
        let object = self.objects.remove(&id.raw()).ok_or(ContractError::InvalidId)?;
        self.clear_lead_if_creature(id);
        if self.last_chime_strike.is_some_and(|(_, source)| source == id) {
            self.last_chime_strike = None;
        }
        self.toy_rolls.remove(&id.raw());
        self.detach_pressure_gate_for(id);
        self.remove_island_care(id);
        if let Some(life) = &mut self.island_life {
            life.foods.remove(&id.raw());
        }
        self.labels.remove(&object.label);
        self.last_touched_entities.retain(|touched| *touched != id);
        if self.last_action_result.as_ref().is_some_and(|result| result.touched_entities.contains(&id)) {
            self.last_action_result = None;
        }
        if let Some(organism_id) = object.organism_id {
            self.detach_carried_objects(organism_id);
            self.ingestion_observations.remove(&organism_id.raw());
        }
        self.ecology.autonomous_critters.retain(|c| c.object_id != id);
        for bed in &mut self.ecology.orchard_beds {
            if bed.last_fruit == Some(id) {
                bed.last_fruit = None;
                bed.offered = false;
            }
        }
        self.rebuild_ecology_metrics();
        Ok(object)
    }
    pub fn editor_move_object(&mut self, id: WorldEntityId, mut position: Vec3f) -> ContractResult<()> {
        id.validate()?;
        position.validate()?;
        bail_if!(self.player_held_object() == Some(id), ContractError::InvalidActionDecision);
        if let Some(terrain) = self.terrain.as_ref() {
            position.y = terrain.surface().height(position.x, position.z).ok_or(ContractError::InvalidId)?;
            bail_if!(
                self.objects.get(&id.raw()).is_some_and(|o| o.kind == WorldObjectKind::Agent)
                    && !terrain.walkable(position.x, position.z),
                ContractError::InvalidId
            );
        }
        let (start, carrier) = self
            .objects
            .get(&id.raw())
            .map(|object| (object.position, object.organism_id))
            .ok_or(ContractError::InvalidId)?;
        let displacement = subtract(position, start);
        let object = self.objects.get_mut(&id.raw()).ok_or(ContractError::InvalidId)?;
        object.grounded_physical.velocity = displacement;
        object.position = position;
        if object.kind == WorldObjectKind::ActivityToy && start != position {
            // An editor move cannot transport a strike or a held pressure edge.
            if let Some(care) = self
                .island_life
                .as_mut()
                .and_then(|life| life.dressing.as_mut())
                .and_then(|dressing| dressing.care.get_mut(&id.raw()))
            {
                care.struck_at = None;
                care.pressed = false;
            }
            if self.last_chime_strike.is_some_and(|(_, source)| source == id) {
                self.last_chime_strike = None;
            }
        }
        self.toy_rolls.remove(&id.raw());
        self.detach_pressure_gate_for(id);
        if let Some(carrier) = carrier {
            self.sync_carried_pose(carrier)?;
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }
    pub fn editor_set_optical_opacity(&mut self, id: WorldEntityId, opacity: f32) -> ContractResult<()> {
        id.validate()?;
        bail_if!(!opacity.is_finite() || !(0.0..=1.0).contains(&opacity), ContractError::ScalarOutOfRange);
        self.objects.get_mut(&id.raw()).ok_or(ContractError::InvalidId)?.optical_opacity = opacity;
        Ok(())
    }
    fn carry_grip(&self, position: Vec3f, body_yaw: f32) -> Vec3f {
        let mut grip =
            add(position, Vec3f::new(body_yaw.cos() * CARRY_GRIP_DISTANCE, 0.0, body_yaw.sin() * CARRY_GRIP_DISTANCE));
        if let Some(terrain) = &self.terrain {
            if let Some(ground) = terrain.surface().height(grip.x, grip.z) {
                grip.y = grip.y.max(ground);
            }
        }
        grip
    }
    fn sync_carried_pose(&mut self, carrier: OrganismId) -> ContractResult<()> {
        self.sync_carried_pose_cached(carrier, None)
    }
    fn sync_carried_pose_cached(
        &mut self,
        carrier: OrganismId,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> ContractResult<()> {
        if motor_cache.is_some_and(|c| !c.has_carried(carrier)) {
            return Ok(());
        }
        let agent = self.agent_for(carrier)?;
        let grip = self.carry_grip(agent.position, agent.body_yaw);
        let apply = |object: &mut WorldObject| {
            if object.carried_by == Some(carrier) {
                object.grounded_physical.velocity = subtract(grip, object.position);
                object.position = grip;
            }
        };
        if let Some(cache) = motor_cache {
            for id in cache.carried_ids_for(carrier) {
                if let Some(object) = self.objects.get_mut(&id) {
                    apply(object);
                }
            }
        } else {
            self.objects.values_mut().for_each(apply);
        }
        Ok(())
    }
    fn carried_interval_positions(
        &self,
        carrier: OrganismId,
        grab_target: Option<WorldEntityId>,
    ) -> Vec<(WorldEntityId, Vec3f, bool)> {
        self.carried_interval_positions_cached(carrier, grab_target, None)
    }
    fn carried_interval_positions_cached(
        &self,
        carrier: OrganismId,
        grab_target: Option<WorldEntityId>,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Vec<(WorldEntityId, Vec3f, bool)> {
        let Some(cache) = motor_cache else {
            return self
                .objects
                .values()
                .filter_map(|o| {
                    let held = o.carried_by == Some(carrier);
                    (held || Some(o.id) == grab_target).then_some((o.id, o.position, held))
                })
                .collect();
        };
        let mut result: Vec<_> = cache
            .carried_ids_for(carrier)
            .filter_map(|id| self.objects.get(&id).filter(|o| o.carried_by == Some(carrier)))
            .map(|o| (o.id, o.position, true))
            .collect();
        if let Some(target_id) = grab_target.filter(|t| !result.iter().any(|(id, _, _)| id == t)) {
            if let Some(o) = self.objects.get(&target_id.raw()) {
                result.push((o.id, o.position, o.carried_by == Some(carrier)));
            }
        }
        result
    }
    fn commit_carried_interval_velocity(&mut self, carrier: OrganismId, positions: &[(WorldEntityId, Vec3f, bool)]) {
        for &(id, position, was_held) in positions {
            if let Some(object) = self.objects.get_mut(&id.raw()) {
                if !object.consumed && (was_held || object.carried_by == Some(carrier)) {
                    object.grounded_physical.velocity = subtract(object.position, position);
                }
            }
        }
    }
    fn carried_pose_reachable(&self, carrier: OrganismId, position: Vec3f, yaw: f32) -> bool {
        self.carried_pose_reachable_cached(carrier, position, yaw, None)
    }
    fn carried_pose_reachable_cached(
        &self,
        carrier: OrganismId,
        position: Vec3f,
        yaw: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        if let Some(cache) = motor_cache {
            if !cache.has_carried(carrier) {
                return self.agent_for(carrier).is_ok();
            }
        }
        let Ok(agent) = self.agent_for(carrier) else {
            return false;
        };
        let delta_yaw =
            (yaw - agent.body_yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        // At most a 5-degree arc per segment, including movement that reorients
        // the body. Check the grip and the body-to-grip reach throughout.
        let steps = (delta_yaw.abs() / 5.0_f32.to_radians()).ceil().max(1.0) as usize;
        let check_object = |object: &WorldObject| -> bool {
            let mut previous = object.position;
            for step in 1..=steps {
                let fraction = step as f32 / steps as f32;
                let body = add(agent.position, scale(subtract(position, agent.position), fraction));
                let grip = self.carry_grip(body, agent.body_yaw + delta_yaw * fraction);
                if !self.physical_contact_reachable_cached(body, grip, motor_cache)
                    || !self.carried_segment_clear_for_cache(previous, grip, object.radius, motor_cache)
                {
                    return false;
                }
                previous = grip;
            }
            true
        };
        if let Some(cache) = motor_cache {
            cache.carried_ids_for(carrier).all(|id| {
                self.objects.get(&id).filter(|object| object.carried_by == Some(carrier)).is_none_or(check_object)
            })
        } else {
            self.objects.values().filter(|object| object.carried_by == Some(carrier)).all(check_object)
        }
    }
    fn detach_carried_objects(&mut self, carrier: OrganismId) {
        for object in self.objects.values_mut() {
            if object.carried_by == Some(carrier) {
                object.carried_by = None;
                object.activity_hold = false;
            }
        }
    }
    pub(crate) fn save_state(&self) -> crate::WorldSaveState {
        let mut organism_records: Vec<_> = self.organism_registry.iter().cloned().collect();
        organism_records.sort_unstable_by_key(|record| record.organism_id().raw());
        let has_agent_objects = self.objects.values().any(|object| object.kind == WorldObjectKind::Agent);
        let organism_records =
            if organism_records.is_empty() && has_agent_objects { None } else { Some(organism_records) };
        let max_present_organism_id = self
            .objects
            .values()
            .filter_map(|object| object.organism_id.map(OrganismId::raw))
            .chain(self.organism_registry.iter().map(|record| record.organism_id().raw()))
            .max()
            .unwrap_or(0);
        let next_organism_id = max_present_organism_id
            .checked_add(1)
            .map_or(self.next_organism_id, |derived| self.next_organism_id.max(derived));
        let external_actor_ids = organism_records.as_ref().map(|_| {
            self.objects
                .values()
                .filter(|object| object.kind == WorldObjectKind::Agent)
                .filter_map(|object| object.organism_id.map(OrganismId::raw))
                .filter(|id| self.organism_registry.get(OrganismId(*id)).is_none())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(OrganismId)
                .collect()
        });
        crate::WorldSaveState {
            seed: self.seed,
            disable_age_death: self.disable_age_death,
            guided_evolution_v1: self.guided_evolution_v1,
            terrain: self.terrain_binding(),
            terrain_state: self.terrain.as_ref().map(crate::WorldTerrain::state),
            island_climate: self.island_climate,
            island_life: self.island_life.clone(),
            tick: self.tick,
            next_entity_id: self.next_entity_id,
            next_organism_id,
            next_spawn_sequence: self.next_spawn_sequence,
            next_utterance_id: self.next_utterance_id,
            objects: self.object_snapshots(),
            last_touched_entities: self.last_touched_entities.clone(),
            ecology: self.ecology.clone(),
            audible_utterances: self.speech.snapshot(),
            delivered_utterance_ticks: self
                .delivered_utterance_ticks
                .iter()
                .map(|(&(listener, utterance), &tick)| (OrganismId(listener), utterance, tick))
                .collect(),
            last_peer_reply_ticks: self
                .last_peer_reply_ticks
                .iter()
                .map(|(&speaker, &tick)| (OrganismId(speaker), tick))
                .collect(),
            peer_pushes: self.peer_pushes.clone(),
            pending_player_care: self.pending_player_care.clone(),
            last_player_care: self.last_player_care.clone(),
            last_familiarity: self.last_familiarity.clone(),
            peer_scent_familiarity: self
                .peer_scent_familiarity
                .iter()
                .map(|(&(observer, peer), &state)| PeerScentFamiliarityRecord {
                    observer: OrganismId(observer),
                    peer: OrganismId(peer),
                    state,
                })
                .collect(),
            ingestion_observations: self.ingestion_observations.clone(),
            player_hold: self.player_hold.clone(),
            last_player_gift: self.last_player_gift,
            toy_rolls: self.toy_rolls.clone(),
            pressure_gates: self.pressure_gates.clone(),
            last_creature_utterance_ticks: self
                .last_creature_utterance_ticks
                .iter()
                .map(|(organism, tick)| (OrganismId(*organism), *tick))
                .collect(),
            habitats: self.habitats.clone(),
            organism_records,
            external_actor_ids,
            voxel_backend: None,
        }
    }
    pub(crate) fn from_save_state(state: &crate::WorldSaveState) -> ContractResult<Self> {
        Self::validate_saved_hold(state)?;
        let terrain = crate::WorldTerrain::restore(state.terrain, state.terrain_state.as_ref())?;
        Self::restore_world_parts(state, terrain)
    }

    pub(crate) fn from_portable_world(state: &crate::WorldSaveState) -> Result<Self, crate::PersistenceError> {
        let terrain = state.validate_with_terrain()?;
        Self::validate_saved_hold(state)?;
        Ok(Self::restore_world_parts(state, terrain)?)
    }

    fn validate_saved_hold(state: &crate::WorldSaveState) -> ContractResult<()> {
        if let Some(hold) = &state.player_hold {
            hold.last_ground.validate()?;
            let object = state.objects.iter().find(|o| o.id == hold.object_id).ok_or(ContractError::InvalidId)?;
            bail_if!(
                object.consumed
                    || object.carried_by.is_some()
                    || (!matches!(
                        object.kind,
                        WorldObjectKind::Agent | WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::Token
                    ) && !player_hand::saved_original_player_chime(object, &state.objects)),
                ContractError::InvalidId
            );
        }
        Ok(())
    }

    fn restore_world_parts(
        state: &crate::WorldSaveState,
        terrain: Option<crate::WorldTerrain>,
    ) -> ContractResult<Self> {
        bail_if!(
            state.island_climate.is_some_and(|climate| {
                terrain.as_ref().is_none_or(|terrain| terrain.binding() != crate::island_v2_terrain().binding())
                    || u64::from(climate.start_offset) >= crate::ISLAND_DAY_TICKS
                    || climate != crate::IslandClimate::at(state.seed, state.tick, climate.start_offset)
            }),
            ContractError::InvalidId
        );
        let max_present_organism_id = state
            .objects
            .iter()
            .filter_map(|object| object.organism_id.map(OrganismId::raw))
            .chain(state.organism_records.iter().flatten().map(|record| record.organism_id().raw()))
            .max()
            .unwrap_or(0);
        bail_if!(state.next_organism_id <= max_present_organism_id, ContractError::InvalidId);
        let has_authoritative_organism_records = state.organism_records.is_some();
        let organism_registry =
            WorldOrganismRegistry::from_exact_records(state.organism_records.iter().flatten().cloned())
                .map_err(map_organism_registry_error)?;
        let mut objects = BTreeMap::new();
        let mut labels = BTreeMap::new();
        let mut tracking_keys = std::collections::BTreeSet::new();
        let mut spawn_sequences = std::collections::BTreeSet::new();
        let mut max_id = 0_u64;
        for object in state.objects.iter().cloned() {
            object.validate_contract()?;
            if let Some(panel) = object.inspection_panel {
                panel.validate(object.kind, object.grounded_physical.material)?;
                bail_if!(
                    panel.reveal.is_some_and(|r| r.tick > state.tick || r.actor.raw() >= state.next_organism_id),
                    ContractError::InvalidId
                );
            }
            let raw_id = object.id.raw();
            bail_if!(
                object.tracking_provenance.world_seed != state.seed
                    || objects.contains_key(&raw_id)
                    || labels.contains_key(&object.label)
                    || !tracking_keys.insert(object.tracking_key)
                    || !spawn_sequences.insert(object.tracking_provenance.spawn_sequence),
                ContractError::InvalidId
            );
            max_id = max_id.max(raw_id);
            labels.insert(object.label.clone(), object.id);
            objects.insert(raw_id, object);
        }
        bail_if!(
            state.next_entity_id <= max_id || (objects.is_empty() && state.next_entity_id < DEFAULT_ENTITY_ID_START),
            ContractError::InvalidId
        );
        let max_spawn_sequence =
            objects.values().map(|object| object.tracking_provenance.spawn_sequence).max().unwrap_or(0);
        bail_if!(
            state.next_spawn_sequence <= max_spawn_sequence || state.next_spawn_sequence == 0,
            ContractError::InvalidId
        );
        state.validate_speech_clock()?;
        state.validate_last_player_gift()?;
        state.validate_toy_rolls()?;
        state.validate_pressure_gates(terrain.as_ref())?;
        state.validate_speech_cooldowns()?;
        state.ecology.validate()?;
        bail_if!(
            state.ecology.orchard_beds.iter().any(|b| b.cycle_started.raw() > state.tick.raw()),
            ContractError::InvalidId
        );
        for c in &state.ecology.autonomous_critters {
            let o = objects.get(&c.object_id.raw()).ok_or(ContractError::InvalidId)?;
            bail_if!(
                o.kind != WorldObjectKind::Food || o.organism_id.is_some() || c.last_tick.raw() > state.tick.raw(),
                ContractError::InvalidId
            );
        }
        for resource in &state.ecology.resources {
            let object = objects.get(&resource.object_id.raw()).ok_or(ContractError::InvalidId)?;
            bail_if!(object.kind != WorldObjectKind::Food, ContractError::InvalidId);
        }
        for touched in &state.last_touched_entities {
            touched.validate()?;
            bail_if!(!objects.contains_key(&touched.raw()), ContractError::InvalidId);
        }
        state.validate_interactions(|id| {
            has_authoritative_organism_records
                && id > 0
                && id < state.next_organism_id
                && !objects.values().any(|o| {
                    o.kind == WorldObjectKind::Agent
                        && o.organism_id == Some(OrganismId(id))
                        && organism_registry.get(OrganismId(id)).is_none()
                })
        })?;
        let mut world = Self {
            seed: state.seed,
            disable_age_death: state.disable_age_death,
            guided_evolution_v1: state.guided_evolution_v1,
            terrain,
            island_climate: state.island_climate,
            island_life: state.island_life.clone(),
            tick: state.tick,
            next_entity_id: state.next_entity_id,
            next_organism_id: state.next_organism_id,
            next_spawn_sequence: state.next_spawn_sequence,
            next_utterance_id: state.next_utterance_id,
            objects,
            labels,
            last_touched_entities: state.last_touched_entities.clone(),
            last_action_result: None,
            ingestion_observations: state.ingestion_observations.clone(),
            ecology: state.ecology.clone(),
            speech: SpatialSpeechBus::restore(state.audible_utterances.clone(), state.tick)?,
            delivered_utterance_ticks: state
                .delivered_utterance_ticks
                .iter()
                .map(|&(listener, utterance, tick)| ((listener.raw(), utterance), tick))
                .collect(),
            peer_pushes: state.peer_pushes.clone(),
            pending_player_care: state.pending_player_care.clone(),
            last_player_care: state.last_player_care.clone(),
            last_familiarity: state.last_familiarity.clone(),
            peer_scent_familiarity: {
                let mut map = BTreeMap::new();
                for record in &state.peer_scent_familiarity {
                    record.observer.validate()?;
                    record.peer.validate()?;
                    bail_if!(
                        record.observer == record.peer
                            || !record.state.familiarity.is_finite()
                            || !(0.0..=1.0).contains(&record.state.familiarity),
                        ContractError::ScalarOutOfRange
                    );
                    map.insert((record.observer.raw(), record.peer.raw()), record.state);
                }
                map
            },
            player_hold: state.player_hold.clone(),
            last_player_gift: state.last_player_gift,
            player_lead: None,
            toy_rolls: state.toy_rolls.clone(),
            pressure_gates: state.pressure_gates.clone(),
            last_chime_strike: None,
            last_creature_utterance_ticks: state
                .last_creature_utterance_ticks
                .iter()
                .map(|(organism, tick)| (organism.raw(), *tick))
                .collect(),
            last_peer_reply_ticks: state
                .last_peer_reply_ticks
                .iter()
                .map(|&(speaker, tick)| (speaker.raw(), tick))
                .collect(),
            tracked_objects: TrackedObjectRegistry::new(state.seed, DEFAULT_TRACKED_OBJECT_CAPACITY_PER_ORGANISM)?,
            habitats: state.habitats.clone(),
            organism_registry,
            #[cfg(test)]
            injected_post_action_failure: false,
            #[cfg(test)]
            injected_tick_late_failure_after_first_organism: false,
        };
        if has_authoritative_organism_records {
            world.validate_complete_organism_bindings(true)?;
            world.pending_player_care.retain(|id, _| {
                world.organism_registry.get(OrganismId(*id)).is_some_and(|record| record.lifecycle().is_alive())
            });
            world.last_player_care.retain(|id, _| world.organism_registry.get(OrganismId(*id)).is_some());
            world.last_familiarity.retain(|id, _| world.organism_registry.get(OrganismId(*id)).is_some());
            world.peer_scent_familiarity.retain(|&(obs, peer), _| {
                world.organism_registry.get(OrganismId(obs)).is_some()
                    && world.organism_registry.get(OrganismId(peer)).is_some()
            });
            world.prune_retired_island_orphans();
        }
        // A pear can be absent from the world without being gone. Keep the
        // link (including whether it was offered) while it is in the satchel.
        let dressing = world.island_life.as_ref().and_then(|life| life.dressing.as_ref());
        for bed in &mut world.ecology.orchard_beds {
            if bed.last_fruit.is_some_and(|id| {
                id.raw() < state.next_entity_id
                    && !world.objects.contains_key(&id.raw())
                    && !dressing.is_some_and(|d| d.stores_food(id))
            }) {
                bed.last_fruit = None;
                bed.offered = false;
            }
        }
        world.validate_ingestion_observations()?;
        world.restore_relief()?;
        world.validate_player_hold()?;
        world.validate_island_life()?;
        Ok(world)
    }
    pub fn perception_frame_draft(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<PerceptionFrameDraft> {
        self.perception_frame_draft_with_bindings(organism_id, tick, profile, homeostasis).map(|(draft, _)| draft)
    }
    pub fn perception_frame_draft_indexed(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<PerceptionFrameDraft> {
        self.perception_frame_draft_indexed_with_bindings(organism_id, tick, profile, homeostasis, index)
            .map(|(draft, _)| draft)
    }
    pub fn perception_frame_draft_with_bindings(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<(PerceptionFrameDraft, Option<GroundedCandidateBinding>)> {
        let staged = self.perception_frame_draft_readonly_inner(organism_id, tick, profile, homeostasis, None, None)?;
        Ok(self.commit_staged_perception_draft(staged))
    }
    pub fn perception_frame_draft_indexed_with_bindings(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<(PerceptionFrameDraft, Option<GroundedCandidateBinding>)> {
        let staged =
            self.perception_frame_draft_readonly_inner(organism_id, tick, profile, homeostasis, Some(index), None)?;
        Ok(self.commit_staged_perception_draft(staged))
    }
    pub fn perception_frame_draft_profiled(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
        timing: &mut HeadlessPerceptionTiming,
    ) -> ContractResult<(PerceptionFrameDraft, Option<GroundedCandidateBinding>)> {
        let staged = self.perception_frame_draft_readonly_inner(
            organism_id,
            tick,
            profile,
            homeostasis,
            Some(index),
            Some(timing),
        )?;
        Ok(self.commit_staged_perception_draft(staged))
    }
    pub fn perception_frame_draft_readonly(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: &HeadlessPerceptionBatchIndex,
        timing: Option<&mut HeadlessPerceptionTiming>,
    ) -> ContractResult<StagedPerceptionDraft> {
        self.perception_frame_draft_readonly_inner(organism_id, tick, profile, homeostasis, Some(index), timing)
    }
    pub fn commit_staged_perception_draft(
        &mut self,
        staged: StagedPerceptionDraft,
    ) -> (PerceptionFrameDraft, Option<GroundedCandidateBinding>) {
        if let Some(tracked) = staged.tracked_update {
            self.tracked_objects.commit_staged_observer(staged.organism_id, tracked);
        }
        for (utterance_id, heard_tick) in staged.delivered_utterances {
            self.delivered_utterance_ticks.entry((staged.organism_id.raw(), utterance_id)).or_insert(heard_tick);
        }
        (staged.draft, staged.candidate_binding)
    }

    fn perception_frame_draft_readonly_inner(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
        index: Option<&HeadlessPerceptionBatchIndex>,
        mut timing: Option<&mut HeadlessPerceptionTiming>,
    ) -> ContractResult<StagedPerceptionDraft> {
        homeostasis.validate_contract().map_err(|_| ContractError::InvalidPerceptionFrame)?;
        bail_if!(homeostasis.tick != tick, ContractError::InvalidPerceptionFrame);
        let provenance = SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick)?;
        match profile {
            SensorProfile::PrivilegedAffordanceV1 => {
                let report = self.sensory_report_inner(organism_id, tick, index)?;
                let candidates = enumerate_privileged_candidates(&report, profile)?;
                let body = BodySnapshot {
                    pose: Pose { translation: report.core_snapshot.observer_position, rotation: Quatf::IDENTITY },
                    velocity: Velocity::ZERO,
                };
                let draft = PerceptionFrameDraft::new(
                    organism_id,
                    tick,
                    profile,
                    report.core_snapshot,
                    body,
                    homeostasis,
                    candidates,
                    provenance,
                    Vec::new(),
                )?;
                Ok(StagedPerceptionDraft {
                    organism_id,
                    draft,
                    candidate_binding: None,
                    tracked_update: None,
                    delivered_utterances: Vec::new(),
                })
            }
            SensorProfile::GroundedObjectSlotsV1
            | SensorProfile::GroundedTerrainVisionV1
            | SensorProfile::GroundedTerrainMotionV3
            | SensorProfile::GroundedTerrainObjectPortsV2 => {
                let terrain_vision = profile.has_terrain_vision();
                let started = timing.as_ref().map(|_| std::time::Instant::now());
                organism_id.validate()?;
                let observer = match index {
                    Some(index) => self.indexed_agent_for(organism_id, index)?,
                    None => self.agent_for(organism_id)?,
                };
                let sight_cache = terrain_vision.then(|| self.build_observer_sight_cache(observer, index));
                let snapshot = self.physical_observation_snapshot_inner(
                    organism_id,
                    tick,
                    observer,
                    terrain_vision,
                    index,
                    sight_cache.as_ref(),
                )?;
                let (mut grounded, tracked_update) =
                    GroundedSensorExtractor::extract_staged(&snapshot, &self.tracked_objects, profile)?;
                let embodiment = self.organism_registry.get(organism_id).map(WorldOrganismRecord::embodiment);
                if terrain_vision {
                    grounded.calibrate(embodiment)?;
                }
                if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                    HeadlessPerceptionTiming::add(&mut timing.visibility_ns, started);
                }
                // Possession is a real grip contact. Nominate only a target
                // already present in this visual snapshot, after calibration;
                // the enumerator independently requires its contact evidence.
                let active_contact = grounded
                    .transports()
                    .iter()
                    .find(|transport| self.objects[&transport.transport_entity.raw()].carried_by == Some(organism_id))
                    .map(|transport| transport.transport_entity)
                    .or_else(|| {
                        grounded
                            .slots()
                            .iter()
                            .zip(grounded.transports())
                            .find(|(slot, _)| slot.contact > 0.0)
                            .map(|(_, transport)| transport.transport_entity)
                    });
                // Private registry genotype/expression is authoritative. No fixture,
                // hidden object class, or current food state selects this repertoire.
                let architecture = self
                    .organism_registry
                    .get(organism_id)
                    .map(|record| *record.phenotype().brain_genome.cognitive_architecture());
                let orientation_architecture = architecture
                    .filter(|a| profile == SensorProfile::GroundedObjectSlotsV1 && a.grounded_orientation_repertoire());
                let started = timing.as_ref().map(|_| std::time::Instant::now());
                let candidates = if let Some(a) = &orientation_architecture {
                    enumerate_grounded_candidates_with_orientation_v3(&grounded, profile, active_contact, None, a)?
                } else {
                    enumerate_grounded_candidates(&grounded, profile, active_contact)?
                };
                if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                    HeadlessPerceptionTiming::add(&mut timing.candidates_ns, started);
                }
                let binding = GroundedCandidateBinding::new(
                    grounded.clone(),
                    profile,
                    active_contact,
                    orientation_architecture.is_some(),
                );
                let (mut sensory, body, slots, transports) = grounded.into_parts();
                // Bind only already observed bodies to personal recognition.
                // Physical identity is not a friendly label or learned affinity.
                let mut social_index = 0;
                for transport in &transports {
                    let object = &self.objects[&transport.transport_entity.raw()];
                    let Some(agent_id) = object.organism_id else {
                        continue;
                    };
                    if object.kind != WorldObjectKind::Agent
                        || self.organism_registry.get(agent_id).is_some_and(|record| !record.lifecycle().is_alive())
                    {
                        continue;
                    }
                    let yaw = object.body_yaw + object.head_yaw;
                    sensory.social_context.nearest_agents[social_index] = Some(SocialAgentSnapshot {
                        agent_id,
                        body_entity: Some(object.id),
                        relative_position: subtract(object.position, body.pose.translation),
                        gaze_direction: Vec3f::new(yaw.cos(), 0.0, yaw.sin()),
                        orientation_forward: Vec3f::new(object.body_yaw.cos(), 0.0, object.body_yaw.sin()),
                        affinity: SignedValence::ZERO,
                        proximity: NormalizedScalar::new(proximity_salience(
                            distance(object.position, body.pose.translation),
                            HEADLESS_VISION_RADIUS,
                        ))?,
                    });
                    social_index += 1;
                    if social_index == MAX_SOCIAL_AGENTS {
                        break;
                    }
                }
                if terrain_vision {
                    let started = timing.as_ref().map(|_| std::time::Instant::now());
                    let obstacles = match index {
                        Some(index) => self.indexed_local_obstacles(
                            observer.position,
                            HEADLESS_VISION_RADIUS
                                .max(index.max_contact_radius)
                                .max(island_life::PAVILION_HEARTH_WARMTH_RADIUS)
                                .max(island_life::EMBERSTONE_WARMTH_RADIUS)
                                .max(island_life::LANTERN_WARMTH_RADIUS),
                            index,
                        )?,
                        None => self
                            .objects
                            .values()
                            .filter(|object| object.kind == WorldObjectKind::Obstacle && !object.consumed)
                            .collect(),
                    };
                    sensory.channels.visual_affordance =
                        self.terrain_vision_fan_with_cache(observer, sight_cache.as_ref().expect("sight cache built"));
                    let vision_gain = embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Vision));
                    scale_sensory_group(&mut sensory.channels.visual_affordance, vision_gain);
                    if let Some(objects) =
                        index.map(|index| self.indexed_nonvisual_objects(observer, index)).transpose()?.flatten()
                    {
                        self.grounded_nonvisual_channels_from_objects(
                            observer,
                            &mut sensory,
                            objects.into_iter(),
                            &obstacles,
                            index,
                        )?;
                    } else {
                        self.grounded_nonvisual_channels_from_objects(
                            observer,
                            &mut sensory,
                            self.objects.values(),
                            &obstacles,
                            index,
                        )?;
                    }
                    if let (Some(timing), Some(started)) = (timing, started) {
                        HeadlessPerceptionTiming::add(&mut timing.terrain_vision_ns, started);
                    }
                }
                // Explicit inherited self-proprioception. This reports occupancy of
                // the organism's own grip, not object kind or candidate identity.
                // Count a complete authoritative scan, including entries that do
                // not match, so accounting does not depend on iteration order.
                let grip_proprioception = if profile == SensorProfile::GroundedObjectSlotsV1
                    && architecture.is_some_and(|a| a.grip_proprioception())
                {
                    let mut inspected_objects = 0_u64;
                    let mut held = false;
                    for object in self.objects.values() {
                        inspected_objects += 1;
                        held |= object.carried_by == Some(organism_id);
                    }
                    let gain = embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Touch));
                    let receipt = alife_core::GripProprioceptionV1::new(inspected_objects, held, gain)?;
                    sensory.channels.tactile_contact[2] = receipt.calibrated_output();
                    Some(receipt)
                } else {
                    None
                };
                // Player cues are present in every grounded profile. Vocal praise and
                // scold are already calibrated by spatial hearing on receipt, and
                // non-damaging touch is calibrated by touch gain on receipt. Calibrate
                // player damage touch once, then max-mix without attenuating.
                if let Some(event) = self.pending_player_care.get(&organism_id.raw()) {
                    let sleeping =
                        self.organism_registry.get(organism_id).is_some_and(|r| r.biochemistry().body.sleeping);
                    let touch_gain = embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Touch));
                    if !sleeping {
                        sensory.channels.auditory_acoustic[1] = event.player_reward;
                        sensory.channels.auditory_acoustic[2] = event.social_disapproval_v1;
                        sensory.channels.tactile_contact[0] =
                            sensory.channels.tactile_contact[0].max(event.social_contact.clamp(0.0, 1.0));
                    }
                    sensory.channels.tactile_contact[0] =
                        sensory.channels.tactile_contact[0].max((event.damage * touch_gain).clamp(0.0, 1.0));
                }
                let hearing_gain = embodiment.map_or(1.0, |body| body.sensor_gain(SensorCapability::Hearing));
                let heard = if hearing_gain > 0.0 {
                    self.speech.heard_tokens_filtered(organism_id, body.pose.translation, tick, |utterance_id| {
                        self.delivered_utterance_ticks
                            .get(&(organism_id.raw(), utterance_id))
                            .is_some_and(|heard_tick| heard_tick.raw() < tick.raw())
                    })?
                } else {
                    Vec::new()
                };
                let mut delivered_utterances = Vec::new();
                let mut language_context = LanguageContextSnapshot::default();
                for (index, mut token) in heard.into_iter().take(MAX_HEARD_TOKENS).enumerate() {
                    if !self.delivered_utterance_ticks.contains_key(&(organism_id.raw(), token.utterance_id)) {
                        delivered_utterances.push((token.utterance_id, tick));
                    }
                    if terrain_vision {
                        token.confidence = Confidence::new((token.confidence.raw() * hearing_gain).clamp(0.0, 1.0))?;
                    }
                    token.confidence = Confidence::new(
                        (token.confidence.raw() * self.inherited_word_gain(organism_id, token.token_id))
                            .clamp(0.0, 1.0),
                    )?;
                    sensory.channels.auditory_acoustic[0] =
                        sensory.channels.auditory_acoustic[0].max(token.confidence.raw());
                    language_context.teacher_channel_marker =
                        language_context.teacher_channel_marker.or(token.teacher_channel);
                    language_context.heard_tokens[index] = Some(token);
                }
                if language_context.heard_tokens.iter().any(Option::is_some) {
                    language_context.word_confidence = Confidence::new(0.8)?;
                }
                alife_core::ScopedDialogueAcousticV1::apply(&language_context, &mut sensory.channels);
                sensory.language_context = language_context;
                sensory.validate_contract()?;
                let draft = PerceptionFrameDraft::with_body_signals(
                    organism_id,
                    tick,
                    profile,
                    sensory,
                    body,
                    homeostasis,
                    candidates,
                    provenance,
                    slots,
                    orientation_architecture.as_ref(),
                    grip_proprioception,
                )?;
                Ok(StagedPerceptionDraft {
                    organism_id,
                    draft,
                    candidate_binding: Some(binding),
                    tracked_update,
                    delivered_utterances,
                })
            }
        }
    }
    pub fn physical_observation_snapshot(
        &self,
        organism_id: OrganismId,
        tick: Tick,
    ) -> ContractResult<PhysicalObservationSnapshot> {
        organism_id.validate()?;
        let observer = self.agent_for(organism_id)?;
        self.physical_observation_snapshot_inner(organism_id, tick, observer, false, None, None)
    }
    fn physical_observation_snapshot_inner(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        observer: &WorldObject,
        terrain_vision: bool,
        index: Option<&HeadlessPerceptionBatchIndex>,
        sight_cache: Option<&ObserverSightCache>,
    ) -> ContractResult<PhysicalObservationSnapshot> {
        let BodySnapshot { pose: observer_pose, velocity: observer_velocity } =
            observer.grounded_observer_body(terrain_vision);
        let local_contact_obstacles = match index {
            Some(index) => Some(self.indexed_local_obstacles(
                observer.position,
                EAT_RADIUS.max(index.max_contact_radius),
                index,
            )?),
            None => None,
        };
        let segment_clear = |ignored: Option<WorldEntityId>, end: Vec3f| -> bool {
            match &local_contact_obstacles {
                Some(obstacles) => {
                    self.solid_segment_clear_from(observer.position, end, ignored, obstacles.iter().copied())
                }
                None => self.solid_segment_clear_from(observer.position, end, ignored, self.objects.values()),
            }
        };
        let nearby = index.map(|idx| self.indexed_nearby_objects(observer, idx)).transpose()?;
        let mut visible = Vec::new();
        let mut inspect = |object: &WorldObject| -> ContractResult<()> {
            if object.id == observer.id || object.consumed {
                return Ok(());
            }
            let measured_distance = distance(observer.position, object.position);
            if measured_distance > HEADLESS_VISION_RADIUS {
                return Ok(());
            }
            if terrain_vision
                && !match sight_cache {
                    Some(cache) => self.object_in_sight_with_cache(observer, object, index, cache),
                    None => self.object_in_sight(observer, object, index),
                }
            {
                return Ok(());
            }
            let reachable = (terrain_vision || measured_distance <= object.radius)
                && measured_distance <= EAT_RADIUS
                && segment_clear(None, object.position);
            let contact = object.carried_by == Some(organism_id)
                || if terrain_vision {
                    measured_distance <= self.visible_slot_contact_radius(object)
                        && segment_clear(Some(object.id), object.position)
                } else {
                    measured_distance <= object.radius && reachable
                };
            let mut properties = object.grounded_physical;
            if terrain_vision && !reachable && !contact {
                properties.chemical[2] = 0.0;
            }
            visible.push((
                measured_distance,
                PhysicalObservedObject {
                    transport_entity: object.id,
                    tracking_provenance: object.tracking_provenance,
                    tracking_key: object.tracking_key,
                    position: object.position,
                    properties,
                    contact,
                    confidence: Confidence::new(
                        proximity_salience(measured_distance, HEADLESS_VISION_RADIUS).max(0.1),
                    )?,
                },
            ));
            Ok(())
        };
        if let Some(nearby) = nearby {
            for object in nearby {
                inspect(object)?;
            }
        } else {
            for object in self.objects.values() {
                inspect(object)?;
            }
        }
        visible.sort_by(|left, right| {
            left.0.total_cmp(&right.0).then_with(|| left.1.tracking_key.cmp(&right.1.tracking_key))
        });
        if visible.len() > MAX_VISIBLE_ENTITIES {
            if let Some(carried_idx) = visible
                .iter()
                .position(|(_, observed)| {
                    self.objects[&observed.transport_entity.raw()].carried_by == Some(organism_id)
                })
                .filter(|&i| i >= MAX_VISIBLE_ENTITIES)
            {
                visible.swap(MAX_VISIBLE_ENTITIES - 1, carried_idx);
            }
        }
        visible.truncate(MAX_VISIBLE_ENTITIES);
        let snapshot = PhysicalObservationSnapshot {
            observer: organism_id,
            tick,
            observer_pose,
            observer_velocity,
            visible: visible.into_iter().map(|(_, object)| object).collect(),
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    fn indexed_local_obstacles<'a>(
        &'a self,
        center: Vec3f,
        reach: f32,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<Vec<&'a WorldObject>> {
        let mut out = Vec::new();
        let mut missing = false;
        if index.max_obstacle_radius.is_finite() && reach.is_finite() {
            let pad = reach + index.max_obstacle_radius + 1e-3;
            let min = Vec3f::new(center.x - pad, center.y - pad, center.z - pad);
            let max = Vec3f::new(center.x + pad, center.y + pad, center.z + pad);
            if index.obstacle_cells.for_each_in_aabb(min, max, 125, |id| match self.objects.get(id) {
                Some(object) => out.push(object),
                None => missing = true,
            }) {
                return if missing { Err(ContractError::InvalidPerceptionFrame) } else { Ok(out) };
            }
        }
        index
            .obstacle_entities
            .iter()
            .map(|id| self.objects.get(id).ok_or(ContractError::InvalidPerceptionFrame))
            .collect()
    }

    /// Two local samples of four physical odor bands. No source identity,
    /// object kind, exact bearing, or target is returned to cognition.
    fn grounded_nonvisual_channels_from_objects<'a>(
        &self,
        observer: &WorldObject,
        sensory: &mut SensorySnapshot,
        objects: impl Iterator<Item = &'a WorldObject>,
        obstacles: &[&WorldObject],
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> ContractResult<()> {
        let thermal_index = index.map(|index| &index.thermal_index);
        let record = observer.organism_id.and_then(|id| self.organism_registry.get(id));
        let gain = |capability| record.map_or(1.0, |record| record.embodiment().sensor_gain(capability));
        let yaw = observer.body_yaw + observer.head_yaw;
        let lateral = Vec3f::new(-yaw.sin() * 0.25, 0.0, yaw.cos() * 0.25);
        let samples = [add(observer.position, lateral), subtract(observer.position, lateral)];
        for object in objects.filter(|object| object.id != observer.id && !object.consumed) {
            for (side, sample) in samples.iter().enumerate() {
                let attenuation = proximity_salience(distance(*sample, object.position), HEADLESS_VISION_RADIUS);
                for (component, chemical) in object.grounded_physical.chemical.iter().take(2).enumerate() {
                    let band = component * 2 + usize::from(*chemical < 0.0);
                    sensory.channels.smell_chemistry[band * 2 + side] += chemical.abs() * attenuation;
                }
            }
            // Contact survives turning away, but cannot cross another obstacle
            // entity or terrain AABB. Height-field reach uses the same existing
            // contract as physical actions below.
            // The contacted object itself must not occlude its own surface.
            let object_distance = distance(observer.position, object.position);
            // The existing nonvisual query covers the hearing radius even
            // behind the observer. A sound is neither speech nor social care.
            if object.kind == WorldObjectKind::ActivityToy && object_distance < DEFAULT_HEARING_RADIUS {
                if let Some(at) = self.island_care(object.id).and_then(|care| care.struck_at) {
                    let level = island_dressing::strike_intensity(
                        sensory.tick,
                        at,
                        object_distance,
                        gain(SensorCapability::Hearing),
                    );
                    sensory.channels.auditory_acoustic[0] = sensory.channels.auditory_acoustic[0].max(level);
                }
            }
            let mut segment_clear = None;
            let mut is_clear = || {
                *segment_clear.get_or_insert_with(|| {
                    self.solid_segment_clear_from(
                        observer.position,
                        object.position,
                        Some(object.id),
                        obstacles.iter().copied(),
                    )
                })
            };
            if object_distance <= self.body_tactile_contact_radius(object) && is_clear() {
                sensory.channels.tactile_contact[0] = 1.0;
                let heat = object.grounded_physical.surface_temperature;
                sensory.channels.tactile_contact[3] = sensory.channels.tactile_contact[3].max(heat.max(0.0));
                sensory.channels.tactile_contact[4] = sensory.channels.tactile_contact[4].max((-heat).max(0.0));
            }
            // Island radiant warmth from hearths, volcanic emberstones, and dusk/night lanterns.
            if let Some(climate) = self.island_climate {
                let radiant_source = if object.kind == WorldObjectKind::Obstacle
                    && object.grounded_physical.surface_temperature > 0.
                    && self.is_pavilion_hearth_object(object)
                {
                    Some((
                        island_life::PAVILION_HEARTH_WARMTH_RADIUS,
                        object.grounded_physical.surface_temperature.max(0.0),
                    ))
                } else if object.label.starts_with("island-landmark-volcanic_emberstone-") {
                    Some((island_life::EMBERSTONE_WARMTH_RADIUS, object.grounded_physical.surface_temperature.max(0.0)))
                } else if matches!(climate.phase(), crate::DayPhase::Dusk | crate::DayPhase::Night)
                    && self.player_held_object() != Some(object.id)
                    && self
                        .island_care(object.id)
                        .is_some_and(|care| care.kind == crate::island_dressing::IslandCareKind::Lantern)
                {
                    Some((island_life::LANTERN_WARMTH_RADIUS, 0.50))
                } else {
                    None
                };
                if let Some((radius, peak)) = radiant_source {
                    if object_distance < radius && peak > 0.0 && is_clear() {
                        let radiant = peak * (1.0 - object_distance / radius);
                        sensory.channels.tactile_contact[3] = sensory.channels.tactile_contact[3].max(radiant);
                    }
                }
            }
            if object.carried_by == observer.organism_id && observer.organism_id.is_some() {
                sensory.channels.tactile_contact[2] = 1.0;
            }
        }
        if self.island_climate.is_some() {
            if let Some(terrain) = &self.terrain {
                let mut add_fallback_radiant = |pos_xz: [f32; 2], radius: f32, temp: f32| {
                    let pos = Vec3f::new(
                        pos_xz[0],
                        terrain.surface().height(pos_xz[0], pos_xz[1]).unwrap_or(observer.position.y),
                        pos_xz[1],
                    );
                    let dist = distance(observer.position, pos);
                    if dist < radius
                        && self.solid_segment_clear_from(observer.position, pos, None, obstacles.iter().copied())
                    {
                        sensory.channels.tactile_contact[3] =
                            sensory.channels.tactile_contact[3].max(temp * (1.0 - dist / radius));
                    }
                };
                if self.entity_id("island-landmark-pavilion_hearth").is_none()
                    && self.island_dressing_state().and_then(|s| s.village.as_ref()).is_none()
                {
                    add_fallback_radiant(
                        self.hearth_xz(),
                        island_life::PAVILION_HEARTH_WARMTH_RADIUS,
                        ISLAND_HEARTH_TEMPERATURE,
                    );
                }
                if self.entity_id("island-landmark-volcanic_emberstone-spring").is_none() {
                    add_fallback_radiant(
                        crate::sanctuary::EMBERSTONE_XZ,
                        island_life::EMBERSTONE_WARMTH_RADIUS,
                        ISLAND_EMBERSTONE_TEMPERATURE,
                    );
                }
            }
            if let Some(site) = self.island_thermal_site_cached(observer.position, thermal_index) {
                if site.hot_spring {
                    sensory.channels.tactile_contact[3] = sensory.channels.tactile_contact[3].max(0.65);
                }
                let vitals = observer.organism_id.and_then(|id| self.island_vitals(id));
                let wetness = vitals.map_or(0.0, |v| v.wetness);
                let warmth_bonus = vitals.map_or(0.0, |v| v.warmth_bonus);
                let air = site.ambient_air(observer.position.y, wetness, warmth_bonus);
                if air < island_life::ISLAND_COMFORT_AIR_MIN {
                    let ambient_cold = ((island_life::ISLAND_COMFORT_AIR_MIN - air) / 0.45).clamp(0.0, 1.0);
                    sensory.channels.tactile_contact[4] = sensory.channels.tactile_contact[4].max(ambient_cold);
                } else if air > island_life::ISLAND_COMFORT_AIR_MAX {
                    let ambient_hot = ((air - island_life::ISLAND_COMFORT_AIR_MAX) / 0.30).clamp(0.0, 1.0);
                    sensory.channels.tactile_contact[3] = sensory.channels.tactile_contact[3].max(ambient_hot);
                }
            }
        }
        let ground = self
            .terrain
            .as_ref()
            .map_or(Some(0.0), |terrain| terrain.surface().height(observer.position.x, observer.position.z));
        sensory.channels.tactile_contact[1] =
            f32::from(ground.is_some_and(|height| (observer.position.y - height).abs() <= 0.1));
        if let Some(record) = record {
            sensory.channels.pain_signal = NormalizedScalar::new(
                (record.biochemistry().homeostasis.drives.pain * gain(SensorCapability::Interoception)).clamp(0.0, 1.0),
            )?;
        }
        if let Some(observation) = observer
            .organism_id
            .and_then(|id| self.ingestion_observations.get(&id.raw()))
            .filter(|observation| observation.active_at(sensory.tick))
            .filter(|_| record.is_none_or(|record| record.lifecycle().is_alive()))
        {
            let taste = observation.taste * gain(SensorCapability::Chemical);
            sensory.channels.tactile_contact[5] = taste.max(0.0);
            sensory.channels.tactile_contact[6] = (-taste).max(0.0);
        }
        // Sample the same volatile cue as the reproductive emitter. Each
        // nostril gets a concentration, never a target, bearing or action.
        if let Some(own) = record.filter(|r| r.lifecycle().is_alive()) {
            self.visit_mates(own.organism_id(), sensory.tick, None, index, |pair, _, _, position| {
                if pair.scent > 0.0 {
                    for (sample, band) in samples.iter().zip(&mut sensory.channels.smell_chemistry[6..8]) {
                        *band = band.max(proximity_salience(distance(*sample, position), MATE_SCENT_RADIUS));
                    }
                }
            })?;
        }
        let chem_gain = gain(SensorCapability::Chemical);
        // Preserve exact linear calibration for ordinary single-source smells
        // (`<= 0.8`), then smoothly saturate crowded multi-source sums above the
        // knee so both nostrils never flat-clamp at 1.0 and erase gradients.
        const SMELL_SATURATION_KNEE: f32 = 0.8;
        const SMELL_SATURATION_HEADROOM: f32 = 1.0 - SMELL_SATURATION_KNEE;
        for value in &mut sensory.channels.smell_chemistry[..6] {
            let scaled = (*value * chem_gain).max(0.0);
            *value = if scaled <= SMELL_SATURATION_KNEE {
                scaled
            } else {
                let excess = scaled - SMELL_SATURATION_KNEE;
                (SMELL_SATURATION_KNEE + SMELL_SATURATION_HEADROOM * (excess / (SMELL_SATURATION_HEADROOM + excess)))
                    .clamp(0.0, 1.0)
            };
        }
        for value in &mut sensory.channels.smell_chemistry[6..] {
            *value = (*value * chem_gain).clamp(0.0, 1.0);
        }
        for value in &mut sensory.channels.tactile_contact {
            *value = (*value * gain(SensorCapability::Touch)).clamp(0.0, 1.0);
        }
        Ok(())
    }
    pub(super) fn object_in_sight(
        &self,
        observer: &WorldObject,
        target: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> bool {
        if !within_vision_cone(observer, target.position) {
            return false;
        }
        let eye = Vec3f::new(observer.position.x, observer.position.y + VISION_EYE_HEIGHT, observer.position.z);
        let bounds = target.sight_bounds(self);
        let target_point = Vec3f::new(target.position.x, target.position.y + bounds.sample_height(), target.position.z);
        let range = distance(eye, target_point);
        if range <= target.radius {
            return true;
        }
        let direction = scale(subtract(target_point, eye), 1.0 / range);
        self.first_sight_hit_with_surface(eye, direction, range, observer.id, Some(target.id), index, Some(&bounds))
            .is_none_or(|(hit, _)| hit >= range - target.radius * 0.25)
    }

    fn build_observer_sight_cache(
        &self,
        observer: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> ObserverSightCache {
        self.collect_observer_sight_cache(
            observer,
            index.map(|i| (&i.opaque_cells, i.max_opaque_reach, None::<&[u64]>)),
            None,
        )
    }

    pub(super) fn build_observer_sight_cache_from_motor(
        &self,
        observer: &WorldObject,
        cache: &HeadlessMotorCache,
    ) -> ObserverSightCache {
        self.collect_observer_sight_cache(
            observer,
            Some((
                &cache.static_opaque_cells,
                cache.max_static_opaque_reach,
                Some(cache.dynamic_opaque_ids.as_slice()),
            )),
            Some(cache.opaque.as_slice()),
        )
    }

    fn collect_observer_sight_cache(
        &self,
        observer: &WorldObject,
        indexed: Option<SightIndex<'_>>,
        fallback_ids: Option<&[u64]>,
    ) -> ObserverSightCache {
        let eye = Vec3f::new(observer.position.x, observer.position.y + VISION_EYE_HEIGHT, observer.position.z);
        let max_vertical_reach = HEADLESS_VISION_RADIUS + 4.0;
        let (min_x, max_x) = (eye.x - HEADLESS_VISION_RADIUS - 1e-4, eye.x + HEADLESS_VISION_RADIUS + 1e-4);
        let (min_z, max_z) = (eye.z - HEADLESS_VISION_RADIUS - 1e-4, eye.z + HEADLESS_VISION_RADIUS + 1e-4);
        let mut opaques = Vec::new();
        let in_xz = |p: Vec3f, r: f32| p.x + r >= min_x && p.x - r <= max_x && p.z + r >= min_z && p.z - r <= max_z;
        let mut used_cells = false;
        if let Some((cells, max_reach, dynamic_ids)) = indexed {
            if max_reach.is_finite() {
                let pad_xz = HEADLESS_VISION_RADIUS + max_reach;
                let pad_y = max_vertical_reach + max_reach;
                let min = Vec3f::new(eye.x - pad_xz, eye.y - pad_y, eye.z - pad_xz);
                let max = Vec3f::new(eye.x + pad_xz, eye.y + pad_y, eye.z + pad_xz);
                used_cells = cells.for_each_in_aabb(min, max, 125, |occluder| {
                    if occluder.id != observer.id && in_xz(occluder.position, occluder.radius) {
                        opaques.push(*occluder);
                    }
                });
                if used_cells {
                    if let Some(ids) = dynamic_ids {
                        for id in ids {
                            if let Some(object) = self.objects.get(id) {
                                if object.id != observer.id
                                    && object.blocks_sight()
                                    && in_xz(object.position, object.radius)
                                {
                                    opaques.push(object.sight_bounds(self));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut push_object = |object: &WorldObject| {
            if object.id != observer.id && object.blocks_sight() && in_xz(object.position, object.radius) {
                opaques.push(object.sight_bounds(self));
            }
        };
        if !used_cells {
            if let Some(ids) = fallback_ids {
                for id in ids {
                    if let Some(object) = self.objects.get(id) {
                        push_object(object);
                    }
                }
            } else {
                for object in self.objects.values() {
                    push_object(object);
                }
            }
        }
        let mut boxes = Vec::new();
        if let Some(terrain) = self.terrain.as_ref() {
            terrain.surface().collect_obstacles_in_aabb(min_x, max_x, min_z, max_z, &mut boxes);
        }
        ObserverSightCache { eye, max_vertical_reach, opaques, boxes }
    }

    fn march_ground_ray(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_dist: f32,
        cutoff: Option<f32>,
        bisect: bool,
    ) -> Option<f32> {
        let terrain_ref = self.terrain.as_ref();
        let mut previous = 0.0_f32;
        let mut distance_along = 0.25_f32.min(max_dist);
        loop {
            if cutoff.is_some_and(|c| previous >= c) {
                return None;
            }
            let point = add(origin, scale(direction, distance_along));
            let ground = terrain_ref.map_or(Some(0.0), |t| t.surface().height_only(point.x, point.z));
            if ground.is_some_and(|height| point.y <= height) {
                if !bisect || cutoff.is_some_and(|c| distance_along < c) {
                    return Some(distance_along);
                }
                let mut low = previous;
                let mut high = distance_along;
                for _ in 0..8 {
                    let middle = (low + high) * 0.5;
                    let p = add(origin, scale(direction, middle));
                    let surface = terrain_ref.map_or(Some(0.0), |t| t.surface().height_only(p.x, p.z));
                    if surface.is_some_and(|height| p.y <= height) {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                return Some(high);
            }
            if distance_along >= max_dist {
                return None;
            }
            previous = distance_along;
            distance_along = (distance_along + 0.25).min(max_dist);
        }
    }

    fn clip_ray_to_passable_terrain(&self, origin: Vec3f, dx: f32, dz: f32, range: f32) -> f32 {
        let Some(terrain) = self.terrain.as_ref() else {
            return range;
        };
        let surface = terrain.surface();
        let limits = terrain.limits();
        let max_d = range * HEADLESS_VISION_RADIUS;
        let mut d = 0.25_f32;
        while d <= max_d {
            let impassable = match surface.sample(origin.x + dx * d, origin.z + dz * d) {
                None => true,
                Some((h, g)) => {
                    surface.water_level.is_some_and(|w| h < w - limits.max_wading_depth)
                        || g[0].hypot(g[1]) > limits.max_slope
                }
            };
            if impassable {
                return range.min((d / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0));
            }
            d += 0.25;
        }
        range
    }

    pub(super) fn object_in_sight_with_cache(
        &self,
        observer: &WorldObject,
        target: &WorldObject,
        index: Option<&HeadlessPerceptionBatchIndex>,
        cache: &ObserverSightCache,
    ) -> bool {
        if !within_vision_cone(observer, target.position) {
            return false;
        }
        let eye = cache.eye;
        let bounds = target.sight_bounds(self);
        let target_point = Vec3f::new(target.position.x, target.position.y + bounds.sample_height(), target.position.z);
        if (target_point.y - eye.y).abs() > cache.max_vertical_reach {
            return self.object_in_sight(observer, target, index);
        }
        let range = distance(eye, target_point);
        if range <= target.radius {
            return true;
        }
        let direction = scale(subtract(target_point, eye), 1.0 / range);
        let cutoff = range - target.radius * 0.25;
        let (min_x, max_x, min_z, max_z) = ray_xz_bounds(eye, direction, range);
        let mut nearest = range;
        for occluder in &cache.opaques {
            if occluder.id == target.id {
                continue;
            }
            let (p, r) = (occluder.position, occluder.radius);
            if p.x + r < min_x || p.x - r > max_x || p.z + r < min_z || p.z - r > max_z {
                continue;
            }
            if let Some(hit) = occluder.occluding_hit(eye, direction, nearest, Some(&bounds)) {
                if hit < cutoff {
                    return false;
                }
                nearest = hit;
            }
        }
        for &box_bounds in &cache.boxes {
            if box_bounds[2] < min_x || box_bounds[0] > max_x || box_bounds[3] < min_z || box_bounds[1] > max_z {
                continue;
            }
            if let Some(hit) = sight_box_hit(eye, direction, box_bounds, nearest) {
                if hit < cutoff {
                    return false;
                }
                nearest = hit;
            }
        }
        self.march_ground_ray(eye, direction, nearest, Some(cutoff), true).is_none_or(|hit| hit >= cutoff)
    }

    fn terrain_vision_fan_with_cache(
        &self,
        observer: &WorldObject,
        cache: &ObserverSightCache,
    ) -> [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT] {
        let mut rays = [1.0; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT];
        let eye = cache.eye;
        let mut ray_opaques: Vec<SightBounds> = Vec::with_capacity(16);
        let mut ray_boxes: Vec<[f32; 6]> = Vec::with_capacity(8);
        for (ray_index, range) in rays.iter_mut().enumerate() {
            let fraction = ray_index as f32 / (SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT - 1) as f32;
            let yaw = observer.body_yaw + observer.head_yaw + (2.0 * fraction - 1.0) * VISION_HALF_ANGLE;
            let (dz, dx) = yaw.sin_cos();
            let (min_x, max_x, min_z, max_z) = ray_xz_bounds(eye, Vec3f::new(dx, 0.0, dz), HEADLESS_VISION_RADIUS);
            ray_opaques.clear();
            ray_opaques.extend(cache.opaques.iter().copied().filter(|o| {
                o.position.x + o.radius >= min_x
                    && o.position.x - o.radius <= max_x
                    && o.position.z + o.radius >= min_z
                    && o.position.z - o.radius <= max_z
            }));
            ray_boxes.clear();
            ray_boxes.extend(
                cache
                    .boxes
                    .iter()
                    .copied()
                    .filter(|b| b[2] >= min_x && b[0] <= max_x && b[3] >= min_z && b[1] <= max_z),
            );
            let solid_hit = |dir: Vec3f| {
                let (mut nearest, mut hit_any) = (HEADLESS_VISION_RADIUS, false);
                for occluder in &ray_opaques {
                    if let Some(hit) = occluder.hit(eye, dir, nearest) {
                        nearest = hit;
                        hit_any = true;
                    }
                }
                for &bounds in &ray_boxes {
                    if let Some(hit) = sight_box_hit(eye, dir, bounds, nearest) {
                        nearest = hit;
                        hit_any = true;
                    }
                }
                hit_any.then_some(nearest)
            };
            let direction = normalize(Vec3f::new(dx, VISION_RAY_PITCH, dz));
            let solid = solid_hit(direction);
            let mut nearest = solid.unwrap_or(HEADLESS_VISION_RADIUS);
            let ground = self.march_ground_ray(eye, direction, nearest, None, true);
            if let Some(hit) = ground {
                nearest = hit;
            }
            if solid.is_some() || ground.is_some() {
                *range = (nearest / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0);
            }
            if !ray_opaques.is_empty() || !ray_boxes.is_empty() {
                for pitch in VISION_LOWER_RAY_PITCHES {
                    let direction = normalize(Vec3f::new(dx, pitch, dz));
                    let Some(solid_nearest) = solid_hit(direction) else { continue };
                    let candidate_norm = (solid_nearest / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0);
                    if candidate_norm < *range
                        && self.march_ground_ray(eye, direction, solid_nearest, None, false).is_none()
                    {
                        *range = range.min(candidate_norm);
                    }
                }
            }
            *range = self.clip_ray_to_passable_terrain(observer.position, dx, dz, *range);
        }
        rays
    }

    #[cfg(test)]
    fn terrain_vision_fan_naive(&self, observer: &WorldObject) -> [f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT] {
        let mut rays = [1.0; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT];
        let eye = Vec3f::new(observer.position.x, observer.position.y + VISION_EYE_HEIGHT, observer.position.z);
        for (ray_index, range) in rays.iter_mut().enumerate() {
            let fraction = ray_index as f32 / (SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT - 1) as f32;
            let yaw = observer.body_yaw + observer.head_yaw + (2.0 * fraction - 1.0) * VISION_HALF_ANGLE;
            let (dz, dx) = yaw.sin_cos();
            let direction = normalize(Vec3f::new(dx, VISION_RAY_PITCH, dz));
            if let Some((hit, _)) =
                self.first_sight_hit_with_surface(eye, direction, HEADLESS_VISION_RADIUS, observer.id, None, None, None)
            {
                *range = (hit / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0);
            }
            for pitch in VISION_LOWER_RAY_PITCHES {
                let direction = normalize(Vec3f::new(dx, pitch, dz));
                if let Some((hit, true)) = self.first_sight_hit_with_surface(
                    eye,
                    direction,
                    HEADLESS_VISION_RADIUS,
                    observer.id,
                    None,
                    None,
                    None,
                ) {
                    *range = range.min((hit / HEADLESS_VISION_RADIUS).clamp(0.0, 1.0));
                }
            }
            *range = self.clip_ray_to_passable_terrain(observer.position, dx, dz, *range);
        }
        rays
    }

    fn first_sight_hit(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
    ) -> Option<f32> {
        self.first_sight_hit_with_surface(origin, direction, max_range, observer, target, None, None)
            .map(|(distance, _)| distance)
    }

    #[allow(clippy::too_many_arguments)]
    fn first_sight_hit_with_surface(
        &self,
        origin: Vec3f,
        direction: Vec3f,
        max_range: f32,
        observer: WorldEntityId,
        target: Option<WorldEntityId>,
        index: Option<&HeadlessPerceptionBatchIndex>,
        target_bounds: Option<&SightBounds>,
    ) -> Option<(f32, bool)> {
        let mut nearest = max_range;
        let mut found = false;
        let mut solid_surface = false;
        let ray_bounds_2d = max_range.is_finite().then(|| ray_xz_bounds(origin, direction, max_range));
        let mut test_occluder = |occluder: SightBounds| {
            if occluder.id == observer || Some(occluder.id) == target {
                return;
            }
            if let Some((min_x, max_x, min_z, max_z)) = ray_bounds_2d {
                let (p, r) = (occluder.position, occluder.radius);
                if p.x + r < min_x || p.x - r > max_x || p.z + r < min_z || p.z - r > max_z {
                    return;
                }
            }
            if let Some(hit) = occluder.occluding_hit(origin, direction, nearest, target_bounds) {
                nearest = hit;
                found = true;
                solid_surface = true;
            }
        };
        let mut used_index = false;
        if let Some(index) = index {
            if index.max_opaque_reach.is_finite() && max_range.is_finite() {
                let end = add(origin, scale(direction, max_range));
                let pad = index.max_opaque_reach;
                let min = Vec3f::new(origin.x.min(end.x) - pad, origin.y.min(end.y) - pad, origin.z.min(end.z) - pad);
                let max = Vec3f::new(origin.x.max(end.x) + pad, origin.y.max(end.y) + pad, origin.z.max(end.z) + pad);
                used_index = index.opaque_cells.for_each_in_aabb(min, max, 64, |&occluder| test_occluder(occluder));
            }
        }
        if !used_index {
            for object in self.objects.values() {
                if object.blocks_sight() {
                    test_occluder(object.sight_bounds(self));
                }
            }
        }
        if let Some(terrain) = self.terrain.as_ref() {
            for &bounds in terrain.surface().obstacles.iter() {
                if let Some((min_x, max_x, min_z, max_z)) = ray_bounds_2d {
                    if bounds[2] < min_x || bounds[0] > max_x || bounds[3] < min_z || bounds[1] > max_z {
                        continue;
                    }
                }
                if let Some(hit) = sight_box_hit(origin, direction, bounds, nearest) {
                    nearest = hit;
                    found = true;
                    solid_surface = true;
                }
            }
        }
        if let Some(hit) = self.march_ground_ray(origin, direction, nearest, None, true) {
            nearest = hit;
            found = true;
            solid_surface = false;
        }
        found.then_some((nearest, solid_surface))
    }
    pub fn perception_frame(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfile,
        homeostasis: HomeostaticSnapshot,
    ) -> ContractResult<PerceptionFrame> {
        self.perception_frame_draft(organism_id, tick, profile, homeostasis)?.finalize(PerceptionContextBlock::empty())
    }
    pub fn sensory_report(&self, organism_id: OrganismId, tick: Tick) -> ContractResult<HeadlessSensoryReport> {
        self.sensory_report_inner(organism_id, tick, None)
    }
    fn sensory_report_inner(
        &self,
        organism_id: OrganismId,
        tick: Tick,
        index: Option<&HeadlessPerceptionBatchIndex>,
    ) -> ContractResult<HeadlessSensoryReport> {
        organism_id.validate()?;
        let (agent, visible_entities) = match index {
            Some(idx) => {
                let agent = self.indexed_agent_for(organism_id, idx)?;
                let visible =
                    Self::visible_entities_from_objects(agent, self.indexed_nearby_objects(agent, idx)?.into_iter());
                (agent, visible)
            }
            None => {
                let agent = self.agent_for(organism_id)?;
                (agent, Self::visible_entities_from_objects(agent, self.objects.values()))
            }
        };
        let embodiment = self.organism_registry.get(organism_id).map(WorldOrganismRecord::embodiment);
        bail_if!(embodiment.is_some_and(|state| state.source_tick() > tick), ContractError::NonMonotonicTick);
        let sensor_gain = |capability| embodiment.map_or(1.0, |state| state.sensor_gain(capability));
        let vision_gain = sensor_gain(SensorCapability::Vision);
        let hearing_gain = sensor_gain(SensorCapability::Hearing);
        let chemical_gain = sensor_gain(SensorCapability::Chemical);
        let touch_gain = sensor_gain(SensorCapability::Touch);
        let pain = self.organism_registry.get(organism_id).map_or(0.0, |record| {
            record.biochemistry().homeostasis.drives.pain * sensor_gain(SensorCapability::Interoception)
        });
        let proprioceptive_gain = embodiment.map_or(1.0, EmbodimentState::proprioceptive_gain);
        let contact_entities = visible_entities
            .iter()
            .filter(|visible| visible.distance <= HEADLESS_CONTACT_RADIUS)
            .map(|visible| visible.id)
            .collect::<Vec<_>>();
        let mut visual = [0.0_f32; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT];
        let mut auditory = [0.0_f32; SENSORY_AUDITORY_CHANNEL_COUNT];
        let mut smell = [0.0_f32; SENSORY_SMELL_CHANNEL_COUNT];
        let mut tactile = [0.0_f32; SENSORY_TACTILE_CHANNEL_COUNT];
        let mut affordances = AffordanceBits::NONE;
        let mut vocal_tokens = [None; MAX_HEARD_TOKENS];
        let mut social_proximity = [None; MAX_SOCIAL_AGENTS];
        let mut heard_index = 0;
        let mut social_index = 0;
        let mut teacher_channel_marker = None;
        for visible in &visible_entities {
            affordances |= visible.affordances;
            let salience = proximity_salience(visible.distance, HEADLESS_VISION_RADIUS);
            match visible.kind {
                WorldObjectKind::Food => {
                    visual[0] = visual[0].max(salience);
                    smell[0] = smell[0].max(salience);
                }
                WorldObjectKind::Hazard => {
                    visual[1] = visual[1].max(salience);
                    smell[1] = smell[1].max(salience);
                }
                WorldObjectKind::Ball | WorldObjectKind::ActivityToy | WorldObjectKind::PressurePlate => {
                    visual[2] = visual[2].max(salience);
                }
                WorldObjectKind::Obstacle => {
                    visual[2] = visual[2].max(salience);
                    tactile[0] = tactile[0].max(if visible.distance <= HEADLESS_CONTACT_RADIUS { 1.0 } else { 0.0 });
                }
                WorldObjectKind::Agent => {
                    visual[3] = visual[3].max(salience);
                    if social_index < MAX_SOCIAL_AGENTS {
                        let object = self.objects.get(&visible.id.raw()).expect("visible id exists");
                        if let Some(agent_id) = object.organism_id {
                            social_proximity[social_index] = Some(SocialProximityEntry {
                                agent_id,
                                proximity: NormalizedScalar::new(salience)?,
                                confidence: Confidence::new(0.8)?,
                            });
                            social_index += 1;
                        }
                    }
                }
                WorldObjectKind::Token => {
                    visual[7] = visual[7].max(salience);
                    auditory[0] = auditory[0].max(salience);
                    if hearing_gain > 0.0
                        && heard_index < MAX_HEARD_TOKENS
                        && visible.distance <= DEFAULT_HEARING_RADIUS
                    {
                        let object = self.objects.get(&visible.id.raw()).expect("visible id exists");
                        if let Some(token_id) = object.token_id {
                            vocal_tokens[heard_index] = Some(HeardToken {
                                utterance_id: UtteranceId::new(visible.id.raw())?,
                                sequence_position: 0,
                                source_kind: UtteranceSourceKind::Teacher,
                                speaker_id: None,
                                addressee: None,
                                source_entity: Some(visible.id),
                                token_id,
                                source_position: object.position,
                                confidence: Confidence::new((salience.max(0.1) * hearing_gain).clamp(0.0, 1.0))?,
                                teacher_channel: object.teacher_channel,
                            });
                            teacher_channel_marker = teacher_channel_marker.or(object.teacher_channel);
                            heard_index += 1;
                        }
                    }
                }
            }
        }
        if hearing_gain > 0.0 {
            for mut heard in self.speech.heard_tokens(organism_id, agent.position, tick)? {
                if heard_index >= MAX_HEARD_TOKENS {
                    break;
                }
                let confidence = (heard.confidence.raw() * hearing_gain).clamp(0.0, 1.0);
                heard.confidence = Confidence::new(confidence)?;
                auditory[0] = auditory[0].max(confidence);
                teacher_channel_marker = teacher_channel_marker.or(heard.teacher_channel);
                vocal_tokens[heard_index] = Some(heard);
                heard_index += 1;
            }
        }
        for token in vocal_tokens.iter_mut().flatten() {
            token.confidence = Confidence::new(
                (token.confidence.raw() * self.inherited_word_gain(organism_id, token.token_id)).clamp(0.0, 1.0),
            )?;
        }
        if !contact_entities.is_empty() {
            tactile[1] = 1.0;
        }
        scale_sensory_group(&mut visual, vision_gain);
        scale_sensory_group(&mut auditory, hearing_gain);
        scale_sensory_group(&mut smell, chemical_gain);
        scale_sensory_group(&mut tactile, touch_gain);
        if vision_gain == 0.0 && chemical_gain == 0.0 && touch_gain == 0.0 {
            affordances = AffordanceBits::NONE;
        }
        let channels = SensoryChannels::try_from_groups(
            visual,
            auditory,
            smell,
            tactile,
            NormalizedScalar::new(pain.clamp(0.0, 1.0))?,
            NormalizedScalar::new(
                ((visible_entities.len() as f32 / MAX_VISIBLE_ENTITIES as f32) * proprioceptive_gain).clamp(0.0, 1.0),
            )?,
            affordances,
        )?;
        let context_streams = ContextStreams {
            vocal_tokens,
            social_proximity,
            ambient_light: NormalizedScalar::new(self.ambient_light_for_tick())?,
            ..ContextStreams::default()
        };
        context_streams.validate_contract()?;
        let mut core_snapshot = SensorySnapshot::new(organism_id, tick, agent.position, channels, context_streams)?;
        core_snapshot.language_context = LanguageContextSnapshot {
            heard_tokens: vocal_tokens,
            word_confidence: Confidence::new(if heard_index > 0 { (0.8 * hearing_gain).clamp(0.0, 1.0) } else { 0.0 })?,
            teacher_channel_marker,
            ..LanguageContextSnapshot::default()
        };
        for (index, entry) in social_proximity.iter().flatten().enumerate() {
            let object = visible_entities
                .iter()
                .filter_map(|visible| self.objects.get(&visible.id.raw()))
                .find(|object| object.organism_id == Some(entry.agent_id))
                .expect("social proximity object exists");
            let peer_affinity = self
                .effective_peer_scent_affinity(organism_id, entry.agent_id, tick)
                .map_or(object.social_affinity, |eff| (eff * 2.0 - 1.0).clamp(-1.0, 1.0));
            core_snapshot.social_context.nearest_agents[index] = Some(SocialAgentSnapshot {
                agent_id: entry.agent_id,
                body_entity: Some(object.id),
                relative_position: subtract(object.position, agent.position),
                gaze_direction: Vec3f::new(0.0, 1.0, 0.0),
                orientation_forward: Vec3f::new(0.0, 1.0, 0.0),
                affinity: SignedValence::new(peer_affinity)?,
                proximity: entry.proximity,
            });
        }
        core_snapshot.validate_contract()?;
        let ecology =
            self.ecology.sensory_summary(agent.position, tick, self.active_food_count(), self.active_hazard_count());
        ecology.validate()?;
        Ok(HeadlessSensoryReport {
            core_snapshot,
            visible_entities,
            contact_entities,
            touched_entities: self.last_touched_entities.clone(),
            ecology,
        })
    }
    pub fn apply_command(&mut self, command: &ActionCommand) -> ContractResult<HeadlessActionResult> {
        command.validate_contract()?;
        let result = self.execute_command(command)?;
        self.last_touched_entities = result.touched_entities.clone();
        self.last_action_result = Some(result.clone());
        Ok(result)
    }

    /// Executes a bounded factorized command bundle as one world transaction.
    pub fn apply_registered_motor_bundle(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        let mut extra_targets = Vec::with_capacity(bundle.channels.len());
        let mut touches_vocal = false;
        for ch in &bundle.channels {
            touches_vocal |= ch.channel == MotorChannel::Vocal;
            if let Some(ent) = ch.target.and_then(|t| t.entity) {
                extra_targets.push(ent);
            }
        }
        let rollback =
            SingleOrganismRollback::capture(self, bundle.organism_id, world_entity_id, &extra_targets, touches_vocal);
        let result = self.apply_registered_motor_bundle_inner(bundle, world_entity_id, None, None, None);
        if result.is_err() {
            rollback.restore(self);
        }
        result
    }

    /// Organism-owned perception/memory evidence modulates inherited chemistry;
    /// it supplies no reward or action. The enclosing runtime owns rollback.
    pub fn apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.apply_motor_with_perceived_novelty_cached(
            bundle,
            world_entity_id,
            neural,
            novelty,
            object_novelty,
            false,
            false,
            None,
        )
    }
    #[doc(hidden)]
    pub fn begin_registered_motor_batch(&mut self) -> ContractResult<HeadlessMotorBatch<'_>> {
        self.validate_organism_bindings()?;
        let expected_cells = (self.objects.len() / 4).max(16);
        let mut cache = HeadlessMotorCache {
            initial_object_count: self.objects.len(),
            static_obstacle_cells: SpatialCellMap::with_capacity(expected_cells),
            static_opaque_cells: SpatialCellMap::with_capacity(expected_cells),
            static_object_cells: SpatialCellMap::with_capacity(expected_cells),
            scented_peers: self.collect_scented_peers(),
            ..HeadlessMotorCache::default()
        };
        for object in self.objects.values() {
            cache.thermal_index.index_object(object);
            if object.consumed {
                continue;
            }
            let is_static_object = object.carried_by.is_none()
                && matches!(
                    object.kind,
                    WorldObjectKind::Obstacle
                        | WorldObjectKind::ActivityToy
                        | WorldObjectKind::PressurePlate
                        | WorldObjectKind::Hazard
                );
            let is_static_obstacle = is_static_object && object.kind == WorldObjectKind::Obstacle;
            let cell = is_static_object.then(|| perception_cell(object.position));
            if object.blocks_sight() {
                cache.opaque.push(object.id.raw());
                if let Some(cell) = cell {
                    let bounds = object.sight_bounds(self);
                    let reach = object.radius.max(2.0 * bounds.sample_height() + object.radius);
                    cache.max_static_opaque_reach =
                        if reach.is_finite() { cache.max_static_opaque_reach.max(reach) } else { f32::INFINITY };
                    cache.static_opaque_cells.push(cell, bounds);
                } else {
                    cache.dynamic_opaque_ids.push(object.id.raw());
                }
            }
            if let Some(cell) = cell {
                cache.static_object_cells.push(cell, object.id.raw());
                cache.max_static_object_radius = if object.radius.is_finite() {
                    cache.max_static_object_radius.max(object.radius)
                } else {
                    f32::INFINITY
                };
                if is_static_obstacle {
                    cache.static_obstacle_cells.push(cell, object.id.raw());
                    cache.max_obstacle_radius = if object.radius.is_finite() {
                        cache.max_obstacle_radius.max(object.radius)
                    } else {
                        f32::INFINITY
                    };
                }
            } else {
                cache.dynamic_object_ids.push(object.id.raw());
            }
            if let Some(carrier) = object.carried_by {
                cache.carried.push((carrier.raw(), object.id.raw()));
            }
            match object.kind {
                WorldObjectKind::Obstacle => cache.obstacles.push(object.id.raw()),
                WorldObjectKind::Hazard => cache.hazards.push(object.id.raw()),
                WorldObjectKind::Agent => cache.agents.push(object.id.raw()),
                _ => {}
            }
        }
        Ok(HeadlessMotorBatch { world: self, cache })
    }
    #[allow(clippy::too_many_arguments)]
    fn apply_motor_with_perceived_novelty_cached(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: &NeuralEmissionFrame,
        novelty: f32,
        object_novelty: &[(WorldEntityId, f32)],
        cohort_validated: bool,
        defer_biochemistry_digest: bool,
        motor_cache: Option<&mut HeadlessMotorCache>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        bail_if!(
            !novelty.is_finite()
                || !(0.0..=1.0).contains(&novelty)
                || object_novelty.len() > bundle.channels.len()
                || object_novelty
                    .iter()
                    .any(|(id, value)| id.raw() == 0 || !value.is_finite() || !(0.0..=1.0).contains(value)),
            ContractError::ScalarOutOfRange.into()
        );
        self.execute_registered_motor_bundle(
            bundle,
            world_entity_id,
            Some(neural),
            Some((novelty, object_novelty)),
            None,
            cohort_validated,
            defer_biochemistry_digest,
            motor_cache,
        )
    }
    fn advance_biology_inner(
        &mut self,
        organism: OrganismId,
        tick: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        relief: alife_core::ThermalBalanceCandidate,
        defer_biochemistry_digest: bool,
    ) -> ContractResult<()> {
        let needs_extended = defer_biochemistry_digest
            || self.disable_age_death
            || relief.passive_relief > 0.0
            || relief.passive_organ_repair > 0.0
            || relief.suppress_sleep_thermal_relief;
        if needs_extended {
            self.organism_registry.advance_biology_extended(
                organism,
                tick,
                event,
                neural,
                relief,
                !self.disable_age_death,
                defer_biochemistry_digest,
            )
        } else if let Some(neural) = neural {
            self.organism_registry.advance_biology_with_neural_emission(organism, tick, event, neural)
        } else {
            self.organism_registry.advance_biology(organism, tick, event)
        }
        .map_err(map_organism_registry_error)
    }
    fn apply_registered_motor_bundle_inner(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: Option<&NeuralEmissionFrame>,
        novelty: Option<(f32, &[(WorldEntityId, f32)])>,
        translation: Option<&mut awake_translation::AwakeTranslationState>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        self.execute_registered_motor_bundle(bundle, world_entity_id, neural, novelty, translation, false, false, None)
    }
    #[allow(clippy::too_many_arguments, reason = "The checked cohort and evidence are independent.")]
    fn execute_registered_motor_bundle(
        &mut self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        neural: Option<&NeuralEmissionFrame>,
        novelty: Option<(f32, &[(WorldEntityId, f32)])>,
        mut translation: Option<&mut awake_translation::AwakeTranslationState>,
        cohort_validated: bool,
        defer_biochemistry_digest: bool,
        mut motor_cache: Option<&mut HeadlessMotorCache>,
    ) -> Result<HeadlessMotorTransactionReceipt, HeadlessMotorTransactionError> {
        let outcome_tick = self.validate_motor_subject(bundle, world_entity_id, cohort_validated)?;
        let record = self.organism_registry.get(bundle.organism_id).ok_or(ContractError::InvalidId)?;
        let embodiment = record.embodiment().clone();
        let biology_before = *record.biochemistry();
        let phenotype = record.phenotype();
        let locomotor_capacity =
            biology_before.graph_state().locomotor_capacity(&phenotype.chemistry.biochemical)?.map(|chemical| {
                let organ = biology_before.body.organ(alife_core::OrganKind::Locomotor);
                let reserve = (organ.energy / (0.5 + 0.5 * phenotype.body.metabolic_efficiency)).clamp(0.0, 1.0);
                chemical * reserve * organ.integrity
            });
        let initial_position = self.objects.get(&world_entity_id.raw()).ok_or(ContractError::InvalidId)?.position;
        let carried_positions = self.carried_interval_positions_cached(
            bundle.organism_id,
            bundle
                .channels
                .iter()
                .find(|channel| channel.channel == MotorChannel::Manipulation)
                .and_then(|channel| channel.target.and_then(|target| target.entity)),
            motor_cache.as_deref(),
        );
        let (initial_hazard_contact, initial_peer_touch) =
            self.body_contacts_at_cached(world_entity_id, initial_position, motor_cache.as_deref());
        let drives = biology_before.homeostasis.drives;
        let carrying = carried_positions.iter().any(|entry| entry.2);
        let mut channels = bundle
            .channels
            .iter()
            .map(|command| {
                let mut adapted = adapt_motor_channel_to_embodiment(command, &embodiment, locomotor_capacity)?;
                if command.channel == MotorChannel::Locomotion && command.primitive != HeadlessActionIds::NO_LOCOMOTION
                {
                    let stage = crate::presentation::life_stage(phenotype, record.birth_tick(), self.tick())
                        .ok_or(ContractError::InvalidDecisionEvidence)?;
                    let mut arousal = drives
                        .fear
                        .max(drives.pain)
                        .max(drives.hunger)
                        .max(drives.temperature_stress)
                        .max(drives.loneliness);
                    if command.primitive == HeadlessActionIds::APPROACH {
                        arousal = arousal.max(drives.curiosity).max(drives.extension[0]);
                    }
                    let speed = voluntary_speed(stage, carrying, arousal, command.primitive == HeadlessActionIds::FLEE);
                    adapted.intensity = Intensity::new(adapted.intensity.raw() * (speed / 2.0))?;
                }
                Ok::<_, HeadlessMotorTransactionError>(adapted)
            })
            .collect::<Result<Vec<_>, _>>()?;
        channels.sort_by_key(|command| motor_channel_order(command.channel));
        if let Some(state) = translation.as_deref_mut() {
            state.begin(self, bundle.organism_id, world_entity_id, locomotor_capacity, &embodiment)?;
        }
        let initial_yaw = self.objects[&world_entity_id.raw()].body_yaw;
        let has_non_vocal_channel = channels.iter().any(|command| command.channel != MotorChannel::Vocal);
        let mut same_tick_consumed: Vec<WorldEntityId> = Vec::new();
        let mut executed = Vec::with_capacity(channels.len());
        let mut channel_turned = Vec::with_capacity(channels.len());
        for channel in &mut channels {
            let yaw_before = self.objects[&world_entity_id.raw()].body_yaw;
            if matches!(channel.primitive, HeadlessActionIds::TURN_LEFT | HeadlessActionIds::TURN_RIGHT) {
                let used = signed_turn(initial_yaw, yaw_before).abs();
                let remaining =
                    if used + 1e-5 >= BODY_TURN_STEP { 0.0 } else { (1.0 - used / BODY_TURN_STEP).max(0.0) };
                channel.intensity = Intensity::new(channel.intensity.raw().min(remaining))?;
            }
            let command = legacy_action_for_motor_channel(bundle.organism_id, channel)?;
            let action_kind = classify_action(&command);
            let mut ancillary_unavailable_vocal = false;
            let mut result = if translation.as_ref().is_some_and(|state| state.preempts(&command)) {
                self.finish_action(
                    command,
                    false,
                    Some(ReferenceActionFailure::ActionRejected),
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                    OutcomeProfile::no_manipulation(),
                    Vec::new(),
                )?
            } else if translation.is_some()
                && matches!(
                    action_kind,
                    HeadlessAction::StepForward
                        | HeadlessAction::Move
                        | HeadlessAction::Approach
                        | HeadlessAction::Flee
                )
            {
                self.execute_awake_translation(&command, translation.as_deref_mut().unwrap())?
            } else if channel.channel == MotorChannel::Vocal {
                match decode_vocal_channel_payload(channel)? {
                    Some(decoded) => {
                        if decoded.ancillary && !has_non_vocal_channel {
                            return Err(ContractError::InvalidDecisionEvidence.into());
                        }
                        if decoded.ancillary
                            && self.is_speech_on_cooldown_with_peer(
                                command.organism_id,
                                decoded.prompted,
                                decoded.peer_prompted,
                            )
                        {
                            ancillary_unavailable_vocal = true;
                            self.finish_action(
                                command,
                                false,
                                Some(ReferenceActionFailure::ActionRejected),
                                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                                OutcomeProfile::no_manipulation(),
                                Vec::new(),
                            )?
                        } else {
                            self.apply_neural_command_with_peer_prompt(
                                &command,
                                Some(decoded.payload),
                                decoded.prompted,
                                decoded.peer_prompted,
                            )?
                        }
                    }
                    None => self.apply_neural_command(&command, None, false)?,
                }
            } else {
                self.execute_command_cached_with_consumed(&command, motor_cache.as_deref(), &same_tick_consumed)?
            };
            if action_kind == HeadlessAction::Eat
                && result.execution.succeeded
                && result.execution.physical.contact == PhysicalContactKind::Consumed
            {
                if let Some(target) = result.execution.physical.target_entity {
                    same_tick_consumed.push(target);
                }
            }
            if let Some(cache) = motor_cache.as_deref_mut() {
                for transfer in &result.grip_transfers {
                    cache.sync_carried_entity(transfer.object, &self.objects);
                }
                if action_kind == HeadlessAction::Eat && result.execution.succeeded {
                    if let Some(target) = result.execution.physical.target_entity {
                        cache.sync_carried_entity(target, &self.objects);
                    }
                }
            }
            if let Some((_, objects)) = novelty {
                let interaction_novelty = objects
                    .iter()
                    .find(|(id, _)| Some(*id) == result.command.target_entity)
                    .map_or(0.0, |(_, value)| *value);
                if result.execution.succeeded
                    && result.phase == ActionPhase::Completed
                    && !result.grip_transfers.iter().any(|transfer| {
                        Some(transfer.object) == result.command.target_entity
                            && matches!(transfer.kind, GripTransferKind::Released | GripTransferKind::Placed)
                    })
                    && matches!(
                        classify_action(&result.command),
                        HeadlessAction::Inspect | HeadlessAction::Play | HeadlessAction::Grab | HeadlessAction::Eat
                    )
                {
                    result.body_event.investigation = interaction_novelty;
                }
            }
            if let Some(state) = translation.as_deref_mut() {
                state.observe_voluntary(&command, &result)?;
            }
            let yaw_after = self.objects[&world_entity_id.raw()].body_yaw;
            channel_turned.push(signed_turn(yaw_before, yaw_after).abs() > 1e-6);
            executed.push((channel.clone(), result, ancillary_unavailable_vocal));
        }
        let action_body_event = executed
            .iter()
            .fold(BodyEventDelta::zero(), |total, (_, result, _)| combine_body_event(total, result.body_event));
        if let Some(state) = translation.as_deref_mut() {
            // Only fresh action damage is unlocalized. A harmful held object
            // is not an escapable source. Ingestion has already consumed and
            // released the food, so its new internal dose permits fallback.
            let acute_damage = executed
                .iter()
                .filter(|(_, result, _)| {
                    !result.execution.physical.target_entity.is_some_and(|target| {
                        self.objects.get(&target.raw()).is_some_and(|object| {
                            object.kind == WorldObjectKind::Hazard && object.carried_by == Some(bundle.organism_id)
                        })
                    })
                })
                .map(|(_, result, _)| result.body_event.damage)
                .fold(0.0_f32, f32::max);
            let voluntary_displacement = executed
                .iter()
                .fold(Vec3f::ZERO, |sum, (_, result, _)| add(sum, result.execution.physical.displacement));
            state.finish_late_response(
                self,
                bundle.organism_id,
                world_entity_id,
                acute_damage,
                voluntary_displacement,
            )?;
        }
        let final_position = self.objects.get(&world_entity_id.raw()).ok_or(ContractError::InvalidId)?.position;
        let (final_hazard_contact, final_peer_touch) = if final_position == initial_position {
            (initial_hazard_contact, initial_peer_touch)
        } else {
            self.body_contacts_at_cached(world_entity_id, final_position, motor_cache.as_deref())
        };
        let hazard_contact = initial_hazard_contact.or(final_hazard_contact);
        let action_and_hazard_event = hazard_contact
            .map_or(action_body_event, |(_, pain)| merge_hazard_contact_body_event(action_body_event, pain));
        let mut ambient_event = self.mate_event_cached(bundle.organism_id, outcome_tick, motor_cache.as_deref())?;
        ambient_event.social_contact = peer_touch_dose(initial_peer_touch || final_peer_touch);
        let kin_event = self.kin_scent_ambient_event(
            bundle.organism_id,
            outcome_tick,
            motor_cache.as_deref().map(|c| c.scented_peers.as_slice()),
        );
        let ambient_event = combine_body_event(ambient_event, kin_event);
        let body_event = combine_body_event(ambient_event, action_and_hazard_event);
        let applied_care =
            self.pending_player_care.remove(&bundle.organism_id.raw()).unwrap_or_else(BodyEventDelta::zero);
        let mut body_event = combine_body_event(body_event, applied_care);
        if let Some((novelty, _)) = novelty {
            body_event.perceived_novelty = novelty;
        }
        let ordinary_incompatible_active = executed
            .iter()
            .zip(&channel_turned)
            .any(|((channel, result, _), &turned)| is_incompatible_active_channel_for_rest(channel, result, turned));
        let mut ordinary_body_event = normalize_sleep_recovery_for_motion(
            body_event,
            executed.iter().map(|(_, result, _)| result.execution.physical.displacement),
        );
        if ordinary_incompatible_active || ordinary_body_event.damage > 0.0 {
            ordinary_body_event.sleep_recovery = 0.0;
        }
        if let Some(state) = translation.as_ref() {
            if let Some(reflex) = &state.withdrawal {
                body_event.energy = (body_event.energy - reflex.energy_cost).clamp(-1.0, 1.0);
                for source in &reflex.sources {
                    body_event.damage = body_event.damage.max(self.objects[&source.raw()].hazard_pain);
                }
            }
        }
        let withdrawal_moved = translation
            .as_ref()
            .and_then(|state| state.withdrawal.as_ref())
            .is_some_and(|r| r.displacement != Vec3f::ZERO);
        let pre_island_rest_incompatible = ordinary_incompatible_active || withdrawal_moved || body_event.damage > 0.0;
        body_event = normalize_sleep_recovery_for_motion(
            body_event,
            executed
                .iter()
                .map(|(_, result, _)| result.execution.physical.displacement)
                .chain(translation.as_ref().and_then(|state| state.withdrawal.as_ref()).map(|r| r.displacement)),
        );
        if pre_island_rest_incompatible {
            body_event.sleep_recovery = 0.0;
        }
        if let Some(state) = translation.as_deref_mut() {
            state.bind_ordinary_body_equivalence(ordinary_body_event, body_event);
        }
        let stationary_and_quiet = !pre_island_rest_incompatible
            && executed
                .iter()
                .filter(|(_, _, ancillary_unavailable_vocal)| !*ancillary_unavailable_vocal)
                .all(|(_, result, _)| result.execution.succeeded);
        let island = self.island_body_interval_with_sync_cached(
            bundle.organism_id,
            final_position,
            body_event,
            stationary_and_quiet,
            motor_cache.as_deref(),
        );
        let mut body_event = island.body_event;
        let rest_suppressed = pre_island_rest_incompatible || body_event.damage > 0.0;
        if rest_suppressed {
            body_event.sleep_recovery = 0.0;
            for (_, result, _) in &mut executed {
                if classify_action(&result.command) == HeadlessAction::Rest {
                    suppress_rest_result(result)?;
                }
            }
        }
        let relief = alife_core::ThermalBalanceCandidate {
            passive_relief: island.thermal_passive_relief.clamp(0.0, 1.0),
            suppress_sleep_thermal_relief: false,
            passive_organ_repair: island.passive_organ_repair.clamp(0.0, 1.0),
        };
        body_event.validate_contract()?;
        let care_biology_before =
            *self.organism_registry.get(bundle.organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
        self.advance_biology_inner(
            bundle.organism_id,
            outcome_tick,
            body_event,
            neural,
            relief,
            defer_biochemistry_digest,
        )?;
        if cohort_validated {
            if !defer_biochemistry_digest {
                self.validate_single_organism_binding(bundle.organism_id, world_entity_id)?;
            }
        } else {
            self.validate_organism_bindings()?;
        }
        let biology_after =
            *self.organism_registry.get(bundle.organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
        self.record_player_care_receipt(
            bundle.organism_id,
            applied_care,
            outcome_tick,
            &care_biology_before,
            &biology_after,
        );
        let mut touched = BTreeSet::new();
        let mut channel_observations = Vec::new();
        let mut channel_outcomes = Vec::new();
        let mut channel_receipts = Vec::new();
        for (channel, result, _) in &executed {
            for entity in &result.touched_entities {
                touched.insert(entity.raw());
            }
            let observation = measured_motor_channel_observation(channel, result)?;
            let physical = result.execution.physical;
            if let Some(observation) = observation {
                channel_observations.push(observation);
            }
            channel_outcomes.push(ChannelPhysicalOutcome::new(channel.channel, physical)?.with_execution_evidence(
                alife_core::ExecutedChannelEvidenceV1::new(
                    channel.primitive,
                    channel.target.and_then(|target| target.entity),
                    result.execution.succeeded,
                    result.body_event,
                )?,
            )?);
            channel_receipts.push(HeadlessMotorChannelReceipt {
                command: channel.clone(),
                phase: result.phase,
                grip_transfers: result.grip_transfers.clone(),
                play_stimulation: result.body_event.play_stimulation,
                investigation: result.body_event.investigation,
                observation,
                physical,
                eat_failure: result.eat_failure,
            });
        }
        if let Some((hazard_id, _)) = hazard_contact {
            touched.insert(hazard_id.raw());
        }
        self.last_touched_entities = touched.into_iter().map(WorldEntityId).collect();
        self.last_action_result = executed
            .iter()
            .rev()
            .find(|(_, _, ancillary_unavailable_vocal)| !*ancillary_unavailable_vocal)
            .or_else(|| executed.last())
            .map(|(_, result, _)| result.clone());
        let physical = aggregate_motor_physical_outcome(&executed)?;
        let actual_displacement = translation
            .as_ref()
            .and_then(|state| state.withdrawal.as_ref())
            .map_or(physical.displacement, |reflex| add(physical.displacement, reflex.displacement));
        self.commit_current_interval_velocity(bundle.organism_id, actual_displacement)?;
        self.commit_carried_interval_velocity(bundle.organism_id, &carried_positions);
        let joint =
            JointPhysicalOutcome::new(physical, channel_observations)?.with_channel_outcomes(channel_outcomes)?;
        let has_incompatible_active_succeeded =
            executed.iter().zip(&channel_turned).any(|((channel, result, _), &turned)| {
                classify_action(&result.command) != HeadlessAction::Rest
                    && result.execution.succeeded
                    && is_incompatible_active_channel_for_rest(channel, result, turned)
            });
        let succeeded = executed
            .iter()
            .filter(|(_, _, ancillary_unavailable_vocal)| !*ancillary_unavailable_vocal)
            .all(|(_, result, _)| {
                result.execution.succeeded
                    || (classify_action(&result.command) == HeadlessAction::Rest && has_incompatible_active_succeeded)
            });
        #[cfg(test)]
        if self.injected_post_action_failure {
            return Err(HeadlessMotorTransactionError::Contract(ContractError::InvalidDecisionEvidence));
        }
        Ok(HeadlessMotorTransactionReceipt {
            bundle: bundle.clone(),
            outcome_tick,
            succeeded,
            joint,
            channel_receipts,
            grip_transfers: executed.iter().flat_map(|(_, result, _)| result.grip_transfers.iter().copied()).collect(),
            body_event,
            biology_before,
            biology_after,
        })
    }
    fn validate_action_subject(
        &self,
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
    ) -> ContractResult<&WorldOrganismRecord> {
        let record = self.organism_registry.get(organism_id).ok_or(ContractError::InvalidId)?;
        bail_if!(record.biochemistry().tick != self.tick, ContractError::NonMonotonicTick);
        bail_if!(
            !record.lifecycle().is_alive() || record.world_entity_id() != world_entity_id,
            ContractError::InvalidId
        );
        let object = self.objects.get(&world_entity_id.raw()).ok_or(ContractError::InvalidId)?;
        bail_if!(
            object.kind != WorldObjectKind::Agent
                || object.organism_id != Some(organism_id)
                || self
                    .organism_registry
                    .get_by_world_entity_id(world_entity_id)
                    .is_none_or(|bound| bound.organism_id() != organism_id),
            ContractError::InvalidId
        );
        Ok(record)
    }
    fn validate_motor_subject(
        &self,
        bundle: &MotorCommandBundle,
        world_entity_id: WorldEntityId,
        cohort_validated: bool,
    ) -> Result<Tick, HeadlessMotorTransactionError> {
        bundle.validate_contract()?;
        world_entity_id.validate()?;
        if !cohort_validated {
            self.validate_organism_bindings()?;
        }
        bail_if!(bundle.tick != self.tick, ContractError::NonMonotonicTick.into());
        let outcome_tick = self.tick.raw().checked_add(1).map(Tick::new).ok_or(ContractError::InvalidId)?;
        let record = self.validate_action_subject(bundle.organism_id, world_entity_id)?;
        for command in &bundle.channels {
            if record.embodiment().effector_gain(effector_capability_for_motor_channel(command)) == 0.0 {
                return Err(HeadlessMotorTransactionError::UnsupportedChannel(command.channel));
            }
        }
        Ok(outcome_tick)
    }
    pub fn apply_registered_command(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
    ) -> ContractResult<HeadlessActionBiologyReceipt> {
        let targets = command.target_entity.as_slice();
        let rollback = SingleOrganismRollback::capture(
            self,
            command.organism_id,
            world_entity_id,
            targets,
            classify_action(command) == HeadlessAction::Vocalize,
        );
        let result = self.apply_registered_command_inner(command, world_entity_id, outcome_tick);
        if result.is_err() {
            rollback.restore(self);
        }
        result
    }
    fn apply_registered_command_inner(
        &mut self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
    ) -> ContractResult<HeadlessActionBiologyReceipt> {
        let biology_before = self.validate_registered_action(command, world_entity_id, outcome_tick)?;
        let initial_position = self.objects[&world_entity_id.raw()].position;
        let initial_yaw = self.objects[&world_entity_id.raw()].body_yaw;
        let (initial_hazard_contact, initial_peer_touch) = self.body_contacts_at(world_entity_id, initial_position);
        let mut action_result = self.apply_command(command)?;
        let final_position = self.objects[&world_entity_id.raw()].position;
        let final_yaw = self.objects[&world_entity_id.raw()].body_yaw;
        let (final_hazard_contact, final_peer_touch) = if final_position == initial_position {
            (initial_hazard_contact, initial_peer_touch)
        } else {
            self.body_contacts_at(world_entity_id, final_position)
        };
        if let Some((hazard_id, pain)) = initial_hazard_contact.or(final_hazard_contact) {
            action_result.body_event = merge_hazard_contact_body_event(action_result.body_event, pain);
            if !action_result.touched_entities.contains(&hazard_id) {
                action_result.touched_entities.push(hazard_id);
            }
        }
        action_result.body_event.social_contact = peer_touch_dose(initial_peer_touch || final_peer_touch);
        let applied_care =
            self.pending_player_care.remove(&command.organism_id.raw()).unwrap_or_else(BodyEventDelta::zero);
        action_result.body_event = combine_body_event(action_result.body_event, applied_care);
        let turned = signed_turn(initial_yaw, final_yaw).abs() > 1e-6;
        let active_command = action_result.execution.physical.displacement != Vec3f::ZERO
            || turned
            || (action_result.execution.succeeded
                && matches!(
                    classify_action(command),
                    HeadlessAction::Eat | HeadlessAction::Grab | HeadlessAction::Play
                ));
        let stationary_and_quiet =
            !active_command && action_result.execution.succeeded && action_result.body_event.damage == 0.0;
        let island = self.island_body_interval_with_sync(
            command.organism_id,
            final_position,
            action_result.body_event,
            stationary_and_quiet,
        );
        let mut body_event = island.body_event;
        if classify_action(command) == HeadlessAction::Rest && (active_command || body_event.damage > 0.0) {
            body_event.sleep_recovery = 0.0;
            suppress_rest_result(&mut action_result)?;
        }
        let relief = alife_core::ThermalBalanceCandidate {
            passive_relief: island.thermal_passive_relief.clamp(0.0, 1.0),
            suppress_sleep_thermal_relief: false,
            passive_organ_repair: island.passive_organ_repair.clamp(0.0, 1.0),
        };
        action_result.body_event = body_event;
        self.last_action_result = Some(action_result.clone());
        let care_biology_before =
            *self.organism_registry.get(command.organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
        self.advance_biology_inner(command.organism_id, outcome_tick, body_event, None, relief, false)?;
        self.validate_organism_bindings()?;
        let biology_after =
            *self.organism_registry.get(command.organism_id).ok_or(ContractError::InvalidId)?.biochemistry();
        if biology_after.tick != outcome_tick || action_result.command != *command {
            return Err(ContractError::InvalidActionDecision);
        }
        self.record_player_care_receipt(
            command.organism_id,
            applied_care,
            outcome_tick,
            &care_biology_before,
            &biology_after,
        );
        #[cfg(test)]
        bail_if!(self.injected_post_action_failure, ContractError::InvalidDecisionEvidence);
        Ok(HeadlessActionBiologyReceipt {
            organism_id: command.organism_id,
            world_entity_id,
            outcome_tick,
            action_result,
            biology_before,
            biology_after,
        })
    }
    fn validate_registered_action(
        &self,
        command: &ActionCommand,
        world_entity_id: WorldEntityId,
        outcome_tick: Tick,
    ) -> ContractResult<BiochemistryState> {
        command.validate_contract()?;
        world_entity_id.validate()?;
        self.validate_organism_bindings()?;
        let expected_tick = self.tick.raw().checked_add(1).map(Tick::new).ok_or(ContractError::InvalidId)?;
        bail_if!(outcome_tick != expected_tick, ContractError::NonMonotonicTick);
        Ok(*self.validate_action_subject(command.organism_id, world_entity_id)?.biochemistry())
    }
    #[cfg(test)]
    fn inject_post_action_failure(&mut self) {
        self.injected_post_action_failure = true;
    }

    /// Executes a neural action while accepting speech content only from the
    /// GPU-authored payload receipt. A missing payload cannot fall through to
    /// the legacy deterministic token emitter.
    pub fn apply_neural_command(
        &mut self,
        command: &ActionCommand,
        speech_payload: Option<SpeechMotorPayload>,
        prompted: bool,
    ) -> ContractResult<HeadlessActionResult> {
        self.apply_neural_command_with_peer_prompt(command, speech_payload, prompted, false)
    }
    pub fn apply_neural_command_with_peer_prompt(
        &mut self,
        command: &ActionCommand,
        speech_payload: Option<SpeechMotorPayload>,
        prompted: bool,
        peer_prompted: bool,
    ) -> ContractResult<HeadlessActionResult> {
        command.validate_contract()?;
        if command.kind != ActionKind::Vocalize {
            bail_if!(speech_payload.is_some(), ContractError::InvalidDecisionEvidence);
            return self.apply_command(command);
        }
        let Some(payload) = speech_payload
            .filter(|_| !self.is_speech_on_cooldown_with_peer(command.organism_id, prompted, peer_prompted))
        else {
            let result = self.finish_action(
                *command,
                false,
                Some(ReferenceActionFailure::ActionRejected),
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::missing_affordance(),
                Vec::new(),
            )?;
            self.last_touched_entities.clear();
            self.last_action_result = Some(result.clone());
            return Ok(result);
        };
        let used_peer_fast_reply = !prompted
            && peer_prompted
            && self
                .last_creature_utterance_ticks
                .get(&command.organism_id.raw())
                .is_some_and(|last| self.tick.raw().saturating_sub(last.raw()) < SPONTANEOUS_SPEECH_COOLDOWN_TICKS);
        let utterance_id = UtteranceId::new(self.next_utterance_id)?;
        let addressee = command
            .target_entity
            .and_then(|entity| {
                self.organism_registry
                    .get_by_world_entity_id(entity)
                    .filter(|resident| resident.lifecycle().is_alive() && resident.organism_id() != command.organism_id)
                    .map(WorldOrganismRecord::organism_id)
            })
            .or_else(|| self.directed_speech_receiver(command.organism_id, payload.speech_act));
        let utterance = self.emit_creature_utterance(utterance_id, command.organism_id, addressee, payload)?;
        self.last_creature_utterance_ticks.insert(command.organism_id.raw(), self.tick);
        if used_peer_fast_reply {
            self.last_peer_reply_ticks.insert(command.organism_id.raw(), self.tick);
        }
        let mut result = self.finish_action(
            *command,
            true,
            None,
            physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.02)?,
            OutcomeProfile::vocalize(),
            Vec::new(),
        )?;
        result.emitted_utterance = Some(utterance);
        self.last_touched_entities.clear();
        self.last_action_result = Some(result.clone());
        Ok(result)
    }
    fn is_speech_on_cooldown_with_peer(&self, organism_id: OrganismId, prompted: bool, peer_prompted: bool) -> bool {
        let Some(&last) = self.last_creature_utterance_ticks.get(&organism_id.raw()) else {
            return false;
        };
        let elapsed = self.tick.raw().saturating_sub(last.raw());
        if prompted {
            return elapsed < PROMPTED_SPEECH_COOLDOWN_TICKS;
        }
        if elapsed >= SPONTANEOUS_SPEECH_COOLDOWN_TICKS {
            return false;
        }
        if peer_prompted && elapsed >= PEER_REPLY_SPEECH_COOLDOWN_TICKS {
            // Allow at most one prompt peer reply per spontaneous cooldown window
            // to prevent rapid ping-pong chatter feedback loops between peers.
            let recently_peer_replied = self.last_peer_reply_ticks.get(&organism_id.raw()).is_some_and(|reply_tick| {
                self.tick.raw().saturating_sub(reply_tick.raw()) < SPONTANEOUS_SPEECH_COOLDOWN_TICKS
            });
            return recently_peer_replied;
        }
        true
    }
    fn directed_speech_receiver(&self, speaker: OrganismId, act: SpeechActKind) -> Option<OrganismId> {
        if !matches!(
            act,
            SpeechActKind::Request | SpeechActKind::Respond | SpeechActKind::Acknowledge | SpeechActKind::Refuse
        ) {
            return None;
        }
        let source = self.agent_for(speaker).ok()?;
        let yaw = source.body_yaw + source.head_yaw;
        let mut listeners = self.organism_registry.iter().filter_map(|candidate| {
            if candidate.organism_id() == speaker || !candidate.lifecycle().is_alive() {
                return None;
            }
            let listener = self.entity(candidate.world_entity_id())?;
            let delta = subtract(listener.position, source.position);
            let horizontal = delta.x.hypot(delta.z);
            let facing = delta.x * yaw.cos() + delta.z * yaw.sin();
            (horizontal > 0.0
                && facing >= 0.92 * horizontal
                && horizontal.hypot(delta.y) <= crate::DEFAULT_SPEECH_HEARING_RADIUS
                && self.solid_segment_clear(source.position, listener.position))
            .then(|| candidate.organism_id())
        });
        let receiver = listeners.next()?;
        listeners.next().is_none().then_some(receiver)
    }
    fn insert_object(&mut self, mut spec: SpawnSpec<'_>) -> ContractResult<WorldEntityId> {
        spec.position.validate()?;
        if let Some(organism_id) = spec.organism_id {
            organism_id.validate()?;
        }
        bail_if!(
            [spec.nutrition, spec.hazard_pain, spec.social_affinity].iter().any(|v| !v.is_finite()),
            ContractError::NonFiniteFloat
        );
        if let Some(terrain) = self.terrain.as_ref() {
            spec.position.y =
                terrain.surface().height(spec.position.x, spec.position.z).ok_or(ContractError::InvalidId)?;
            bail_if!(
                spec.kind == WorldObjectKind::Agent && !terrain.walkable(spec.position.x, spec.position.z),
                ContractError::InvalidId
            );
        }
        bail_if!(
            spec.label.is_empty()
                || self.labels.contains_key(spec.label)
                || (matches!(spec.kind, WorldObjectKind::Agent)
                    && spec.organism_id.is_some_and(|id| self.objects.values().any(|o| o.organism_id == Some(id)))),
            ContractError::InvalidId
        );
        let id = WorldEntityId(self.next_entity_id);
        // Reserve supplied external actor identities immediately, so a future
        // birth and a save/load normalization cannot reuse or change them.
        let next_organism_id = match spec.organism_id {
            Some(organism) => self.next_organism_id.max(organism.raw().checked_add(1).ok_or(ContractError::InvalidId)?),
            None => self.next_organism_id,
        };
        let next_entity_id = self.next_entity_id.checked_add(1).ok_or(ContractError::InvalidId)?;
        let spawn_sequence = self.next_spawn_sequence;
        let next_spawn_sequence =
            self.next_spawn_sequence.checked_add(1).ok_or(ContractError::TrackedObjectIdentityExhausted)?;
        let tracking_provenance = PhysicalTrackingProvenance {
            schema_version: PHYSICAL_TRACKING_PROVENANCE_SCHEMA_VERSION,
            world_seed: self.seed,
            zone_id: self.ecology.zone_at(spec.position).map_or(0, |zone| zone.id.raw()),
            spawn_sequence,
            lineage_key: spec.organism_id.map_or(0, OrganismId::raw),
        };
        tracking_provenance.validate_contract()?;
        let tracking_key = tracking_provenance.canonical_key();
        let object = WorldObject {
            schema_version: crate::WORLD_OBJECT_SAVE_SCHEMA_VERSION,
            id,
            label: spec.label.to_string(),
            kind: spec.kind,
            organism_id: spec.organism_id,
            position: spec.position,
            body_yaw: 0.0,
            head_yaw: 0.0,
            optical_opacity: 1.0,
            radius: HEADLESS_CONTACT_RADIUS,
            nutrition: spec.nutrition.clamp(0.0, 1.0),
            hazard_pain: spec.hazard_pain.clamp(0.0, 1.0),
            ingested_repair_v1: 0.0,
            token_id: spec.token_id,
            social_affinity: spec.social_affinity.clamp(-1.0, 1.0),
            teacher_channel: spec.teacher_channel,
            consumed: false,
            carried_by: None,
            activity_hold: false,
            local_steering: None,
            grounded_physical: GroundedPhysicalProperties::deterministic_for_kind(spec.kind, spawn_sequence),
            inspection_panel: None,
            tracking_provenance,
            tracking_key,
        };
        self.next_entity_id = next_entity_id;
        self.next_organism_id = next_organism_id;
        self.next_spawn_sequence = next_spawn_sequence;
        self.objects.insert(id.raw(), object);
        self.labels.insert(spec.label.to_string(), id);
        Ok(id)
    }
    fn execute_command(&mut self, command: &ActionCommand) -> ContractResult<HeadlessActionResult> {
        self.execute_command_cached_with_consumed(command, None, &[])
    }
    fn execute_command_cached_with_consumed(
        &mut self,
        command: &ActionCommand,
        motor_cache: Option<&HeadlessMotorCache>,
        same_tick_consumed: &[WorldEntityId],
    ) -> ContractResult<HeadlessActionResult> {
        let positions = self.carried_interval_positions_cached(
            command.organism_id,
            matches!(classify_action(command), HeadlessAction::Grab | HeadlessAction::Eat | HeadlessAction::Play)
                .then_some(command.target_entity)
                .flatten(),
            motor_cache,
        );
        let result = self.execute_command_inner(command, motor_cache, same_tick_consumed)?;
        self.commit_carried_interval_velocity(command.organism_id, &positions);
        Ok(result)
    }
    fn execute_command_inner(
        &mut self,
        command: &ActionCommand,
        motor_cache: Option<&HeadlessMotorCache>,
        same_tick_consumed: &[WorldEntityId],
    ) -> ContractResult<HeadlessActionResult> {
        let agent_id = self.agent_entity_id(command.organism_id)?;
        let action = classify_action(command);
        match action {
            HeadlessAction::Idle => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::idle(),
                Vec::new(),
            ),
            HeadlessAction::NoManipulation
            | HeadlessAction::NoLocomotion
            | HeadlessAction::NoPosture
            | HeadlessAction::HoldGaze => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::no_manipulation(),
                Vec::new(),
            ),
            HeadlessAction::Rest => self.finish_action(
                *command,
                true,
                None,
                physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                OutcomeProfile::rest(),
                Vec::new(),
            ),
            HeadlessAction::LookLeft | HeadlessAction::LookRight | HeadlessAction::LookCenter => {
                let agent = self.objects.get_mut(&agent_id.raw()).ok_or(ContractError::InvalidId)?;
                let previous_head = agent.head_yaw;
                agent.head_yaw = match action {
                    HeadlessAction::LookLeft => {
                        (agent.head_yaw + HEAD_SWIVEL_STEP * command.intensity.raw()).min(HEAD_SWIVEL_LIMIT)
                    }
                    HeadlessAction::LookRight => {
                        (agent.head_yaw - HEAD_SWIVEL_STEP * command.intensity.raw()).max(-HEAD_SWIVEL_LIMIT)
                    }
                    HeadlessAction::LookCenter => 0.0,
                    _ => unreachable!(),
                };
                let swivel_effort = ((agent.head_yaw - previous_head).abs() / HEAD_SWIVEL_STEP).clamp(0.0, 1.0);
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.005 * swivel_effort)?,
                    OutcomeProfile::look_with_effort(swivel_effort),
                    Vec::new(),
                )
            }
            HeadlessAction::TurnLeft | HeadlessAction::TurnRight => {
                if self.player_held_object() == Some(agent_id) || self.led_creature() == Some(agent_id) {
                    return self.finish_action(
                        *command,
                        false,
                        Some(ReferenceActionFailure::Blocked),
                        physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.0)?,
                        OutcomeProfile::blocked_turn(0.0),
                        Vec::new(),
                    );
                }
                let turn_effort = command.intensity.raw();
                if turn_effort <= 1e-6 {
                    return self.finish_action(
                        *command,
                        true,
                        None,
                        physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
                        OutcomeProfile::no_manipulation(),
                        Vec::new(),
                    );
                }
                let agent = self.objects.get(&agent_id.raw()).ok_or(ContractError::InvalidId)?;
                let sign = if matches!(action, HeadlessAction::TurnLeft) { 1.0 } else { -1.0 };
                let yaw = (agent.body_yaw + sign * BODY_TURN_STEP * turn_effort + std::f32::consts::PI)
                    .rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                if !self.carried_pose_reachable_cached(command.organism_id, agent.position, yaw, motor_cache) {
                    return self.finish_action(
                        *command,
                        false,
                        Some(ReferenceActionFailure::Blocked),
                        physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.01 * turn_effort)?,
                        OutcomeProfile::blocked_turn(turn_effort),
                        Vec::new(),
                    );
                }
                self.objects.get_mut(&agent_id.raw()).unwrap().body_yaw = yaw;
                self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.01 * turn_effort)?,
                    OutcomeProfile::look_with_effort(turn_effort),
                    Vec::new(),
                )
            }
            HeadlessAction::StepForward => {
                self.execute_move_with_interval_cached(*command, agent_id, MoveIntent::Forward, None, motor_cache)
            }
            HeadlessAction::Inspect => {
                let target = match self.require_target(command) {
                    Ok(target) => target,
                    Err(_) => return self.invalid_target(*command, command.target_entity),
                };
                let agent_position = self.objects.get(&agent_id.raw()).ok_or(ContractError::InvalidId)?.position;
                let consumed_by_sibling_bite = same_tick_consumed.contains(&target);
                let (in_reach, target_is_live, hazard_pain) = self
                    .objects
                    .get(&target.raw())
                    .map(|object| {
                        if consumed_by_sibling_bite {
                            (true, true, None)
                        } else {
                            (
                                self.physical_contact_reachable_cached(agent_position, object.position, motor_cache),
                                !object.consumed
                                    && object.organism_id.is_none_or(|organism_id| {
                                        self.organism_registry
                                            .get(organism_id)
                                            .is_none_or(|record| record.lifecycle().is_alive())
                                    }),
                                (object.kind == WorldObjectKind::Hazard).then_some(object.hazard_pain),
                            )
                        }
                    })
                    .ok_or(ContractError::InvalidId)?;
                if !target_is_live {
                    return self.missing_affordance(*command, Some(target), 0.02);
                }
                let profile = if in_reach {
                    hazard_pain.map_or_else(OutcomeProfile::inspect, OutcomeProfile::hazard)
                } else {
                    OutcomeProfile::inspect()
                };
                let contact = if in_reach { PhysicalContactKind::Touch } else { PhysicalContactKind::None };
                let touched = if in_reach { vec![target] } else { Vec::new() };
                let result = self.finish_action(
                    *command,
                    true,
                    None,
                    physical(contact, Some(target), Vec3f::ZERO, 0.02)?,
                    profile,
                    touched,
                )?;
                if in_reach {
                    self.reveal_inspection_panel(target, command.organism_id);
                }
                Ok(result)
            }
            HeadlessAction::Eat => {
                let mut result = self.execute_eat(*command)?;
                if !result.execution.succeeded {
                    result.eat_failure = Some(self.classify_failed_eat(command));
                }
                Ok(result)
            }
            HeadlessAction::Move => {
                self.execute_move_with_interval_cached(*command, agent_id, MoveIntent::Absolute, None, motor_cache)
            }
            HeadlessAction::Approach => {
                self.execute_move_with_interval_cached(*command, agent_id, MoveIntent::Approach, None, motor_cache)
            }
            HeadlessAction::Flee => {
                self.execute_move_with_interval_cached(*command, agent_id, MoveIntent::Flee, None, motor_cache)
            }
            HeadlessAction::Grab => self.execute_grab(*command, agent_id),
            HeadlessAction::Play => self.execute_play(*command, agent_id),
            HeadlessAction::Vocalize => {
                let token = self.emit_vocalization_token(command.organism_id)?;
                self.finish_action(
                    *command,
                    true,
                    None,
                    physical(PhysicalContactKind::None, Some(token), Vec3f::ZERO, 0.02)?,
                    OutcomeProfile::vocalize(),
                    vec![token],
                )
            }
        }
    }
    fn execute_play(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
    ) -> ContractResult<HeadlessActionResult> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        let agent = self.objects.get(&agent_id.raw()).ok_or(ContractError::InvalidId)?;
        let toy = self.objects.get(&target.raw()).ok_or(ContractError::InvalidId)?;
        let agent_pos = agent.position;
        let actor_is_live = !agent.consumed
            && self.organism_registry.get(command.organism_id).is_none_or(|record| record.lifecycle().is_alive());
        let effector = self
            .organism_registry
            .get(command.organism_id)
            .is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0);
        let toy_kind = toy.kind;
        let toy_pos = toy.position;
        let toy_consumed = toy.consumed;
        let toy_hazard_pain = toy.hazard_pain;
        let toy_carried_by = toy.carried_by;
        let toy_organism = toy.organism_id;
        let reachable = self.physical_contact_reachable(agent_pos, toy_pos);
        #[cfg(feature = "play-contact-study")]
        if matches!(toy_kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy) {
            // Private execution trace. No writes to the world, perception, controller, or save.
            // Ordinarily this is later than the frame sampled by the eye, after any locomotion.
            let actor = command.organism_id;
            let held: Vec<_> =
                self.objects.values().filter(|o| !o.consumed && o.carried_by == Some(actor)).map(|o| o.id).collect();
            let grip = self.carry_grip(agent_pos, agent.body_yaw);
            let pickup = toy_kind == WorldObjectKind::Ball && toy_carried_by != Some(actor);
            let previous = held.first().copied().filter(|&id| id != target);
            let swap = previous.filter(|_| pickup).map(|id| self.hand_placement(actor, id, Some(target)).is_some());
            let trace = serde_json::json!({
                "tick": self.tick.raw(), "actor":actor.raw(), "target":target.raw(), "kind":format!("{toy_kind:?}"),
                "actor_at":agent_pos, "target_at":toy_pos, "grip_at":grip,
                "distance_m":distance(agent_pos,toy_pos), "limit_m":EAT_RADIUS,
                "effector":effector, "actor_live":actor_is_live, "consumed":toy_consumed,
                "active_holder":toy_carried_by.map(|id|id.raw()), "player_holds":self.player_held_object()==Some(target),
                "reachable":reachable, "contact_clear":self.solid_segment_clear(agent_pos,toy_pos),
                "pickup":pickup, "grip_reachable":self.physical_contact_reachable(agent_pos,grip),
                "object_grip_path_clear": self.solid_segment_clear(toy_pos,grip),
                "valid_grasp":pickup.then(||self.grasp_target_is_reachable(actor,agent_id,target)),
                "held":held.iter().map(|id|id.raw()).collect::<Vec<_>>(), "previous_placeable":swap,
            });
            eprintln!("QUALIA_PLAY_CONTACT {trace}");
        }
        // Reaching out to play with a live hazard still incurs ordinary contact pain.
        if toy_kind == WorldObjectKind::Hazard && !toy_consumed && reachable && actor_is_live {
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
                OutcomeProfile::hazard(toy_hazard_pain),
                vec![target],
            );
        }
        // The existing activation motor pushes a peer or operates a fixed toy
        // directly in one action, without requiring a redundant drop tick.
        if let Some(peer) = toy_organism {
            let actor = command.organism_id;
            if !effector
                || !actor_is_live
                || command.intensity.raw() <= 0.0
                || actor == peer
                || toy_consumed
                || self.player_held_object() == Some(target)
                || !reachable
                || [actor, peer]
                    .iter()
                    .any(|id| self.organism_registry.get(*id).is_none_or(|r| !r.lifecycle().is_alive()))
            {
                return self.invalid_target(command, Some(target));
            }
            let attempted = self.peer_pushes.get(&actor.raw()).is_some_and(|p| p.target == peer && p.attempted);
            let mut profile = OutcomeProfile::grab();
            profile.body_event.social_contact = peer_touch_dose(true);
            let result = self.finish_action(
                command,
                true,
                None,
                physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
                profile,
                vec![target],
            )?;
            self.peer_pushes.insert(actor.raw(), PeerPush { target: peer, tick: self.tick, attempted });
            return Ok(result);
        }
        if !effector
            || !actor_is_live
            || toy_consumed
            || !matches!(toy_kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy)
            || self.player_held_object() == Some(target)
            || toy_carried_by.is_some_and(|id| id != command.organism_id)
            || !reachable
        {
            return self.missing_affordance(command, Some(target), 0.06);
        }
        // Play on a reachable unheld Ball acquires it (atomically placing any
        // previous hold) and plays immediately on first pickup.
        if toy_kind == WorldObjectKind::Ball && toy_carried_by != Some(command.organism_id) {
            if !self.grasp_target_is_reachable(command.organism_id, agent_id, target) {
                return self.missing_affordance(command, Some(target), 0.06);
            }
            let mut held_iter = self
                .objects
                .values()
                .filter(|object| !object.consumed && object.carried_by == Some(command.organism_id));
            let first_held = held_iter.next().map(|object| object.id);
            if held_iter.next().is_some() {
                return self.missing_affordance(command, Some(target), 0.06);
            }
            let placement = if let Some(held) = first_held {
                let Some(position) = self.hand_placement(command.organism_id, held, Some(target)) else {
                    return self.missing_affordance(command, Some(target), 0.06);
                };
                Some((held, position))
            } else {
                None
            };
            return self.commit_hand_transition_with_play(
                command,
                agent_id,
                target,
                placement,
                true,
                command.intensity.raw(),
                true,
            );
        }
        // A voluntary physical activation. Stimulation is a measured event;
        // the inherited emitter/receptor/value circuit determines its effect.
        let mut profile = OutcomeProfile::grab();
        profile.body_event.play_stimulation = command.intensity.raw();
        let result = self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
            profile,
            vec![target],
        )?;
        if toy_kind == WorldObjectKind::ActivityToy {
            self.last_chime_strike = Some((self.tick, target));
            if let Some(care) = self
                .island_life
                .as_mut()
                .and_then(|life| life.dressing.as_mut())
                .and_then(|dressing| dressing.care.get_mut(&target.raw()))
            {
                care.struck_at = Some(self.tick);
            }
        }
        Ok(result)
    }
    fn grasp_target_is_reachable(
        &self,
        organism_id: OrganismId,
        agent_id: WorldEntityId,
        target: WorldEntityId,
    ) -> bool {
        let Some(agent) = self.objects.get(&agent_id.raw()) else {
            return false;
        };
        let agent_position = agent.position;
        let agent_is_live = !agent.consumed
            && self.organism_registry.get(organism_id).is_none_or(|record| record.lifecycle().is_alive());
        let Some(object) = self.objects.get(&target.raw()) else {
            return false;
        };
        let target_position = object.position;
        let target_kind = object.kind;
        let target_organism = object.organism_id;
        let target_carried_by = object.carried_by;
        let target_consumed = object.consumed;
        let has_manipulation_effector = self
            .organism_registry
            .get(organism_id)
            .is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0);
        let target_is_live = !target_consumed
            && target_organism.is_none_or(|organism_id| {
                self.organism_registry.get(organism_id).is_none_or(|record| record.lifecycle().is_alive())
            });
        let already_held = target_carried_by == Some(organism_id);
        let target_is_mobile = already_held
            || (matches!(target_kind, WorldObjectKind::Food | WorldObjectKind::Token | WorldObjectKind::Ball)
                && self.island_care(target).is_none_or(|care| care.kind.portable()));
        let target_is_self = target == agent_id || target_organism == Some(organism_id);
        let owned_by_other = target_carried_by.is_some_and(|owner| owner != organism_id);
        let grip = self.carry_grip(agent.position, agent.body_yaw);
        let within_reach = self.physical_contact_reachable(agent_position, target_position)
            && (already_held
                || (self.physical_contact_reachable(agent_position, grip)
                    && self.solid_segment_clear(target_position, grip)));
        agent_is_live
            && has_manipulation_effector
            && target_is_live
            && target_is_mobile
            && !target_is_self
            && !owned_by_other
            && self.island_dressing_state().is_none_or(|s| s.editing_ball != Some(target))
            && self.player_held_object() != Some(target)
            && within_reach
    }

    /// Read-only world admission for acquiring a currently unheld object.
    pub fn can_acquire_with_grab(&self, organism: OrganismId, target: WorldEntityId) -> bool {
        self.entity(target).is_some_and(|o| o.carried_by.is_none())
            && self.agent_entity_id(organism).is_ok_and(|body| self.grab_target_is_legal(organism, body, target))
    }
    fn grab_target_is_legal(&self, organism_id: OrganismId, agent_id: WorldEntityId, target: WorldEntityId) -> bool {
        self.grasp_target_is_reachable(organism_id, agent_id, target)
            // Corrupt extra possession must not prevent detaching this exact
            // legacy hold. Capacity constrains acquisition, not release.
            && (self.objects[&target.raw()].carried_by == Some(organism_id)
                || self.activity_grip_available(organism_id, target))
    }

    /// Read-only eligibility for opt-in offline safe-food supervision. This
    /// authorizes a real Eat bite/meal opportunity (including single-step
    /// acquire-and-first-bite on loose reachable food), never free consumption.
    /// Perception and production decoder masks must still ground the label.
    pub fn safe_food_eat_is_available(&self, organism_id: OrganismId, target: WorldEntityId) -> bool {
        let Some(food) = self.objects.get(&target.raw()) else {
            return false;
        };
        let Ok(agent) = self.agent_entity_id(organism_id) else {
            return false;
        };
        let Some(record) = self.organism_registry.get(organism_id) else {
            return false;
        };
        food.kind == WorldObjectKind::Food
            && !food.consumed
            && food.nutrition.is_finite()
            && food.nutrition > 0.0
            && food.hazard_pain == 0.0
            && self.player_held_object() != Some(target)
            && record.lifecycle().is_alive()
            && record.embodiment().effector_gain(EffectorCapability::Ingestion) > 0.0
            && self.grasp_target_is_reachable(organism_id, agent, target)
            && self.activity_grip_available(organism_id, target)
            && food.carried_by.is_none_or(|owner| owner == organism_id)
    }
    fn eat_can_pick_up(&self, organism_id: OrganismId, target: WorldEntityId) -> bool {
        let Some(food) = self.objects.get(&target.raw()) else {
            return false;
        };
        let Ok(agent_id) = self.agent_entity_id(organism_id) else {
            return false;
        };
        food.kind == WorldObjectKind::Food
            && food.carried_by.is_none()
            && self.player_held_object() != Some(target)
            && self.grasp_target_is_reachable(organism_id, agent_id, target)
            && self.activity_grip_available(organism_id, target)
    }
    fn execute_grab(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
    ) -> ContractResult<HeadlessActionResult> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        let target_carried_by = self.objects[&target.raw()].carried_by;
        let previous_position = self.objects[&target.raw()].position;
        if !self.grab_target_is_legal(command.organism_id, agent_id, target) {
            let hazard_touch = (target_carried_by != Some(command.organism_id))
                .then(|| {
                    let agent = self.objects.get(&agent_id.raw())?;
                    let object = self.objects.get(&target.raw())?;
                    let agent_is_live = !agent.consumed
                        && self
                            .organism_registry
                            .get(command.organism_id)
                            .is_none_or(|record| record.lifecycle().is_alive());
                    let has_manipulation_effector = self
                        .organism_registry
                        .get(command.organism_id)
                        .is_none_or(|r| r.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0);
                    (agent_is_live
                        && has_manipulation_effector
                        && object.kind == WorldObjectKind::Hazard
                        && !object.consumed
                        && self.player_held_object() != Some(target)
                        && self.physical_contact_reachable(agent.position, object.position))
                    .then_some(object.hazard_pain)
                })
                .flatten();
            let (contact, profile, touched) = if let Some(pain) = hazard_touch {
                (PhysicalContactKind::Touch, OutcomeProfile::hazard(pain), vec![target])
            } else {
                (PhysicalContactKind::None, OutcomeProfile::missing_affordance(), Vec::new())
            };
            return self.finish_action(
                command,
                false,
                Some(ReferenceActionFailure::MissingAffordance),
                physical(contact, Some(target), Vec3f::ZERO, 0.06)?,
                profile,
                touched,
            );
        }
        if target_carried_by != Some(command.organism_id) {
            let held = self
                .objects
                .values()
                .find(|object| !object.consumed && object.carried_by == Some(command.organism_id))
                .map(|object| object.id);
            let placement = if let Some(held) = held {
                let Some(position) = self.hand_placement(command.organism_id, held, Some(target)) else {
                    return self.missing_affordance(command, Some(target), 0.06);
                };
                Some((held, position))
            } else {
                None
            };
            return self.commit_hand_transition(command, agent_id, target, placement, true);
        }
        let Some(position) = self.hand_placement(command.organism_id, target, None) else {
            return self.missing_affordance(command, Some(target), 0.06);
        };
        position.validate()?;
        // Construct the receipt before detaching so a contract error preserves the hold.
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Touch, Some(target), Vec3f::ZERO, 0.06)?,
            OutcomeProfile::grab(),
            vec![target],
        )?;
        self.toy_rolls.remove(&target.raw());
        let object = self.objects.get_mut(&target.raw()).expect("validated held target exists");
        object.grounded_physical.velocity = subtract(position, previous_position);
        object.position = position;
        object.carried_by = None;
        object.activity_hold = false;
        result.grip_transfers.push(GripTransfer {
            object: target,
            previous_owner: target_carried_by,
            new_owner: None,
            previous_position,
            new_position: position,
            kind: GripTransferKind::Released,
        });
        Ok(result)
    }
    fn emit_vocalization_token(&mut self, organism_id: OrganismId) -> ContractResult<WorldEntityId> {
        let position = self.agent_for(organism_id)?.position;
        let label = format!("voice-token-{}", organism_id.raw());
        let token_id = VOCAL_TOKEN_ID_BASE.saturating_add((organism_id.raw() % 10_000) as u32);
        if let Some(existing) = self.labels.get(&label).copied() {
            if let Some(object) = self.objects.get_mut(&existing.raw()) {
                object.position = position;
                object.token_id = Some(token_id);
                object.consumed = false;
            }
            return Ok(existing);
        }
        self.insert_object(SpawnSpec {
            label: &label,
            kind: WorldObjectKind::Token,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: Some(token_id),
            social_affinity: 0.0,
            teacher_channel: None,
        })
    }
    fn execute_eat(&mut self, command: ActionCommand) -> ContractResult<HeadlessActionResult> {
        let target = match self.require_target(&command) {
            Ok(target) => target,
            Err(_) => return self.invalid_target(command, command.target_entity),
        };
        let Some(target_position) = self.objects.get(&target.raw()).map(|object| object.position) else {
            return self.invalid_target(command, Some(target));
        };
        let agent = self.agent_for(command.organism_id)?;
        if !self.physical_contact_reachable(agent.position, target_position) {
            return self.missing_affordance(command, Some(target), 0.04);
        }
        let agent_id = self.agent_entity_id(command.organism_id)?;
        if self.objects[&target.raw()].kind == WorldObjectKind::Food {
            return self.execute_eat_food(command, agent_id, target);
        }
        // Non-food attempts retain their ordinary reachable contact and hazard
        // consequences, without acquiring or releasing any possession.
        let Some(object) = self.objects.get(&target.raw()) else {
            return self.invalid_target(command, Some(target));
        };
        let consumed = object.consumed;
        let kind = object.kind;
        let hazard_pain = object.hazard_pain;
        let touched = (!consumed).then_some(target).into_iter().collect();
        let profile = if kind == WorldObjectKind::Hazard && !consumed {
            OutcomeProfile::hazard(hazard_pain)
        } else {
            OutcomeProfile::missing_affordance()
        };
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::MissingAffordance),
            physical(
                if consumed { PhysicalContactKind::None } else { PhysicalContactKind::Touch },
                Some(target),
                Vec3f::ZERO,
                0.04,
            )?,
            profile,
            touched,
        )
    }
    fn execute_move_with_interval(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
        intent: MoveIntent,
        translation: Option<&mut awake_translation::AwakeTranslationState>,
    ) -> ContractResult<HeadlessActionResult> {
        self.execute_move_with_interval_cached(command, agent_id, intent, translation, None)
    }
    fn execute_move_with_interval_cached(
        &mut self,
        command: ActionCommand,
        agent_id: WorldEntityId,
        intent: MoveIntent,
        mut translation: Option<&mut awake_translation::AwakeTranslationState>,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> ContractResult<HeadlessActionResult> {
        if self.player_held_object() == Some(agent_id) || self.led_creature() == Some(agent_id) {
            return self.blocked_local_move_with_effort(command, None, 0.0);
        }
        let start = self.objects.get(&agent_id.raw()).expect("agent exists").position;
        if command.target_entity.is_some_and(|target| !self.objects.contains_key(&target.raw())) {
            return self.invalid_target(command, command.target_entity);
        }
        let time_metric = if self.terrain.is_some() {
            awake_translation::TranslationTimeMetric::GroundPlane
        } else {
            awake_translation::TranslationTimeMetric::Spatial
        };
        let mut observed_goal = None;
        let max_step = MOVE_STEP * command.intensity.raw();
        let mut planned_time = awake_translation::PlannedTranslationTime::full(max_step);
        let step_toward_metric = |from, to, step| {
            if self.terrain.is_some() {
                step_toward_planar(from, to, step)
            } else {
                step_toward(from, to, step)
            }
        };
        let step_away_metric = |from, to, step| {
            if self.terrain.is_some() {
                step_away_planar(from, to, step)
            } else {
                step_away(from, to, step)
            }
        };
        let destination = match intent {
            MoveIntent::Forward => {
                let yaw = self.objects.get(&agent_id.raw()).expect("agent exists").body_yaw;
                Some(add(start, Vec3f::new(yaw.cos() * max_step, 0.0, yaw.sin() * max_step)))
            }
            MoveIntent::Absolute if command.target_position.is_some() => command.target_position.map(|target| {
                planned_time =
                    awake_translation::PlannedTranslationTime::toward(subtract(target, start), max_step, time_metric);
                step_toward_metric(start, target, max_step)
            }),
            MoveIntent::Absolute | MoveIntent::Approach => {
                let Some(target) = command.target_entity else {
                    return self.invalid_target(command, None);
                };
                if let Some(relative) = self.visible_motion_target_cached(command.organism_id, target, motor_cache)? {
                    observed_goal = Some((target, relative));
                    planned_time = awake_translation::PlannedTranslationTime::toward(relative, max_step, time_metric);
                    Some(step_toward_metric(start, add(start, relative), max_step))
                } else if let Some(remembered) = command.target_position {
                    // A creature-supplied remembered point permits a straight
                    // movement only. It cannot authorize a local detour.
                    planned_time = awake_translation::PlannedTranslationTime::toward(
                        subtract(remembered, start),
                        max_step,
                        time_metric,
                    );
                    Some(step_toward_metric(start, remembered, max_step))
                } else {
                    return self.blocked_local_move_with_effort(command, None, command.intensity.raw());
                }
            }
            MoveIntent::Flee => {
                let observed = match command.target_entity {
                    Some(target) => self.visible_motion_target_cached(command.organism_id, target, motor_cache)?,
                    None => None,
                };
                observed
                    .map(|relative| add(start, relative))
                    .or(command.target_position)
                    .map(|target| step_away_metric(start, target, max_step))
            }
        };
        let Some(mut destination) = destination else {
            return self.invalid_target(command, command.target_entity);
        };
        destination.validate()?;
        let mut detour = false;
        if let Some((target, relative)) = observed_goal {
            let Some((selected, diverted)) = self.steer_visible_step_cached(
                command.organism_id,
                target,
                relative,
                destination,
                max_step,
                planned_time.duration,
                motor_cache,
            )?
            else {
                return self.blocked_local_move_with_effort(
                    command,
                    None,
                    max_step / MOVE_STEP * planned_time.duration,
                );
            };
            destination = selected;
            detour = diverted;
        }
        // Select a local bearing before imposing the actuator limit. Keep exact
        // aligned endpoints (including short arrivals and perpendicular escapes).
        let initial_yaw = self.objects[&agent_id.raw()].body_yaw;
        let delta = subtract(destination, start);
        let planar = delta.x.hypot(delta.z);
        // A chosen retreat can start with a backward step while still in contact.
        let recoil = intent == MoveIntent::Flee
            && command
                .target_entity
                .and_then(|id| self.objects.get(&id.raw()))
                .is_some_and(|object| !object.consumed && distance(start, object.position) <= object.radius);
        let error = if recoil || matches!(intent, MoveIntent::Forward) || planar <= f32::EPSILON {
            0.0
        } else {
            signed_turn(initial_yaw, delta.z.atan2(delta.x))
        };
        let taper = ((90.0 - error.to_degrees().abs()) / 60.0).clamp(0.0, 1.0);
        let turn = error.clamp(-BODY_TURN_STEP, BODY_TURN_STEP);
        let yaw = if turn == 0. { initial_yaw } else { signed_turn(0., initial_yaw + turn) };
        let step_scale = if intent == MoveIntent::Flee && !recoil && planar > f32::EPSILON {
            taper.max(FLEE_RETREAT_MIN_SCALE)
        } else {
            taper
        };
        let max_step = max_step * step_scale;
        if intent == MoveIntent::Flee && !recoil && planar > f32::EPSILON {
            planned_time = awake_translation::PlannedTranslationTime::full(max_step);
            if step_scale != 1.0 {
                let travel = max_step * planned_time.duration;
                destination = if self.terrain.is_some() {
                    add(start, Vec3f::new(delta.x / planar * travel, 0.0, delta.z / planar * travel))
                } else {
                    let len3 = distance(Vec3f::ZERO, delta);
                    add(start, scale(delta, travel / len3))
                };
            }
        } else if turn != error {
            let toward = match intent {
                MoveIntent::Approach | MoveIntent::Absolute => {
                    observed_goal.map(|(_, v)| v).or_else(|| command.target_position.map(|v| subtract(v, start)))
                }
                _ => None,
            };
            planned_time = toward.map_or_else(
                || awake_translation::PlannedTranslationTime::full(max_step),
                |relative| awake_translation::PlannedTranslationTime::toward(relative, max_step, time_metric),
            );
            let ratio = if self.terrain.is_some() { 1.0 } else { planar / distance(Vec3f::ZERO, delta) };
            let travel = max_step * planned_time.duration;
            let horizontal = travel * ratio;
            destination = add(
                start,
                Vec3f::new(
                    yaw.cos() * horizontal,
                    if self.terrain.is_some() { 0.0 } else { travel * delta.y / distance(Vec3f::ZERO, delta) },
                    yaw.sin() * horizontal,
                ),
            );
        }
        if let Some(state) = translation.as_deref_mut() {
            state.set_planned_time(planned_time, max_step);
        }
        let blocked_effort = max_step / MOVE_STEP * planned_time.duration;
        let can_pivot = turn != 0.0 && (destination == start || turn != error);
        let resolved_destination = if turn != 0.0 && destination == start {
            Err(None)
        } else if let Some(bounded) =
            self.bounded_translation_endpoint(start, destination, max_step, planned_time.duration)
        {
            let grounded = match self.terrain.as_ref() {
                Some(terrain) => terrain.resolve_move(start, bounded),
                None => Some(bounded),
            };
            if let Some(grounded) = grounded {
                if let Some(bounded) =
                    self.bounded_translation_endpoint(start, grounded, max_step, planned_time.duration)
                {
                    if let Some(blocker) = self.first_motion_blocker_cached(start, bounded, motor_cache) {
                        Err(Some(blocker))
                    } else if !self.carried_pose_reachable_cached(command.organism_id, bounded, yaw, motor_cache) {
                        Err(None)
                    } else {
                        Ok(bounded)
                    }
                } else {
                    Err(None)
                }
            } else {
                Err(None)
            }
        } else {
            Err(None)
        };
        let mut destination = match resolved_destination {
            Ok(valid_destination) => valid_destination,
            Err(blocker) => {
                // If the intended direction needs more than one turn step and our
                // clamped step is blocked (or tapered to zero), plant the feet and turn.
                if can_pivot {
                    let turn_effort = (turn.abs() / BODY_TURN_STEP).clamp(0.0, 1.0);
                    if !self.carried_pose_reachable_cached(command.organism_id, start, yaw, motor_cache) {
                        return self.finish_action(
                            command,
                            false,
                            Some(ReferenceActionFailure::Blocked),
                            physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.01 * turn_effort)?,
                            OutcomeProfile::blocked_turn(turn_effort),
                            Vec::new(),
                        );
                    }
                    if let Some(state) = translation.as_deref_mut() {
                        state.set_planned_time(awake_translation::PlannedTranslationTime::full(0.), 0.);
                    }
                    self.objects.get_mut(&agent_id.raw()).unwrap().body_yaw = yaw;
                    self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
                    self.commit_local_steering(command.organism_id, observed_goal, Vec3f::ZERO, detour)?;
                    return self.finish_action(
                        command,
                        true,
                        None,
                        physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.01 * turn_effort)?,
                        OutcomeProfile::look_with_effort(turn_effort),
                        Vec::new(),
                    );
                }
                return self.blocked_local_move_with_effort(command, blocker, blocked_effort);
            }
        };
        let contact_plan = match translation.as_ref() {
            Some(state) => state.swept_contact_plan(self, &command, agent_id, start, destination)?,
            None => None,
        };
        if let Some(plan) = &contact_plan {
            // From this point onward, even a fail-closed terrain/carry return
            // is candidate intervention, not the ordinary selected execution.
            if let Some(state) = translation.as_deref_mut() {
                state.mark_voluntary_execution_altered();
            }
            if let Some(terrain) = &self.terrain {
                // Never place a clipped swept contact above/below the actual
                // ground. Until the path is grounded exactly, reject this
                // staged move rather than invent an intermediate surface.
                if terrain
                    .resolve_move(start, plan.position)
                    .is_none_or(|grounded| distance(grounded, plan.position) > 1e-5)
                {
                    return self.blocked_local_move_with_effort(command, None, blocked_effort);
                }
            }
            destination = plan.position;
        }
        let grounded_hazards =
            self.grounded_hazard_contacts_cached(command.organism_id, start, destination, motor_cache)?;
        let mut touched = Vec::new();
        let non_hazard_hit = |object: &WorldObject| -> bool {
            object.id != agent_id
                && !object.consumed
                && object.kind != WorldObjectKind::Hazard
                && (object.position.x - destination.x).abs() <= object.radius
                && (object.position.z - destination.z).abs() <= object.radius
                && (object.position.y - destination.y).abs() <= object.radius
                && distance(object.position, destination) <= object.radius
        };
        let used_motor_cache = motor_cache.is_some_and(|cache| {
            if self.objects.len() != cache.initial_object_count || !cache.max_static_object_radius.is_finite() {
                return false;
            }
            let pad = cache.max_static_object_radius + 1e-3;
            let min = Vec3f::new(destination.x - pad, destination.y - pad, destination.z - pad);
            let max = Vec3f::new(destination.x + pad, destination.y + pad, destination.z + pad);
            if !cache.static_object_cells.for_each_in_aabb(min, max, 125, |id| {
                if let Some(object) = self.objects.get(id).filter(|o| non_hazard_hit(o)) {
                    touched.push(object.id);
                }
            }) {
                return false;
            }
            for id in &cache.dynamic_object_ids {
                if let Some(object) = self.objects.get(id).filter(|o| non_hazard_hit(o)) {
                    touched.push(object.id);
                }
            }
            if let Some(contacts) = &grounded_hazards {
                for &id in contacts {
                    if id != agent_id
                        && self.objects.get(&id.raw()).is_some_and(|o| !o.consumed && o.kind == WorldObjectKind::Hazard)
                    {
                        touched.push(id);
                    }
                }
            } else {
                for id in &cache.hazards {
                    if let Some(object) = self.objects.get(id) {
                        if object.id != agent_id
                            && !object.consumed
                            && object.kind == WorldObjectKind::Hazard
                            && (distance(object.position, destination) <= object.radius
                                || distance(
                                    object.position,
                                    closest_point_on_segment(object.position, start, destination),
                                ) <= object.radius)
                        {
                            touched.push(object.id);
                        }
                    }
                }
            }
            touched.sort_unstable_by_key(|id| id.raw());
            touched.dedup();
            true
        });
        if !used_motor_cache {
            touched.clear();
            for (&id, object) in &self.objects {
                if id == agent_id.raw() || object.consumed {
                    continue;
                }
                let hit = if object.kind == WorldObjectKind::Hazard {
                    match &grounded_hazards {
                        Some(contacts) => contacts.contains(&object.id),
                        None => {
                            distance(object.position, destination) <= object.radius
                                || distance(
                                    object.position,
                                    closest_point_on_segment(object.position, start, destination),
                                ) <= object.radius
                        }
                    }
                } else {
                    non_hazard_hit(object)
                };
                if hit {
                    touched.push(WorldEntityId(id));
                }
            }
        }
        if let Some(plan) = &contact_plan {
            for id in &plan.sources {
                if !touched.contains(id) {
                    touched.push(*id);
                }
            }
            touched.sort_unstable_by_key(|id| id.raw());
        }
        // Prefer endpoint contacts, matching body-contact proximity. Keep the
        // nearest swept-only contact as a fallback and entity-ID ties stable.
        let hazard = touched
            .iter()
            .filter_map(|id| {
                self.objects.get(&id.raw()).filter(|object| object.kind == WorldObjectKind::Hazard).map(|object| {
                    let separation = distance(object.position, destination);
                    let endpoint_contact = separation <= object.radius;
                    (*id, object.hazard_pain, !endpoint_contact, separation)
                })
            })
            .min_by(|left, right| {
                left.2
                    .cmp(&right.2)
                    .then_with(|| left.3.total_cmp(&right.3))
                    .then_with(|| left.0.raw().cmp(&right.0.raw()))
            })
            .map(|(id, pain, _, _)| (id, pain));
        let displacement = subtract(destination, start);
        if contact_plan.is_some()
            && !self.carried_pose_reachable_cached(command.organism_id, destination, yaw, motor_cache)
        {
            return self.blocked_local_move_with_effort(command, None, blocked_effort);
        }
        if let Some(agent) = self.objects.get_mut(&agent_id.raw()) {
            agent.position = destination;
            agent.body_yaw = yaw;
        }
        self.sync_carried_pose_cached(command.organism_id, motor_cache)?;
        self.commit_local_steering(command.organism_id, observed_goal, displacement, detour)?;
        if let Some(dressing) = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()) {
            dressing.tread(start, destination, self.tick.raw());
        }
        let zone_hazard = self.ecology.zone_at(destination).map_or(0.0, |zone| zone.hazard_pressure);
        let agent_contact = touched
            .iter()
            .find(|id| self.objects.get(&id.raw()).is_some_and(|object| object.kind == WorldObjectKind::Agent));
        let (profile, contact, target) = if let Some((hazard_id, pain)) = hazard {
            (OutcomeProfile::hazard(pain), PhysicalContactKind::Collision, Some(hazard_id))
        } else if zone_hazard > 0.0 {
            (OutcomeProfile::hazard(zone_hazard), PhysicalContactKind::Moved, command.target_entity)
        } else if matches!(intent, MoveIntent::Absolute) && agent_contact.is_some() {
            (OutcomeProfile::movement(), PhysicalContactKind::Collision, agent_contact.copied())
        } else {
            (OutcomeProfile::movement(), PhysicalContactKind::Moved, command.target_entity)
        };
        // Peer exposure is measured once at the biology boundary, independently
        // of static affinity and how many motor channels report the same touch.
        // The swept-contact path allocates the elapsed fraction separately.
        let effort = max_step / MOVE_STEP * if contact_plan.is_some() { 1.0 } else { planned_time.duration };
        let mut profile = profile;
        profile.energy *= effort;
        profile.body_event.energy *= effort;
        profile.homeostatic_delta.drives.brain_atp *= effort;
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(contact, target, displacement, 0.08 * effort)?,
            profile,
            touched,
        )?;
        if let (Some(state), Some(plan)) = (translation, contact_plan) {
            state.finish_swept_contact(self, &command, agent_id, &mut result, plan)?;
        }
        Ok(result)
    }
    fn finish_action(
        &mut self,
        command: ActionCommand,
        succeeded: bool,
        failure: Option<ReferenceActionFailure>,
        physical: PhysicalActionOutcome,
        profile: OutcomeProfile,
        touched_entities: Vec<WorldEntityId>,
    ) -> ContractResult<HeadlessActionResult> {
        let execution = if succeeded {
            ReferenceActionExecution::succeeded(physical)?
        } else {
            ReferenceActionExecution::failed(failure.unwrap_or(ReferenceActionFailure::ActionRejected), physical)?
        };
        let mut observation = ReferenceOutcomeObservation::new(
            succeeded,
            profile.homeostatic_delta,
            SignedValence::ZERO,
            NormalizedScalar::new(profile.frustration)?,
            NormalizedScalar::new(profile.pain)?,
            SignedValence::new(profile.energy)?,
            NormalizedScalar::new(profile.prediction_error)?,
        )?;
        observation.contradiction_observed = profile.contradiction || !succeeded;
        let result = HeadlessActionResult {
            command,
            phase: if succeeded { ActionPhase::Completed } else { ActionPhase::Attempt },
            execution,
            observation,
            body_event: profile.body_event,
            touched_entities,
            grip_transfers: Vec::new(),
            emitted_utterance: None,
            eat_failure: None,
        };
        self.commit_current_interval_velocity(command.organism_id, physical.displacement)?;
        Ok(result)
    }
    fn require_target(&self, command: &ActionCommand) -> ContractResult<WorldEntityId> {
        let Some(target) = command.target_entity else {
            return Err(ContractError::InvalidId);
        };
        if self.objects.contains_key(&target.raw()) {
            Ok(target)
        } else {
            Err(ContractError::InvalidId)
        }
    }
    fn invalid_target(
        &mut self,
        command: ActionCommand,
        target: Option<WorldEntityId>,
    ) -> ContractResult<HeadlessActionResult> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::ActionRejected),
            physical(PhysicalContactKind::None, target, Vec3f::ZERO, 0.03)?,
            OutcomeProfile::invalid_target(),
            Vec::new(),
        )
    }
    fn missing_affordance(
        &mut self,
        command: ActionCommand,
        target: Option<WorldEntityId>,
        energy_cost: f32,
    ) -> ContractResult<HeadlessActionResult> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::MissingAffordance),
            physical(PhysicalContactKind::None, target, Vec3f::ZERO, energy_cost)?,
            OutcomeProfile::missing_affordance(),
            Vec::new(),
        )
    }
    fn commit_current_interval_velocity(&mut self, organism_id: OrganismId, displacement: Vec3f) -> ContractResult<()> {
        let agent_id = self.agent_entity_id(organism_id)?;
        self.objects.get_mut(&agent_id.raw()).ok_or(ContractError::InvalidId)?.grounded_physical.velocity =
            displacement;
        // Single-action and joint boundaries then commit actual held-object
        // displacement. Clear stale motion even for direct neural vocalization.
        for object in self.objects.values_mut() {
            if object.carried_by == Some(organism_id) {
                object.grounded_physical.velocity = Vec3f::ZERO;
            }
        }
        Ok(())
    }
    fn agent_entity_id(&self, organism_id: OrganismId) -> ContractResult<WorldEntityId> {
        self.objects
            .iter()
            .find_map(|(id, object)| (object.organism_id == Some(organism_id)).then_some(WorldEntityId(*id)))
            .ok_or(ContractError::InvalidId)
    }
    fn agent_for(&self, organism_id: OrganismId) -> ContractResult<&WorldObject> {
        let id = self.agent_entity_id(organism_id)?;
        self.objects.get(&id.raw()).ok_or(ContractError::InvalidId)
    }
    fn indexed_agent_for(
        &self,
        organism_id: OrganismId,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<&WorldObject> {
        self.validate_perception_batch_index(index)?;
        let entity = index.organism_entities.get(&organism_id.raw()).ok_or(ContractError::InvalidId)?;
        self.objects.get(entity).ok_or(ContractError::InvalidId)
    }
    fn validate_perception_batch_index(&self, index: &HeadlessPerceptionBatchIndex) -> ContractResult<()> {
        if index.world_seed != self.seed || index.world_tick != self.tick || index.object_count != self.objects.len() {
            return Err(ContractError::InvalidPerceptionFrame);
        }
        Ok(())
    }
    fn indexed_nearby_objects<'a>(
        &'a self,
        observer: &WorldObject,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<Vec<&'a WorldObject>> {
        self.validate_perception_batch_index(index)?;
        let (cell_x, cell_y, cell_z) = perception_cell(observer.position);
        let mut nearby = Vec::new();
        for x in cell_x.saturating_sub(1)..=cell_x.saturating_add(1) {
            for y in cell_y.saturating_sub(1)..=cell_y.saturating_add(1) {
                for z in cell_z.saturating_sub(1)..=cell_z.saturating_add(1) {
                    if let Some(ids) = index.cells.get(&(x, y, z)) {
                        for id in ids {
                            nearby.push(self.objects.get(id).ok_or(ContractError::InvalidPerceptionFrame)?);
                        }
                    }
                }
            }
        }
        Ok(nearby)
    }

    /// Complete physical odor/contact candidates from this immutable batch.
    /// None selects the canonical full scan when the query is unsafe or costly.
    fn indexed_nonvisual_objects<'a>(
        &'a self,
        observer: &WorldObject,
        index: &HeadlessPerceptionBatchIndex,
    ) -> ContractResult<Option<Vec<&'a WorldObject>>> {
        self.validate_perception_batch_index(index)?;
        if index.object_count <= NONVISUAL_SMALL_WORLD_OBJECTS || index.nonvisual_requires_full_scan {
            return Ok(None);
        }
        let candidate_limit = index.object_count.div_ceil(NONVISUAL_CANDIDATE_DENSITY_DIVISOR);
        // The observer cell is inside any successful query bounds: the
        // bounds include its center with at least HEADLESS_CONTACT_RADIUS.
        // A dense own cell therefore proves the unchanged occupancy fallback
        // before trigonometry, bounds construction, or empty-cell probes.
        if index.cells.get(&perception_cell(observer.position)).is_some_and(|cell| cell.len() >= candidate_limit) {
            return Ok(None);
        }
        let yaw = observer.body_yaw + observer.head_yaw;
        let lateral = Vec3f::new(-yaw.sin() * 0.25, 0.0, yaw.cos() * 0.25);
        let samples = [add(observer.position, lateral), subtract(observer.position, lateral)];
        let Some(NonvisualCellBounds { minimum, maximum, cell_count }) =
            nonvisual_cell_bounds(observer.position, samples, index.max_contact_radius)
        else {
            return Ok(None);
        };
        // Avoid probing more empty cells than the canonical scan has objects.
        if cell_count > MAX_NONVISUAL_QUERY_CELLS || cell_count > index.object_count as u64 {
            return Ok(None);
        }
        let mut ids = Vec::new();
        for x in minimum.0..=maximum.0 {
            for y in minimum.1..=maximum.1 {
                for z in minimum.2..=maximum.2 {
                    if let Some(cell) = index.cells.get(&(x, y, z)) {
                        // Check occupancy before copying IDs, sorting, or resolving
                        // objects. Self/consumed IDs conservatively count too.
                        if cell.len() >= candidate_limit.saturating_sub(ids.len()) {
                            return Ok(None);
                        }
                        ids.extend_from_slice(cell);
                    }
                }
            }
        }
        // Restored carried poses need not be near their owner. Possession is
        // physical contact even when no smell/radius bound reaches the center.
        if let Some(carried) = observer.organism_id.and_then(|owner| index.carried_entities.get(&owner.raw())) {
            // Duplicate spatial/ownership IDs may select an earlier safe scan.
            if carried.len() >= candidate_limit.saturating_sub(ids.len()) {
                return Ok(None);
            }
            ids.extend_from_slice(carried);
        }
        // Match the canonical BTreeMap order before floating-point addition.
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .map(|id| self.objects.get(&id).ok_or(ContractError::InvalidPerceptionFrame))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }
    fn visible_entities_from_objects<'a>(
        observer: &WorldObject,
        objects: impl Iterator<Item = &'a WorldObject>,
    ) -> Vec<VisibleWorldEntity> {
        let mut visible = objects
            .filter(|object| object.id != observer.id && !object.consumed)
            .filter_map(|object| {
                let distance = distance(observer.position, object.position);
                (distance <= HEADLESS_VISION_RADIUS).then_some(VisibleWorldEntity {
                    id: object.id,
                    kind: object.kind,
                    relative_position: subtract(object.position, observer.position),
                    distance,
                    affordances: object.affordances(),
                })
            })
            .collect::<Vec<_>>();
        visible.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.id.raw().cmp(&b.id.raw())));
        visible.truncate(MAX_VISIBLE_ENTITIES);
        visible
    }

    /// Terrain owns the declared locomotion limits; worlds without a heightfield
    /// use the same default body envelope.
    fn body_tactile_contact_radius(&self, object: &WorldObject) -> f32 {
        match object.kind {
            // Painful hazards match `consider_hazard`'s exact damage surface so
            // stepping clear immediately ends body tactile contact.
            WorldObjectKind::Hazard if object.hazard_pain > 0.0 => object.radius,
            // Solid obstacles keep the whisker/bumper reach (`HEADLESS_CONTACT_RADIUS`)
            // because swept-sphere collision stops bodies just outside `radius + body_radius`,
            // so body touch must still feel walls pressed directly ahead.
            _ => object.radius.max(HEADLESS_CONTACT_RADIUS),
        }
    }
    fn visible_slot_contact_radius(&self, object: &WorldObject) -> f32 {
        match object.kind {
            // Painful hazards match `consider_hazard`'s exact damage surface so
            // stepping clear immediately ends visible-slot contact rather than
            // triggering phantom retreat loops.
            WorldObjectKind::Hazard if object.hazard_pain > 0.0 => object.radius,
            // Solid obstacles match real body-surface clearance so passing a
            // doorway post without colliding never triggers phantom wall grabs.
            WorldObjectKind::Obstacle => object.radius + self.locomotion_body_radius(),
            _ => object.radius.max(HEADLESS_CONTACT_RADIUS),
        }
    }
    fn locomotion_body_radius(&self) -> f32 {
        self.terrain
            .as_ref()
            .map_or(crate::LocomotionLimits::default().body_radius, |terrain| terrain.limits().body_radius)
    }
    fn first_motion_blocker(&self, start: Vec3f, end: Vec3f) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(start, end, self.locomotion_body_radius(), None)
    }
    fn first_motion_blocker_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(start, end, self.locomotion_body_radius(), motor_cache)
    }

    /// Read-only route witness under the ordinary body and terrain envelope.
    pub fn route_segment_is_clear(&self, start: Vec3f, end: Vec3f) -> bool {
        start.validate().is_ok()
            && end.validate().is_ok()
            && self.first_motion_blocker(start, end).is_none()
            && self
                .terrain
                .as_ref()
                .is_none_or(|terrain| terrain.surface().resolve_move_with(start, end, terrain.limits()) == Some(end))
    }
    fn first_motion_blocker_with_radius(&self, start: Vec3f, end: Vec3f, body_radius: f32) -> Option<WorldEntityId> {
        self.first_motion_blocker_with_radius_cached(start, end, body_radius, None)
    }
    fn first_motion_blocker_with_radius_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        body_radius: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Option<WorldEntityId> {
        let mut best: Option<(f64, WorldEntityId)> =
            self.masonry_hit_cached(start, end, body_radius, motor_cache, |a, b| {
                motion_sphere_entry(a, b, Vec3f::ZERO, 1.)
            });
        let mut consider = |object: &WorldObject| {
            if object.kind == WorldObjectKind::Obstacle && !object.consumed {
                if let Some(entry) = motion_sphere_entry(start, end, object.position, object.radius + body_radius) {
                    if best.is_none_or(|b| entry.total_cmp(&b.0).then_with(|| object.id.raw().cmp(&b.1.raw())).is_lt())
                    {
                        best = Some((entry, object.id));
                    }
                }
            }
        };
        if let Some(cache) = motor_cache {
            for object in cache.local_obstacles(start, distance(start, end) + body_radius, self) {
                consider(object);
            }
        } else {
            self.objects.values().for_each(consider);
        }
        best.map(|(_, id)| id)
    }

    /// Contact legality checks obstacle entities and terrain AABBs independently
    /// of gaze and opacity. Ground-level poses do not yet define effector height
    /// for height-field reach.
    fn physical_contact_reachable(&self, start: Vec3f, end: Vec3f) -> bool {
        self.physical_contact_reachable_cached(start, end, None)
    }
    fn physical_contact_reachable_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        distance(start, end) <= EAT_RADIUS && self.solid_segment_clear_for_cache(start, end, motor_cache)
    }
    fn solid_segment_clear(&self, start: Vec3f, end: Vec3f) -> bool {
        self.solid_segment_clear_from(start, end, None, self.objects.values())
    }
    fn solid_segment_clear_for_cache(
        &self,
        start: Vec3f,
        end: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        if let Some(cache) = motor_cache {
            let reach = distance(start, end);
            let local = cache.local_obstacles(start, reach, self);
            self.solid_segment_clear_from(start, end, None, local.into_iter())
        } else {
            self.solid_segment_clear(start, end)
        }
    }
    fn carried_segment_clear_for_cache(
        &self,
        start: Vec3f,
        end: Vec3f,
        carried_radius: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> bool {
        if !carried_radius.is_finite() || carried_radius < 0.0 {
            return false;
        }
        let length = distance(start, end);
        if !length.is_finite() {
            return false;
        }
        let obstacle_blocked = |object: &WorldObject| {
            object.kind == WorldObjectKind::Obstacle
                && !object.consumed
                && (object.blocks_segment(start, end)
                    || (carried_radius > 0.0
                        && motion_sphere_entry(start, end, object.position, object.radius + carried_radius).is_some()))
        };
        let blocked = if let Some(cache) = motor_cache {
            cache.local_obstacles(start, length + carried_radius, self).into_iter().any(obstacle_blocked)
        } else {
            self.objects.values().any(obstacle_blocked)
        };
        if blocked {
            return false;
        }
        let Some(terrain) = self.terrain.as_ref() else {
            return true;
        };
        let pad = carried_radius + 1e-4;
        let min_x = start.x.min(end.x) - pad;
        let max_x = start.x.max(end.x) + pad;
        let min_z = start.z.min(end.z) - pad;
        let max_z = start.z.max(end.z) + pad;
        let direction = if length > f32::EPSILON { scale(subtract(end, start), length.recip()) } else { Vec3f::ZERO };
        !terrain.surface().any_obstacle_in_aabb_matching(min_x, max_x, min_z, max_z, |bounds| {
            if sight_box_hit(start, direction, bounds, length).is_some() {
                return true;
            }
            if carried_radius == 0.0 {
                return false;
            }
            let expanded = [
                bounds[0] - carried_radius,
                bounds[1] - carried_radius,
                bounds[2] + carried_radius,
                bounds[3] + carried_radius,
                bounds[4] - carried_radius,
                bounds[5] + carried_radius,
            ];
            if sight_box_hit(start, Vec3f::ZERO, expanded, 0.0).is_none() {
                return sight_box_hit(start, direction, expanded, length).is_some();
            }
            if length <= f32::EPSILON {
                return true;
            }
            let cx = start.x.clamp(bounds[0], bounds[2]);
            let cy = start.y.clamp(bounds[4], bounds[5]);
            let cz = start.z.clamp(bounds[1], bounds[3]);
            let dot = (f64::from(start.x) - f64::from(cx)) * (f64::from(end.x) - f64::from(start.x))
                + (f64::from(start.y) - f64::from(cy)) * (f64::from(end.y) - f64::from(start.y))
                + (f64::from(start.z) - f64::from(cz)) * (f64::from(end.z) - f64::from(start.z));
            !(dot > 0.0 && box_distance_squared(end, bounds) > box_distance_squared(start, bounds))
        })
    }
    fn carried_static_pose_clear(&self, previous_grip: Vec3f, next_grip: Vec3f, carried_radius: f32) -> bool {
        if !carried_radius.is_finite() || carried_radius < 0.0 {
            return false;
        }
        let obstacle_blocked = self.objects.values().any(|obstacle| {
            if obstacle.kind != WorldObjectKind::Obstacle || obstacle.consumed {
                return false;
            }
            if obstacle.blocks_position(next_grip) {
                return true;
            }
            if carried_radius == 0.0 {
                return false;
            }
            let radius_squared = f64::from(obstacle.radius + carried_radius).powi(2);
            let previous = sphere_distance_squared(previous_grip, obstacle.position);
            let next = sphere_distance_squared(next_grip, obstacle.position);
            next <= radius_squared && (previous > radius_squared || next < previous)
        });
        if obstacle_blocked {
            return false;
        }
        let pad = carried_radius + 1e-4;
        !self.terrain.as_ref().is_some_and(|terrain| {
            terrain.surface().any_obstacle_in_aabb_matching(
                next_grip.x - pad,
                next_grip.x + pad,
                next_grip.z - pad,
                next_grip.z + pad,
                |bounds| {
                    if sight_box_hit(next_grip, Vec3f::ZERO, bounds, 0.0).is_some() {
                        return true;
                    }
                    if carried_radius == 0.0 {
                        return false;
                    }
                    let radius_squared = f64::from(carried_radius).powi(2);
                    let previous = box_distance_squared(previous_grip, bounds);
                    let next = box_distance_squared(next_grip, bounds);
                    next <= radius_squared && (previous > radius_squared || next < previous)
                },
            )
        })
    }
    fn solid_segment_clear_from<'a>(
        &self,
        start: Vec3f,
        end: Vec3f,
        ignored: Option<WorldEntityId>,
        mut obstacles: impl Iterator<Item = &'a WorldObject>,
    ) -> bool {
        if obstacles.any(|object| {
            Some(object.id) != ignored
                && object.kind == WorldObjectKind::Obstacle
                && !object.consumed
                && object.blocks_segment(start, end)
        }) {
            return false;
        }
        let Some(terrain) = self.terrain.as_ref() else {
            return true;
        };
        let min_x = start.x.min(end.x) - 1e-4;
        let max_x = start.x.max(end.x) + 1e-4;
        let min_z = start.z.min(end.z) - 1e-4;
        let max_z = start.z.max(end.z) + 1e-4;
        let length = distance(start, end);
        let direction = if length <= f32::EPSILON { Vec3f::ZERO } else { scale(subtract(end, start), 1.0 / length) };
        let max_range = if length <= f32::EPSILON { 0.0 } else { length };
        !terrain.surface().any_obstacle_in_aabb_matching(min_x, max_x, min_z, max_z, |bounds| {
            sight_box_hit(start, direction, bounds, max_range).is_some()
        })
    }

    fn body_contacts_at(&self, own_entity: WorldEntityId, position: Vec3f) -> (Option<(WorldEntityId, f32)>, bool) {
        self.body_contacts_at_cached(own_entity, position, None)
    }
    fn body_contacts_at_cached(
        &self,
        own_entity: WorldEntityId,
        position: Vec3f,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> (Option<(WorldEntityId, f32)>, bool) {
        let mut hazard: Option<(WorldEntityId, f32, f32)> = None;
        let mut peer_touch = false;
        let consider_hazard = |object: &WorldObject, hazard: &mut Option<(WorldEntityId, f32, f32)>| {
            let separation = distance(object.position, position);
            if separation <= object.radius
                && hazard.is_none_or(|(prev_id, prev_dist, _)| {
                    separation.total_cmp(&prev_dist).then_with(|| object.id.raw().cmp(&prev_id.raw())).is_lt()
                })
            {
                *hazard = Some((object.id, separation, object.hazard_pain));
            }
        };
        let is_peer_touch = |object: &WorldObject| -> bool {
            distance(object.position, position) <= object.radius.min(HEADLESS_CONTACT_RADIUS)
                && object
                    .organism_id
                    .is_some_and(|id| self.organism_registry.get(id).is_none_or(|r| r.lifecycle().is_alive()))
                && self.physical_contact_reachable_cached(position, object.position, motor_cache)
        };
        if let Some(cache) = motor_cache {
            for id in &cache.hazards {
                if let Some(object) = self
                    .objects
                    .get(id)
                    .filter(|o| o.id != own_entity && !o.consumed && o.kind == WorldObjectKind::Hazard)
                {
                    consider_hazard(object, &mut hazard);
                }
            }
            for id in &cache.agents {
                if let Some(object) = self
                    .objects
                    .get(id)
                    .filter(|o| o.id != own_entity && !o.consumed && o.kind == WorldObjectKind::Agent)
                {
                    if is_peer_touch(object) {
                        peer_touch = true;
                        break;
                    }
                }
            }
        } else {
            for object in self.objects.values() {
                if object.id == own_entity || object.consumed {
                    continue;
                }
                match object.kind {
                    WorldObjectKind::Hazard => consider_hazard(object, &mut hazard),
                    WorldObjectKind::Agent if !peer_touch => peer_touch = is_peer_touch(object),
                    _ => {}
                }
            }
        }
        (hazard.map(|(id, _, pain)| (id, pain)), peer_touch)
    }
    pub fn advance_ecology(&mut self) -> EcologyStepReport {
        let mut report = EcologyStepReport { tick: self.tick, ..EcologyStepReport::default() };
        if self.ecology.zones.is_empty() && self.ecology.resources.is_empty() {
            self.rebuild_ecology_metrics();
            report.metrics = self.ecology.metrics();
            return report;
        }
        let resource_ids = self.ecology.resources.iter().map(|resource| resource.object_id).collect::<Vec<_>>();
        for object_id in resource_ids {
            if self.island_food(object_id).is_some() {
                continue;
            }
            let Some(object) = self.objects.get_mut(&object_id.raw()) else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let Some(resource) = self.ecology.resource_by_object_mut(object_id) else {
                continue;
            };
            if object.consumed {
                if let Some(consumed_at) = resource.consumed_at_tick {
                    let elapsed = self.tick.raw().saturating_sub(consumed_at.raw());
                    if elapsed >= resource.regrow_after_ticks as u64 {
                        object.consumed = false;
                        object.nutrition = resource.base_nutrition.clamp(0.0, 1.0);
                        resource.last_regrown_tick = Some(self.tick);
                        resource.consumed_at_tick = None;
                        resource.low_salience_marker = false;
                        report.regrown_entities.push(object_id);
                        self.ecology.metrics.resources_regrown =
                            self.ecology.metrics.resources_regrown.saturating_add(1);
                    }
                }
            } else if let Some(regrown_at) = resource.last_regrown_tick {
                let elapsed = self.tick.raw().saturating_sub(regrown_at.raw());
                if elapsed >= resource.decay_after_ticks as u64 {
                    resource.low_salience_marker = true;
                    report.cleanup_marked_entities.push(object_id);
                    self.ecology.metrics.cleanup_marked = self.ecology.metrics.cleanup_marked.saturating_add(1);
                }
            }
        }
        self.spawn_ecology_resources(&mut report);
        self.rebuild_ecology_metrics();
        report.metrics = self.ecology.metrics();
        report
    }
    fn spawn_ecology_resources(&mut self, report: &mut EcologyStepReport) {
        let mut spawned_this_tick = 0_usize;
        let policies = self.ecology.spawn_policies.clone();
        for (policy_index, mut policy) in policies.into_iter().enumerate() {
            if spawned_this_tick >= self.ecology.config.max_spawn_per_tick {
                break;
            }
            if self.tick.raw() < policy.next_spawn_tick.raw() {
                continue;
            }
            let generated_prefix = format!("{}-", policy.label_prefix);
            let active_for_prefix = self
                .objects
                .values()
                .filter(|object| {
                    object.kind == WorldObjectKind::Food
                        && !object.consumed
                        && object
                            .label
                            .strip_prefix(&generated_prefix)
                            .is_some_and(|suffix| suffix.parse::<u32>().is_ok())
                })
                .count();
            if active_for_prefix >= policy.max_active
                || self.objects.len() >= self.ecology.config.max_world_objects
                || self.ecology.resources.len() >= self.ecology.config.max_resource_records
            {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                self.ecology.metrics.cap_rejections = self.ecology.metrics.cap_rejections.saturating_add(1);
                continue;
            }
            let Some(zone) = self.ecology.zone(policy.zone_id).cloned() else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let label = format!("{}-{}", policy.label_prefix, policy.spawned_count);
            let mut position = deterministic_zone_position(&zone, policy.spawned_count);
            if let Some(terrain) = self.terrain.as_ref() {
                position.z = zone.center.z + position.y - zone.center.y;
                position.y = zone.center.y;
                // Keep a blocked sample from permanently starving this spawn policy.
                let safe = [1.0, 0.75, 0.5, 0.25, 0.0].into_iter().find_map(|fraction| {
                    let x = zone.center.x + (position.x - zone.center.x) * fraction;
                    let z = zone.center.z + (position.z - zone.center.z) * fraction;
                    terrain.walkable(x, z).then_some(Vec3f::new(x, position.y, z))
                });
                let Some(safe) = safe else {
                    report.cap_rejections = report.cap_rejections.saturating_add(1);
                    continue;
                };
                position = safe;
            }
            let Ok(id) = self.insert_object(SpawnSpec {
                label: &label,
                kind: WorldObjectKind::Food,
                organism_id: None,
                position,
                nutrition: policy.nutrition,
                hazard_pain: 0.0,
                token_id: None,
                social_affinity: 0.0,
                teacher_channel: None,
            }) else {
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            };
            let lifecycle = ResourceLifecycle {
                object_id: id,
                home_zone: policy.zone_id,
                base_nutrition: policy.nutrition.clamp(0.0, 1.0),
                regrow_after_ticks: policy.interval_ticks.max(1),
                decay_after_ticks: policy.interval_ticks.saturating_mul(3).max(1),
                consumed_at_tick: None,
                last_regrown_tick: Some(self.tick),
                low_salience_marker: false,
            };
            if self.ecology.add_resource(lifecycle).is_err() {
                if let Some(removed) = self.objects.remove(&id.raw()) {
                    self.labels.remove(&removed.label);
                }
                report.cap_rejections = report.cap_rejections.saturating_add(1);
                continue;
            }
            policy.spawned_count = policy.spawned_count.saturating_add(1);
            policy.next_spawn_tick = Tick::new(self.tick.raw().saturating_add(policy.interval_ticks as u64));
            if let Some(slot) = self.ecology.spawn_policies.get_mut(policy_index) {
                *slot = policy;
            }
            report.spawned_labels.push(label);
            spawned_this_tick += 1;
            self.ecology.metrics.resources_spawned = self.ecology.metrics.resources_spawned.saturating_add(1);
        }
    }
    fn active_food_count(&self) -> usize {
        self.objects.values().filter(|object| object.kind == WorldObjectKind::Food && !object.consumed).count()
    }
    fn active_hazard_count(&self) -> usize {
        self.objects.values().filter(|object| object.kind == WorldObjectKind::Hazard && !object.consumed).count()
    }
    fn rebuild_ecology_metrics(&mut self) {
        if self
            .player_hold
            .as_ref()
            .is_some_and(|hold| self.entity(hold.object_id).is_none_or(|o| o.consumed || o.carried_by.is_some()))
        {
            self.player_hold = None;
        }
        self.prune_invalid_lead();
        let object_kinds = self
            .objects
            .values()
            .filter(|object| matches!(object.kind, WorldObjectKind::Food | WorldObjectKind::Hazard))
            .map(|object| (object.kind == WorldObjectKind::Food, object.consumed));
        self.ecology.rebuild_metrics(object_kinds);
    }
    fn ambient_light_for_tick(&self) -> f32 {
        let phase = crate::ecology::cycle_phase(self.tick, self.ecology.config.cycle_length_ticks);
        if phase < 0.5 {
            0.85
        } else {
            0.35
        }
    }
}

fn write_world_object_signature(digest: &mut CanonicalDigestBuilder, object: &WorldObject) -> ContractResult<()> {
    object.validate_contract()?;
    digest.write_u64(object.id.raw());
    digest.write_utf8(&object.label);
    digest.write_u8(match object.kind {
        WorldObjectKind::Agent => 0,
        WorldObjectKind::Food => 1,
        WorldObjectKind::Hazard => 2,
        WorldObjectKind::Obstacle => 3,
        WorldObjectKind::Token => 4,
        WorldObjectKind::Ball => 5,
        WorldObjectKind::ActivityToy => 6,
        WorldObjectKind::PressurePlate => 7,
    });
    digest.write_opt_with(object.organism_id, |d, id| d.write_u64(id.raw()));
    write_vec3_bits(digest, object.position);
    digest.write_u32s(&[
        object.body_yaw.to_bits(),
        object.head_yaw.to_bits(),
        object.optical_opacity.to_bits(),
        object.radius.to_bits(),
        object.nutrition.to_bits(),
        object.hazard_pain.to_bits(),
    ]);
    digest.write_opt_with(object.token_id, |d, id| d.write_u32(id));
    write_f32_bits(digest, object.social_affinity);
    digest.write_opt_with(object.teacher_channel, |d, ch| d.write_u8(ch.raw()));
    digest.write_bool(object.consumed);
    digest.write_opt_with(object.carried_by, |d, id| d.write_u64(id.raw()));
    digest.write_bool(object.activity_hold);
    digest.write_opt_with(object.local_steering, |d, s| {
        d.write_u64(s.target.raw());
        d.write_u8(s.non_progress_steps);
        write_f32_bits(d, s.best_observed_distance);
    });
    let physical = object.grounded_physical;
    write_vec3_bits(digest, physical.velocity);
    for value in physical
        .color
        .into_iter()
        .chain(physical.material)
        .chain(physical.shape)
        .chain(physical.chemical)
        .chain([physical.surface_temperature])
        .chain(physical.terrain)
    {
        write_f32_bits(digest, value);
    }
    let tracking = object.tracking_provenance;
    digest.write_u16(tracking.schema_version);
    digest.write_u64(tracking.world_seed);
    digest.write_u32(tracking.zone_id);
    digest.write_u64s(&[tracking.spawn_sequence, tracking.lineage_key]);
    digest.write_u64s(&object.tracking_key.0);
    if let Some(panel) = object.inspection_panel {
        panel.validate(object.kind, physical.material)?;
        digest.write_bytes(b"covered-inspection-panel-v1");
        for value in panel.covered_material.into_iter().chain(panel.inner_material) {
            write_f32_bits(digest, value);
        }
        digest.write_opt_with(panel.reveal, |d, r| d.write_u64s(&[r.actor.raw(), r.tick.raw()]));
    }
    if object.ingested_repair_v1 != 0.0 {
        digest.write_bytes(b"food-repair-v1");
        write_f32_bits(digest, object.ingested_repair_v1);
    }
    Ok(())
}

fn write_f32_bits(digest: &mut CanonicalDigestBuilder, value: f32) {
    digest.write_u32(value.to_bits());
}

fn write_vec3_bits(digest: &mut CanonicalDigestBuilder, value: Vec3f) {
    digest.write_u32s(&[value.x.to_bits(), value.y.to_bits(), value.z.to_bits()]);
}

fn grounded_identity_signature(object: &WorldObject) -> String {
    let physical = object.grounded_physical;
    let provenance = object.tracking_provenance;
    format!(
        concat!(
            "physical=",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6},{:.6},{:.6};",
            "{:.6};{:.6},{:.6}|",
            "tracking={},{},{},{}"
        ),
        physical.velocity.x,
        physical.velocity.y,
        physical.velocity.z,
        physical.color[0],
        physical.color[1],
        physical.color[2],
        physical.material[0],
        physical.material[1],
        physical.material[2],
        physical.shape[0],
        physical.shape[1],
        physical.shape[2],
        physical.chemical[0],
        physical.chemical[1],
        physical.chemical[2],
        physical.surface_temperature,
        physical.terrain[0],
        physical.terrain[1],
        provenance.schema_version,
        provenance.zone_id,
        provenance.spawn_sequence,
        provenance.lineage_key,
    )
}

#[derive(Debug)]
pub struct HeadlessScenarioBuilder {
    world: HeadlessWorld,
    error: Option<ContractError>,
}

impl HeadlessScenarioBuilder {
    pub fn new(seed: u64) -> Self {
        Self { world: HeadlessWorld::new(seed), error: None }
    }
    fn base_spec<'a>(label: &'a str, kind: WorldObjectKind, position: Vec3f) -> SpawnSpec<'a> {
        SpawnSpec {
            label,
            kind,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            token_id: None,
            social_affinity: 0.0,
            teacher_channel: None,
        }
    }
    fn apply<T>(mut self, f: impl FnOnce(&mut HeadlessWorld) -> ContractResult<T>) -> Self {
        if self.error.is_none() {
            if let Err(error) = f(&mut self.world) {
                self.error = Some(error);
            }
        }
        self
    }
    pub fn agent(self, label: &str, organism_id: OrganismId, position: Vec3f) -> Self {
        self.apply(|w| {
            w.insert_object(SpawnSpec {
                organism_id: Some(organism_id),
                ..Self::base_spec(label, WorldObjectKind::Agent, position)
            })
        })
    }
    pub fn social_agent(self, label: &str, organism_id: OrganismId, position: Vec3f, affinity: f32) -> Self {
        self.apply(|w| {
            w.insert_object(SpawnSpec {
                organism_id: Some(organism_id),
                social_affinity: affinity,
                ..Self::base_spec(label, WorldObjectKind::Agent, position)
            })
        })
    }
    pub fn food(self, label: &str, position: Vec3f, nutrition: f32) -> Self {
        self.apply(|w| {
            w.insert_object(SpawnSpec { nutrition, ..Self::base_spec(label, WorldObjectKind::Food, position) })
        })
    }
    pub fn hazard(self, label: &str, position: Vec3f, pain: f32) -> Self {
        self.apply(|w| {
            w.insert_object(SpawnSpec {
                hazard_pain: pain,
                ..Self::base_spec(label, WorldObjectKind::Hazard, position)
            })
        })
    }
    pub fn obstacle(mut self, label: &str, position: Vec3f, radius: f32) -> Self {
        self = self.apply(|w| w.insert_object(Self::base_spec(label, WorldObjectKind::Obstacle, position)));
        if let Some(object) = self.world.entity_id(label).and_then(|id| self.world.objects.get_mut(&id.raw())) {
            object.radius = radius.max(0.1);
        }
        self
    }
    pub fn toy(self, label: &str, position: Vec3f, movable: bool) -> Self {
        self.apply(|w| w.spawn_toy(label, position, movable))
    }
    pub fn pressure_plate(self, label: &str, position: Vec3f, radius: f32) -> Self {
        self.apply(|w| {
            w.editor_spawn_object(WorldEditorSpawnSpec::simple(label, WorldObjectKind::PressurePlate, position, radius))
        })
    }
    pub fn token(self, label: &str, position: Vec3f, token_id: u32) -> Self {
        self.apply(|w| {
            w.insert_object(SpawnSpec {
                token_id: Some(token_id),
                ..Self::base_spec(label, WorldObjectKind::Token, position)
            })
        })
    }
    pub fn grounded_physical(self, label: &str, properties: GroundedPhysicalProperties) -> Self {
        self.apply(|w| {
            w.entity_id(label)
                .ok_or(ContractError::InvalidId)
                .and_then(|id| w.set_grounded_physical_properties(id, properties))
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn terrain_zone(
        self,
        id: u32,
        label: &str,
        kind: TerrainZoneKind,
        center: Vec3f,
        radius: f32,
        resource_bias: f32,
        hazard_pressure: f32,
    ) -> Self {
        self.apply(|w| {
            TerrainZone::new(EcologyZoneId(id), label, kind, center, radius, resource_bias, hazard_pressure)
                .and_then(|zone| w.add_terrain_zone(zone))
        })
    }
    pub fn track_resource(self, label: &str, zone_id: u32, regrow_after_ticks: u32, decay_after_ticks: u32) -> Self {
        self.apply(|w| {
            w.entity_id(label).ok_or(ContractError::InvalidId).and_then(|id| {
                w.track_resource_lifecycle(id, EcologyZoneId(zone_id), regrow_after_ticks, decay_after_ticks)
            })
        })
    }
    pub fn build(self) -> ContractResult<HeadlessWorld> {
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.world),
        }
    }
}

pub struct HeadlessWorldCommand;

impl HeadlessWorldCommand {
    pub fn eat(organism_id: OrganismId, target: WorldEntityId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, HeadlessActionIds::EAT, ActionKind::Interact, Some(target), None)
    }

    /// Use the activation motor on a specific peer.
    pub fn push(organism_id: OrganismId, target: WorldEntityId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, HeadlessActionIds::PLAY, ActionKind::Interact, Some(target), None)
    }
    pub fn approach(organism_id: OrganismId, target: WorldEntityId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, HeadlessActionIds::APPROACH, ActionKind::Move, Some(target), None)
    }
    pub fn rest(organism_id: OrganismId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, ActionKind::Rest.canonical_id(), ActionKind::Rest, None, None)
    }
    pub fn vocalize(organism_id: OrganismId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, ActionKind::Vocalize.canonical_id(), ActionKind::Vocalize, None, None)
    }
    pub fn idle(organism_id: OrganismId) -> ContractResult<ActionCommand> {
        Self::structured(organism_id, ActionKind::Idle.canonical_id(), ActionKind::Idle, None, None)
    }
    fn structured(
        organism_id: OrganismId,
        action_id: ActionId,
        kind: ActionKind,
        target_entity: Option<WorldEntityId>,
        target_position: Option<Vec3f>,
    ) -> ContractResult<ActionCommand> {
        ActionCommand::structured(
            organism_id,
            action_id,
            kind,
            alife_core::ActionTarget::new(target_entity, target_position),
            Intensity::new(1.0)?,
            alife_core::DurationTicks::new(1),
            Confidence::new(0.9)?,
            0,
            None,
            None,
            None,
        )
    }
}

impl crate::ActionLegalityChecker for HeadlessWorld {
    fn check_action(&self, action: &ActionCommand) -> crate::ActionLegality {
        if action.target_entity.is_some_and(|id| !self.objects.contains_key(&id.raw())) {
            return crate::ActionLegality::ImpossibleTarget;
        }
        if classify_action(action) == HeadlessAction::Eat {
            let Some(target) = action.target_entity else {
                return crate::ActionLegality::ImpossibleTarget;
            };
            let Some(object) = self.objects.get(&target.raw()) else {
                return crate::ActionLegality::ImpossibleTarget;
            };
            let Ok(agent) = self.agent_for(action.organism_id) else {
                return crate::ActionLegality::BlockedByWorldState;
            };
            let has_ingestion = self
                .organism_registry
                .get(action.organism_id)
                .is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Ingestion) > 0.0);
            if object.kind != WorldObjectKind::Food
                || object.consumed
                || !has_ingestion
                || !self.grab_target_is_legal(action.organism_id, agent.id, target)
                || !self.activity_grip_available(action.organism_id, target)
                || (object.carried_by != Some(action.organism_id) && !self.eat_can_pick_up(action.organism_id, target))
                || !self.physical_contact_reachable(agent.position, object.position)
            {
                return crate::ActionLegality::BlockedByWorldState;
            }
        }
        crate::ActionLegality::Legal
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeadlessAction {
    Idle,
    NoManipulation,
    NoLocomotion,
    NoPosture,
    Rest,
    LookLeft,
    LookRight,
    LookCenter,
    TurnLeft,
    TurnRight,
    StepForward,
    HoldGaze,
    Inspect,
    Move,
    Approach,
    Flee,
    Eat,
    Grab,
    Play,
    Vocalize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveIntent {
    Forward,
    Absolute,
    Approach,
    Flee,
}

fn classify_action(command: &ActionCommand) -> HeadlessAction {
    match command.action_id {
        HeadlessActionIds::STEP_FORWARD => HeadlessAction::StepForward,
        HeadlessActionIds::TURN_LEFT => HeadlessAction::TurnLeft,
        HeadlessActionIds::TURN_RIGHT => HeadlessAction::TurnRight,
        HeadlessActionIds::HOLD_GAZE => HeadlessAction::HoldGaze,
        HeadlessActionIds::EAT => HeadlessAction::Eat,
        HeadlessActionIds::APPROACH => HeadlessAction::Approach,
        HeadlessActionIds::FLEE => HeadlessAction::Flee,
        HeadlessActionIds::GRAB => HeadlessAction::Grab,
        HeadlessActionIds::PLAY => HeadlessAction::Play,
        HeadlessActionIds::NO_MANIPULATION => HeadlessAction::NoManipulation,
        HeadlessActionIds::NO_LOCOMOTION => HeadlessAction::NoLocomotion,
        HeadlessActionIds::NO_POSTURE => HeadlessAction::NoPosture,
        HeadlessActionIds::LOOK_LEFT => HeadlessAction::LookLeft,
        HeadlessActionIds::LOOK_RIGHT => HeadlessAction::LookRight,
        HeadlessActionIds::LOOK_CENTER => HeadlessAction::LookCenter,
        _ => match command.kind {
            ActionKind::Idle => HeadlessAction::Idle,
            ActionKind::Rest => HeadlessAction::Rest,
            ActionKind::Inspect => HeadlessAction::Inspect,
            ActionKind::Look => HeadlessAction::LookCenter,
            ActionKind::Move => HeadlessAction::Move,
            ActionKind::Hold | ActionKind::Interact => HeadlessAction::Grab,
            ActionKind::Vocalize | ActionKind::Write | ActionKind::Gesture => HeadlessAction::Vocalize,
        },
    }
}

fn motor_channel_order(channel: MotorChannel) -> u16 {
    match channel {
        MotorChannel::Locomotion => 0,
        MotorChannel::Orientation => 1,
        MotorChannel::Manipulation => 2,
        MotorChannel::Vocal => 3,
        MotorChannel::Posture => 4,
        MotorChannel::SpeciesSpecific(id) => 0x100 + u16::from(id),
    }
}

fn effector_capability_for_motor_channel(command: &ChannelCommand) -> EffectorCapability {
    match command.channel {
        MotorChannel::Locomotion => EffectorCapability::Translation,
        MotorChannel::Orientation => EffectorCapability::Rotation,
        MotorChannel::Manipulation if command.primitive == HeadlessActionIds::EAT => EffectorCapability::Ingestion,
        MotorChannel::Manipulation | MotorChannel::SpeciesSpecific(_) => EffectorCapability::Manipulation,
        MotorChannel::Vocal => EffectorCapability::Vocalization,
        MotorChannel::Posture => EffectorCapability::Rest,
    }
}

fn conception_trial(seed: u64, maternal: OrganismId, paternal: OrganismId, tick: Tick) -> f32 {
    let mut bits = seed ^ maternal.raw().rotate_left(17) ^ paternal.raw().rotate_left(31) ^ tick.raw();
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    bits ^= bits >> 31;
    (bits >> 40) as f32 / (1_u32 << 24) as f32
}

fn voluntary_speed(stage: alife_core::DevelopmentStage, carrying: bool, arousal: f32, flee: bool) -> f32 {
    use alife_core::DevelopmentStage::*;
    let scale = match stage {
        Hatchling => 0.56,
        Juvenile => 0.68,
        Adolescent => 0.86,
        Adult => 1.0,
        Elder => 0.99,
    };
    let t = ((arousal - 0.35) / 0.45).clamp(0., 1.);
    let urgency = if flee { 1. } else { t * t * (3. - 2. * t) };
    let walk = if carrying { 0.60 } else { 0.80 };
    scale * (walk + (2.0 - walk) * urgency)
}

fn adapt_motor_channel_to_embodiment(
    command: &ChannelCommand,
    embodiment: &EmbodimentState,
    locomotor_capacity: Option<f32>,
) -> Result<ChannelCommand, HeadlessMotorTransactionError> {
    let capability = effector_capability_for_motor_channel(command);
    let mut gain = embodiment.effector_gain(capability);
    bail_if!(gain == 0.0, HeadlessMotorTransactionError::UnsupportedChannel(command.channel));
    if matches!(capability, EffectorCapability::Translation | EffectorCapability::Rotation) {
        gain *= embodiment.proprioceptive_gain();
    }
    let capacity = if capability == EffectorCapability::Translation { locomotor_capacity.unwrap_or(1.0) } else { 1.0 };
    let mut adapted = command.clone();
    adapted.intensity = Intensity::new((command.intensity.raw() * gain).clamp(0.0, 1.0) * capacity)?;
    adapted.validate_contract()?;
    Ok(adapted)
}

struct DecodedVocalChannelPayload {
    payload: SpeechMotorPayload,
    prompted: bool,
    peer_prompted: bool,
    ancillary: bool,
}

fn decode_vocal_channel_payload(command: &ChannelCommand) -> ContractResult<Option<DecodedVocalChannelPayload>> {
    let values = &command.payload.values;
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() < 5 || values[0] != alife_core::VOCAL_CHANNEL_PAYLOAD_MAGIC_V1 {
        return Err(ContractError::InvalidDecisionEvidence);
    }
    let speech_act =
        SpeechActKind::try_from_raw(u8::try_from(values[1]).map_err(|_| ContractError::InvalidDecisionEvidence)?)?;
    let flags = values[2];
    let known_flags = alife_core::VOCAL_CHANNEL_FLAG_PROMPTED_V1
        | alife_core::VOCAL_CHANNEL_FLAG_ANCILLARY_V1
        | alife_core::VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1;
    bail_if!(flags & !known_flags != 0, ContractError::InvalidDecisionEvidence);
    let prompted = flags & alife_core::VOCAL_CHANNEL_FLAG_PROMPTED_V1 != 0;
    let peer_prompted = flags & alife_core::VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1 != 0;
    let ancillary = flags & alife_core::VOCAL_CHANNEL_FLAG_ANCILLARY_V1 != 0;
    let confidence = Confidence::new(values[3] as f32 / 65_535.0)?;
    let tokens = values[4..]
        .iter()
        .map(|raw| LanguageTokenId::new(u16::try_from(*raw).map_err(|_| ContractError::InvalidDecisionEvidence)?))
        .collect::<Result<Vec<_>, _>>()?;
    SpeechMotorPayload::try_new(speech_act, tokens, confidence)
        .map(|payload| Some(DecodedVocalChannelPayload { payload, prompted, peer_prompted, ancillary }))
}

fn legacy_action_for_motor_channel(
    organism_id: OrganismId,
    command: &ChannelCommand,
) -> Result<ActionCommand, HeadlessMotorTransactionError> {
    let target_or_dir =
        || command.target.unwrap_or_else(|| alife_core::ActionTarget::new(None, Some(command.direction)));
    let (action_id, kind, target) = match command.channel {
        MotorChannel::Locomotion => (
            if matches!(
                command.primitive,
                HeadlessActionIds::APPROACH
                    | HeadlessActionIds::FLEE
                    | HeadlessActionIds::NO_LOCOMOTION
                    | HeadlessActionIds::STEP_FORWARD
            ) {
                command.primitive
            } else {
                ActionKind::Move.canonical_id()
            },
            ActionKind::Move,
            if command.primitive == HeadlessActionIds::NO_LOCOMOTION {
                alife_core::ActionTarget::NONE
            } else {
                target_or_dir()
            },
        ),
        MotorChannel::Manipulation => (
            if matches!(
                command.primitive,
                HeadlessActionIds::EAT
                    | HeadlessActionIds::GRAB
                    | HeadlessActionIds::PLAY
                    | HeadlessActionIds::NO_MANIPULATION
            ) {
                command.primitive
            } else {
                ActionKind::Interact.canonical_id()
            },
            if command.primitive == HeadlessActionIds::GRAB { ActionKind::Hold } else { ActionKind::Interact },
            if command.primitive == HeadlessActionIds::NO_MANIPULATION {
                alife_core::ActionTarget::NONE
            } else {
                target_or_dir()
            },
        ),
        MotorChannel::Vocal => (
            ActionKind::Vocalize.canonical_id(),
            ActionKind::Vocalize,
            command.target.unwrap_or(alife_core::ActionTarget::NONE),
        ),
        MotorChannel::Posture if command.primitive == ActionKind::Idle.canonical_id() => {
            (ActionKind::Idle.canonical_id(), ActionKind::Idle, alife_core::ActionTarget::NONE)
        }
        MotorChannel::Posture if command.primitive == ActionKind::Rest.canonical_id() => {
            (ActionKind::Rest.canonical_id(), ActionKind::Rest, alife_core::ActionTarget::NONE)
        }
        MotorChannel::Posture if command.primitive == ActionKind::Inspect.canonical_id() => (
            ActionKind::Inspect.canonical_id(),
            ActionKind::Inspect,
            command.target.unwrap_or(alife_core::ActionTarget::NONE),
        ),
        MotorChannel::Posture if command.primitive == HeadlessActionIds::NO_POSTURE => {
            (HeadlessActionIds::NO_POSTURE, ActionKind::Hold, alife_core::ActionTarget::NONE)
        }
        MotorChannel::Orientation
            if matches!(
                command.primitive,
                HeadlessActionIds::LOOK_LEFT
                    | HeadlessActionIds::LOOK_RIGHT
                    | HeadlessActionIds::LOOK_CENTER
                    | HeadlessActionIds::TURN_LEFT
                    | HeadlessActionIds::TURN_RIGHT
                    | HeadlessActionIds::HOLD_GAZE
            ) =>
        {
            (command.primitive, ActionKind::Look, alife_core::ActionTarget::NONE)
        }
        MotorChannel::Posture | MotorChannel::Orientation | MotorChannel::SpeciesSpecific(_) => {
            return Err(HeadlessMotorTransactionError::UnsupportedChannel(command.channel));
        }
    };
    Ok(ActionCommand::structured(
        organism_id,
        action_id,
        kind,
        target,
        command.intensity,
        command.duration_ticks,
        command.confidence,
        0,
        None,
        None,
        None,
    )?)
}

fn peer_touch_dose(touching: bool) -> f32 {
    if touching {
        PEER_TOUCH_PER_INTERVAL
    } else {
        0.0
    }
}

/// Sleep is a stationary interval, not merely a selected posture. Inspect each
/// realized path segment, since opposite voluntary/reflex movements can cancel
/// in the net outcome while still doing physical work. Preserve all other costs
/// and doses, including failed attempts that produced no displacement.
fn normalize_sleep_recovery_for_motion(
    mut event: BodyEventDelta,
    displacements: impl IntoIterator<Item = Vec3f>,
) -> BodyEventDelta {
    if displacements.into_iter().any(|step| step != Vec3f::ZERO) {
        event.sleep_recovery = 0.0;
    }
    event
}

fn is_incompatible_active_channel_for_rest(
    channel: &ChannelCommand,
    result: &HeadlessActionResult,
    turned: bool,
) -> bool {
    if result.execution.physical.displacement != Vec3f::ZERO {
        return true;
    }
    if !result.execution.succeeded {
        return false;
    }
    match classify_action(&result.command) {
        HeadlessAction::Eat | HeadlessAction::Grab | HeadlessAction::Play => true,
        HeadlessAction::TurnLeft | HeadlessAction::TurnRight => turned || channel.intensity.raw() > 0.0,
        HeadlessAction::StepForward | HeadlessAction::Move | HeadlessAction::Approach | HeadlessAction::Flee => turned,
        _ => false,
    }
}

fn suppress_rest_result(result: &mut HeadlessActionResult) -> ContractResult<()> {
    result.phase = ActionPhase::Attempt;
    result.execution = ReferenceActionExecution::failed(
        ReferenceActionFailure::ActionRejected,
        physical(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0)?,
    )?;
    result.body_event.sleep_recovery = 0.0;
    result.observation = ReferenceOutcomeObservation::new(
        false,
        HomeostaticDelta::zero(),
        SignedValence::ZERO,
        NormalizedScalar::ZERO,
        NormalizedScalar::ZERO,
        SignedValence::ZERO,
        NormalizedScalar::new(0.05)?,
    )?;
    result.observation.contradiction_observed = true;
    Ok(())
}

fn combine_body_event(total: BodyEventDelta, event: BodyEventDelta) -> BodyEventDelta {
    BodyEventDelta {
        energy: (total.energy + event.energy).clamp(-1.0, 1.0),
        damage: (total.damage + event.damage).clamp(0.0, 1.0),
        temperature_stress: (total.temperature_stress + event.temperature_stress).clamp(0.0, 1.0),
        nutrition: (total.nutrition + event.nutrition).clamp(0.0, 1.0),
        ingested_repair_v1: (total.ingested_repair_v1 + event.ingested_repair_v1).clamp(0.0, 1.0),
        // Contact is exposure in this interval, not a count of reporting channels.
        social_contact: total.social_contact.max(event.social_contact),
        player_reward: (total.player_reward + event.player_reward).clamp(0.0, 1.0),
        social_disapproval_v1: total.social_disapproval_v1.max(event.social_disapproval_v1),
        play_stimulation: (total.play_stimulation + event.play_stimulation).clamp(0.0, 1.0),
        perceived_novelty: (total.perceived_novelty + event.perceived_novelty).clamp(0.0, 1.0),
        investigation: (total.investigation + event.investigation).clamp(0.0, 1.0),
        sleep_recovery: (total.sleep_recovery + event.sleep_recovery).clamp(0.0, 1.0),
        mating_opportunity: (total.mating_opportunity + event.mating_opportunity).clamp(0.0, 1.0),
        mate_scent: total.mate_scent.max(event.mate_scent),
    }
}

fn merge_hazard_contact_body_event(total: BodyEventDelta, hazard_pain: f32) -> BodyEventDelta {
    BodyEventDelta { damage: total.damage.max(hazard_pain.clamp(0.0, 1.0)), ..total }
}

fn measured_motor_channel_observation(
    command: &ChannelCommand,
    result: &HeadlessActionResult,
) -> ContractResult<Option<MeasuredChannelObservation>> {
    if command.channel != MotorChannel::Locomotion {
        return Ok(None);
    }
    let displacement = result.execution.physical.displacement;
    let measured_intensity = (distance(Vec3f::ZERO, displacement) / MOVE_STEP).clamp(0.0, 1.0);
    Ok(Some(MeasuredChannelObservation::new(
        command.channel,
        result.execution.succeeded,
        NormalizedScalar::new(measured_intensity)?,
        displacement,
    )?))
}

fn aggregate_motor_physical_outcome(
    executed: &[(ChannelCommand, HeadlessActionResult, bool)],
) -> ContractResult<PhysicalActionOutcome> {
    let mut displacement = Vec3f::ZERO;
    let mut contact = PhysicalContactKind::None;
    let mut target_entity = None;
    let mut collision_normal = None;
    let mut contact_priority = 0;
    let mut energy_cost = 0.0;
    for (_, result, _) in executed {
        let physical = result.execution.physical;
        displacement = Vec3f::new(
            displacement.x + physical.displacement.x,
            displacement.y + physical.displacement.y,
            displacement.z + physical.displacement.z,
        );
        energy_cost = (energy_cost + physical.energy_cost.raw()).clamp(0.0, 1.0);
        let priority = physical_contact_priority(physical.contact);
        if priority >= contact_priority && (priority > 0 || physical.target_entity.is_some()) {
            contact = physical.contact;
            target_entity = physical.target_entity;
            collision_normal = physical.collision_normal;
            contact_priority = priority;
        }
    }
    let outcome = PhysicalActionOutcome {
        contact,
        target_entity,
        displacement,
        collision_normal,
        energy_cost: NormalizedScalar::new(energy_cost)?,
    };
    outcome.validate_contract()?;
    Ok(outcome)
}

fn physical_contact_priority(contact: PhysicalContactKind) -> u8 {
    match contact {
        PhysicalContactKind::None => 0,
        PhysicalContactKind::Moved => 1,
        PhysicalContactKind::Touch => 2,
        PhysicalContactKind::Consumed => 3,
        PhysicalContactKind::Blocked => 4,
        PhysicalContactKind::Collision => 5,
    }
}

#[derive(Debug, Clone, Copy)]
struct OutcomeProfile {
    homeostatic_delta: HomeostaticDelta,
    frustration: f32,
    pain: f32,
    energy: f32,
    prediction_error: f32,
    contradiction: bool,
    body_event: BodyEventDelta,
}

impl OutcomeProfile {
    fn ok(drives: DriveDelta, energy: f32, err: f32) -> Self {
        Self::new(drives, EndocrineDelta::zero(), 0.0, 0.0, energy, err, false)
    }
    fn fail(drives: DriveDelta, energy: f32, err: f32) -> Self {
        Self::new(drives, EndocrineDelta::zero(), 1.0, 0.0, energy, err, true)
    }
    fn look_with_effort(effort: f32) -> Self {
        Self::ok(DriveDelta::zero(), -0.002 * effort.clamp(0.0, 1.0), 0.0)
    }
    fn no_manipulation() -> Self {
        Self::ok(DriveDelta::zero(), 0.0, 0.0)
    }
    fn idle() -> Self {
        Self::ok(DriveDelta::zero(), -0.01, 0.05)
    }
    fn rest() -> Self {
        Self::new(
            DriveDelta { fatigue: -0.35, brain_atp: 0.12, ..DriveDelta::zero() },
            EndocrineDelta { sleep_pressure: -0.1, serotonin: 0.05, ..EndocrineDelta::zero() },
            0.0,
            0.0,
            0.0,
            0.05,
            false,
        )
        .with_body_event(BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })
    }
    fn inspect() -> Self {
        Self::ok(DriveDelta { curiosity: -0.03, brain_atp: -0.01, ..DriveDelta::zero() }, -0.01, 0.1)
    }
    fn food(nutrition: f32, pain: f32) -> Self {
        let (nutrition, pain) = (nutrition.clamp(0.0, 1.0), pain.clamp(0.0, 1.0));
        let energy = (nutrition * 0.5 - pain * 0.25).clamp(-1.0, 1.0);
        Self::new(
            DriveDelta {
                hunger: -nutrition,
                fear: pain * 0.5,
                pain: pain * 0.8,
                brain_atp: nutrition * 0.35,
                ..DriveDelta::zero()
            },
            EndocrineDelta {
                dopamine: (0.15 - pain * 0.2).clamp(-1.0, 1.0),
                cortisol: pain * 0.7,
                serotonin: 0.05,
                ..EndocrineDelta::zero()
            },
            0.0,
            pain,
            energy,
            (0.05 + pain * 0.75).clamp(0.0, 1.0),
            pain > 0.0,
        )
        .with_body_event(BodyEventDelta { energy, nutrition, damage: pain, ..BodyEventDelta::zero() })
    }
    fn movement() -> Self {
        Self::ok(DriveDelta { brain_atp: -0.04, curiosity: 0.01, ..DriveDelta::zero() }, -0.04, 0.08)
    }
    fn hazard(pain: f32) -> Self {
        let pain = pain.clamp(0.0, 1.0);
        Self::new(
            DriveDelta { fear: pain * 0.45, pain, brain_atp: -0.08, ..DriveDelta::zero() },
            EndocrineDelta { adrenaline: pain * 0.25, cortisol: pain * 0.2, dopamine: -0.1, ..EndocrineDelta::zero() },
            0.25,
            pain,
            -0.08,
            0.8,
            true,
        )
        .with_body_event(BodyEventDelta { damage: pain, ..BodyEventDelta::zero() })
    }
    fn blocked() -> Self {
        Self::fail(DriveDelta { brain_atp: -0.03, ..DriveDelta::zero() }, -0.03, 0.6)
    }
    fn blocked_with_effort(effort: f32) -> Self {
        let effort = effort.clamp(0.0, 1.0);
        let mut p = Self::blocked();
        p.energy *= effort;
        p.body_event.energy *= effort;
        p.homeostatic_delta.drives.brain_atp *= effort;
        p
    }
    fn blocked_turn(effort: f32) -> Self {
        let mut p = Self::blocked();
        p.energy = -0.002 * effort.clamp(0.0, 1.0);
        p.body_event.energy = p.energy;
        p.homeostatic_delta.drives.brain_atp = 0.0;
        p
    }
    fn missing_affordance() -> Self {
        Self::fail(DriveDelta { curiosity: 0.1, brain_atp: -0.02, ..DriveDelta::zero() }, -0.02, 0.85)
    }
    fn invalid_target() -> Self {
        Self::fail(DriveDelta { curiosity: 0.05, brain_atp: -0.01, ..DriveDelta::zero() }, -0.01, 0.9)
    }
    fn grab() -> Self {
        Self::ok(DriveDelta { brain_atp: -0.03, ..DriveDelta::zero() }, -0.03, 0.1)
    }
    fn vocalize() -> Self {
        Self::new(
            DriveDelta { loneliness: -0.02, brain_atp: -0.01, ..DriveDelta::zero() },
            EndocrineDelta { oxytocin: 0.03, ..EndocrineDelta::zero() },
            0.0,
            0.0,
            -0.01,
            0.1,
            false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn new(
        drives: DriveDelta,
        hormones: EndocrineDelta,
        frustration: f32,
        pain: f32,
        energy: f32,
        prediction_error: f32,
        contradiction: bool,
    ) -> Self {
        Self {
            homeostatic_delta: HomeostaticDelta { drives, hormones },
            frustration,
            pain,
            energy,
            prediction_error,
            contradiction,
            body_event: BodyEventDelta { energy, ..BodyEventDelta::zero() },
        }
    }
    fn with_body_event(mut self, body_event: BodyEventDelta) -> Self {
        self.body_event = BodyEventDelta { energy: self.body_event.energy, ..body_event };
        self
    }
}

fn physical(
    contact: PhysicalContactKind,
    target_entity: Option<WorldEntityId>,
    displacement: Vec3f,
    energy_cost: f32,
) -> ContractResult<PhysicalActionOutcome> {
    let outcome = PhysicalActionOutcome {
        contact,
        target_entity,
        displacement,
        collision_normal: None,
        energy_cost: NormalizedScalar::new(energy_cost.clamp(0.0, 1.0))?,
    };
    outcome.validate_contract()?;
    Ok(outcome)
}

fn solid_segment_clear_among<'a, 'b>(
    start: Vec3f,
    end: Vec3f,
    ignored: Option<WorldEntityId>,
    mut obstacles: impl Iterator<Item = &'a WorldObject>,
    mut boxes: impl Iterator<Item = &'b [f32; 6]>,
) -> bool {
    let length = distance(start, end);
    if obstacles.any(|object| {
        Some(object.id) != ignored
            && object.kind == WorldObjectKind::Obstacle
            && !object.consumed
            && object.blocks_segment(start, end)
    }) {
        return false;
    }
    if length <= f32::EPSILON {
        return !boxes.any(|bounds| sight_box_hit(start, Vec3f::ZERO, *bounds, 0.0).is_some());
    }
    let direction = scale(subtract(end, start), 1.0 / length);
    !boxes.any(|bounds| sight_box_hit(start, direction, *bounds, length).is_some())
}

fn box_distance_squared(point: Vec3f, bounds: [f32; 6]) -> f64 {
    let dx = f64::from((bounds[0] - point.x).max(0.0).max(point.x - bounds[2]));
    let dy = f64::from((bounds[4] - point.y).max(0.0).max(point.y - bounds[5]));
    let dz = f64::from((bounds[1] - point.z).max(0.0).max(point.z - bounds[3]));
    dx * dx + dy * dy + dz * dz
}

fn closest_point_on_segment(point: Vec3f, start: Vec3f, end: Vec3f) -> Vec3f {
    let segment = subtract(end, start);
    let segment_length_squared = segment.x * segment.x + segment.y * segment.y + segment.z * segment.z;
    if segment_length_squared == 0.0 {
        return start;
    }
    let from_start = subtract(point, start);
    let projection =
        (from_start.x * segment.x + from_start.y * segment.y + from_start.z * segment.z) / segment_length_squared;
    let clamped_projection = projection.clamp(0.0, 1.0);
    Vec3f::new(
        start.x + segment.x * clamped_projection,
        start.y + segment.y * clamped_projection,
        start.z + segment.z * clamped_projection,
    )
}

fn distance(a: Vec3f, b: Vec3f) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn add(a: Vec3f, b: Vec3f) -> Vec3f {
    Vec3f::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

fn scale(value: Vec3f, factor: f32) -> Vec3f {
    Vec3f::new(value.x * factor, value.y * factor, value.z * factor)
}

fn normalize(value: Vec3f) -> Vec3f {
    let length = distance(value, Vec3f::ZERO);
    scale(value, 1.0 / length)
}

fn sight_sphere_hit(origin: Vec3f, direction: Vec3f, center: Vec3f, radius: f32, max_range: f32) -> Option<f32> {
    let relative = subtract(origin, center);
    let projection = relative.x * direction.x + relative.y * direction.y + relative.z * direction.z;
    let offset = relative.x * relative.x + relative.y * relative.y + relative.z * relative.z - radius * radius;
    let discriminant = projection * projection - offset;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    // Both intersections behind the origin miss the forward ray. Keep a
    // zero-distance hit when the eye is inside or on the sphere.
    if -projection + root < 0.0 {
        return None;
    }
    let hit = (-projection - root).max(0.0);
    (hit <= max_range).then_some(hit)
}

fn sight_box_hit(origin: Vec3f, direction: Vec3f, bounds: [f32; 6], max_range: f32) -> Option<f32> {
    let mut entry = 0.0_f32;
    let mut exit = max_range;
    for (position, velocity, minimum, maximum) in [
        (origin.x, direction.x, bounds[0], bounds[2]),
        (origin.y, direction.y, bounds[4], bounds[5]),
        (origin.z, direction.z, bounds[1], bounds[3]),
    ] {
        if velocity.abs() <= f32::EPSILON {
            if position < minimum || position > maximum {
                return None;
            }
        } else {
            let near = (minimum - position) / velocity;
            let far = (maximum - position) / velocity;
            entry = entry.max(near.min(far));
            exit = exit.min(near.max(far));
            if entry > exit {
                return None;
            }
        }
    }
    Some(entry)
}

fn within_vision_cone(observer: &WorldObject, target_pos: Vec3f) -> bool {
    let relative = subtract(target_pos, observer.position);
    if relative.x == 0.0 && relative.z == 0.0 {
        return true;
    }
    let bearing = relative.z.atan2(relative.x);
    let gaze = observer.body_yaw + observer.head_yaw;
    let delta = (bearing - gaze + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    delta.abs() <= VISION_HALF_ANGLE
}

fn ray_xz_bounds(origin: Vec3f, direction: Vec3f, range: f32) -> (f32, f32, f32, f32) {
    let end_x = origin.x + direction.x * range;
    let end_z = origin.z + direction.z * range;
    (origin.x.min(end_x) - 1e-4, origin.x.max(end_x) + 1e-4, origin.z.min(end_z) - 1e-4, origin.z.max(end_z) + 1e-4)
}

fn perception_cell(position: Vec3f) -> CellKey {
    let scale = 1.0 / HEADLESS_VISION_RADIUS;
    ((position.x * scale).floor() as i32, (position.y * scale).floor() as i32, (position.z * scale).floor() as i32)
}

fn perception_cell_box(min: Vec3f, max: Vec3f, max_cells: i64) -> Option<(CellKey, CellKey)> {
    let min_c = perception_cell(min);
    let max_c = perception_cell(max);
    let dx = i64::from(max_c.0) - i64::from(min_c.0) + 1;
    let dy = i64::from(max_c.1) - i64::from(min_c.1) + 1;
    let dz = i64::from(max_c.2) - i64::from(min_c.2) + 1;
    (dx > 0 && dy > 0 && dz > 0 && dx * dy * dz <= max_cells).then_some((min_c, max_c))
}

fn grid_cell_2d(position: Vec3f, size: f32) -> CellKey {
    ((position.x / size).floor() as i32, 0, (position.z / size).floor() as i32)
}

struct NonvisualCellBounds {
    minimum: CellKey,
    maximum: CellKey,
    cell_count: u64,
}

/// Union of touch support and both actual rounded lateral odor samples.
/// Widen in f64 before flooring so f32 distance/subtraction rounding cannot
/// drop a boundary contact. Eight f32 epsilons cover the three squared terms,
/// their additions and sqrt. Effective support radii are at least 0.75, so
/// squared-distance underflow cannot remove a boundary candidate.
/// The odor cube reaches at least 8.25 from the observer at ordinary positions.
fn nonvisual_cell_bounds(observer: Vec3f, samples: [Vec3f; 2], contact_radius: f32) -> Option<NonvisualCellBounds> {
    let mut minimum = [i32::MAX; 3];
    let mut maximum = [i32::MIN; 3];
    for (center, radius) in
        [(observer, contact_radius), (samples[0], HEADLESS_VISION_RADIUS), (samples[1], HEADLESS_VISION_RADIUS)]
    {
        if !radius.is_finite() || radius < HEADLESS_CONTACT_RADIUS {
            return None;
        }
        let radius = f64::from(radius) * (1.0 + 8.0 * f64::from(f32::EPSILON));
        for (axis, coordinate) in [center.x, center.y, center.z].into_iter().enumerate() {
            if !coordinate.is_finite() {
                return None;
            }
            let coordinate = f64::from(coordinate);
            let scale = f64::from(HEADLESS_VISION_RADIUS);
            minimum[axis] = minimum[axis].min(((coordinate - radius) / scale).floor() as i32);
            maximum[axis] = maximum[axis].max(((coordinate + radius) / scale).floor() as i32);
        }
    }
    let mut cell_count = 1_u64;
    for axis in 0..3 {
        let width = (i64::from(maximum[axis]) - i64::from(minimum[axis]) + 1) as u64;
        cell_count = cell_count.checked_mul(width)?;
    }
    Some(NonvisualCellBounds {
        minimum: (minimum[0], minimum[1], minimum[2]),
        maximum: (maximum[0], maximum[1], maximum[2]),
        cell_count,
    })
}

fn subtract(a: Vec3f, b: Vec3f) -> Vec3f {
    Vec3f::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

fn proximity_salience(distance: f32, radius: f32) -> f32 {
    if radius <= 0.0 {
        return 0.0;
    }
    (1.0 - distance / radius).clamp(0.0, 1.0)
}

fn scale_sensory_group<const N: usize>(values: &mut [f32; N], gain: f32) {
    for value in values {
        *value = (*value * gain).clamp(0.0, 1.0);
    }
}

fn signed_turn(from: f32, to: f32) -> f32 {
    let delta = to - from;
    let angle = delta.sin().atan2(delta.cos());
    // Resolve the antipode identically for +PI, -PI and signed zero.
    if std::f32::consts::PI - angle.abs() <= 4. * f32::EPSILON {
        std::f32::consts::PI
    } else {
        angle
    }
}

fn step_toward(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let delta = subtract(target, start);
    let length = distance(start, target);
    if length <= step || length == 0.0 {
        target
    } else {
        Vec3f::new(
            start.x + delta.x / length * step,
            start.y + delta.y / length * step,
            start.z + delta.z / length * step,
        )
    }
}

fn step_toward_planar(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let dx = target.x - start.x;
    let dz = target.z - start.z;
    let length = dx.hypot(dz);
    if length <= step || length == 0.0 {
        Vec3f::new(target.x, start.y, target.z)
    } else {
        Vec3f::new(start.x + dx / length * step, start.y, start.z + dz / length * step)
    }
}

fn step_away(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let delta = subtract(start, target);
    let length = distance(start, target);
    if length == 0.0 {
        Vec3f::new(start.x + step, start.y, start.z)
    } else {
        Vec3f::new(
            start.x + delta.x / length * step,
            start.y + delta.y / length * step,
            start.z + delta.z / length * step,
        )
    }
}

fn step_away_planar(start: Vec3f, target: Vec3f, step: f32) -> Vec3f {
    let dx = start.x - target.x;
    let dz = start.z - target.z;
    let length = dx.hypot(dz);
    if length == 0.0 {
        Vec3f::new(start.x + step, start.y, start.z)
    } else {
        Vec3f::new(start.x + dx / length * step, start.y, start.z + dz / length * step)
    }
}

#[cfg(test)]
fn test_island_v2_world(seed: u64, founders: u16) -> HeadlessWorld {
    let config = crate::CanonicalNewGameConfig::phase3(seed, founders).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut w = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
    w.enable_island_v2_for_new_game().unwrap();
    w
}

#[cfg(test)]
fn test_json_reload(world: &HeadlessWorld) -> HeadlessWorld {
    let state = world.save_state();
    let restored = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(state, restored);
    let restored = HeadlessWorld::from_save_state(&restored).unwrap();
    assert_eq!(world.canonical_signature_digest().unwrap(), restored.canonical_signature_digest().unwrap());
    restored
}

#[cfg(test)]
fn test_founder_record(seed: u64, organism_id: OrganismId, world_entity_id: WorldEntityId) -> WorldOrganismRecord {
    let genome = alife_core::CreatureGenome::early_mammal_founder(
        seed,
        alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biochemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    WorldOrganismRecord::new(organism_id, world_entity_id, genome, phenotype, biochemistry, Tick::ZERO).unwrap()
}

#[cfg(test)]
fn test_channel_cmd(
    channel: MotorChannel,
    primitive: ActionId,
    target: Option<alife_core::ActionTarget>,
    direction: Vec3f,
    confidence: f32,
) -> ChannelCommand {
    ChannelCommand::new(
        channel,
        primitive,
        target,
        direction,
        Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        0.0,
        Confidence::new(confidence).unwrap(),
        0,
    )
    .unwrap()
}

#[cfg(test)]
mod task_6_factorized_motor_tests {
    use super::*;
    const ORGANISM_ID: OrganismId = OrganismId(7);
    fn prepared_world() -> (HeadlessWorld, WorldEntityId, WorldEntityId, MotorCommandBundle) {
        let mut world = HeadlessScenarioBuilder::new(36_001)
            .agent("agent", ORGANISM_ID, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let (agent, food) = (world.entity_id("agent").unwrap(), world.entity_id("food").unwrap());
        world.register_organism_record(test_founder_record(0xE10_3601, ORGANISM_ID, agent)).unwrap();
        let target = Some(alife_core::ActionTarget::new(Some(food), None));
        let bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(1).unwrap(),
            Tick::ZERO,
            vec![
                test_channel_cmd(MotorChannel::Manipulation, HeadlessActionIds::EAT, target, Vec3f::ZERO, 0.9),
                test_channel_cmd(
                    MotorChannel::Locomotion,
                    HeadlessActionIds::APPROACH,
                    target,
                    Vec3f::new(1.0, 0.0, 0.0),
                    0.9,
                ),
            ],
        )
        .unwrap();
        (world, agent, food, bundle)
    }
    fn hold_food_for_meal(world: &mut HeadlessWorld, food: WorldEntityId) {
        let grab =
            HeadlessWorldCommand::structured(ORGANISM_ID, HeadlessActionIds::GRAB, ActionKind::Hold, Some(food), None)
                .unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM_ID));
        assert!(!world.entity(food).unwrap().consumed);
    }

    #[test]
    fn rest_motion_normalization_preserves_doses_and_detects_cancelled_paths() {
        let event = BodyEventDelta {
            energy: -0.12,
            damage: 0.02,
            temperature_stress: 0.03,
            nutrition: 0.04,
            ingested_repair_v1: 0.0,
            social_contact: 0.05,
            player_reward: 0.06,
            social_disapproval_v1: 0.0,
            play_stimulation: 0.07,
            perceived_novelty: 0.08,
            investigation: 0.09,
            sleep_recovery: 1.0,
            mating_opportunity: 0.11,
            mate_scent: 0.12,
        };
        assert_eq!(normalize_sleep_recovery_for_motion(event, []), event);
        assert_eq!(normalize_sleep_recovery_for_motion(event, [Vec3f::ZERO]), event);
        let expected = BodyEventDelta { sleep_recovery: 0.0, ..event };
        let (outward, return_path) = (Vec3f::new(0.1, 0.0, 0.0), Vec3f::new(-0.1, 0.0, 0.0));
        assert_eq!(normalize_sleep_recovery_for_motion(event, [outward]), expected);
        assert_eq!(normalize_sleep_recovery_for_motion(event, [outward, return_path]), expected);
        assert_eq!(normalize_sleep_recovery_for_motion(expected, [return_path]), expected);
    }

    #[test]
    fn factorized_bundle_executes_as_one_joint_transaction_and_rolls_back() {
        let (mut world, agent, food, bundle) = prepared_world();
        hold_food_for_meal(&mut world, food);
        let biology_before = *world.organism_registry().get(ORGANISM_ID).unwrap().biochemistry();
        let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();
        assert_eq!((&receipt.bundle, receipt.outcome_tick, receipt.succeeded), (&bundle, Tick::new(1), true));
        assert_eq!((receipt.joint.channel_observations.len(), receipt.channel_receipts.len()), (1, 2));
        assert_eq!(receipt.channel_receipts[0].command.channel, MotorChannel::Locomotion);
        let expected_bio = biology_before
            .advance(Tick::new(1), receipt.body_event, world.organism_registry().get(ORGANISM_ID).unwrap().phenotype())
            .unwrap();
        assert_eq!(receipt.biology_after, expected_bio);
        assert!(world.entity(food).unwrap().is_consumed());

        let mut conflicting = world.clone();
        let conflicting_bio = *conflicting.organism_registry().get(ORGANISM_ID).unwrap().biochemistry();
        let events =
            BTreeMap::from([(ORGANISM_ID.raw(), BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })]);
        assert_eq!(conflicting.try_advance_tick_with_body_events(&events), Err(ContractError::NonMonotonicTick));
        assert_eq!(conflicting.tick(), Tick::ZERO);
        assert_eq!(*conflicting.organism_registry().get(ORGANISM_ID).unwrap().biochemistry(), conflicting_bio);
        assert_eq!(world.try_advance_tick_with_body_events(&BTreeMap::new()).unwrap(), Tick::new(1));
        assert_eq!(*world.organism_registry().get(ORGANISM_ID).unwrap().biochemistry(), receipt.biology_after);

        let (mut w, a, _, _) = prepared_world();
        let (sig, objs) = (w.canonical_signature_digest().unwrap(), w.object_snapshots());
        for (seq, ch) in [(2, MotorChannel::Orientation), (3, MotorChannel::SpeciesSpecific(9))] {
            let bad = MotorCommandBundle::new(
                ORGANISM_ID,
                alife_core::ExperienceSequenceId::new(seq).unwrap(),
                Tick::ZERO,
                vec![test_channel_cmd(ch, HeadlessActionIds::EAT, None, Vec3f::ZERO, 0.9)],
            )
            .unwrap();
            assert_eq!(
                w.apply_registered_motor_bundle(&bad, a),
                Err(HeadlessMotorTransactionError::UnsupportedChannel(ch))
            );
            assert_eq!(
                (w.canonical_signature_digest().unwrap(), w.object_snapshots(), w.tick()),
                (sig, objs.clone(), Tick::ZERO)
            );
        }

        let (mut domain_world, domain_agent, domain_food, _) = prepared_world();
        let domain_bundle = MotorCommandBundle::new(
            ORGANISM_ID,
            alife_core::ExperienceSequenceId::new(4).unwrap(),
            Tick::ZERO,
            vec![test_channel_cmd(
                MotorChannel::Locomotion,
                HeadlessActionIds::EAT,
                Some(alife_core::ActionTarget::new(Some(domain_food), None)),
                Vec3f::new(1.0, 0.0, 0.0),
                0.9,
            )],
        )
        .unwrap();
        let domain_receipt = domain_world.apply_registered_motor_bundle(&domain_bundle, domain_agent).unwrap();
        assert_eq!(domain_receipt.bundle, domain_bundle);
        assert_eq!(domain_receipt.channel_receipts.len(), 1);
        assert_eq!(domain_receipt.channel_receipts[0].command.channel, MotorChannel::Locomotion);
        assert!(!domain_world.entity(domain_food).unwrap().is_consumed());

        let (mut failing_world, failing_agent, failing_food, failing_bundle) = prepared_world();
        hold_food_for_meal(&mut failing_world, failing_food);
        let (before_sig, before_objs, before_rec) = (
            failing_world.canonical_signature_digest().unwrap(),
            failing_world.object_snapshots(),
            failing_world.organism_registry().get(ORGANISM_ID).unwrap().clone(),
        );
        failing_world.inject_post_action_failure();
        assert_eq!(
            failing_world.apply_registered_motor_bundle(&failing_bundle, failing_agent),
            Err(HeadlessMotorTransactionError::Contract(ContractError::InvalidDecisionEvidence))
        );
        assert_eq!(
            (
                failing_world.canonical_signature_digest().unwrap(),
                failing_world.object_snapshots(),
                failing_world.organism_registry().get(ORGANISM_ID),
                failing_world.tick(),
            ),
            (before_sig, before_objs, Some(&before_rec), Tick::ZERO)
        );
    }
}

#[cfg(test)]
mod task_3_2a_tests {
    use super::*;
    const LOW: OrganismId = OrganismId(7);
    const HIGH: OrganismId = OrganismId(19);
    fn world_with_order(order: &[OrganismId]) -> HeadlessWorld {
        let mut world = HeadlessScenarioBuilder::new(41_001)
            .agent("agent-low", LOW, Vec3f::ZERO)
            .agent("agent-high", HIGH, Vec3f::new(0.5, 0.0, 0.0))
            .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
            .terrain_zone(1, "meadow", TerrainZoneKind::Meadow, Vec3f::ZERO, 3.0, 0.8, 0.0)
            .track_resource("food", 1, 1, 4)
            .build()
            .unwrap();
        let (low_ent, high_ent) = (world.entity_id("agent-low").unwrap(), world.entity_id("agent-high").unwrap());
        for &id in order {
            let ent = if id == LOW { low_ent } else { high_ent };
            world.register_organism_record(test_founder_record(0xE10_4100 + id.raw(), id, ent)).unwrap();
        }
        world
    }
    fn consume_and_prepare(world: &mut HeadlessWorld) -> WorldEntityId {
        let food = world.entity_id("food").unwrap();
        let grab =
            HeadlessWorldCommand::structured(LOW, HeadlessActionIds::GRAB, ActionKind::Hold, Some(food), None).unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        let result = world.apply_command(&HeadlessWorldCommand::eat(LOW, food).unwrap()).unwrap();
        assert!(
            result.execution.succeeded
                && result.body_event.nutrition == 0.6
                && world.entity(food).unwrap().is_consumed()
        );
        world
            .emit_player_tokens(None, Vec3f::new(-1.0, 0.0, 0.0), vec![alife_core::LanguageTokenId::new(42).unwrap()])
            .unwrap();
        food
    }
    fn rec(world: &HeadlessWorld, id: OrganismId) -> WorldOrganismRecord {
        world.organism_registry().get(id).unwrap().clone()
    }

    #[test]
    fn try_advance_tick_updates_all_registered_biology_and_resource_lifecycle_in_stable_order_and_rolls_back_late_failure(
    ) {
        let mut forward = world_with_order(&[LOW, HIGH]);
        let mut reverse = world_with_order(&[HIGH, LOW]);
        let (forward_food, reverse_food) = (consume_and_prepare(&mut forward), consume_and_prepare(&mut reverse));
        let (before_low, before_high) = (rec(&forward, LOW), rec(&forward, HIGH));
        let expected_low =
            before_low.biochemistry().advance(Tick::new(1), BodyEventDelta::zero(), before_low.phenotype()).unwrap();
        let expected_high =
            before_high.biochemistry().advance(Tick::new(1), BodyEventDelta::zero(), before_high.phenotype()).unwrap();

        let mut late_failure = forward.clone();
        let snap = (
            late_failure.tick(),
            rec(&late_failure, LOW),
            rec(&late_failure, HIGH),
            late_failure.object_snapshots(),
            late_failure.ecology().clone(),
            late_failure.ecology_metrics(),
            late_failure.audible_utterances(),
            late_failure.last_touched_entities.clone(),
            late_failure.last_action_result.clone(),
            late_failure.canonical_signature_digest().unwrap(),
        );
        late_failure.inject_tick_late_failure_after_first_organism_for_test();
        assert_eq!(late_failure.try_advance_tick(), Err(ContractError::InvalidDecisionEvidence));
        assert_eq!(
            (
                late_failure.tick(),
                rec(&late_failure, LOW),
                rec(&late_failure, HIGH),
                late_failure.object_snapshots(),
                late_failure.ecology().clone(),
                late_failure.ecology_metrics(),
                late_failure.audible_utterances(),
                late_failure.last_touched_entities.clone(),
                late_failure.last_action_result.clone(),
                late_failure.canonical_signature_digest().unwrap(),
            ),
            snap
        );

        assert_eq!(
            (forward.try_advance_tick().unwrap(), reverse.try_advance_tick().unwrap()),
            (Tick::new(1), Tick::new(1))
        );
        assert_eq!(forward.organism_registry().get(LOW).unwrap().biochemistry(), &expected_low);
        assert_eq!(forward.organism_registry().get(HIGH).unwrap().biochemistry(), &expected_high);
        assert_ne!(expected_low.homeostasis, before_low.biochemistry().homeostasis);
        assert_ne!(expected_high.homeostasis, before_high.biochemistry().homeostasis);
        for (world, food) in [(&forward, forward_food), (&reverse, reverse_food)] {
            assert!(!world.entity(food).unwrap().is_consumed() && world.entity(food).unwrap().nutrition == 0.6);
            assert_eq!(world.ecology_metrics().resources_regrown, 1);
            let res = world.ecology().resources.iter().find(|r| r.object_id == food).unwrap();
            assert_eq!(
                (res.consumed_at_tick, res.last_regrown_tick, res.low_salience_marker),
                (None, Some(Tick::new(1)), false)
            );
        }
        assert_eq!(forward.canonical_signature_digest().unwrap(), reverse.canonical_signature_digest().unwrap());
        for id in [LOW, HIGH] {
            assert_eq!(rec(&forward, id), rec(&reverse, id));
        }
    }
}

#[cfg(test)]
mod task_4_3a2_tests {
    use super::*;
    mod mating_reach;
    use crate::{
        AppearanceSex::{Female, Male},
        GESTATION_TICKS,
    };
    const MATERNAL_ID: OrganismId = OrganismId(7);
    const PATERNAL_ID: OrganismId = OrganismId(19);
    const COMPATIBILITY_FAMILY_ID: u64 = 7;
    fn founder(seed: u64, compatibility_family_id: u64) -> alife_core::CreatureGenome {
        let mut genome = alife_core::CreatureGenome::early_mammal_founder(
            seed,
            alife_core::FoundationGeneticIdentity::new(
                10,
                1,
                compatibility_family_id,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        genome.reproduction.fertility = alife_core::ContinuousLocus::mean(1.0, 1.0).unwrap();
        genome
    }
    fn prepared_world(paternal_position: Vec3f, paternal_compatibility_family_id: u64) -> (HeadlessWorld, Tick) {
        let (mg, pg) =
            (founder(0xE10_43A1, COMPATIBILITY_FAMILY_ID), founder(0xE10_43B3, paternal_compatibility_family_id));
        let (mp, pp) = (mg.express().unwrap(), pg.express().unwrap());
        let period = u64::from(alife_core::BiochemistryCadence::early_mammal().reproduction_ticks);
        let next_tick = Tick(((mp.development.puberty_tick.raw() / period) + 1) * period);
        let current_tick = Tick(next_tick.raw() - 1);
        let mut world = HeadlessScenarioBuilder::new(43_002)
            .agent("parent-maternal", MATERNAL_ID, Vec3f::ZERO)
            .agent("parent-paternal", PATERNAL_ID, paternal_position)
            .build()
            .unwrap();
        world.tick = current_tick;
        let mut habitats = world.habitat_authority().clone();
        for (id, label, genome, phenotype) in
            [(MATERNAL_ID, "parent-maternal", mg, mp), (PATERNAL_ID, "parent-paternal", pg, pp)]
        {
            let entity = world.entity_id(label).unwrap();
            let bio = alife_core::BiochemistryState::new_with_age(&phenotype, current_tick, current_tick).unwrap();
            world
                .register_organism_record(
                    WorldOrganismRecord::new(id, entity, genome, phenotype.clone(), bio, Tick::ZERO).unwrap(),
                )
                .unwrap();
            world
                .organism_registry
                .with_biology_mut(id, |b| {
                    b.apply_chemical_overrides(
                        &phenotype,
                        &alife_core::ChemicalOverrides {
                            reproductive_drive: Some(1.0),
                            developmental_hormone: Some(1.0),
                            ..Default::default()
                        },
                    )
                    .map_err(crate::OrganismRegistryError::InvalidRecord)
                })
                .unwrap();
            habitats.register_creature(id, crate::habitat::HabitatId::DEFAULT_WILD, Tick::ZERO).unwrap();
        }
        world.replace_habitat_authority(habitats).unwrap();
        mating_reach::set_pair_sexes(&mut world, Female, Male);
        (world, next_tick)
    }
    fn records(world: &HeadlessWorld) -> Vec<WorldOrganismRecord> {
        let mut records = world.organism_registry().iter().cloned().collect::<Vec<_>>();
        records.sort_unstable_by_key(|record| record.organism_id().raw());
        records
    }
    fn push_partner(world: &mut HeadlessWorld) {
        let target = world.agent_entity_id(PATERNAL_ID).unwrap();
        assert!(
            world.apply_command(&HeadlessWorldCommand::push(MATERNAL_ID, target).unwrap()).unwrap().execution.succeeded
        );
    }

    #[test]
    fn nearby_ready_compatible_parents_create_one_deterministic_newborn() {
        let (mut forward, next_tick) = prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        let (mut replay, replay_next_tick) = prepared_world(Vec3f::new(0.5, 0.0, 0.0), COMPATIBILITY_FAMILY_ID);
        for (own_id, other_id) in [(MATERNAL_ID, PATERNAL_ID), (PATERNAL_ID, MATERNAL_ID)] {
            let (own, other) =
                (forward.organism_registry().get(own_id).unwrap(), forward.organism_registry().get(other_id).unwrap());
            assert_eq!(
                forward.mating_response(own_id, next_tick).unwrap(),
                own.phenotype().reproduction.mate_response(
                    own.phenotype(),
                    other.phenotype(),
                    other.biochemistry().body.health
                )
            );
        }
        let parents_before = records(&forward);
        let expected_child_id = OrganismId(forward.next_organism_id);
        let (m_gid, p_gid) = (
            forward.organism_registry().get(MATERNAL_ID).unwrap().genome().id,
            forward.organism_registry().get(PATERNAL_ID).unwrap().genome().id,
        );
        for world in [&mut forward, &mut replay] {
            push_partner(world);
        }
        assert_eq!(
            (forward.try_advance_tick().unwrap(), replay.try_advance_tick().unwrap()),
            (next_tick, replay_next_tick)
        );
        assert_eq!(forward.object_count(), 2);
        let spent: f32 = parents_before
            .iter()
            .map(|p| {
                p.biochemistry().body.energy
                    - forward.organism_registry().get(p.organism_id()).unwrap().biochemistry().body.energy
            })
            .sum();
        assert!(spent > 0.0 && spent < 0.11);
        for _ in 0..GESTATION_TICKS {
            forward.try_advance_tick().unwrap();
            replay.try_advance_tick().unwrap();
        }
        let birth_tick = Tick(next_tick.raw() + GESTATION_TICKS);
        assert_eq!((forward.object_count(), forward.organism_registry().iter().count()), (3, 3));
        let child = forward.organism_registry().get(expected_child_id).unwrap();
        let child_obj = forward.entity(child.world_entity_id()).unwrap();
        assert_eq!(
            (child_obj.kind, child_obj.organism_id, child_obj.position),
            (WorldObjectKind::Agent, Some(expected_child_id), Vec3f::ZERO)
        );
        assert_eq!(child_obj.label, format!("organism-{}", expected_child_id.raw()));
        assert_eq!(child.genome().parent_genome_ids, vec![m_gid, p_gid]);
        assert_eq!(child.phenotype(), &child.genome().express().unwrap());
        assert_eq!(
            (child.biochemistry().body.energy, child.biochemistry().development.age_ticks, child.birth_tick()),
            (1.0, Tick::ZERO, birth_tick)
        );
        assert!(child.lifecycle().is_alive() && child.genome().conception_seed != 0);
        assert_eq!((child.archive(), child.phenotype().lineage_id), (&Default::default(), child.genome().lineage_id));
        let maternal_hab = forward.habitat_authority().membership(MATERNAL_ID).unwrap().habitat_id;
        let child_mem = forward.habitat_authority().membership(expected_child_id).unwrap();
        assert_eq!((child_mem.habitat_id, child_mem.entered_tick), (maternal_hab, birth_tick));
        assert_eq!(replay.habitat_authority().membership(expected_child_id).unwrap(), child_mem);
        assert_eq!(records(&forward), records(&replay));
        assert_eq!(forward.canonical_signature_digest().unwrap(), replay.canonical_signature_digest().unwrap());
    }
}

#[cfg(test)]
mod eat_possession_tests {
    use super::*;
    use crate::{ActionLegality, ActionLegalityChecker};
    const ORGANISM: OrganismId = OrganismId(1);

    #[test]
    fn reachable_loose_food_eat_acquires_and_takes_first_bite_atomically() {
        let mut world = HeadlessScenarioBuilder::new(70_007)
            .agent("learner", ORGANISM, Vec3f::ZERO)
            .food("food", Vec3f::new(0.0, 0.0, 0.6), 0.6)
            .build()
            .unwrap();
        let food = world.entity_id("food").unwrap();
        let command = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        let position_before = world.entity(food).unwrap().position;
        assert_eq!(world.check_action(&command), ActionLegality::Legal);
        let meal = world.apply_command(&command).unwrap();
        assert_eq!((meal.command, meal.execution.succeeded, meal.phase), (command, true, ActionPhase::Completed));
        assert_eq!(
            (
                meal.execution.physical.contact,
                meal.execution.physical.target_entity,
                meal.execution.physical.displacement,
                meal.execution.physical.energy_cost.raw()
            ),
            (PhysicalContactKind::Consumed, Some(food), Vec3f::ZERO, 0.06)
        );
        assert_eq!(
            (&meal.touched_entities, meal.body_event.nutrition, meal.body_event.energy),
            (&vec![food], 0.6, 0.6 * 0.5 - 0.03)
        );
        assert_eq!(
            (meal.observation.homeostatic_delta.drives.hunger, meal.observation.frustration_delta.raw()),
            (-0.6, 0.0)
        );
        let grip = world.carry_grip(Vec3f::ZERO, 0.0);
        let obj = world.entity(food).unwrap();
        assert_eq!(
            (obj.consumed, obj.carried_by, obj.activity_hold, obj.position, obj.grounded_physical.velocity),
            (true, None, false, grip, subtract(grip, position_before))
        );
        assert_eq!(meal.grip_transfers.len(), 2);
        assert_eq!(
            (
                meal.grip_transfers[0].kind,
                meal.grip_transfers[0].previous_position,
                meal.grip_transfers[0].new_position
            ),
            (GripTransferKind::Acquired, position_before, grip)
        );
        assert_eq!(
            (meal.grip_transfers[1].kind, meal.grip_transfers[1].previous_position),
            (GripTransferKind::Consumed, grip)
        );
        assert!(world.ingestion_observations.contains_key(&ORGANISM.raw()));
        world.advance_tick();
        let stale = world.apply_command(&command).unwrap();
        assert_eq!(
            (stale.execution.succeeded, stale.phase, stale.body_event.nutrition),
            (false, ActionPhase::Attempt, 0.0)
        );
    }

    #[test]
    fn cached_terrain_vision_visibility_and_readonly_perception_match_naive_bit_exact() {
        for (label, terrain) in [("island-v1", crate::island_terrain()), ("island-v2", crate::island_v2_terrain())] {
            let positions = [
                (OrganismId(1), Vec3f::new(88.0, 0.0, 182.0), 0.35_f32),
                (OrganismId(2), Vec3f::new(93.5, 0.0, 184.0), -1.10_f32),
                (OrganismId(3), Vec3f::new(97.0, 0.0, 188.5), 2.40_f32),
            ];
            let mut b = HeadlessScenarioBuilder::new(88421);
            for (i, &(oid, pos, _)) in positions.iter().enumerate() {
                b = b.agent(&format!("a{i}"), oid, pos);
            }
            for i in 0..8 {
                b = b.food(&format!("f{i}"), Vec3f::new(89.0 + i as f32 * 1.1, 0.0, 181.5 + (i % 3) as f32 * 2.2), 0.5);
            }
            for i in 0..4 {
                b = b.obstacle(
                    &format!("obs{i}"),
                    Vec3f::new(90.0 + i as f32 * 2.0, 0.0, 183.0 + (i % 2) as f32 * 3.0),
                    0.75,
                );
            }
            let mut world = b.build().unwrap();
            world.enable_terrain_for_new_game(terrain, Vec3f::new(92.0, 0.0, 185.0)).unwrap();
            for (i, &(oid, pos, yaw)) in positions.iter().enumerate() {
                let wid = world.entity_id(&format!("a{i}")).unwrap();
                let h = world.terrain.as_ref().unwrap().surface().height(pos.x, pos.z).unwrap();
                let obj = world.objects.get_mut(&wid.raw()).unwrap();
                obj.position = Vec3f::new(pos.x, h, pos.z);
                obj.body_yaw = yaw;
                world.register_organism_record(test_founder_record(100 + i as u64, oid, wid)).unwrap();
            }
            let index = world.build_perception_batch_index().unwrap();
            for &(oid, _, _) in &positions {
                let obs = world.agent_for(oid).unwrap();
                let cache = world.build_observer_sight_cache(obs, Some(&index));
                assert_eq!(
                    world.terrain_vision_fan_naive(obs).map(f32::to_bits),
                    world.terrain_vision_fan_with_cache(obs, &cache).map(f32::to_bits),
                    "{label} oid={} fan mismatch",
                    oid.raw()
                );
                for obj in world.objects.values() {
                    if obj.id != obs.id && distance(obs.position, obj.position) <= HEADLESS_VISION_RADIUS {
                        assert_eq!(
                            world.object_in_sight(obs, obj, None),
                            world.object_in_sight_with_cache(obs, obj, Some(&index), &cache),
                            "{label} oid={} target={} visibility mismatch",
                            oid.raw(),
                            obj.id.raw()
                        );
                    }
                }
            }
            let (mut serial, mut parallel) = (world.clone(), world.clone());
            let (s_idx, p_idx) =
                (serial.build_perception_batch_index().unwrap(), parallel.build_perception_batch_index().unwrap());
            let serial_drafts: Vec<_> = positions
                .iter()
                .map(|&(oid, _, _)| {
                    let h = serial.organism_registry().get(oid).unwrap().biochemistry().homeostasis;
                    serial
                        .perception_frame_draft_indexed_with_bindings(
                            oid,
                            Tick::ZERO,
                            SensorProfile::GroundedTerrainVisionV1,
                            h,
                            &s_idx,
                        )
                        .unwrap()
                        .0
                })
                .collect();
            let staged: Vec<_> = positions
                .iter()
                .map(|&(oid, _, _)| {
                    let h = parallel.organism_registry().get(oid).unwrap().biochemistry().homeostasis;
                    parallel
                        .perception_frame_draft_readonly(
                            oid,
                            Tick::ZERO,
                            SensorProfile::GroundedTerrainVisionV1,
                            h,
                            &p_idx,
                            None,
                        )
                        .unwrap()
                })
                .collect();
            let parallel_drafts: Vec<_> =
                staged.into_iter().map(|s| parallel.commit_staged_perception_draft(s).0).collect();
            assert_eq!(serial_drafts, parallel_drafts, "{label} staged perception draft mismatch");
            assert_eq!(serial.canonical_signature_digest().unwrap(), parallel.canonical_signature_digest().unwrap());

            let (mut uncached, mut cached) = (serial.clone(), serial.clone());
            let actions: Vec<_> = serial_drafts
                .iter()
                .enumerate()
                .map(|(i, draft)| {
                    let oid = OrganismId((i + 1) as u64);
                    let wid = uncached.agent_entity_id(oid).unwrap();
                    let cand = draft
                        .candidates()
                        .iter()
                        .find(|c| c.action_id == HeadlessActionIds::APPROACH)
                        .or_else(|| draft.candidates().iter().find(|c| c.action_id == HeadlessActionIds::STEP_FORWARD))
                        .unwrap();
                    let bundle = MotorCommandBundle::new(
                        oid,
                        alife_core::ExperienceSequenceId::new(1).unwrap(),
                        Tick::ZERO,
                        vec![test_channel_cmd(
                            MotorChannel::Locomotion,
                            cand.action_id,
                            Some(cand.target),
                            Vec3f::new(1.0, 0.0, 0.0),
                            1.0,
                        )],
                    )
                    .unwrap();
                    (wid, bundle, NeuralEmissionFrame::new(Tick::ZERO, 1, Vec::new()).unwrap())
                })
                .collect();
            let uncached_r: Vec<_> = actions
                .iter()
                .map(|(wid, b, n)| {
                    uncached
                        .apply_motor_with_perceived_novelty_cached(b, *wid, n, 0.25, &[], false, false, None)
                        .unwrap()
                })
                .collect();
            let mut batch = cached.begin_registered_motor_batch().unwrap();
            let cached_r: Vec<_> = actions
                .iter()
                .map(|(wid, b, n)| batch.apply_with_perceived_novelty(b, *wid, n, 0.25, &[]).unwrap())
                .collect();
            drop(batch);
            assert_eq!(uncached_r, cached_r, "{label} cached motor batch receipt mismatch");
            assert_eq!(uncached.canonical_signature_digest().unwrap(), cached.canonical_signature_digest().unwrap());
        }
    }
}

fn sphere_distance_squared(point: Vec3f, center: Vec3f) -> f64 {
    (f64::from(point.x) - f64::from(center.x)).powi(2)
        + (f64::from(point.y) - f64::from(center.y)).powi(2)
        + (f64::from(point.z) - f64::from(center.z)).powi(2)
}

/// None means outside. Overlapping motion may only separate monotonically:
/// squared distance has derivative 2*(radial_dot + t*|delta|²). Strictly
/// interior orthogonal motion separates; at the boundary require outward motion.
/// Shared by authoritative movement and bounded steering, not static placement.
fn sphere_start_escape(start: Vec3f, delta: [f64; 3], center: Vec3f, radius: f32) -> Option<bool> {
    let separation = sphere_distance_squared(start, center);
    let radius_squared = f64::from(radius).powi(2);
    if separation > radius_squared {
        return None;
    }
    let radial_dot = (f64::from(start.x) - f64::from(center.x)) * delta[0]
        + (f64::from(start.y) - f64::from(center.y)) * delta[1]
        + (f64::from(start.z) - f64::from(center.z)) * delta[2];
    let nonzero = delta.iter().any(|component| *component != 0.0);
    Some(nonzero && (radial_dot > 0.0 || (separation < radius_squared && radial_dot == 0.0)))
}

/// Closed swept sphere for body motion only. The center remains the authored
/// object position, including elevation. One expanded radius governs admission,
/// overlap, tangency and ranking; existing overlap can only escape monotonically.
/// f64 avoids f32 discriminant cancellation.
fn motion_sphere_entry(start: Vec3f, end: Vec3f, center: Vec3f, radius: f32) -> Option<f64> {
    let delta = [
        f64::from(end.x) - f64::from(start.x),
        f64::from(end.y) - f64::from(start.y),
        f64::from(end.z) - f64::from(start.z),
    ];
    let offset = [
        f64::from(center.x) - f64::from(start.x),
        f64::from(center.y) - f64::from(start.y),
        f64::from(center.z) - f64::from(start.z),
    ];
    let radius_squared = f64::from(radius).powi(2);
    if let Some(escaping) = sphere_start_escape(start, delta, center, radius) {
        return (!escaping).then_some(0.0);
    }
    let length_squared = delta.iter().map(|v| v * v).sum::<f64>();
    if length_squared == 0.0 {
        return None;
    }
    let middle = offset.iter().zip(delta).map(|(o, d)| o * d).sum::<f64>() / length_squared;
    let squared_distance = |t: f64| offset.iter().zip(delta).map(|(o, d)| (o - t * d).powi(2)).sum::<f64>();
    if squared_distance(middle.clamp(0.0, 1.0)) > radius_squared {
        return None;
    }
    let half_span = ((radius_squared - squared_distance(middle)).max(0.0) / length_squared).sqrt();
    Some((middle - half_span).clamp(0.0, 1.0))
}

mod translation_budget;

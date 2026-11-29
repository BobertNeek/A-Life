//! Frozen foundation ABI and N2048 trainable layouts.

use std::mem::size_of;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::blake3_digest::{domain_hasher, Blake3Write};
use crate::{
    ActiveTilePolicy, BiologicalPriority, Blake3Digest, BrainCapacityClass, BrainClassId,
    BrainPhenotype, CanonicalDigestBuilder, LobeKind, LobeLayout, ProjectionType,
    ScaffoldContractError, SensorProfile, UpdateCadence,
};
use crate::{LanguageCodebookV1, LobeRegion};

const LAYOUT_DOMAIN: &[u8] = b"alife.foundation.layout-abi.v1";
const ROUTE_DOMAIN: &[u8] = b"alife.foundation.route-abi.v1";
const PLASTICITY_DOMAIN: &[u8] = b"alife.foundation.plasticity-abi.v1";
const FOUNDATION_PAYLOAD_DOMAIN: &[u8] = b"alife.foundation.weight-payload.v1";
const TRAINING_STAGE_DOMAIN: &[u8] = b"alife.foundation.training-stage.v1";
const PROMOTION_RECEIPT_DOMAIN: &[u8] = b"alife.foundation.promotion-receipt.v1";
const FOUNDATION_BOOTSTRAP_PROVENANCE_DOMAIN: &[u8] = b"alife.foundation.bootstrap-provenance.v1";
const FOUNDATION_ASSET_MAGIC_N512: [u8; 8] = *b"ALFN0512";
const FOUNDATION_ASSET_MAGIC_N2048: [u8; 8] = *b"ALFN2048";
const FOUNDATION_ASSET_CODEC_VERSION: u16 = 1;
const FOUNDATION_ASSET_MAX_WEIGHTS: usize = 65_536;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LifetimePlasticityBand {
    Fixed = 0,
    Slow = 1,
    Fast = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationSectionPolicy {
    fixed_synapses: u32,
    slow_synapses: u32,
    fast_synapses: u32,
}

impl FoundationSectionPolicy {
    pub const fn new(fixed_synapses: u32, slow_synapses: u32, fast_synapses: u32) -> Self {
        Self {
            fixed_synapses,
            slow_synapses,
            fast_synapses,
        }
    }

    pub const fn count(self, band: LifetimePlasticityBand) -> u32 {
        match band {
            LifetimePlasticityBand::Fixed => self.fixed_synapses,
            LifetimePlasticityBand::Slow => self.slow_synapses,
            LifetimePlasticityBand::Fast => self.fast_synapses,
        }
    }

    pub const fn total_synapses(self) -> u32 {
        self.fixed_synapses + self.slow_synapses + self.fast_synapses
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct N2048FoundationRouteSpec {
    source_lobe: LobeKind,
    target_lobe: LobeKind,
    synapse_count: u32,
    section_policy: FoundationSectionPolicy,
    projection_type: ProjectionType,
    active_tile_policy: ActiveTilePolicy,
    update_cadence: UpdateCadence,
    priority: BiologicalPriority,
}

impl N2048FoundationRouteSpec {
    #[allow(clippy::too_many_arguments)]
    const fn new(
        source_lobe: LobeKind,
        target_lobe: LobeKind,
        synapse_count: u32,
        section_policy: FoundationSectionPolicy,
        projection_type: ProjectionType,
        update_cadence: UpdateCadence,
        priority: BiologicalPriority,
    ) -> Self {
        Self {
            source_lobe,
            target_lobe,
            synapse_count,
            section_policy,
            projection_type,
            active_tile_policy: ActiveTilePolicy::EssentialReservation,
            update_cadence,
            priority,
        }
    }

    pub const fn source_lobe(self) -> LobeKind {
        self.source_lobe
    }
    pub const fn target_lobe(self) -> LobeKind {
        self.target_lobe
    }
    pub const fn synapse_count(self) -> u32 {
        self.synapse_count
    }
    pub const fn section_policy(self) -> FoundationSectionPolicy {
        self.section_policy
    }
    pub const fn projection_type(self) -> ProjectionType {
        self.projection_type
    }
    pub const fn active_tile_policy(self) -> ActiveTilePolicy {
        self.active_tile_policy
    }
    pub const fn update_cadence(self) -> UpdateCadence {
        self.update_cadence
    }
    pub const fn priority(self) -> BiologicalPriority {
        self.priority
    }
}

const fn slow(count: u32) -> FoundationSectionPolicy {
    FoundationSectionPolicy::new(0, count, 0)
}

const fn fast(count: u32) -> FoundationSectionPolicy {
    FoundationSectionPolicy::new(0, 0, count)
}

const N2048_ROUTES: [N2048FoundationRouteSpec; 15] = [
    N2048FoundationRouteSpec::new(
        LobeKind::PerceptualIntegration,
        LobeKind::TemporalPredictive,
        3_584,
        slow(3_584),
        ProjectionType::FeedForward,
        UpdateCadence::Hot60Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::SocialCommunication,
        LobeKind::TemporalPredictive,
        3_072,
        slow(3_072),
        ProjectionType::FeedForward,
        UpdateCadence::Hot15To60Hz,
        BiologicalPriority::High,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::InteroceptiveMotivational,
        LobeKind::FlexibleReserve,
        1_024,
        slow(1_024),
        ProjectionType::Homeostatic,
        UpdateCadence::Hot10To30Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::FlexibleReserve,
        LobeKind::TemporalPredictive,
        1_024,
        slow(1_024),
        ProjectionType::Modulatory,
        UpdateCadence::Hot10To30Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::FlexibleReserve,
        LobeKind::ActionPlanning,
        768,
        slow(768),
        ProjectionType::Homeostatic,
        UpdateCadence::Hot10To30Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::TemporalPredictive,
        LobeKind::ActionPlanning,
        3_072,
        FoundationSectionPolicy::new(0, 2_048, 1_024),
        ProjectionType::MotorProposal,
        UpdateCadence::Hot60Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::ActionPlanning,
        LobeKind::ActionPlanning,
        1_536,
        slow(1_536),
        ProjectionType::LateralInhibition,
        UpdateCadence::Hot60Hz,
        BiologicalPriority::Essential,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::TemporalPredictive,
        LobeKind::WorkingContextExecutive,
        1_536,
        fast(1_536),
        ProjectionType::FeedForward,
        UpdateCadence::Hot15To60Hz,
        BiologicalPriority::High,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::WorkingContextExecutive,
        LobeKind::TemporalPredictive,
        1_536,
        fast(1_536),
        ProjectionType::Feedback,
        UpdateCadence::Hot15To60Hz,
        BiologicalPriority::High,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::TemporalPredictive,
        LobeKind::MemoryInterface,
        1_536,
        fast(1_536),
        ProjectionType::FeedForward,
        UpdateCadence::Hot5To15Hz,
        BiologicalPriority::Normal,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::MemoryInterface,
        LobeKind::TemporalPredictive,
        1_536,
        fast(1_536),
        ProjectionType::Feedback,
        UpdateCadence::Hot5To15Hz,
        BiologicalPriority::Normal,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::TemporalPredictive,
        LobeKind::MultimodalAssociation,
        1_536,
        fast(1_536),
        ProjectionType::FeedForward,
        UpdateCadence::Hot5To15Hz,
        BiologicalPriority::Normal,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::MultimodalAssociation,
        LobeKind::TemporalPredictive,
        1_536,
        fast(1_536),
        ProjectionType::Feedback,
        UpdateCadence::Hot5To15Hz,
        BiologicalPriority::Normal,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::MultimodalAssociation,
        LobeKind::WorkingContextExecutive,
        768,
        fast(768),
        ProjectionType::FeedForward,
        UpdateCadence::Hot15To60Hz,
        BiologicalPriority::High,
    ),
    N2048FoundationRouteSpec::new(
        LobeKind::WorkingContextExecutive,
        LobeKind::MultimodalAssociation,
        512,
        fast(512),
        ProjectionType::Feedback,
        UpdateCadence::Hot15To60Hz,
        BiologicalPriority::High,
    ),
];

/// One source-ABI coordinate shard inside a current logical N2048 route.
/// Offsets are relative to the current v2 source and target homologues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct N2048CoordinateSegmentV1 {
    source_offset: u32,
    source_len: u32,
    target_offset: u32,
    target_len: u32,
    synapse_count: u32,
    legacy_route_ordinal: u16,
}

impl N2048CoordinateSegmentV1 {
    const fn new(
        source_offset: u32,
        source_len: u32,
        target_offset: u32,
        target_len: u32,
        synapse_count: u32,
        legacy_route_ordinal: u16,
    ) -> Self {
        Self {
            source_offset,
            source_len,
            target_offset,
            target_len,
            synapse_count,
            legacy_route_ordinal,
        }
    }

    pub(crate) const fn source_offset(self) -> u32 {
        self.source_offset
    }
    pub(crate) const fn source_len(self) -> u32 {
        self.source_len
    }
    pub(crate) const fn target_offset(self) -> u32 {
        self.target_offset
    }
    pub(crate) const fn target_len(self) -> u32 {
        self.target_len
    }
    pub(crate) const fn synapse_count(self) -> u32 {
        self.synapse_count
    }
    pub(crate) const fn legacy_route_ordinal(self) -> u16 {
        self.legacy_route_ordinal
    }
}

const N2048_SEGMENT_ROUTE_0: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 256, 0, 448, 3_584, 0)];
const N2048_SEGMENT_ROUTE_1: [N2048CoordinateSegmentV1; 2] = [
    N2048CoordinateSegmentV1::new(0, 128, 0, 448, 1_536, 1),
    N2048CoordinateSegmentV1::new(128, 128, 0, 448, 1_536, 2),
];
const N2048_SEGMENT_ROUTE_2: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 128, 0, 96, 1_024, 3)];
const N2048_SEGMENT_ROUTE_3: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 96, 0, 448, 1_024, 4)];
const N2048_SEGMENT_ROUTE_4: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 96, 0, 224, 768, 5)];
const N2048_SEGMENT_ROUTE_5: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 448, 0, 224, 3_072, 6)];
const N2048_SEGMENT_ROUTE_6: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 224, 0, 224, 1_536, 7)];
const N2048_SEGMENT_ROUTE_7: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 448, 0, 128, 1_536, 8)];
const N2048_SEGMENT_ROUTE_8: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 128, 0, 448, 1_536, 9)];
const N2048_SEGMENT_ROUTE_9: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 448, 0, 256, 1_536, 10)];
const N2048_SEGMENT_ROUTE_10: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 256, 0, 448, 1_536, 11)];
const N2048_SEGMENT_ROUTE_11: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 448, 0, 256, 1_536, 12)];
const N2048_SEGMENT_ROUTE_12: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 256, 0, 448, 1_536, 13)];
const N2048_SEGMENT_ROUTE_13: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 256, 0, 128, 768, 14)];
const N2048_SEGMENT_ROUTE_14: [N2048CoordinateSegmentV1; 1] =
    [N2048CoordinateSegmentV1::new(0, 128, 0, 256, 512, 15)];

const N2048_COORDINATE_SEGMENTS: [&[N2048CoordinateSegmentV1]; 15] = [
    &N2048_SEGMENT_ROUTE_0,
    &N2048_SEGMENT_ROUTE_1,
    &N2048_SEGMENT_ROUTE_2,
    &N2048_SEGMENT_ROUTE_3,
    &N2048_SEGMENT_ROUTE_4,
    &N2048_SEGMENT_ROUTE_5,
    &N2048_SEGMENT_ROUTE_6,
    &N2048_SEGMENT_ROUTE_7,
    &N2048_SEGMENT_ROUTE_8,
    &N2048_SEGMENT_ROUTE_9,
    &N2048_SEGMENT_ROUTE_10,
    &N2048_SEGMENT_ROUTE_11,
    &N2048_SEGMENT_ROUTE_12,
    &N2048_SEGMENT_ROUTE_13,
    &N2048_SEGMENT_ROUTE_14,
];

pub(crate) fn n2048_coordinate_segments(
    route_index: usize,
) -> Result<&'static [N2048CoordinateSegmentV1], ScaffoldContractError> {
    N2048_COORDINATE_SEGMENTS
        .get(route_index)
        .copied()
        .ok_or(ScaffoldContractError::PhenotypeCompile)
}

pub(crate) fn n2048_coordinate_migration_recipe_digest() -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.foundation.n2048-v1-to-v2-coordinates.v1");
    let layout = N2048FoundationLayoutV1::lobe_layout();
    digest.write_sequence_len(N2048_COORDINATE_SEGMENTS.len());
    for (route_index, segments) in N2048_COORDINATE_SEGMENTS.iter().enumerate() {
        let spec = N2048_ROUTES[route_index];
        let source = layout
            .region(spec.source_lobe())
            .expect("N2048 migration source lobe is present");
        let target = layout
            .region(spec.target_lobe())
            .expect("N2048 migration target lobe is present");
        digest.write_u16(route_index as u16);
        digest.write_u16(spec.source_lobe().raw());
        digest.write_u16(spec.target_lobe().raw());
        digest.write_u32(source.start);
        digest.write_u32(source.len);
        digest.write_u32(target.start);
        digest.write_u32(target.len);
        digest.write_u32(spec.synapse_count());
        digest.write_sequence_len(segments.len());
        for segment in *segments {
            digest.write_u32(segment.source_offset);
            digest.write_u32(segment.source_len);
            digest.write_u32(segment.target_offset);
            digest.write_u32(segment.target_len);
            digest.write_u32(segment.synapse_count);
            digest.write_u16(segment.legacy_route_ordinal);
        }
    }
    digest.finish256()
}

pub struct N2048FoundationLayoutV1;

impl N2048FoundationLayoutV1 {
    pub const NEURON_COUNT: u32 = 2_048;
    pub const RECURRENT_SYNAPSE_COUNT: u32 = 24_576;
    pub const ACTION_DECODER_SYNAPSE_COUNT: u32 = 4_096;
    pub const CANDIDATE_DECODER_SYNAPSE_COUNT: u32 = 3_072;
    pub const CANDIDATE_FAMILY_COUNT: u16 = 8;
    pub const CANDIDATE_MOTOR_UNITS_PER_FAMILY: u16 = 16;
    pub const SPEECH_DECODER_SYNAPSE_COUNT: u32 = 1_024;
    pub const MEMORY_DECODER_SYNAPSE_COUNT: u32 = 4_096;
    pub const MEMORY_DECODER_INPUT_WIDTH: u16 = 64;
    pub const MEMORY_DECODER_OUTPUT_WIDTH: u16 = 64;

    pub fn lobe_layout() -> LobeLayout {
        // Keep the frozen v1 neuron ranges while projecting them into the nine
        // permanent v2 homologues. The two contiguous communication regions
        // are one v2 authority, not duplicate lobe records.
        let regions_and_lengths = [
            (LobeKind::PerceptualIntegration, 256),
            (LobeKind::InteroceptiveMotivational, 128),
            (LobeKind::SocialCommunication, 256),
            (LobeKind::MultimodalAssociation, 256),
            (LobeKind::TemporalPredictive, 448),
            (LobeKind::MemoryInterface, 256),
            (LobeKind::WorkingContextExecutive, 128),
            (LobeKind::ActionPlanning, 224),
            (LobeKind::FlexibleReserve, 96),
        ];
        let mut cursor = 0_u32;
        let mut regions = Vec::with_capacity(LobeKind::ALL.len());
        for (kind, len) in regions_and_lengths {
            regions.push(LobeRegion::enabled(kind, cursor, len));
            cursor += len;
        }
        debug_assert_eq!(cursor, Self::NEURON_COUNT);
        let layout = LobeLayout { regions };
        debug_assert!(layout.validate_for_neuron_count(Self::NEURON_COUNT).is_ok());
        layout
    }

    pub const fn route_specs() -> &'static [N2048FoundationRouteSpec] {
        &N2048_ROUTES
    }

    pub fn route_abi_digest() -> Blake3Digest {
        route_digest(Self::route_specs())
    }

    pub fn plasticity_abi_digest() -> Blake3Digest {
        plasticity_digest(Self::route_specs())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationLayoutId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationId(u64);

impl FoundationId {
    pub const N512_V1: Self = Self(0x004E_3531_325F_5631);
    pub const N512_READOUT_CANDIDATE_V1: Self = Self(0x4E35_3132_5243_0001);
    pub const N2048_V1: Self = Self(0x4E32_3034_385F_5631);
    pub const N2048_EXPERIMENTAL_GRAPH_V1: Self = Self(0x4E32_3034_3845_0001);
    pub const N2048_EXPERIMENTAL_ANCHORED_V2: Self = Self(0x4E32_3034_3845_0002);
    pub const N2048_EXPERIMENTAL_SIGNED_MOTOR_V3: Self = Self(0x4E32_3034_3845_0003);

    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationVersion(u32);

impl FoundationVersion {
    pub const V1: Self = Self(1);

    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationCompatibilityFamilyId(u64);

impl FoundationCompatibilityFamilyId {
    pub const N512_FOUNDATION: Self = Self(0x4E35_3132_5F00_FA11);
    pub const N2048_FOUNDATION: Self = Self(0x4E32_3034_385F_FA11);
    pub const N2048_EXPERIMENTAL_GRAPH: Self = Self(0x4E32_3034_3845_FA11);
    pub const N2048_EXPERIMENTAL_ANCHORED: Self = Self(0x4E32_3034_3845_FA12);
    pub const N2048_EXPERIMENTAL_SIGNED_MOTOR: Self = Self(0x4E32_3034_3845_FA13);

    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationWeightAssetRef {
    digest: Blake3Digest,
    weight_count: u32,
}

/// Training-curriculum identity bound into an immutable foundation payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrainingStageManifest {
    schema_version: u16,
    curriculum_version: u32,
    evaluation_version: u32,
    completed_stage_count: u16,
    manifest_digest: Blake3Digest,
}

impl TrainingStageManifest {
    pub fn bootstrap() -> Self {
        Self::new(0, 0, 0)
    }

    pub fn new(
        curriculum_version: u32,
        evaluation_version: u32,
        completed_stage_count: u16,
    ) -> Self {
        let mut value = Self {
            schema_version: 1,
            curriculum_version,
            evaluation_version,
            completed_stage_count,
            manifest_digest: Blake3Digest::default(),
        };
        value.manifest_digest = value.recompute_digest();
        value
    }

    pub const fn curriculum_version(self) -> u32 {
        self.curriculum_version
    }

    pub const fn evaluation_version(self) -> u32 {
        self.evaluation_version
    }

    pub const fn completed_stage_count(self) -> u16 {
        self.completed_stage_count
    }

    pub const fn digest(self) -> Blake3Digest {
        self.manifest_digest
    }

    fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1 || self.manifest_digest != self.recompute_digest() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }

    fn recompute_digest(self) -> Blake3Digest {
        let mut digest = domain_hasher(TRAINING_STAGE_DOMAIN);
        digest.write_u16(self.schema_version);
        digest.write_u32(self.curriculum_version);
        digest.write_u32(self.evaluation_version);
        digest.write_u16(self.completed_stage_count);
        Blake3Digest::from_hasher(digest)
    }
}

/// Distinguishes bootstrap assets from assets with evaluation and provenance evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationPromotionReceipt {
    schema_version: u16,
    training_manifest_digest: Blake3Digest,
    evaluation_evidence_digest: Option<Blake3Digest>,
    provenance_digest: Blake3Digest,
    receipt_digest: Blake3Digest,
}

impl FoundationPromotionReceipt {
    pub fn bootstrap(training: TrainingStageManifest) -> Self {
        let mut provenance = domain_hasher(FOUNDATION_BOOTSTRAP_PROVENANCE_DOMAIN);
        for byte in training.digest().bytes() {
            provenance.write_u8(*byte);
        }
        Self::new(
            training.digest(),
            None,
            Blake3Digest::from_hasher(provenance),
        )
    }

    pub fn promoted(
        training_manifest_digest: Blake3Digest,
        evaluation_evidence_digest: Blake3Digest,
        provenance_digest: Blake3Digest,
    ) -> Result<Self, ScaffoldContractError> {
        if evaluation_evidence_digest == Blake3Digest::default()
            || provenance_digest == Blake3Digest::default()
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(Self::new(
            training_manifest_digest,
            Some(evaluation_evidence_digest),
            provenance_digest,
        ))
    }

    fn new(
        training_manifest_digest: Blake3Digest,
        evaluation_evidence_digest: Option<Blake3Digest>,
        provenance_digest: Blake3Digest,
    ) -> Self {
        let mut value = Self {
            schema_version: 1,
            training_manifest_digest,
            evaluation_evidence_digest,
            provenance_digest,
            receipt_digest: Blake3Digest::default(),
        };
        value.receipt_digest = value.recompute_digest();
        value
    }

    pub const fn is_promoted(self) -> bool {
        self.evaluation_evidence_digest.is_some()
    }

    pub const fn digest(self) -> Blake3Digest {
        self.receipt_digest
    }

    fn validate(self, training: TrainingStageManifest) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1
            || self.training_manifest_digest != training.digest()
            || self.provenance_digest == Blake3Digest::default()
            || self
                .evaluation_evidence_digest
                .is_some_and(|digest| digest == Blake3Digest::default())
            || self.receipt_digest != self.recompute_digest()
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }

    fn recompute_digest(self) -> Blake3Digest {
        let mut digest = domain_hasher(PROMOTION_RECEIPT_DOMAIN);
        digest.write_u16(self.schema_version);
        for byte in self.training_manifest_digest.bytes() {
            digest.write_u8(*byte);
        }
        write_optional_blake3_digest(&mut digest, self.evaluation_evidence_digest);
        for byte in self.provenance_digest.bytes() {
            digest.write_u8(*byte);
        }
        Blake3Digest::from_hasher(digest)
    }
}

impl FoundationWeightAssetRef {
    pub const fn digest(self) -> Blake3Digest {
        self.digest
    }

    pub const fn weight_count(self) -> u32 {
        self.weight_count
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationManifest {
    schema_version: u16,
    foundation_id: FoundationId,
    foundation_version: FoundationVersion,
    compatibility_family_id: FoundationCompatibilityFamilyId,
    capacity_class_id: BrainClassId,
    sensor_profile: SensorProfile,
    layout_digest: Blake3Digest,
    language_codebook_digest: Blake3Digest,
    action_decoder_digest: [u64; 4],
    speech_decoder_digest: Option<[u64; 4]>,
    memory_decoder_digest: Option<[u64; 4]>,
    route_abi_digest: Blake3Digest,
    plasticity_abi_digest: Blake3Digest,
    address_map_digest: Blake3Digest,
    training_stage: TrainingStageManifest,
    promotion_receipt: FoundationPromotionReceipt,
    weight_asset: FoundationWeightAssetRef,
}

impl FoundationManifest {
    pub fn from_phenotype(
        phenotype: &BrainPhenotype,
        weight_asset: FoundationWeightAssetRef,
    ) -> Result<Self, ScaffoldContractError> {
        let selection = phenotype.foundation_abi();
        let experimental = selection.n2048_experimental_graph().is_some();
        let selected_layout_digest = if experimental {
            layout_digest(phenotype.lobe_layout())
        } else {
            selection
                .canonical_v2()
                .ok_or(ScaffoldContractError::PhenotypeCompile)?
                .layout_digest()
        };
        let training_stage = TrainingStageManifest::bootstrap();
        let (foundation_id, compatibility_family_id) = if experimental {
            if selection
                .n2048_experimental_graph()
                .is_some_and(|r| r.is_signed_motor_v3())
            {
                (
                    FoundationId::N2048_EXPERIMENTAL_SIGNED_MOTOR_V3,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_SIGNED_MOTOR,
                )
            } else if selection
                .n2048_experimental_graph()
                .is_some_and(|r| r.is_anchored_v2())
            {
                (
                    FoundationId::N2048_EXPERIMENTAL_ANCHORED_V2,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_ANCHORED,
                )
            } else {
                (
                    FoundationId::N2048_EXPERIMENTAL_GRAPH_V1,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_GRAPH,
                )
            }
        } else {
            foundation_identity_for_class(phenotype.brain_class_id())?
        };
        Ok(Self {
            schema_version: 1,
            foundation_id,
            foundation_version: FoundationVersion::V1,
            compatibility_family_id,
            capacity_class_id: phenotype.brain_class_id(),
            sensor_profile: phenotype.sensor_profile(),
            layout_digest: selected_layout_digest,
            language_codebook_digest: phenotype.language_codebook().canonical_digest(),
            action_decoder_digest: phenotype.candidate_decoder().canonical_digest(),
            speech_decoder_digest: phenotype
                .speech_decoder()
                .map(|decoder| decoder.canonical_digest()),
            memory_decoder_digest: phenotype
                .memory_decoder()
                .map(|decoder| decoder.canonical_digest()),
            route_abi_digest: phenotype.route_abi_digest(),
            plasticity_abi_digest: phenotype.plasticity_abi_digest(),
            address_map_digest: phenotype.persistent_address_map().digest(),
            training_stage,
            promotion_receipt: FoundationPromotionReceipt::bootstrap(training_stage),
            weight_asset,
        })
    }

    pub const fn foundation_id(&self) -> FoundationId {
        self.foundation_id
    }

    pub const fn foundation_version(&self) -> FoundationVersion {
        self.foundation_version
    }

    pub const fn compatibility_family_id(&self) -> FoundationCompatibilityFamilyId {
        self.compatibility_family_id
    }

    pub const fn capacity_class_id(&self) -> BrainClassId {
        self.capacity_class_id
    }

    pub const fn sensor_profile(&self) -> SensorProfile {
        self.sensor_profile
    }

    pub const fn layout_digest(&self) -> Blake3Digest {
        self.layout_digest
    }

    pub const fn route_abi_digest(&self) -> Blake3Digest {
        self.route_abi_digest
    }

    pub const fn plasticity_abi_digest(&self) -> Blake3Digest {
        self.plasticity_abi_digest
    }

    pub const fn address_map_digest(&self) -> Blake3Digest {
        self.address_map_digest
    }

    pub const fn action_decoder_digest(&self) -> [u64; 4] {
        self.action_decoder_digest
    }

    pub const fn weight_asset(&self) -> FoundationWeightAssetRef {
        self.weight_asset
    }

    pub const fn training_stage(&self) -> TrainingStageManifest {
        self.training_stage
    }

    pub const fn promotion_receipt(&self) -> FoundationPromotionReceipt {
        self.promotion_receipt
    }

    pub fn validate_against(
        &self,
        phenotype: &BrainPhenotype,
    ) -> Result<(), ScaffoldContractError> {
        let selection = phenotype.foundation_abi();
        let experimental = selection.n2048_experimental_graph().is_some();
        let selected_layout_digest = if experimental {
            layout_digest(phenotype.lobe_layout())
        } else {
            selection
                .canonical_v2()
                .ok_or(ScaffoldContractError::PhenotypeCompile)?
                .layout_digest()
        };
        self.training_stage.validate()?;
        self.promotion_receipt.validate(self.training_stage)?;
        let (foundation_id, compatibility_family_id) = if experimental {
            if selection
                .n2048_experimental_graph()
                .is_some_and(|r| r.is_signed_motor_v3())
            {
                (
                    FoundationId::N2048_EXPERIMENTAL_SIGNED_MOTOR_V3,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_SIGNED_MOTOR,
                )
            } else if selection
                .n2048_experimental_graph()
                .is_some_and(|r| r.is_anchored_v2())
            {
                (
                    FoundationId::N2048_EXPERIMENTAL_ANCHORED_V2,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_ANCHORED,
                )
            } else {
                (
                    FoundationId::N2048_EXPERIMENTAL_GRAPH_V1,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_GRAPH,
                )
            }
        } else {
            foundation_identity_for_class(self.capacity_class_id)?
        };
        if self.schema_version != 1
            || self.foundation_id != foundation_id
            || self.foundation_version != FoundationVersion::V1
            || self.compatibility_family_id != compatibility_family_id
            || self.capacity_class_id != phenotype.brain_class_id()
            || self.sensor_profile != phenotype.sensor_profile()
            || self.layout_digest != selected_layout_digest
            || selection.foundation_id() != Some(self.foundation_id)
            || selection.foundation_version() != Some(self.foundation_version)
            || selection.compatibility_family_id() != Some(self.compatibility_family_id)
            || selection.foundation_weight_asset() != Some(self.weight_asset)
            || self.language_codebook_digest != phenotype.language_codebook().canonical_digest()
            || self.action_decoder_digest != phenotype.candidate_decoder().canonical_digest()
            || self.speech_decoder_digest
                != phenotype
                    .speech_decoder()
                    .map(|decoder| decoder.canonical_digest())
            || self.memory_decoder_digest
                != phenotype
                    .memory_decoder()
                    .map(|decoder| decoder.canonical_digest())
            || self.route_abi_digest != phenotype.route_abi_digest()
            || self.plasticity_abi_digest != phenotype.plasticity_abi_digest()
            || self.address_map_digest != phenotype.persistent_address_map().digest()
            || self.weight_asset.weight_count as usize != phenotype.synapses().len()
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationWeightAsset {
    manifest: FoundationManifest,
    weights: Vec<f32>,
    digest: Blake3Digest,
}

impl FoundationWeightAsset {
    /// Same hereditary coordinates and source training stage. Changes to a
    /// child's plasticity program can require a new manifest for these weights.
    pub(crate) fn same_n2048_founder_coordinates(&self, other: &Self) -> bool {
        let a = self.manifest();
        let b = other.manifest();
        a.foundation_id == FoundationId::N2048_V1
            && b.foundation_id == a.foundation_id
            && b.foundation_version == a.foundation_version
            && b.compatibility_family_id == a.compatibility_family_id
            && b.capacity_class_id == a.capacity_class_id
            && b.sensor_profile == a.sensor_profile
            && b.layout_digest == a.layout_digest
            && b.action_decoder_digest == a.action_decoder_digest
            && b.speech_decoder_digest == a.speech_decoder_digest
            && b.memory_decoder_digest == a.memory_decoder_digest
            && b.language_codebook_digest == a.language_codebook_digest
            && b.route_abi_digest == a.route_abi_digest
            && b.address_map_digest == a.address_map_digest
            && b.training_stage == a.training_stage
            && other.weights == self.weights
    }

    pub const fn is_n2048_signed_motor_v3(&self) -> bool {
        self.manifest.foundation_id.raw() == FoundationId::N2048_EXPERIMENTAL_SIGNED_MOTOR_V3.raw()
    }
    pub const fn uses_n2048_anchored_sensor_layout(&self) -> bool {
        self.is_n2048_anchored_v2() || self.is_n2048_signed_motor_v3()
    }
    pub const fn is_n2048_anchored_v2(&self) -> bool {
        self.manifest.foundation_id.raw() == FoundationId::N2048_EXPERIMENTAL_ANCHORED_V2.raw()
    }
    pub const fn is_n2048_experimental_graph(&self) -> bool {
        self.manifest.foundation_id.raw() == FoundationId::N2048_EXPERIMENTAL_GRAPH_V1.raw()
            || self.uses_n2048_anchored_sensor_layout()
    }

    pub const fn is_nano512_readout_candidate(&self) -> bool {
        self.manifest.foundation_id.raw() == FoundationId::N512_READOUT_CANDIDATE_V1.raw()
    }

    pub(crate) fn nano512_readout_source(
        profile: SensorProfile,
    ) -> Result<BrainPhenotype, ScaffoldContractError> {
        let source = Self::builtin_nano512_v1(profile)?;
        Ok(
            crate::PhenotypeCompiler::compile_fixed_legacy_nano512_compatibility_asset(
                profile, &source,
            )?
            .into_runtime_parts()
            .0,
        )
    }

    /// Unpromoted prior on the fixed playable Nano512 graph. Only candidate
    /// readout genes may change. Personal state has no representation here.
    pub fn from_nano512_readout_candidate(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
    ) -> Result<Self, ScaffoldContractError> {
        let baseline = Self::nano512_readout_source(phenotype.sensor_profile())?;
        if phenotype != &baseline
            || weights.len() != baseline.synapses().len()
            || weights.iter().any(|w| !w.is_finite())
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        for (synapse, weight) in baseline.synapses().iter().zip(&weights) {
            let trainable = matches!(synapse.kind(), crate::CompiledSynapseKind::Decoder(c)
                if c.head() == crate::DecoderHeadKind::ActionCandidate);
            if !trainable && weight.to_bits() != synapse.genetic_weight().to_bits() {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        training_stage.validate()?;
        let source = Self::builtin_nano512_v1(phenotype.sensor_profile())?;
        let mut provenance = domain_hasher(b"alife.nano512.fixed-readout-candidate.v1");
        for byte in source.digest().bytes() {
            provenance.write_u8(*byte);
        }
        for word in baseline.phenotype_hash().0 {
            provenance.write_u64(word);
        }
        let mut manifest = source.manifest.clone();
        manifest.foundation_id = FoundationId::N512_READOUT_CANDIDATE_V1;
        manifest.layout_digest = layout_digest(baseline.lobe_layout());
        manifest.route_abi_digest = baseline.route_abi_digest();
        manifest.plasticity_abi_digest = baseline.plasticity_abi_digest();
        manifest.address_map_digest = baseline.persistent_address_map().digest();
        manifest.action_decoder_digest = baseline.candidate_decoder().canonical_digest();
        manifest.training_stage = training_stage;
        manifest.promotion_receipt = FoundationPromotionReceipt::new(
            training_stage.digest(),
            None,
            Blake3Digest::from_hasher(provenance),
        );
        let digest = compute_weight_asset_digest(&manifest, &weights)?;
        manifest.weight_asset = FoundationWeightAssetRef {
            digest,
            weight_count: weights.len() as u32,
        };
        Ok(Self {
            manifest,
            weights,
            digest,
        })
    }

    pub fn builtin_nano512_v1(
        sensor_profile: SensorProfile,
    ) -> Result<Self, ScaffoldContractError> {
        let bytes: &[u8] = match sensor_profile {
            SensorProfile::PrivilegedAffordanceV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n512-v1-privileged.alife-foundation"
            )),
            SensorProfile::GroundedObjectSlotsV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n512-v1-grounded.alife-foundation"
            )),
            SensorProfile::GroundedTerrainVisionV1
            | SensorProfile::GroundedTerrainObjectPortsV2 => {
                return Err(ScaffoldContractError::SensorProfileMismatch);
            }
        };
        Self::decode_canonical(bytes)
    }

    pub fn builtin_n2048_v1(sensor_profile: SensorProfile) -> Result<Self, ScaffoldContractError> {
        let bytes: &[u8] = match sensor_profile {
            SensorProfile::PrivilegedAffordanceV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n2048-v1-privileged.alife-foundation"
            )),
            SensorProfile::GroundedObjectSlotsV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n2048-v1-grounded.alife-foundation"
            )),
            SensorProfile::GroundedTerrainVisionV1
            | SensorProfile::GroundedTerrainObjectPortsV2 => {
                return Err(ScaffoldContractError::SensorProfileMismatch);
            }
        };
        Self::decode_canonical(bytes)
    }

    pub fn from_phenotype_for_genetic_birth(
        phenotype: &BrainPhenotype,
    ) -> Result<Self, ScaffoldContractError> {
        let training_stage = TrainingStageManifest::bootstrap();
        Self::from_phenotype_with_provenance(
            phenotype,
            training_stage,
            FoundationPromotionReceipt::bootstrap(training_stage),
        )
    }

    pub fn from_phenotype_with_provenance(
        phenotype: &BrainPhenotype,
        training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        let weights = phenotype
            .synapses()
            .iter()
            .map(|synapse| synapse.genetic_weight())
            .collect::<Vec<_>>();
        Self::from_weights_with_provenance(phenotype, weights, training_stage, promotion_receipt)
    }

    /// Builds an unpromoted training candidate from canonical phenotype-order
    /// weights. Optimizer moments, gradients, targets, and auxiliary heads are
    /// intentionally absent from the production foundation asset.
    pub fn from_trained_weights(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
    ) -> Result<Self, ScaffoldContractError> {
        if phenotype.legacy_foundation_compatibility_abi().is_some() {
            return Self::from_nano512_readout_candidate(phenotype, weights, training_stage);
        }
        Self::from_weights_with_provenance(
            phenotype,
            weights,
            training_stage,
            FoundationPromotionReceipt::bootstrap(training_stage),
        )
    }

    /// Builds an immutable foundation bound to evaluation and provenance evidence.
    pub fn from_promoted_weights(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        if !promotion_receipt.is_promoted() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Self::from_weights_with_provenance(phenotype, weights, training_stage, promotion_receipt)
    }

    fn from_weights_with_provenance(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        if foundation_identity_for_class(phenotype.brain_class_id()).is_err()
            || weights.len() != phenotype.synapses().len()
            || weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        training_stage.validate()?;
        promotion_receipt.validate(training_stage)?;
        let mut manifest = FoundationManifest::from_phenotype(
            phenotype,
            FoundationWeightAssetRef {
                digest: Blake3Digest::default(),
                weight_count: u32::try_from(weights.len())
                    .map_err(|_| ScaffoldContractError::PhenotypeCompile)?,
            },
        )?;
        manifest.training_stage = training_stage;
        manifest.promotion_receipt = promotion_receipt;
        let digest = compute_weight_asset_digest(&manifest, &weights)?;
        manifest.weight_asset = FoundationWeightAssetRef {
            digest,
            weight_count: u32::try_from(weights.len())
                .map_err(|_| ScaffoldContractError::PhenotypeCompile)?,
        };
        Ok(Self {
            manifest,
            weights,
            digest,
        })
    }

    pub const fn digest(&self) -> Blake3Digest {
        self.digest
    }

    pub const fn manifest(&self) -> &FoundationManifest {
        &self.manifest
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub const fn asset_ref(&self) -> FoundationWeightAssetRef {
        self.manifest.weight_asset()
    }

    pub fn validate_against(
        &self,
        phenotype: &BrainPhenotype,
    ) -> Result<(), ScaffoldContractError> {
        if let crate::FoundationAbiSelection::Nano512ActionCreditCandidateV2(candidate) =
            phenotype.foundation_abi()
        {
            self.validate_self_contained()?;
            if self != &candidate.asset()? {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            let (expected, _) =
                crate::PhenotypeCompiler::compile_nano512_action_credit_candidate(candidate)?;
            if phenotype != &expected {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        } else if self.is_nano512_readout_candidate() {
            self.validate_self_contained()?;
            let (expected, _) = crate::PhenotypeCompiler::compile_nano512_readout_candidate(self)?;
            if phenotype != &expected {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        } else if let Some(descriptor) = phenotype.migrated_n2048_foundation_v1() {
            descriptor.validate_source_asset(self)?;
            descriptor.validate_for_phenotype(phenotype)?;
        } else if let Some(descriptor) = phenotype.legacy_foundation_compatibility_abi() {
            descriptor.validate_contract()?;
            if descriptor.source_weight_asset() != self.asset_ref() {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            descriptor.validate_for_phenotype(phenotype)?;
        } else {
            self.manifest.validate_against(phenotype)?;
        }
        let expected_weight_count = match phenotype.foundation_abi() {
            crate::FoundationAbiSelection::Nano512ActionCreditCandidateV2(candidate)
                if candidate.cognitive_channel_extension().is_some() =>
            {
                self.weights
                    .len()
                    .checked_add(crate::COGNITIVE_CHANNEL_TOTAL_SYNAPSES as usize)
            }
            _ => Some(self.weights.len()),
        };
        if expected_weight_count != Some(phenotype.synapses().len())
            || self.weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let digest = compute_weight_asset_digest(&self.manifest, &self.weights)?;
        if digest != self.digest || digest != self.manifest.weight_asset.digest {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }

    /// Stable little-endian payload used by checked-in foundation assets and trainer exports.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, ScaffoldContractError> {
        self.validate_self_contained()?;
        let mut out = Vec::with_capacity(512 + self.weights.len() * size_of::<f32>());
        out.extend_from_slice(&foundation_asset_magic(self.manifest.capacity_class_id)?);
        push_u16(&mut out, FOUNDATION_ASSET_CODEC_VERSION);
        encode_manifest(&mut out, &self.manifest);
        push_u32(
            &mut out,
            u32::try_from(self.weights.len())
                .map_err(|_| ScaffoldContractError::PhenotypeCompile)?,
        );
        for weight in &self.weights {
            push_u32(&mut out, weight.to_bits());
        }
        push_blake3(&mut out, self.digest);
        Ok(out)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ScaffoldContractError> {
        let mut cursor = FoundationAssetCursor::new(bytes);
        let magic = cursor.take(FOUNDATION_ASSET_MAGIC_N2048.len())?;
        if magic != FOUNDATION_ASSET_MAGIC_N512 && magic != FOUNDATION_ASSET_MAGIC_N2048 {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        if cursor.u16()? != FOUNDATION_ASSET_CODEC_VERSION {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let manifest = decode_manifest(&mut cursor)?;
        if magic != foundation_asset_magic(manifest.capacity_class_id)?.as_slice() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let weight_count =
            usize::try_from(cursor.u32()?).map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        if weight_count == 0 || weight_count > FOUNDATION_ASSET_MAX_WEIGHTS {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let weight_bytes = weight_count
            .checked_mul(size_of::<f32>())
            .and_then(|value| value.checked_add(32))
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if cursor.remaining() != weight_bytes {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let mut weights = Vec::with_capacity(weight_count);
        for _ in 0..weight_count {
            weights.push(f32::from_bits(cursor.u32()?));
        }
        let digest = cursor.blake3()?;
        if cursor.remaining() != 0 {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let asset = Self {
            manifest,
            weights,
            digest,
        };
        asset.validate_self_contained()?;
        Ok(asset)
    }

    pub(crate) fn validate_self_contained(&self) -> Result<(), ScaffoldContractError> {
        self.manifest.training_stage.validate()?;
        self.manifest
            .promotion_receipt
            .validate(self.manifest.training_stage)?;
        let (foundation_id, compatibility_family_id) = if self.is_n2048_experimental_graph() {
            if self.manifest.capacity_class_id != BrainCapacityClass::N2048_ID
                || self.manifest.layout_digest
                    != layout_digest(&N2048FoundationLayoutV1::lobe_layout())
                || self.weights.len() != 32768
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            if self.is_n2048_signed_motor_v3() {
                (
                    FoundationId::N2048_EXPERIMENTAL_SIGNED_MOTOR_V3,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_SIGNED_MOTOR,
                )
            } else if self.is_n2048_anchored_v2() {
                (
                    FoundationId::N2048_EXPERIMENTAL_ANCHORED_V2,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_ANCHORED,
                )
            } else {
                (
                    FoundationId::N2048_EXPERIMENTAL_GRAPH_V1,
                    FoundationCompatibilityFamilyId::N2048_EXPERIMENTAL_GRAPH,
                )
            }
        } else {
            foundation_identity_for_class(self.manifest.capacity_class_id)?
        };
        if self.manifest.schema_version != 1
            || (self.manifest.foundation_id != foundation_id
                && !self.is_nano512_readout_candidate())
            || self.manifest.foundation_version != FoundationVersion::V1
            || self.manifest.compatibility_family_id != compatibility_family_id
            || self.weights.is_empty()
            || self.weights.len() > FOUNDATION_ASSET_MAX_WEIGHTS
            || self.weights.len() != self.manifest.weight_asset.weight_count as usize
            || self.weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let digest = compute_weight_asset_digest(&self.manifest, &self.weights)?;
        if digest != self.digest || digest != self.manifest.weight_asset.digest {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        if self.is_nano512_readout_candidate() {
            let baseline = Self::nano512_readout_source(self.manifest.sensor_profile)?;
            let expected = Self::from_nano512_readout_candidate(
                &baseline,
                self.weights.clone(),
                self.manifest.training_stage,
            )?;
            if self != &expected {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FoundationAbiBinding {
    schema_version: u16,
    capacity_class_id: BrainClassId,
    layout_id: FoundationLayoutId,
    layout_digest: Blake3Digest,
    foundation_id: Option<FoundationId>,
    foundation_version: Option<FoundationVersion>,
    compatibility_family_id: Option<FoundationCompatibilityFamilyId>,
    weight_asset: Option<FoundationWeightAssetRef>,
    language_codebook: LanguageCodebookV1,
}

impl FoundationAbiBinding {
    pub fn canonical_for_capacity(
        capacity: &BrainCapacityClass,
    ) -> Result<Self, ScaffoldContractError> {
        capacity.validate_contract()?;
        let layout = if capacity.execution().max_neurons() == N2048FoundationLayoutV1::NEURON_COUNT
        {
            N2048FoundationLayoutV1::lobe_layout()
        } else {
            LobeLayout::reference_for_neuron_count(capacity.execution().max_neurons())?
        };
        Ok(Self {
            schema_version: 1,
            capacity_class_id: capacity.id(),
            layout_id: FoundationLayoutId(0xA11F_0000_0000_0000 | u64::from(capacity.id().raw())),
            layout_digest: layout_digest(&layout),
            foundation_id: None,
            foundation_version: None,
            compatibility_family_id: None,
            weight_asset: None,
            language_codebook: LanguageCodebookV1::canonical(),
        })
    }

    pub fn canonical_for_foundation_asset(
        capacity: &BrainCapacityClass,
        asset: &FoundationWeightAsset,
    ) -> Result<Self, ScaffoldContractError> {
        asset.validate_self_contained()?;
        let mut value = Self::canonical_for_capacity(capacity)?;
        // A source asset whose layout predates this capacity's runtime ABI must
        // use an explicit migration descriptor, never a native-v2 label.
        if asset.manifest().layout_digest() != value.layout_digest {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        value.foundation_id = Some(asset.manifest.foundation_id());
        value.foundation_version = Some(asset.manifest.foundation_version());
        value.compatibility_family_id = Some(asset.manifest.compatibility_family_id());
        value.weight_asset = Some(asset.asset_ref());
        value.validate_against(capacity)?;
        Ok(value)
    }

    pub const fn layout_id(&self) -> FoundationLayoutId {
        self.layout_id
    }
    pub const fn capacity_class_id(&self) -> BrainClassId {
        self.capacity_class_id
    }
    pub const fn layout_digest(&self) -> Blake3Digest {
        self.layout_digest
    }
    pub const fn language_codebook(&self) -> &LanguageCodebookV1 {
        &self.language_codebook
    }
    pub const fn foundation_id(&self) -> Option<FoundationId> {
        self.foundation_id
    }
    pub const fn foundation_version(&self) -> Option<FoundationVersion> {
        self.foundation_version
    }
    pub const fn compatibility_family_id(&self) -> Option<FoundationCompatibilityFamilyId> {
        self.compatibility_family_id
    }
    pub const fn foundation_payload_digest(&self) -> Option<Blake3Digest> {
        match self.weight_asset {
            Some(asset) => Some(asset.digest),
            None => None,
        }
    }
    pub const fn foundation_weight_asset(&self) -> Option<FoundationWeightAssetRef> {
        self.weight_asset
    }

    pub fn validate_against(
        &self,
        capacity: &BrainCapacityClass,
    ) -> Result<(), ScaffoldContractError> {
        self.language_codebook.validate_contract()?;
        let canonical = Self::canonical_for_capacity(capacity)?;
        if self.schema_version != 1
            || self.capacity_class_id != canonical.capacity_class_id
            || self.layout_id != canonical.layout_id
            || self.layout_digest != canonical.layout_digest
            || self.language_codebook != canonical.language_codebook
            || !matches!(
                (
                    self.foundation_id,
                    self.foundation_version,
                    self.compatibility_family_id,
                    self.weight_asset,
                ),
                (Some(_), Some(_), Some(_), Some(_)) | (None, None, None, None)
            )
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        if let (Some(id), Some(version), Some(family), Some(asset)) = (
            self.foundation_id,
            self.foundation_version,
            self.compatibility_family_id,
            self.weight_asset,
        ) {
            let (expected_id, expected_family) = foundation_identity_for_class(capacity.id())?;
            if id != expected_id
                || version != FoundationVersion::V1
                || family != expected_family
                || asset.weight_count == 0
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        Ok(())
    }
}

fn foundation_identity_for_class(
    class_id: BrainClassId,
) -> Result<(FoundationId, FoundationCompatibilityFamilyId), ScaffoldContractError> {
    match class_id {
        BrainCapacityClass::N512_ID => Ok((
            FoundationId::N512_V1,
            FoundationCompatibilityFamilyId::N512_FOUNDATION,
        )),
        BrainCapacityClass::N2048_ID => Ok((
            FoundationId::N2048_V1,
            FoundationCompatibilityFamilyId::N2048_FOUNDATION,
        )),
        _ => Err(ScaffoldContractError::PhenotypeCompile),
    }
}

fn foundation_asset_magic(class_id: BrainClassId) -> Result<[u8; 8], ScaffoldContractError> {
    match class_id {
        BrainCapacityClass::N512_ID => Ok(FOUNDATION_ASSET_MAGIC_N512),
        BrainCapacityClass::N2048_ID => Ok(FOUNDATION_ASSET_MAGIC_N2048),
        _ => Err(ScaffoldContractError::PhenotypeCompile),
    }
}

impl<'de> Deserialize<'de> for FoundationAbiBinding {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            schema_version: u16,
            capacity_class_id: BrainClassId,
            layout_id: FoundationLayoutId,
            layout_digest: Blake3Digest,
            foundation_id: Option<FoundationId>,
            foundation_version: Option<FoundationVersion>,
            compatibility_family_id: Option<FoundationCompatibilityFamilyId>,
            weight_asset: Option<FoundationWeightAssetRef>,
            language_codebook: LanguageCodebookV1,
        }
        let w = Wire::deserialize(deserializer)?;
        let value = Self {
            schema_version: w.schema_version,
            capacity_class_id: w.capacity_class_id,
            layout_id: w.layout_id,
            layout_digest: w.layout_digest,
            foundation_id: w.foundation_id,
            foundation_version: w.foundation_version,
            compatibility_family_id: w.compatibility_family_id,
            weight_asset: w.weight_asset,
            language_codebook: w.language_codebook,
        };
        let capacity = BrainCapacityClass::supported_for_id(value.capacity_class_id)
            .map_err(D::Error::custom)?;
        value
            .validate_against(&capacity)
            .map_err(D::Error::custom)?;
        Ok(value)
    }
}

fn compute_weight_asset_digest(
    manifest: &FoundationManifest,
    weights: &[f32],
) -> Result<Blake3Digest, ScaffoldContractError> {
    if weights.is_empty() || weights.iter().any(|weight| !weight.is_finite()) {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    let mut digest = domain_hasher(FOUNDATION_PAYLOAD_DOMAIN);
    digest.write_u64(manifest.foundation_id.raw());
    digest.write_u32(manifest.foundation_version.raw());
    digest.write_u16(manifest.capacity_class_id.raw());
    digest.write_u16(manifest.sensor_profile.raw());
    for source in [
        manifest.layout_digest,
        manifest.language_codebook_digest,
        manifest.route_abi_digest,
        manifest.plasticity_abi_digest,
        manifest.address_map_digest,
    ] {
        for byte in source.bytes() {
            digest.write_u8(*byte);
        }
    }
    for word in manifest.action_decoder_digest {
        digest.write_u64(word);
    }
    write_optional_digest(&mut digest, manifest.speech_decoder_digest);
    write_optional_digest(&mut digest, manifest.memory_decoder_digest);
    for source in [
        manifest.training_stage.digest(),
        manifest.promotion_receipt.digest(),
    ] {
        for byte in source.bytes() {
            digest.write_u8(*byte);
        }
    }
    digest.write_len(weights.len());
    for weight in weights {
        digest.write_u32(weight.to_bits());
    }
    Ok(Blake3Digest::from_hasher(digest))
}

fn write_optional_blake3_digest(digest: &mut blake3::Hasher, value: Option<Blake3Digest>) {
    match value {
        Some(value) => {
            digest.write_u8(1);
            for byte in value.bytes() {
                digest.write_u8(*byte);
            }
        }
        None => digest.write_u8(0),
    }
}

fn write_optional_digest(digest: &mut blake3::Hasher, value: Option<[u64; 4]>) {
    match value {
        Some(words) => {
            digest.write_u8(1);
            for word in words {
                digest.write_u64(word);
            }
        }
        None => digest.write_u8(0),
    }
}

fn encode_manifest(out: &mut Vec<u8>, manifest: &FoundationManifest) {
    push_u16(out, manifest.schema_version);
    push_u64(out, manifest.foundation_id.raw());
    push_u32(out, manifest.foundation_version.raw());
    push_u64(out, manifest.compatibility_family_id.raw());
    push_u16(out, manifest.capacity_class_id.raw());
    push_u16(out, manifest.sensor_profile.raw());
    push_blake3(out, manifest.layout_digest);
    push_blake3(out, manifest.language_codebook_digest);
    push_digest4(out, manifest.action_decoder_digest);
    push_optional_digest4(out, manifest.speech_decoder_digest);
    push_optional_digest4(out, manifest.memory_decoder_digest);
    push_blake3(out, manifest.route_abi_digest);
    push_blake3(out, manifest.plasticity_abi_digest);
    push_blake3(out, manifest.address_map_digest);
    encode_training_stage(out, manifest.training_stage);
    encode_promotion_receipt(out, manifest.promotion_receipt);
    push_blake3(out, manifest.weight_asset.digest);
    push_u32(out, manifest.weight_asset.weight_count);
}

fn decode_manifest(
    cursor: &mut FoundationAssetCursor<'_>,
) -> Result<FoundationManifest, ScaffoldContractError> {
    let schema_version = cursor.u16()?;
    let foundation_id = FoundationId(cursor.u64()?);
    let foundation_version = FoundationVersion(cursor.u32()?);
    let compatibility_family_id = FoundationCompatibilityFamilyId(cursor.u64()?);
    let capacity_class_id = BrainClassId(cursor.u16()?);
    let sensor_profile = SensorProfile::try_from_raw(cursor.u16()?)?;
    let layout_digest = cursor.blake3()?;
    let language_codebook_digest = cursor.blake3()?;
    let action_decoder_digest = cursor.digest4()?;
    let speech_decoder_digest = cursor.optional_digest4()?;
    let memory_decoder_digest = cursor.optional_digest4()?;
    let route_abi_digest = cursor.blake3()?;
    let plasticity_abi_digest = cursor.blake3()?;
    let address_map_digest = cursor.blake3()?;
    let training_stage = decode_training_stage(cursor)?;
    let promotion_receipt = decode_promotion_receipt(cursor)?;
    let weight_asset = FoundationWeightAssetRef {
        digest: cursor.blake3()?,
        weight_count: cursor.u32()?,
    };
    Ok(FoundationManifest {
        schema_version,
        foundation_id,
        foundation_version,
        compatibility_family_id,
        capacity_class_id,
        sensor_profile,
        layout_digest,
        language_codebook_digest,
        action_decoder_digest,
        speech_decoder_digest,
        memory_decoder_digest,
        route_abi_digest,
        plasticity_abi_digest,
        address_map_digest,
        training_stage,
        promotion_receipt,
        weight_asset,
    })
}

fn encode_training_stage(out: &mut Vec<u8>, training: TrainingStageManifest) {
    push_u16(out, training.schema_version);
    push_u32(out, training.curriculum_version);
    push_u32(out, training.evaluation_version);
    push_u16(out, training.completed_stage_count);
    push_blake3(out, training.manifest_digest);
}

fn decode_training_stage(
    cursor: &mut FoundationAssetCursor<'_>,
) -> Result<TrainingStageManifest, ScaffoldContractError> {
    Ok(TrainingStageManifest {
        schema_version: cursor.u16()?,
        curriculum_version: cursor.u32()?,
        evaluation_version: cursor.u32()?,
        completed_stage_count: cursor.u16()?,
        manifest_digest: cursor.blake3()?,
    })
}

fn encode_promotion_receipt(out: &mut Vec<u8>, receipt: FoundationPromotionReceipt) {
    push_u16(out, receipt.schema_version);
    push_blake3(out, receipt.training_manifest_digest);
    push_optional_blake3(out, receipt.evaluation_evidence_digest);
    push_blake3(out, receipt.provenance_digest);
    push_blake3(out, receipt.receipt_digest);
}

fn decode_promotion_receipt(
    cursor: &mut FoundationAssetCursor<'_>,
) -> Result<FoundationPromotionReceipt, ScaffoldContractError> {
    Ok(FoundationPromotionReceipt {
        schema_version: cursor.u16()?,
        training_manifest_digest: cursor.blake3()?,
        evaluation_evidence_digest: cursor.optional_blake3()?,
        provenance_digest: cursor.blake3()?,
        receipt_digest: cursor.blake3()?,
    })
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_blake3(out: &mut Vec<u8>, value: Blake3Digest) {
    out.extend_from_slice(value.bytes());
}

fn push_digest4(out: &mut Vec<u8>, value: [u64; 4]) {
    for word in value {
        push_u64(out, word);
    }
}

fn push_optional_digest4(out: &mut Vec<u8>, value: Option<[u64; 4]>) {
    match value {
        Some(value) => {
            out.push(1);
            push_digest4(out, value);
        }
        None => out.push(0),
    }
}

fn push_optional_blake3(out: &mut Vec<u8>, value: Option<Blake3Digest>) {
    match value {
        Some(value) => {
            out.push(1);
            push_blake3(out, value);
        }
        None => out.push(0),
    }
}

struct FoundationAssetCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> FoundationAssetCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], ScaffoldContractError> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        self.offset = end;
        Ok(value)
    }

    fn u8(&mut self) -> Result<u8, ScaffoldContractError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, ScaffoldContractError> {
        let bytes = self
            .take(2)?
            .try_into()
            .map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn u32(&mut self) -> Result<u32, ScaffoldContractError> {
        let bytes = self
            .take(4)?
            .try_into()
            .map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, ScaffoldContractError> {
        let bytes = self
            .take(8)?
            .try_into()
            .map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn blake3(&mut self) -> Result<Blake3Digest, ScaffoldContractError> {
        let bytes = self
            .take(32)?
            .try_into()
            .map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        Ok(Blake3Digest::from_bytes(bytes))
    }

    fn digest4(&mut self) -> Result<[u64; 4], ScaffoldContractError> {
        Ok([self.u64()?, self.u64()?, self.u64()?, self.u64()?])
    }

    fn optional_digest4(&mut self) -> Result<Option<[u64; 4]>, ScaffoldContractError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.digest4()?)),
            _ => Err(ScaffoldContractError::PhenotypeCompile),
        }
    }

    fn optional_blake3(&mut self) -> Result<Option<Blake3Digest>, ScaffoldContractError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.blake3()?)),
            _ => Err(ScaffoldContractError::PhenotypeCompile),
        }
    }
}

pub(crate) fn layout_digest(layout: &LobeLayout) -> Blake3Digest {
    let mut h = domain_hasher(LAYOUT_DOMAIN);
    h.write_len(layout.regions.len());
    for region in &layout.regions {
        h.write_u16(region.kind.raw());
        h.write_u32(region.start);
        h.write_u32(region.len);
        h.write_u8(region.enabled as u8);
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn route_digest(routes: &[N2048FoundationRouteSpec]) -> Blake3Digest {
    let mut h = domain_hasher(ROUTE_DOMAIN);
    h.write_len(routes.len());
    for route in routes {
        h.write_u16(route.source_lobe.raw());
        h.write_u16(route.target_lobe.raw());
        h.write_u32(route.synapse_count);
        h.write_u8(route.projection_type.raw());
        h.write_u8(route.active_tile_policy.raw());
        h.write_u8(route.update_cadence.raw());
        h.write_u8(route.priority.raw());
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn plasticity_digest(routes: &[N2048FoundationRouteSpec]) -> Blake3Digest {
    let mut h = domain_hasher(PLASTICITY_DOMAIN);
    h.write_len(routes.len());
    for route in routes {
        h.write_u16(route.source_lobe.raw());
        h.write_u16(route.target_lobe.raw());
        for band in [
            LifetimePlasticityBand::Fixed,
            LifetimePlasticityBand::Slow,
            LifetimePlasticityBand::Fast,
        ] {
            h.write_u8(band as u8);
            h.write_u32(route.section_policy.count(band));
        }
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn procedural_route_digest(
    routes: impl IntoIterator<Item = (LobeKind, LobeKind, u32)>,
) -> Blake3Digest {
    let rows = routes.into_iter().collect::<Vec<_>>();
    let mut h = domain_hasher(ROUTE_DOMAIN);
    h.write_len(rows.len());
    for (source, target, count) in rows {
        h.write_u16(source.raw());
        h.write_u16(target.raw());
        h.write_u32(count);
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn procedural_plasticity_digest(
    routes: impl IntoIterator<Item = (u16, u32, u32)>,
) -> Blake3Digest {
    let rows = routes.into_iter().collect::<Vec<_>>();
    let mut h = domain_hasher(PLASTICITY_DOMAIN);
    h.write_len(rows.len());
    for (route, count, alpha_bits) in rows {
        h.write_u16(route);
        h.write_u32(count);
        h.write_u32(alpha_bits);
    }
    Blake3Digest::from_hasher(h)
}

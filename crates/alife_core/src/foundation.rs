//! Frozen foundation ABI and N2048 trainable layouts.

use std::mem::size_of;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::blake3_digest::{domain_hasher, Blake3Write};
use crate::{
    reject_if, ActiveTilePolicy, BiologicalPriority, Blake3Digest, BrainCapacityClass, BrainClassId, BrainPhenotype,
    CanonicalDigestBuilder, ContractError, ContractError::PhenotypeCompile, ContractResult, LanguageCodebookV1,
    LobeKind, LobeLayout, LobeRegion, ProjectionType, SensorProfile, UpdateCadence,
};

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
        Self { fixed_synapses, slow_synapses, fast_synapses }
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
    copy_getters! {
        source_lobe: LobeKind, target_lobe: LobeKind, synapse_count: u32, section_policy: FoundationSectionPolicy,
        projection_type: ProjectionType, active_tile_policy: ActiveTilePolicy, update_cadence: UpdateCadence,
        priority: BiologicalPriority,
    }
}

const fn slow(count: u32) -> FoundationSectionPolicy {
    FoundationSectionPolicy::new(0, count, 0)
}
const fn fast(count: u32) -> FoundationSectionPolicy {
    FoundationSectionPolicy::new(0, 0, count)
}

macro_rules! n2048_route {
    ($src:ident => $dst:ident, $n:expr, $pol:expr, $proj:ident, $cad:ident, $pri:ident) => {
        N2048FoundationRouteSpec::new(
            LobeKind::$src,
            LobeKind::$dst,
            $n,
            $pol,
            ProjectionType::$proj,
            UpdateCadence::$cad,
            BiologicalPriority::$pri,
        )
    };
}

const N2048_ROUTES: [N2048FoundationRouteSpec; 15] = [
    n2048_route!(PerceptualIntegration => TemporalPredictive, 3_584, slow(3_584), FeedForward, Hot60Hz, Essential),
    n2048_route!(SocialCommunication => TemporalPredictive, 3_072, slow(3_072), FeedForward, Hot15To60Hz, High),
    n2048_route!(InteroceptiveMotivational => FlexibleReserve, 1_024, slow(1_024), Homeostatic, Hot10To30Hz, Essential),
    n2048_route!(FlexibleReserve => TemporalPredictive, 1_024, slow(1_024), Modulatory, Hot10To30Hz, Essential),
    n2048_route!(FlexibleReserve => ActionPlanning, 768, slow(768), Homeostatic, Hot10To30Hz, Essential),
    n2048_route!(TemporalPredictive => ActionPlanning, 3_072, FoundationSectionPolicy::new(0, 2_048, 1_024), MotorProposal, Hot60Hz, Essential),
    n2048_route!(ActionPlanning => ActionPlanning, 1_536, slow(1_536), LateralInhibition, Hot60Hz, Essential),
    n2048_route!(TemporalPredictive => WorkingContextExecutive, 1_536, fast(1_536), FeedForward, Hot15To60Hz, High),
    n2048_route!(WorkingContextExecutive => TemporalPredictive, 1_536, fast(1_536), Feedback, Hot15To60Hz, High),
    n2048_route!(TemporalPredictive => MemoryInterface, 1_536, fast(1_536), FeedForward, Hot5To15Hz, Normal),
    n2048_route!(MemoryInterface => TemporalPredictive, 1_536, fast(1_536), Feedback, Hot5To15Hz, Normal),
    n2048_route!(TemporalPredictive => MultimodalAssociation, 1_536, fast(1_536), FeedForward, Hot5To15Hz, Normal),
    n2048_route!(MultimodalAssociation => TemporalPredictive, 1_536, fast(1_536), Feedback, Hot5To15Hz, Normal),
    n2048_route!(MultimodalAssociation => WorkingContextExecutive, 768, fast(768), FeedForward, Hot15To60Hz, High),
    n2048_route!(WorkingContextExecutive => MultimodalAssociation, 512, fast(512), Feedback, Hot15To60Hz, High),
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
        Self { source_offset, source_len, target_offset, target_len, synapse_count, legacy_route_ordinal }
    }
    copy_getters! {
        source_offset: u32, source_len: u32, target_offset: u32, target_len: u32,
        synapse_count: u32, legacy_route_ordinal: u16,
    }
}

const N2048_COORDINATE_SEGMENTS: [&[N2048CoordinateSegmentV1]; 15] = [
    &[N2048CoordinateSegmentV1::new(0, 256, 0, 448, 3_584, 0)],
    &[
        N2048CoordinateSegmentV1::new(0, 128, 0, 448, 1_536, 1),
        N2048CoordinateSegmentV1::new(128, 128, 0, 448, 1_536, 2),
    ],
    &[N2048CoordinateSegmentV1::new(0, 128, 0, 96, 1_024, 3)],
    &[N2048CoordinateSegmentV1::new(0, 96, 0, 448, 1_024, 4)],
    &[N2048CoordinateSegmentV1::new(0, 96, 0, 224, 768, 5)],
    &[N2048CoordinateSegmentV1::new(0, 448, 0, 224, 3_072, 6)],
    &[N2048CoordinateSegmentV1::new(0, 224, 0, 224, 1_536, 7)],
    &[N2048CoordinateSegmentV1::new(0, 448, 0, 128, 1_536, 8)],
    &[N2048CoordinateSegmentV1::new(0, 128, 0, 448, 1_536, 9)],
    &[N2048CoordinateSegmentV1::new(0, 448, 0, 256, 1_536, 10)],
    &[N2048CoordinateSegmentV1::new(0, 256, 0, 448, 1_536, 11)],
    &[N2048CoordinateSegmentV1::new(0, 448, 0, 256, 1_536, 12)],
    &[N2048CoordinateSegmentV1::new(0, 256, 0, 448, 1_536, 13)],
    &[N2048CoordinateSegmentV1::new(0, 256, 0, 128, 768, 14)],
    &[N2048CoordinateSegmentV1::new(0, 128, 0, 256, 512, 15)],
];

pub(crate) fn n2048_coordinate_segments(route_index: usize) -> ContractResult<&'static [N2048CoordinateSegmentV1]> {
    N2048_COORDINATE_SEGMENTS.get(route_index).copied().ok_or(PhenotypeCompile)
}

pub(crate) fn n2048_coordinate_migration_recipe_digest() -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.foundation.n2048-v1-to-v2-coordinates.v1");
    let layout = N2048FoundationLayoutV1::lobe_layout();
    digest.write_sequence_len(N2048_COORDINATE_SEGMENTS.len());
    for (route_index, segments) in N2048_COORDINATE_SEGMENTS.iter().enumerate() {
        let spec = N2048_ROUTES[route_index];
        let source = layout.region(spec.source_lobe()).expect("N2048 migration source lobe is present");
        let target = layout.region(spec.target_lobe()).expect("N2048 migration target lobe is present");
        digest.write_u16(route_index as u16);
        digest.write_u16(spec.source_lobe().raw());
        digest.write_u16(spec.target_lobe().raw());
        digest.write_u32s(&[source.start, source.len, target.start, target.len, spec.synapse_count()]);
        digest.write_sequence_len(segments.len());
        for s in *segments {
            digest.write_u32s(&[s.source_offset, s.source_len, s.target_offset, s.target_len, s.synapse_count]);
            digest.write_u16(s.legacy_route_ordinal);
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
    pub const N2048_V1: Self = Self(0x4E32_3034_385F_5631);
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
    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FoundationWeightAssetRef {
    digest: Blake3Digest,
    weight_count: u32,
}
impl FoundationWeightAssetRef {
    pub const fn digest(self) -> Blake3Digest {
        self.digest
    }
    pub const fn weight_count(self) -> u32 {
        self.weight_count
    }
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
    pub fn new(curriculum_version: u32, evaluation_version: u32, completed_stage_count: u16) -> Self {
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
    copy_getters! { curriculum_version: u32, evaluation_version: u32, completed_stage_count: u16 }
    pub const fn digest(self) -> Blake3Digest {
        self.manifest_digest
    }
    fn validate(self) -> ContractResult<()> {
        reject_if(self.schema_version != 1 || self.manifest_digest != self.recompute_digest(), PhenotypeCompile)
    }
    fn recompute_digest(self) -> Blake3Digest {
        let mut d = domain_hasher(TRAINING_STAGE_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32(self.curriculum_version);
        d.write_u32(self.evaluation_version);
        d.write_u16(self.completed_stage_count);
        Blake3Digest::from_hasher(d)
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
        write_blake3_bytes(&mut provenance, training.digest());
        Self::new(training.digest(), None, Blake3Digest::from_hasher(provenance))
    }
    pub fn promoted(
        training_manifest_digest: Blake3Digest,
        evaluation_evidence_digest: Blake3Digest,
        provenance_digest: Blake3Digest,
    ) -> ContractResult<Self> {
        bail_if!(
            evaluation_evidence_digest == Blake3Digest::default() || provenance_digest == Blake3Digest::default(),
            PhenotypeCompile,
        );
        Ok(Self::new(training_manifest_digest, Some(evaluation_evidence_digest), provenance_digest))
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
    fn validate(self, training: TrainingStageManifest) -> ContractResult<()> {
        reject_if(
            self.schema_version != 1
                || self.training_manifest_digest != training.digest()
                || self.provenance_digest == Blake3Digest::default()
                || self.evaluation_evidence_digest.is_some_and(|d| d == Blake3Digest::default())
                || self.receipt_digest != self.recompute_digest(),
            PhenotypeCompile,
        )
    }
    fn recompute_digest(self) -> Blake3Digest {
        let mut d = domain_hasher(PROMOTION_RECEIPT_DOMAIN);
        d.write_u16(self.schema_version);
        write_blake3_bytes(&mut d, self.training_manifest_digest);
        write_optional_blake3_digest(&mut d, self.evaluation_evidence_digest);
        write_blake3_bytes(&mut d, self.provenance_digest);
        Blake3Digest::from_hasher(d)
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
    pub fn from_phenotype(phenotype: &BrainPhenotype, weight_asset: FoundationWeightAssetRef) -> ContractResult<Self> {
        let layout_digest = phenotype.foundation_abi().canonical_v2().ok_or(PhenotypeCompile)?.layout_digest();
        let training_stage = TrainingStageManifest::bootstrap();
        let (foundation_id, compatibility_family_id) = foundation_identity_for_class(phenotype.brain_class_id())?;
        Ok(Self {
            schema_version: 1,
            foundation_id,
            foundation_version: FoundationVersion::V1,
            compatibility_family_id,
            capacity_class_id: phenotype.brain_class_id(),
            sensor_profile: phenotype.sensor_profile(),
            layout_digest,
            language_codebook_digest: phenotype.language_codebook().canonical_digest(),
            action_decoder_digest: phenotype.candidate_decoder().canonical_digest(),
            speech_decoder_digest: phenotype.speech_decoder().map(|d| d.canonical_digest()),
            memory_decoder_digest: phenotype.memory_decoder().map(|d| d.canonical_digest()),
            route_abi_digest: phenotype.route_abi_digest(),
            plasticity_abi_digest: phenotype.plasticity_abi_digest(),
            address_map_digest: phenotype.persistent_address_map().digest(),
            training_stage,
            promotion_receipt: FoundationPromotionReceipt::bootstrap(training_stage),
            weight_asset,
        })
    }
    copy_getters! {
        foundation_id: FoundationId, foundation_version: FoundationVersion,
        compatibility_family_id: FoundationCompatibilityFamilyId, capacity_class_id: BrainClassId,
        sensor_profile: SensorProfile, layout_digest: Blake3Digest, route_abi_digest: Blake3Digest,
        plasticity_abi_digest: Blake3Digest, address_map_digest: Blake3Digest, action_decoder_digest: [u64; 4],
        weight_asset: FoundationWeightAssetRef, training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        let sel = phenotype.foundation_abi();
        let sel_layout = sel.canonical_v2().ok_or(PhenotypeCompile)?.layout_digest();
        self.training_stage.validate()?;
        self.promotion_receipt.validate(self.training_stage)?;
        let (foundation_id, compatibility_family_id) = foundation_identity_for_class(self.capacity_class_id)?;
        reject_if(
            self.schema_version != 1
                || self.foundation_id != foundation_id
                || self.foundation_version != FoundationVersion::V1
                || self.compatibility_family_id != compatibility_family_id
                || self.capacity_class_id != phenotype.brain_class_id()
                || self.sensor_profile != phenotype.sensor_profile()
                || self.layout_digest != sel_layout
                || sel.foundation_id() != Some(self.foundation_id)
                || sel.foundation_version() != Some(self.foundation_version)
                || sel.compatibility_family_id() != Some(self.compatibility_family_id)
                || sel.foundation_weight_asset() != Some(self.weight_asset)
                || self.language_codebook_digest != phenotype.language_codebook().canonical_digest()
                || self.action_decoder_digest != phenotype.candidate_decoder().canonical_digest()
                || self.speech_decoder_digest != phenotype.speech_decoder().map(|d| d.canonical_digest())
                || self.memory_decoder_digest != phenotype.memory_decoder().map(|d| d.canonical_digest())
                || self.route_abi_digest != phenotype.route_abi_digest()
                || self.plasticity_abi_digest != phenotype.plasticity_abi_digest()
                || self.address_map_digest != phenotype.persistent_address_map().digest()
                || self.weight_asset.weight_count as usize != phenotype.synapses().len(),
            PhenotypeCompile,
        )
    }
}

mod arc_f32_slice_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;
    pub(super) fn serialize<S: Serializer>(v: &Arc<[f32]>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().serialize(s)
    }
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<[f32]>, D::Error> {
        Vec::<f32>::deserialize(d).map(Arc::from)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationWeightAsset {
    manifest: FoundationManifest,
    #[serde(with = "arc_f32_slice_serde")]
    weights: std::sync::Arc<[f32]>,
    digest: Blake3Digest,
}

impl FoundationWeightAsset {
    /// Same complete packed address map, hereditary weight bytes and training stage.
    pub(crate) fn same_n2048_founder_coordinates(&self, other: &Self) -> bool {
        let (a, b) = (self.manifest(), other.manifest());
        a.foundation_id == FoundationId::N2048_V1
            && b.foundation_id == a.foundation_id
            && b.foundation_version == a.foundation_version
            && b.compatibility_family_id == a.compatibility_family_id
            && b.capacity_class_id == a.capacity_class_id
            && b.sensor_profile == a.sensor_profile
            && b.layout_digest == a.layout_digest
            && b.language_codebook_digest == a.language_codebook_digest
            && b.address_map_digest == a.address_map_digest
            && b.training_stage == a.training_stage
            && self.weights.len() == other.weights.len()
            && self.weights.iter().zip(other.weights.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    }
    pub fn builtin_nano512_v1(sensor_profile: SensorProfile) -> ContractResult<Self> {
        let bytes: &[u8] = match sensor_profile {
            SensorProfile::PrivilegedAffordanceV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n512-v1-privileged.alife-foundation"
            )),
            SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainVisionV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n512-v1-grounded.alife-foundation"
            )),
            SensorProfile::GroundedTerrainObjectPortsV2 | SensorProfile::GroundedTerrainMotionV3 => {
                return Err(ContractError::SensorProfileMismatch)
            }
        };
        Self::decode_canonical(bytes)
    }
    pub fn builtin_n2048_v1(sensor_profile: SensorProfile) -> ContractResult<Self> {
        let bytes: &[u8] = match sensor_profile {
            SensorProfile::PrivilegedAffordanceV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n2048-v1-privileged.alife-foundation"
            )),
            SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainVisionV1 => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../assets/brain_foundations/n2048-v1-grounded.alife-foundation"
            )),
            SensorProfile::GroundedTerrainObjectPortsV2 | SensorProfile::GroundedTerrainMotionV3 => {
                return Err(ContractError::SensorProfileMismatch)
            }
        };
        Self::decode_canonical(bytes)
    }
    pub fn from_phenotype_for_genetic_birth(phenotype: &BrainPhenotype) -> ContractResult<Self> {
        let stage = TrainingStageManifest::bootstrap();
        Self::from_phenotype_with_provenance(phenotype, stage, FoundationPromotionReceipt::bootstrap(stage))
    }
    pub fn from_phenotype_with_provenance(
        phenotype: &BrainPhenotype,
        training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    ) -> ContractResult<Self> {
        let weights = phenotype.synapses().iter().map(|s| s.genetic_weight()).collect::<Vec<_>>();
        Self::from_weights_with_provenance(phenotype, weights, training_stage, promotion_receipt)
    }
    pub fn from_trained_weights(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
    ) -> ContractResult<Self> {
        Self::from_weights_with_provenance(
            phenotype,
            weights,
            training_stage,
            FoundationPromotionReceipt::bootstrap(training_stage),
        )
    }
    fn from_weights_with_provenance(
        phenotype: &BrainPhenotype,
        weights: Vec<f32>,
        training_stage: TrainingStageManifest,
        promotion_receipt: FoundationPromotionReceipt,
    ) -> ContractResult<Self> {
        bail_if!(
            foundation_identity_for_class(phenotype.brain_class_id()).is_err()
                || weights.len() != phenotype.synapses().len()
                || weights.iter().any(|w| !w.is_finite()),
            PhenotypeCompile,
        );
        training_stage.validate()?;
        promotion_receipt.validate(training_stage)?;
        let weight_count = u32::try_from(weights.len()).map_err(|_| PhenotypeCompile)?;
        let mut manifest = FoundationManifest::from_phenotype(
            phenotype,
            FoundationWeightAssetRef { digest: Blake3Digest::default(), weight_count },
        )?;
        manifest.training_stage = training_stage;
        manifest.promotion_receipt = promotion_receipt;
        let digest = compute_weight_asset_digest(&manifest, &weights)?;
        manifest.weight_asset = FoundationWeightAssetRef { digest, weight_count };
        Ok(Self { manifest, weights: std::sync::Arc::from(weights), digest })
    }
    copy_getters! { digest: Blake3Digest }
    ref_getters! { manifest: &FoundationManifest }
    slice_getters! { weights: &[f32] }
    pub const fn asset_ref(&self) -> FoundationWeightAssetRef {
        self.manifest.weight_asset()
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        if let Some(d) = phenotype.migrated_n2048_foundation_v1() {
            d.validate_source_asset(self)?;
            d.validate_for_phenotype(phenotype)?;
        } else if let Some(d) = phenotype.legacy_foundation_compatibility_abi() {
            d.validate_contract()?;
            bail_if!(d.source_weight_asset() != self.asset_ref(), PhenotypeCompile);
            d.validate_for_phenotype(phenotype)?;
        } else {
            self.manifest.validate_against(phenotype)?;
        }
        bail_if!(
            self.weights.len() != phenotype.synapses().len() || self.weights.iter().any(|w| !w.is_finite()),
            PhenotypeCompile,
        );
        let digest = compute_weight_asset_digest(&self.manifest, &self.weights)?;
        reject_if(digest != self.digest || digest != self.manifest.weight_asset.digest, PhenotypeCompile)
    }

    /// Stable little-endian payload used by checked-in foundation assets and trainer exports.
    pub fn encode_canonical(&self) -> ContractResult<Vec<u8>> {
        self.validate_self_contained()?;
        let mut out = Vec::with_capacity(512 + self.weights.len() * size_of::<f32>());
        out.extend_from_slice(&foundation_asset_magic(self.manifest.capacity_class_id)?);
        push_u16(&mut out, FOUNDATION_ASSET_CODEC_VERSION);
        encode_manifest(&mut out, &self.manifest);
        push_u32(&mut out, u32::try_from(self.weights.len()).map_err(|_| PhenotypeCompile)?);
        for w in self.weights.iter() {
            push_u32(&mut out, w.to_bits());
        }
        push_blake3(&mut out, self.digest);
        Ok(out)
    }
    pub fn decode_canonical(bytes: &[u8]) -> ContractResult<Self> {
        let mut c = FoundationAssetCursor::new(bytes);
        let magic = c.take(FOUNDATION_ASSET_MAGIC_N2048.len())?;
        bail_if!(
            (magic != FOUNDATION_ASSET_MAGIC_N512 && magic != FOUNDATION_ASSET_MAGIC_N2048)
                || c.u16()? != FOUNDATION_ASSET_CODEC_VERSION,
            PhenotypeCompile,
        );
        let manifest = decode_manifest(&mut c)?;
        bail_if!(magic != foundation_asset_magic(manifest.capacity_class_id)?.as_slice(), PhenotypeCompile);
        let weight_count = usize::try_from(c.u32()?).map_err(|_| PhenotypeCompile)?;
        bail_if!(weight_count == 0 || weight_count > FOUNDATION_ASSET_MAX_WEIGHTS, PhenotypeCompile);
        let weight_bytes =
            weight_count.checked_mul(size_of::<f32>()).and_then(|v| v.checked_add(32)).ok_or(PhenotypeCompile)?;
        bail_if!(c.remaining() != weight_bytes, PhenotypeCompile);
        let mut weights = Vec::with_capacity(weight_count);
        for _ in 0..weight_count {
            weights.push(f32::from_bits(c.u32()?));
        }
        let digest = c.blake3()?;
        bail_if!(c.remaining() != 0, PhenotypeCompile);
        let asset = Self { manifest, weights: std::sync::Arc::from(weights), digest };
        asset.validate_self_contained()?;
        Ok(asset)
    }
    pub(crate) fn validate_self_contained(&self) -> ContractResult<()> {
        self.manifest.training_stage.validate()?;
        self.manifest.promotion_receipt.validate(self.manifest.training_stage)?;
        let (foundation_id, compatibility_family_id) = foundation_identity_for_class(self.manifest.capacity_class_id)?;
        bail_if!(
            self.manifest.schema_version != 1
                || self.manifest.foundation_id != foundation_id
                || self.manifest.foundation_version != FoundationVersion::V1
                || self.manifest.compatibility_family_id != compatibility_family_id
                || self.weights.is_empty()
                || self.weights.len() > FOUNDATION_ASSET_MAX_WEIGHTS
                || self.weights.len() != self.manifest.weight_asset.weight_count as usize
                || self.weights.iter().any(|w| !w.is_finite()),
            PhenotypeCompile,
        );
        let digest = compute_weight_asset_digest(&self.manifest, &self.weights)?;
        reject_if(digest != self.digest || digest != self.manifest.weight_asset.digest, PhenotypeCompile)
    }
}

validated_record! {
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
    } => validate_decoded
}

impl FoundationAbiBinding {
    fn validate_decoded(&self) -> ContractResult<()> {
        self.validate_against(&BrainCapacityClass::production_for_id(self.capacity_class_id)?)
    }
    pub fn canonical_for_capacity(capacity: &BrainCapacityClass) -> ContractResult<Self> {
        capacity.validate_contract()?;
        let layout = match capacity.id() {
            BrainCapacityClass::N2048_ID => N2048FoundationLayoutV1::lobe_layout(),
            _ => LobeLayout::reference_for_neuron_count(capacity.execution().max_neurons())?,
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
    ) -> ContractResult<Self> {
        asset.validate_self_contained()?;
        let mut value = Self::canonical_for_capacity(capacity)?;
        bail_if!(asset.manifest().layout_digest() != value.layout_digest, PhenotypeCompile);
        value.foundation_id = Some(asset.manifest.foundation_id());
        value.foundation_version = Some(asset.manifest.foundation_version());
        value.compatibility_family_id = Some(asset.manifest.compatibility_family_id());
        value.weight_asset = Some(asset.asset_ref());
        value.validate_against(capacity)?;
        Ok(value)
    }
    copy_getters! {
        layout_id: FoundationLayoutId, capacity_class_id: BrainClassId, layout_digest: Blake3Digest,
        foundation_id: Option<FoundationId>, foundation_version: Option<FoundationVersion>,
        compatibility_family_id: Option<FoundationCompatibilityFamilyId>,
    }
    ref_getters! { language_codebook: &LanguageCodebookV1 }
    pub const fn foundation_payload_digest(&self) -> Option<Blake3Digest> {
        match self.weight_asset {
            Some(a) => Some(a.digest),
            None => None,
        }
    }
    pub const fn foundation_weight_asset(&self) -> Option<FoundationWeightAssetRef> {
        self.weight_asset
    }
    pub fn validate_against(&self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        self.language_codebook.validate_contract()?;
        let c = Self::canonical_for_capacity(capacity)?;
        bail_if!(
            self.schema_version != 1
                || self.capacity_class_id != c.capacity_class_id
                || self.layout_id != c.layout_id
                || self.layout_digest != c.layout_digest
                || self.language_codebook != c.language_codebook
                || !matches!(
                    (self.foundation_id, self.foundation_version, self.compatibility_family_id, self.weight_asset),
                    (Some(_), Some(_), Some(_), Some(_)) | (None, None, None, None)
                ),
            PhenotypeCompile,
        );
        if let (Some(id), Some(version), Some(family), Some(asset)) =
            (self.foundation_id, self.foundation_version, self.compatibility_family_id, self.weight_asset)
        {
            let (expected_id, expected_family) = foundation_identity_for_class(capacity.id())?;
            bail_if!(
                id != expected_id
                    || version != FoundationVersion::V1
                    || family != expected_family
                    || asset.weight_count == 0,
                PhenotypeCompile,
            );
        }
        Ok(())
    }
}

fn foundation_identity_for_class(
    class_id: BrainClassId,
) -> ContractResult<(FoundationId, FoundationCompatibilityFamilyId)> {
    match class_id {
        BrainCapacityClass::N512_ID => Ok((FoundationId::N512_V1, FoundationCompatibilityFamilyId::N512_FOUNDATION)),
        BrainCapacityClass::N2048_ID => Ok((FoundationId::N2048_V1, FoundationCompatibilityFamilyId::N2048_FOUNDATION)),
        _ => Err(PhenotypeCompile),
    }
}

fn foundation_asset_magic(class_id: BrainClassId) -> ContractResult<[u8; 8]> {
    match class_id {
        BrainCapacityClass::N512_ID => Ok(FOUNDATION_ASSET_MAGIC_N512),
        BrainCapacityClass::N2048_ID => Ok(FOUNDATION_ASSET_MAGIC_N2048),
        _ => Err(PhenotypeCompile),
    }
}

fn write_blake3_bytes(digest: &mut blake3::Hasher, value: Blake3Digest) {
    for byte in value.bytes() {
        digest.write_u8(*byte);
    }
}

fn compute_weight_asset_digest(manifest: &FoundationManifest, weights: &[f32]) -> ContractResult<Blake3Digest> {
    bail_if!(weights.is_empty() || weights.iter().any(|w| !w.is_finite()), PhenotypeCompile);
    let mut d = domain_hasher(FOUNDATION_PAYLOAD_DOMAIN);
    d.write_u64(manifest.foundation_id.raw());
    d.write_u32(manifest.foundation_version.raw());
    d.write_u16(manifest.capacity_class_id.raw());
    d.write_u16(manifest.sensor_profile.raw());
    for source in [
        manifest.layout_digest,
        manifest.language_codebook_digest,
        manifest.route_abi_digest,
        manifest.plasticity_abi_digest,
        manifest.address_map_digest,
    ] {
        write_blake3_bytes(&mut d, source);
    }
    for word in manifest.action_decoder_digest {
        d.write_u64(word);
    }
    write_optional_digest(&mut d, manifest.speech_decoder_digest);
    write_optional_digest(&mut d, manifest.memory_decoder_digest);
    for source in [manifest.training_stage.digest(), manifest.promotion_receipt.digest()] {
        write_blake3_bytes(&mut d, source);
    }
    d.write_len(weights.len());
    for w in weights {
        d.write_u32(w.to_bits());
    }
    Ok(Blake3Digest::from_hasher(d))
}

fn write_optional_blake3_digest(d: &mut blake3::Hasher, value: Option<Blake3Digest>) {
    match value {
        Some(v) => {
            d.write_u8(1);
            write_blake3_bytes(d, v);
        }
        None => d.write_u8(0),
    }
}
fn write_optional_digest(d: &mut blake3::Hasher, value: Option<[u64; 4]>) {
    match value {
        Some(ws) => {
            d.write_u8(1);
            for w in ws {
                d.write_u64(w);
            }
        }
        None => d.write_u8(0),
    }
}

fn encode_manifest(out: &mut Vec<u8>, m: &FoundationManifest) {
    push_u16(out, m.schema_version);
    push_u64(out, m.foundation_id.raw());
    push_u32(out, m.foundation_version.raw());
    push_u64(out, m.compatibility_family_id.raw());
    push_u16(out, m.capacity_class_id.raw());
    push_u16(out, m.sensor_profile.raw());
    push_blake3(out, m.layout_digest);
    push_blake3(out, m.language_codebook_digest);
    push_digest4(out, m.action_decoder_digest);
    push_optional(out, m.speech_decoder_digest, push_digest4);
    push_optional(out, m.memory_decoder_digest, push_digest4);
    push_blake3(out, m.route_abi_digest);
    push_blake3(out, m.plasticity_abi_digest);
    push_blake3(out, m.address_map_digest);
    push_u16(out, m.training_stage.schema_version);
    push_u32(out, m.training_stage.curriculum_version);
    push_u32(out, m.training_stage.evaluation_version);
    push_u16(out, m.training_stage.completed_stage_count);
    push_blake3(out, m.training_stage.manifest_digest);
    push_u16(out, m.promotion_receipt.schema_version);
    push_blake3(out, m.promotion_receipt.training_manifest_digest);
    push_optional(out, m.promotion_receipt.evaluation_evidence_digest, push_blake3);
    push_blake3(out, m.promotion_receipt.provenance_digest);
    push_blake3(out, m.promotion_receipt.receipt_digest);
    push_blake3(out, m.weight_asset.digest);
    push_u32(out, m.weight_asset.weight_count);
}

fn decode_manifest(c: &mut FoundationAssetCursor<'_>) -> ContractResult<FoundationManifest> {
    Ok(FoundationManifest {
        schema_version: c.u16()?,
        foundation_id: FoundationId(c.u64()?),
        foundation_version: FoundationVersion(c.u32()?),
        compatibility_family_id: FoundationCompatibilityFamilyId(c.u64()?),
        capacity_class_id: BrainClassId(c.u16()?),
        sensor_profile: SensorProfile::try_from_raw(c.u16()?)?,
        layout_digest: c.blake3()?,
        language_codebook_digest: c.blake3()?,
        action_decoder_digest: c.digest4()?,
        speech_decoder_digest: c.optional(FoundationAssetCursor::digest4)?,
        memory_decoder_digest: c.optional(FoundationAssetCursor::digest4)?,
        route_abi_digest: c.blake3()?,
        plasticity_abi_digest: c.blake3()?,
        address_map_digest: c.blake3()?,
        training_stage: TrainingStageManifest {
            schema_version: c.u16()?,
            curriculum_version: c.u32()?,
            evaluation_version: c.u32()?,
            completed_stage_count: c.u16()?,
            manifest_digest: c.blake3()?,
        },
        promotion_receipt: FoundationPromotionReceipt {
            schema_version: c.u16()?,
            training_manifest_digest: c.blake3()?,
            evaluation_evidence_digest: c.optional(FoundationAssetCursor::blake3)?,
            provenance_digest: c.blake3()?,
            receipt_digest: c.blake3()?,
        },
        weight_asset: FoundationWeightAssetRef { digest: c.blake3()?, weight_count: c.u32()? },
    })
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_blake3(out: &mut Vec<u8>, v: Blake3Digest) {
    out.extend_from_slice(v.bytes());
}
fn push_digest4(out: &mut Vec<u8>, v: [u64; 4]) {
    for w in v {
        push_u64(out, w);
    }
}
fn push_optional<T>(out: &mut Vec<u8>, v: Option<T>, f: fn(&mut Vec<u8>, T)) {
    match v {
        Some(x) => {
            out.push(1);
            f(out, x);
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
    fn take(&mut self, count: usize) -> ContractResult<&'a [u8]> {
        let end = self.offset.checked_add(count).ok_or(PhenotypeCompile)?;
        let value = self.bytes.get(self.offset..end).ok_or(PhenotypeCompile)?;
        self.offset = end;
        Ok(value)
    }
    fn array<const N: usize>(&mut self) -> ContractResult<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| PhenotypeCompile)
    }
    fn u8(&mut self) -> ContractResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> ContractResult<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> ContractResult<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> ContractResult<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn blake3(&mut self) -> ContractResult<Blake3Digest> {
        Ok(Blake3Digest::from_bytes(self.array()?))
    }
    fn digest4(&mut self) -> ContractResult<[u64; 4]> {
        Ok([self.u64()?, self.u64()?, self.u64()?, self.u64()?])
    }
    fn optional<T>(&mut self, f: fn(&mut Self) -> ContractResult<T>) -> ContractResult<Option<T>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            _ => Err(PhenotypeCompile),
        }
    }
}

pub(crate) fn layout_digest(layout: &LobeLayout) -> Blake3Digest {
    let mut h = domain_hasher(LAYOUT_DOMAIN);
    h.write_len(layout.regions.len());
    for r in &layout.regions {
        h.write_u16(r.kind.raw());
        h.write_u32(r.start);
        h.write_u32(r.len);
        h.write_u8(r.enabled as u8);
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn route_digest(routes: &[N2048FoundationRouteSpec]) -> Blake3Digest {
    let mut h = domain_hasher(ROUTE_DOMAIN);
    h.write_len(routes.len());
    for r in routes {
        h.write_u16(r.source_lobe.raw());
        h.write_u16(r.target_lobe.raw());
        h.write_u32(r.synapse_count);
        h.write_u8(r.projection_type.raw());
        h.write_u8(r.active_tile_policy.raw());
        h.write_u8(r.update_cadence.raw());
        h.write_u8(r.priority.raw());
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn plasticity_digest(routes: &[N2048FoundationRouteSpec]) -> Blake3Digest {
    let mut h = domain_hasher(PLASTICITY_DOMAIN);
    h.write_len(routes.len());
    for r in routes {
        h.write_u16(r.source_lobe.raw());
        h.write_u16(r.target_lobe.raw());
        for band in [LifetimePlasticityBand::Fixed, LifetimePlasticityBand::Slow, LifetimePlasticityBand::Fast] {
            h.write_u8(band as u8);
            h.write_u32(r.section_policy.count(band));
        }
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn procedural_route_digest(routes: impl IntoIterator<Item = (LobeKind, LobeKind, u32)>) -> Blake3Digest {
    let rows = routes.into_iter().collect::<Vec<_>>();
    let mut h = domain_hasher(ROUTE_DOMAIN);
    h.write_len(rows.len());
    for (src, dst, n) in rows {
        h.write_u16(src.raw());
        h.write_u16(dst.raw());
        h.write_u32(n);
    }
    Blake3Digest::from_hasher(h)
}

pub(crate) fn procedural_plasticity_digest(routes: impl IntoIterator<Item = (u16, u32, u32)>) -> Blake3Digest {
    let rows = routes.into_iter().collect::<Vec<_>>();
    let mut h = domain_hasher(PLASTICITY_DOMAIN);
    h.write_len(rows.len());
    for (route, n, alpha_bits) in rows {
        h.write_u16(route);
        h.write_u32(n);
        h.write_u32(alpha_bits);
    }
    Blake3Digest::from_hasher(h)
}

//! World-owned, Bevy-independent organism identity and biology records.

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, OnceLock},
};

use alife_core::cognitive_work::{CognitiveWorkCostPolicy, CognitiveWorkReceipt};
use alife_core::{
    BiochemistryState, Blake3Digest, BodyEventDelta, CanonicalDigestBuilder, ContractError,
    ContractError::{InvalidId, NonMonotonicTick},
    ContractResult, CreatureGenome, CreaturePhenotype, EmbodimentState, HomeostaticSnapshot, NeuralEmissionFrame,
    OrganismId, SchemaVersions, SleepPhase, Tick, Validate, WorldEntityId,
};
use serde::{ser, Deserialize, Serialize};
use thiserror::Error;

const ORGANISM_REGISTRY_SIGNATURE_ENCODING_VERSION: u16 = 1;
const SPLITMIX64_SEEDS: [u64; 4] =
    [0xa11f_ea7e_d00d_0001, 0xc0de_cafe_51a7_0002, 0x9e37_79b9_7f4a_7c15, 0xd1b5_4a32_d192_ed03];
const LENGTH_FINALIZER: u64 = 0xf1a1_d165_e57a_0000;
pub const GESTATION_TICKS: u64 = 30 * alife_core::WORLD_TICKS_PER_SECOND as u64;

mod registered_record;
use registered_record::RegisteredRecord;

fn is_zero_cognitive_work(value: &CognitiveWorkReceipt) -> bool {
    *value == CognitiveWorkReceipt::zero()
}
fn is_zero_energy_debit(value: &f32) -> bool {
    *value == 0.0
}
fn default_sleep_phase() -> SleepPhase {
    SleepPhase::Awake
}
fn default_sleep_phase_tick() -> Tick {
    Tick::ZERO
}

#[derive(Debug)]
struct DigestSerError(ContractError);
impl fmt::Display for DigestSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
impl std::error::Error for DigestSerError {}
impl ser::Error for DigestSerError {
    fn custom<T: fmt::Display>(_msg: T) -> Self {
        Self(InvalidId)
    }
}

#[inline]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct BinaryDigestHasher {
    streams: [u64; 4],
    buf: [u8; 8],
    buf_len: usize,
    byte_len: u64,
}

impl BinaryDigestHasher {
    fn new(domain: &[u8]) -> Self {
        let mut h = Self { streams: SPLITMIX64_SEEDS, buf: [0; 8], buf_len: 0, byte_len: 0 };
        h.write_tag_bytes(0xd0, domain);
        h
    }
    #[inline]
    fn mix_word(&mut self, word: u64) {
        for s in &mut self.streams {
            *s = splitmix64(*s ^ word);
        }
    }
    #[inline]
    fn push_bytes(&mut self, mut bytes: &[u8]) {
        self.byte_len = self.byte_len.wrapping_add(bytes.len() as u64);
        if self.buf_len > 0 {
            let take = (8 - self.buf_len).min(bytes.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&bytes[..take]);
            self.buf_len += take;
            bytes = &bytes[take..];
            if self.buf_len == 8 {
                self.mix_word(u64::from_le_bytes(self.buf));
                self.buf_len = 0;
            }
        }
        while bytes.len() >= 8 {
            self.mix_word(u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]));
            bytes = &bytes[8..];
        }
        if !bytes.is_empty() {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.buf_len = bytes.len();
        }
    }
    #[inline]
    fn write_tag_bytes(&mut self, tag: u8, bytes: &[u8]) {
        self.push_bytes(&[tag]);
        self.push_bytes(&(bytes.len() as u64).to_le_bytes());
        self.push_bytes(bytes);
    }
    fn finish(mut self) -> [u64; 4] {
        if self.buf_len > 0 {
            self.buf[self.buf_len..].fill(0);
            self.mix_word(u64::from_le_bytes(self.buf));
        }
        self.mix_word(self.byte_len ^ LENGTH_FINALIZER);
        self.streams
    }
}

macro_rules! ser_prim {
    ($($fn_name:ident: $ty:ty => $tag:expr),* $(,)?) => {
        $(
            fn $fn_name(self, v: $ty) -> Result<(), DigestSerError> {
                self.push_bytes(&[$tag]);
                self.push_bytes(&v.to_le_bytes());
                Ok(())
            }
        )*
    };
}
macro_rules! ser_float {
    ($($fn_name:ident: $ty:ty, $bits:ty => $tag:expr),* $(,)?) => {
        $(
            fn $fn_name(self, v: $ty) -> Result<(), DigestSerError> {
                if !v.is_finite() {
                    return Err(DigestSerError(InvalidId));
                }
                let bits: $bits = if v == 0.0 { 0 } else { v.to_bits() };
                self.push_bytes(&[$tag]);
                self.push_bytes(&bits.to_le_bytes());
                Ok(())
            }
        )*
    };
}
macro_rules! ser_compound {
    ($($trait:ident, $method:ident, $end_tag:expr);* $(;)?) => {
        $(
            impl ser::$trait for &mut BinaryDigestHasher {
                type Ok = ();
                type Error = DigestSerError;
                fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), DigestSerError> {
                    value.serialize(&mut **self)
                }
                fn end(self) -> Result<(), DigestSerError> {
                    if let Some(tag) = $end_tag {
                        self.push_bytes(&[tag]);
                    }
                    Ok(())
                }
            }
        )*
    };
}
macro_rules! ser_struct_like {
    ($($trait:ident => $end_tag:expr),* $(,)?) => {
        $(
            impl ser::$trait for &mut BinaryDigestHasher {
                type Ok = ();
                type Error = DigestSerError;
                fn serialize_field<T: ?Sized + Serialize>(&mut self, key: &'static str, v: &T) -> Result<(), DigestSerError> {
                    self.write_tag_bytes(0x1d, key.as_bytes());
                    v.serialize(&mut **self)
                }
                fn end(self) -> Result<(), DigestSerError> {
                    self.push_bytes(&[$end_tag]);
                    Ok(())
                }
            }
        )*
    };
}

impl ser::Serializer for &mut BinaryDigestHasher {
    type Ok = ();
    type Error = DigestSerError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x01, u8::from(v)]);
        Ok(())
    }
    ser_prim!(
        serialize_i8: i8 => 0x02, serialize_i16: i16 => 0x03, serialize_i32: i32 => 0x04, serialize_i64: i64 => 0x05,
        serialize_u8: u8 => 0x06, serialize_u16: u16 => 0x07, serialize_u32: u32 => 0x08, serialize_u64: u64 => 0x09,
    );
    ser_float!(serialize_f32: f32, u32 => 0x0a, serialize_f64: f64, u64 => 0x0b);
    fn serialize_char(self, v: char) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x0c]);
        self.push_bytes(&(v as u32).to_le_bytes());
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<(), DigestSerError> {
        self.write_tag_bytes(0x0d, v.as_bytes());
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), DigestSerError> {
        self.write_tag_bytes(0x0e, v);
        Ok(())
    }
    fn serialize_none(self) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x0f]);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x10]);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x11]);
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x12]);
        Ok(())
    }
    fn serialize_unit_variant(self, _: &'static str, idx: u32, _: &'static str) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x13]);
        self.push_bytes(&idx.to_le_bytes());
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, v: &T) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x14]);
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        idx: u32,
        _: &'static str,
        v: &T,
    ) -> Result<(), DigestSerError> {
        self.push_bytes(&[0x15]);
        self.push_bytes(&idx.to_le_bytes());
        v.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x16]);
        Ok(self)
    }
    fn serialize_tuple(self, len: usize) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x17]);
        self.push_bytes(&(len as u64).to_le_bytes());
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, len: usize) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x18]);
        self.push_bytes(&(len as u64).to_le_bytes());
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        idx: u32,
        _: &'static str,
        len: usize,
    ) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x19]);
        self.push_bytes(&idx.to_le_bytes());
        self.push_bytes(&(len as u64).to_le_bytes());
        Ok(self)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x1a]);
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x1b]);
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        idx: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, DigestSerError> {
        self.push_bytes(&[0x1c]);
        self.push_bytes(&idx.to_le_bytes());
        Ok(self)
    }
}

ser_compound!(
    SerializeSeq, serialize_element, Some(0xfe);
    SerializeTuple, serialize_element, None::<u8>;
    SerializeTupleStruct, serialize_field, None::<u8>;
    SerializeTupleVariant, serialize_field, None::<u8>;
);
ser_struct_like!(SerializeStruct => 0xfc, SerializeStructVariant => 0xfb);
impl ser::SerializeMap for &mut BinaryDigestHasher {
    type Ok = ();
    type Error = DigestSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), DigestSerError> {
        k.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DigestSerError> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<(), DigestSerError> {
        self.push_bytes(&[0xfd]);
        Ok(())
    }
}

#[doc(hidden)]
pub fn body_biochemistry_digest_for_runtime(state: &BiochemistryState) -> ContractResult<[u64; 4]> {
    body_biochemistry_digest(state)
}
fn body_biochemistry_digest(state: &BiochemistryState) -> ContractResult<[u64; 4]> {
    let mut hasher = BinaryDigestHasher::new(b"alife.organism.body-biochemistry.v4");
    state.serialize(&mut hasher).map_err(|e| e.0)?;
    Ok(hasher.finish())
}
fn json_digest<T: Serialize>(domain: &[u8], value: &T, err: ContractError) -> ContractResult<[u64; 4]> {
    let mut digest = CanonicalDigestBuilder::new(domain);
    digest.write_bytes(&serde_json::to_vec(value).map_err(|_| err)?);
    Ok(digest.finish256())
}
fn legacy_body_biochemistry_digest_v3(state: &BiochemistryState) -> ContractResult<[u64; 4]> {
    json_digest(b"alife.organism.body-biochemistry.v3", state, InvalidId)
}
fn embodiment_digest(state: &EmbodimentState) -> ContractResult<[u64; 4]> {
    json_digest(b"alife.organism.embodiment.v3", state, InvalidId)
}
fn genetics_development_digest(genome: &CreatureGenome, phenotype: &CreaturePhenotype) -> ContractResult<[u64; 4]> {
    let mut digest = CanonicalDigestBuilder::new(b"alife.organism.genetics-development.v3");
    digest.write_bytes(&serde_json::to_vec(genome).map_err(|_| ContractError::InvalidGeneticBounds)?);
    digest.write_bytes(&serde_json::to_vec(phenotype).map_err(|_| ContractError::InvalidGeneticBounds)?);
    Ok(digest.finish256())
}
fn initial_brain_digest(organism_id: OrganismId, phenotype: &CreaturePhenotype) -> ContractResult<[u64; 4]> {
    let mut digest = CanonicalDigestBuilder::new(b"alife.organism.brain.birth-state.v3");
    digest.write_u64(organism_id.raw());
    digest.write_bytes(&serde_json::to_vec(&phenotype.brain_genome).map_err(|_| ContractError::PhenotypeCompile)?);
    Ok(digest.finish256())
}
fn initial_memory_digest(organism_id: OrganismId) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.organism.memory.empty-state.v3");
    digest.write_u64(organism_id.raw());
    digest.write_sequence_len(0);
    digest.finish256()
}

#[expect(clippy::too_many_arguments)]
fn lifecycle_persistence_digest(
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    birth_tick: Tick,
    lifecycle: OrganismLifecycle,
    sleep_phase: SleepPhase,
    sleep_phase_tick: Tick,
    sleep_cycle_id: u64,
    sleep_work_units: u64,
    archive: &OrganismArchiveIdentity,
    pregnancy: Option<&Pregnancy>,
) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.organism.lifecycle-persistence.v3");
    digest.write_u64s(&[organism_id.raw(), world_entity_id.raw(), birth_tick.raw()]);
    match lifecycle {
        OrganismLifecycle::Alive => digest.write_u8(0),
        OrganismLifecycle::Dead { death_tick } => {
            digest.write_u8(1);
            digest.write_u64(death_tick.raw());
        }
    }
    digest.write_u8(sleep_phase as u8);
    digest.write_u64s(&[sleep_phase_tick.raw(), sleep_cycle_id, sleep_work_units]);
    for value in [archive.birth_manifest_digest(), archive.life_manifest_digest()] {
        digest.write_opt_with(value, |d, v| d.write_bytes(v.bytes()));
    }
    if let Some(child) = pregnancy {
        digest.write_bytes(b"pregnancy");
        digest.write_u64s(&[child.father.raw(), child.conceived_at.raw(), child.due_at.raw(), child.genome.id.0]);
        digest.write_u32(child.provision.to_bits());
    }
    digest.finish256()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrganismSleepSeal {
    pub phase: SleepPhase,
    pub cycle_id: u64,
    pub tick: Tick,
    pub work_units: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrganismSleepInput {
    pub organism_id: OrganismId,
    pub lifecycle: OrganismLifecycle,
    pub biological_tick: Tick,
    pub energy: f32,
    pub homeostasis: HomeostaticSnapshot,
    pub body_sleeping: bool,
    pub seal: OrganismSleepSeal,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrganismArchiveIdentity {
    birth_manifest_digest: Option<Blake3Digest>,
    life_manifest_digest: Option<Blake3Digest>,
}

impl OrganismArchiveIdentity {
    copy_getters! {
        birth_manifest_digest: Option<Blake3Digest>,
        life_manifest_digest: Option<Blake3Digest>,
    }
    fn validate_contract(&self) -> ContractResult<()> {
        alife_core::reject_if(
            self.birth_manifest_digest
                .iter()
                .chain(self.life_manifest_digest.iter())
                .any(|d| d.bytes().iter().all(|&b| b == 0))
                || (self.life_manifest_digest.is_some() && self.birth_manifest_digest.is_none()),
            InvalidId,
        )
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrganismLifecycle {
    #[default]
    Alive,
    Dead {
        death_tick: Tick,
    },
}

impl OrganismLifecycle {
    pub const fn is_alive(self) -> bool {
        matches!(self, Self::Alive)
    }
    pub const fn death_tick(self) -> Option<Tick> {
        match self {
            Self::Alive => None,
            Self::Dead { death_tick } => Some(death_tick),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum OrganismRegistryError {
    #[error("organism record contract is invalid: {0}")]
    InvalidRecord(#[from] ContractError),
    #[error("organism ID is already registered: {0:?}")]
    DuplicateOrganism(OrganismId),
    #[error("world entity ID is already registered: {0:?}")]
    DuplicateWorldEntity(WorldEntityId),
    #[error("organism ID is not registered: {0:?}")]
    UnknownOrganism(OrganismId),
    #[error("organism is already dead: {0:?}")]
    AlreadyDead(OrganismId),
    #[error("dead organism cannot advance biology: {0:?}")]
    DeadOrganism(OrganismId),
    #[error("organism death tick is invalid: {0:?}")]
    InvalidDeathTick(OrganismId),
    #[error("birth manifest is already linked: {0:?}")]
    BirthManifestAlreadyLinked(OrganismId),
    #[error("life manifest is already linked: {0:?}")]
    LifeManifestAlreadyLinked(OrganismId),
    #[error("life manifest requires a birth manifest: {0:?}")]
    LifeManifestRequiresBirth(OrganismId),
    #[error("life manifest requires a dead organism: {0:?}")]
    LifeManifestRequiresDead(OrganismId),
    #[error("dead organism is missing its linked life manifest: {0:?}")]
    LifeManifestNotLinked(OrganismId),
    #[error("organism registry indexes are not bijective")]
    IndexMismatch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubsystemStateRef {
    pub organism_id: OrganismId,
    pub schema_version: u16,
    pub revision: u64,
    pub causal_tick: Tick,
    pub content_digest: [u64; 4],
}

impl Validate for SubsystemStateRef {
    fn validate_contract(&self) -> ContractResult<()> {
        self.organism_id.validate()?;
        alife_core::reject_if(
            self.schema_version == 0 || self.revision == 0 || self.content_digest == [0; 4],
            InvalidId,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganismSubsystemStateGraph {
    pub organism_id: OrganismId,
    pub transaction_revision: u64,
    pub genetics_development: SubsystemStateRef,
    pub body_biochemistry: SubsystemStateRef,
    pub brain: SubsystemStateRef,
    pub memory: SubsystemStateRef,
    pub embodiment: SubsystemStateRef,
    pub lifecycle_persistence: SubsystemStateRef,
}

impl Validate for OrganismSubsystemStateGraph {
    fn validate_contract(&self) -> ContractResult<()> {
        self.organism_id.validate()?;
        bail_if!(self.transaction_revision == 0, InvalidId);
        for s in [
            &self.genetics_development,
            &self.body_biochemistry,
            &self.brain,
            &self.memory,
            &self.embodiment,
            &self.lifecycle_persistence,
        ] {
            s.validate_contract()?;
            bail_if!(s.organism_id != self.organism_id, ContractError::BrainOwnershipMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct GeneticValidationCache {
    genetics: OnceLock<[u64; 4]>,
    biochemistry: OnceLock<(BiochemistryState, [u64; 4])>,
    embodiment: OnceLock<(EmbodimentState, [u64; 4])>,
}
impl PartialEq for GeneticValidationCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

fn biochemistry_exact_eq(a: &BiochemistryState, b: &BiochemistryState) -> bool {
    *a == *b
        && a.reproduction.mating_opportunity.to_bits() == b.reproduction.mating_opportunity.to_bits()
        && a.body.energy.to_bits() == b.body.energy.to_bits()
}

mod arc_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;
    pub fn serialize<S: Serializer, T: Serialize>(value: &Arc<T>, s: S) -> Result<S::Ok, S::Error> {
        value.as_ref().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Arc<T>, D::Error> {
        T::deserialize(d).map(Arc::new)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pregnancy {
    pub father: OrganismId,
    pub conceived_at: Tick,
    pub due_at: Tick,
    #[serde(with = "arc_serde")]
    pub(crate) genome: Arc<CreatureGenome>,
    pub(crate) appearance: crate::CreatureAppearanceGenome,
    pub(crate) provision: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldOrganismRecord {
    organism_id: OrganismId,
    world_entity_id: WorldEntityId,
    #[serde(with = "arc_serde")]
    genome: Arc<CreatureGenome>,
    #[serde(with = "arc_serde")]
    phenotype: Arc<CreaturePhenotype>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) birth_appearance: Option<crate::CreatureAppearanceGenome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pregnancy: Option<Pregnancy>,
    #[serde(skip)]
    genetic_validation: GeneticValidationCache,
    biochemistry: BiochemistryState,
    state_graph: OrganismSubsystemStateGraph,
    embodiment: EmbodimentState,
    birth_tick: Tick,
    lifecycle: OrganismLifecycle,
    #[serde(default = "default_sleep_phase")]
    sleep_phase: SleepPhase,
    #[serde(default = "default_sleep_phase_tick")]
    sleep_phase_tick: Tick,
    #[serde(default)]
    sleep_cycle_id: u64,
    #[serde(default)]
    sleep_work_units: u64,
    archive: OrganismArchiveIdentity,
    #[serde(default, skip_serializing_if = "is_zero_cognitive_work")]
    cognitive_work: CognitiveWorkReceipt,
    #[serde(default, skip_serializing_if = "is_zero_energy_debit")]
    cognitive_energy_debit: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorldOrganismAdmissionSnapshot {
    pub organism_id: OrganismId,
    pub world_entity_id: WorldEntityId,
    pub genome: CreatureGenome,
    pub phenotype: CreaturePhenotype,
    pub biochemistry: BiochemistryState,
    pub age: Tick,
}

impl WorldOrganismRecord {
    copy_getters! {
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
        birth_appearance: Option<crate::CreatureAppearanceGenome>,
        birth_tick: Tick,
        lifecycle: OrganismLifecycle,
        sleep_phase: SleepPhase,
        sleep_phase_tick: Tick,
        sleep_cycle_id: u64,
        sleep_work_units: u64,
        cognitive_energy_debit: f32,
    }
    ref_getters! {
        biochemistry: &BiochemistryState,
        state_graph: &OrganismSubsystemStateGraph,
        embodiment: &EmbodimentState,
        archive: &OrganismArchiveIdentity,
        cognitive_work: &CognitiveWorkReceipt,
    }
    opt_ref_getters! { pregnancy: &Pregnancy }
    pub fn genome(&self) -> &CreatureGenome {
        &self.genome
    }
    pub fn genome_arc(&self) -> Arc<CreatureGenome> {
        Arc::clone(&self.genome)
    }
    pub fn phenotype(&self) -> &CreaturePhenotype {
        &self.phenotype
    }
    pub fn phenotype_arc(&self) -> Arc<CreaturePhenotype> {
        Arc::clone(&self.phenotype)
    }
    pub fn with_missing_birth_appearance(mut self, appearance: crate::CreatureAppearanceGenome) -> Self {
        self.birth_appearance.get_or_insert(appearance);
        self
    }
    pub(crate) fn set_pregnancy(&mut self, pregnancy: Option<Pregnancy>) -> ContractResult<()> {
        self.pregnancy = pregnancy;
        self.advance_lifecycle_persistence_ref()
    }
    pub fn with_parent_appearances(
        mut self,
        first: crate::CreatureAppearanceGenome,
        second: crate::CreatureAppearanceGenome,
    ) -> Self {
        self.birth_appearance = Some(
            crate::CreatureAppearanceGenome::offspring_from_parents(first, second, self.genome.conception_seed)
                .with_body_phenotype(&self.phenotype.body),
        );
        self
    }
    pub const fn sleep_seal(&self) -> OrganismSleepSeal {
        OrganismSleepSeal {
            phase: self.sleep_phase,
            cycle_id: self.sleep_cycle_id,
            tick: self.sleep_phase_tick,
            work_units: self.sleep_work_units,
        }
    }
    pub fn authoritative_sleep_input(&self) -> ContractResult<OrganismSleepInput> {
        self.validate_contract()?;
        Ok(OrganismSleepInput {
            organism_id: self.organism_id,
            lifecycle: self.lifecycle,
            biological_tick: self.biochemistry.tick,
            energy: self.biochemistry.body.energy,
            homeostasis: self.biochemistry.homeostasis,
            body_sleeping: self.biochemistry.body.sleeping,
            seal: self.sleep_seal(),
        })
    }
    pub fn authoritative_admission_at(&self, world_tick: Tick) -> ContractResult<WorldOrganismAdmissionSnapshot> {
        self.validate_contract()?;
        bail_if!(!self.lifecycle.is_alive() || self.biochemistry.tick != world_tick, NonMonotonicTick);
        Ok(WorldOrganismAdmissionSnapshot {
            organism_id: self.organism_id,
            world_entity_id: self.world_entity_id,
            genome: (*self.genome).clone(),
            phenotype: (*self.phenotype).clone(),
            biochemistry: self.biochemistry,
            age: self.age_at(world_tick)?,
        })
    }
    pub fn new(
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
        genome: CreatureGenome,
        phenotype: CreaturePhenotype,
        biochemistry: BiochemistryState,
        birth_tick: Tick,
    ) -> Result<Self, OrganismRegistryError> {
        let embodiment = EmbodimentState::from_phenotype(world_entity_id, biochemistry.tick, &phenotype)?;
        let genetics_digest = genetics_development_digest(&genome, &phenotype)?;
        let brain_digest = initial_brain_digest(organism_id, &phenotype)?;
        let bio_digest = body_biochemistry_digest(&biochemistry)?;
        biochemistry.validate_against(&phenotype)?;
        let emb_digest = embodiment_digest(&embodiment)?;
        let mk_ref = |schema_version: u16, content_digest: [u64; 4]| SubsystemStateRef {
            organism_id,
            schema_version,
            revision: 1,
            causal_tick: biochemistry.tick,
            content_digest,
        };
        let (brain_schema, emb_schema) = (phenotype.brain_genome.schema_version, embodiment.schema_version());
        let record = Self {
            organism_id,
            world_entity_id,
            genome: Arc::new(genome),
            phenotype: Arc::new(phenotype),
            birth_appearance: None,
            pregnancy: None,
            genetic_validation: GeneticValidationCache {
                genetics: OnceLock::new(),
                biochemistry: OnceLock::from((biochemistry, bio_digest)),
                embodiment: OnceLock::from((embodiment.clone(), emb_digest)),
            },
            biochemistry,
            state_graph: OrganismSubsystemStateGraph {
                organism_id,
                transaction_revision: 1,
                genetics_development: mk_ref(SchemaVersions::CURRENT.genome.raw(), genetics_digest),
                body_biochemistry: mk_ref(SchemaVersions::CURRENT.chemistry.raw(), bio_digest),
                brain: mk_ref(brain_schema, brain_digest),
                memory: mk_ref(1, initial_memory_digest(organism_id)),
                embodiment: mk_ref(emb_schema, emb_digest),
                lifecycle_persistence: mk_ref(
                    SchemaVersions::CURRENT.save.raw(),
                    lifecycle_persistence_digest(
                        organism_id,
                        world_entity_id,
                        birth_tick,
                        OrganismLifecycle::Alive,
                        SleepPhase::Awake,
                        biochemistry.tick,
                        0,
                        0,
                        &OrganismArchiveIdentity::default(),
                        None,
                    ),
                ),
            },
            embodiment,
            birth_tick,
            lifecycle: OrganismLifecycle::Alive,
            sleep_phase: SleepPhase::Awake,
            sleep_phase_tick: biochemistry.tick,
            sleep_cycle_id: 0,
            sleep_work_units: 0,
            archive: OrganismArchiveIdentity::default(),
            cognitive_work: CognitiveWorkReceipt::zero(),
            cognitive_energy_debit: 0.0,
        };
        record.validate_contract()?;
        Ok(record)
    }
    pub fn newborn(
        organism_id: OrganismId,
        world_entity_id: WorldEntityId,
        genome: CreatureGenome,
        phenotype: CreaturePhenotype,
        birth_tick: Tick,
    ) -> Result<Self, OrganismRegistryError> {
        let bio = BiochemistryState::new_with_age(&phenotype, birth_tick, Tick(0))?;
        Self::new(organism_id, world_entity_id, genome, phenotype, bio, birth_tick)
    }
    fn current_lifecycle_digest(&self) -> [u64; 4] {
        lifecycle_persistence_digest(
            self.organism_id,
            self.world_entity_id,
            self.birth_tick,
            self.lifecycle,
            self.sleep_phase,
            self.sleep_phase_tick,
            self.sleep_cycle_id,
            self.sleep_work_units,
            &self.archive,
            self.pregnancy(),
        )
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        if let Some(child) = self.pregnancy() {
            child.father.validate()?;
            bail_if!(
                !self.lifecycle.is_alive()
                    || self.birth_appearance.map(|a| a.sex()) != Some(crate::AppearanceSex::Female)
                    || !self.biochemistry.development.puberty_reached
                    || child.father == self.organism_id
                    || child.conceived_at < self.birth_tick
                    || child.conceived_at > self.biochemistry.tick
                    || child.due_at.raw().checked_sub(child.conceived_at.raw()) != Some(GESTATION_TICKS)
                    || child.genome.parent_genome_ids.first() != Some(&self.genome.id)
                    || !(0.0..=1.0).contains(&child.provision),
                InvalidId,
            );
            if self.genetic_validation.genetics.get().is_none() {
                child.genome.validate_contract()?;
                child.appearance.validate()?;
            }
        }
        let genetics_digest = match self.genetic_validation.genetics.get() {
            Some(&d) => d,
            None => genetics_development_digest(&self.genome, &self.phenotype)?,
        };
        let cached_bio =
            self.genetic_validation.biochemistry.get().filter(|(s, _)| biochemistry_exact_eq(s, &self.biochemistry));
        let bio_digest = match cached_bio {
            Some(&(_, d)) => d,
            None => {
                let binary = body_biochemistry_digest(&self.biochemistry)?;
                let stored = self.state_graph.body_biochemistry.content_digest;
                if stored == binary || legacy_body_biochemistry_digest_v3(&self.biochemistry)? == stored {
                    stored
                } else {
                    binary
                }
            }
        };
        let emb_digest = match self.genetic_validation.embodiment.get() {
            Some((s, d)) if s == &self.embodiment => *d,
            _ => embodiment_digest(&self.embodiment)?,
        };
        self.organism_id.validate()?;
        self.world_entity_id.validate()?;
        self.state_graph.validate_contract()?;
        self.embodiment.validate_contract()?;
        bail_if!(
            self.state_graph.organism_id != self.organism_id
                || self.embodiment.entity_id() != self.world_entity_id
                || self.state_graph.body_biochemistry.causal_tick != self.biochemistry.tick
                || self.state_graph.embodiment.revision != self.embodiment.revision()
                || self.state_graph.embodiment.causal_tick != self.embodiment.source_tick()
                || self.state_graph.body_biochemistry.content_digest != bio_digest
                || self.state_graph.embodiment.content_digest != emb_digest
                || self.state_graph.genetics_development.content_digest != genetics_digest
                || self.state_graph.lifecycle_persistence.content_digest != self.current_lifecycle_digest(),
            ContractError::BrainOwnershipMismatch,
        );
        if self.genetic_validation.genetics.get().is_none() {
            bail_if!(!self.phenotype.matches_genome(&self.genome)?, ContractError::PhenotypeGenomeMismatch);
            let _ = self.genetic_validation.genetics.set(genetics_digest);
        }
        bail_if!(
            self.phenotype.source_genome_id != self.genome.id
                || self.phenotype.lineage_id != self.genome.lineage_id
                || self.biochemistry.source_genome_id != self.genome.id,
            InvalidId,
        );
        if cached_bio.is_none() {
            self.biochemistry.validate_against(&self.phenotype)?;
            let _ = self.genetic_validation.biochemistry.set((self.biochemistry, bio_digest));
        }
        if self.genetic_validation.embodiment.get().is_none() {
            let _ = self.genetic_validation.embodiment.set((self.embodiment.clone(), emb_digest));
        }
        self.cognitive_work.validate_contract()?;
        bail_if!(
            !self.cognitive_energy_debit.is_finite() || self.cognitive_energy_debit < 0.0,
            ContractError::ScalarOutOfRange
        );
        bail_if!(
            self.biochemistry.development.age_ticks != self.age_at(self.biochemistry.tick)?
                || self.birth_tick.raw() > self.biochemistry.tick.raw()
                || self.sleep_phase_tick.raw() > self.biochemistry.tick.raw(),
            NonMonotonicTick,
        );
        match self.lifecycle {
            OrganismLifecycle::Alive if self.archive.life_manifest_digest.is_some() => {
                return Err(InvalidId);
            }
            OrganismLifecycle::Dead { death_tick }
                if death_tick.raw() < self.birth_tick.raw() || death_tick.raw() < self.biochemistry.tick.raw() =>
            {
                return Err(NonMonotonicTick);
            }
            _ => {}
        }
        self.archive.validate_contract()
    }
    pub(crate) fn fill_birth_reserves(&mut self) -> Result<(), OrganismRegistryError> {
        bail_if!(
            self.biochemistry.development.age_ticks != Tick::ZERO,
            OrganismRegistryError::InvalidRecord(InvalidId)
        );
        self.biochemistry.body.set_energy(1.0).map_err(OrganismRegistryError::InvalidRecord)?;
        self.advance_body_state_ref()?;
        self.validate_contract().map_err(OrganismRegistryError::InvalidRecord)
    }
    pub fn age_at(&self, current_tick: Tick) -> ContractResult<Tick> {
        Tick::validate_monotonic(self.birth_tick, current_tick)?;
        Ok(Tick(current_tick.raw() - self.birth_tick.raw()))
    }
    fn requested_cognitive_debit(
        &self,
        receipt: &CognitiveWorkReceipt,
        policy: CognitiveWorkCostPolicy,
    ) -> ContractResult<f32> {
        Ok(policy.energy_debit(receipt)?
            * self.phenotype.body.metabolic_turnover
            * (alife_core::ContinuousLocus::midpoint_value(0.52, 0.60) - self.phenotype.chemistry.brain_atp_efficiency)
                .exp2())
    }
    fn with_biology_rollback<R>(
        &mut self,
        validate_before: bool,
        f: impl FnOnce(&mut Self) -> ContractResult<R>,
    ) -> Result<R, OrganismRegistryError> {
        bail_if!(!self.lifecycle.is_alive(), OrganismRegistryError::DeadOrganism(self.organism_id));
        if validate_before {
            self.validate_contract()?;
        }
        let orig = (self.biochemistry, self.state_graph.clone(), self.cognitive_work, self.cognitive_energy_debit);
        match f(self) {
            Ok(v) => Ok(v),
            Err(error) => {
                (self.biochemistry, self.state_graph, self.cognitive_work, self.cognitive_energy_debit) = orig;
                self.genetic_validation.biochemistry = OnceLock::new();
                Err(error.into())
            }
        }
    }
    fn bump_body_ref(&mut self, rev_delta: u64, digest: Option<[u64; 4]>) -> ContractResult<()> {
        self.state_graph.transaction_revision =
            self.state_graph.transaction_revision.checked_add(rev_delta).ok_or(InvalidId)?;
        let state = &mut self.state_graph.body_biochemistry;
        state.revision = state.revision.checked_add(rev_delta).ok_or(InvalidId)?;
        state.causal_tick = self.biochemistry.tick;
        if let Some(d) = digest {
            state.content_digest = d;
            self.biochemistry.validate_against(&self.phenotype)?;
            self.genetic_validation.biochemistry = OnceLock::from((self.biochemistry, d));
        }
        Ok(())
    }
    fn advance_body_state_ref(&mut self) -> ContractResult<()> {
        let d = body_biochemistry_digest(&self.biochemistry)?;
        self.bump_body_ref(1, Some(d))
    }
    fn advance_lifecycle_persistence_ref(&mut self) -> ContractResult<()> {
        let d = self.current_lifecycle_digest();
        self.state_graph.transaction_revision =
            self.state_graph.transaction_revision.checked_add(1).ok_or(InvalidId)?;
        let state = &mut self.state_graph.lifecycle_persistence;
        state.revision = state.revision.checked_add(1).ok_or(InvalidId)?;
        state.causal_tick = self.biochemistry.tick;
        state.content_digest = d;
        Ok(())
    }
    pub fn account_cognitive_work(
        &mut self,
        receipt: CognitiveWorkReceipt,
        policy: CognitiveWorkCostPolicy,
    ) -> Result<f32, OrganismRegistryError> {
        self.with_biology_rollback(true, |this| {
            receipt.validate_contract()?;
            let debit =
                this.biochemistry.body.debit_energy_pro_rata(this.requested_cognitive_debit(&receipt, policy)?)?;
            this.advance_body_state_ref()?;
            this.cognitive_work = receipt;
            this.cognitive_energy_debit = debit;
            this.validate_contract()?;
            Ok(debit)
        })
    }
    pub fn advance_biology(&mut self, next_tick: Tick, event: BodyEventDelta) -> Result<(), OrganismRegistryError> {
        self.with_biology_rollback(true, |this| {
            let age = this.age_at(next_tick)?;
            this.biochemistry = this.biochemistry.advance_with_age(next_tick, age, event, &this.phenotype)?;
            this.advance_body_state_ref()?;
            this.validate_contract()
        })
    }
    pub fn advance_biology_with_neural_emission(
        &mut self,
        next_tick: Tick,
        event: BodyEventDelta,
        neural: &NeuralEmissionFrame,
    ) -> Result<(), OrganismRegistryError> {
        self.with_biology_rollback(true, |this| {
            let age = this.age_at(next_tick)?;
            this.biochemistry =
                this.biochemistry.advance_with_neural_emission(next_tick, age, event, Some(neural), &this.phenotype)?;
            this.advance_body_state_ref()?;
            this.validate_contract()
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_biology_extended(
        &mut self,
        next_tick: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        thermal_balance: alife_core::ThermalBalanceCandidate,
        age_organs: bool,
        defer_digest: bool,
    ) -> Result<(), OrganismRegistryError> {
        self.with_biology_rollback(!defer_digest, |this| {
            let age = this.age_at(next_tick)?;
            let next = this.biochemistry.advance_with_organ_aging(
                next_tick,
                age,
                event,
                neural,
                &this.phenotype,
                thermal_balance,
                alife_core::AwakeRestEventV1::NONE,
                age_organs,
            )?;
            if defer_digest {
                next.validate_against(&this.phenotype)?;
                this.biochemistry = next;
                this.bump_body_ref(1, None)
            } else {
                this.biochemistry = next;
                this.advance_body_state_ref()?;
                this.validate_contract()
            }
        })
    }
    pub(crate) fn commit_cognitive_work_and_prediction_pulse(
        &mut self,
        receipt: CognitiveWorkReceipt,
        policy: CognitiveWorkCostPolicy,
        source_sequence_id: alife_core::ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> Result<f32, OrganismRegistryError> {
        self.with_biology_rollback(false, |this| {
            receipt.validate_contract()?;
            let debit =
                this.biochemistry.body.debit_energy_pro_rata(this.requested_cognitive_debit(&receipt, policy)?)?;
            this.biochemistry = this.biochemistry.with_prediction_residual_pulse(
                source_sequence_id,
                graph_epoch,
                activity,
                confidence,
            )?;
            this.cognitive_work = receipt;
            this.cognitive_energy_debit = debit;
            let d = body_biochemistry_digest(&this.biochemistry)?;
            this.bump_body_ref(2, Some(d))?;
            this.validate_contract()?;
            Ok(debit)
        })
    }
    pub(crate) fn commit_precomputed_cognitive_work_and_prediction_pulse(
        &mut self,
        receipt: CognitiveWorkReceipt,
        applied_debit: f32,
        biochemistry: BiochemistryState,
        content_digest: [u64; 4],
    ) -> Result<(), OrganismRegistryError> {
        bail_if!(!self.lifecycle.is_alive(), OrganismRegistryError::DeadOrganism(self.organism_id));
        receipt.validate_contract()?;
        bail_if!(
            !applied_debit.is_finite() || applied_debit < 0.0,
            OrganismRegistryError::InvalidRecord(ContractError::ScalarOutOfRange)
        );
        bail_if!(
            biochemistry.tick != self.biochemistry.tick
                || biochemistry.source_genome_id != self.biochemistry.source_genome_id,
            OrganismRegistryError::InvalidRecord(ContractError::InvalidDecisionEvidence),
        );
        #[cfg(debug_assertions)]
        bail_if!(
            body_biochemistry_digest(&biochemistry)? != content_digest,
            OrganismRegistryError::InvalidRecord(ContractError::BrainOwnershipMismatch)
        );
        self.with_biology_rollback(false, |this| {
            biochemistry.validate_against(&this.phenotype)?;
            this.biochemistry = biochemistry;
            this.cognitive_work = receipt;
            this.cognitive_energy_debit = applied_debit;
            this.bump_body_ref(2, Some(content_digest))?;
            this.validate_contract()
        })
    }
    pub fn stage_prediction_residual_pulse(
        &mut self,
        source_sequence_id: alife_core::ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> Result<(), OrganismRegistryError> {
        self.with_biology_rollback(true, |this| {
            this.biochemistry = this.biochemistry.with_prediction_residual_pulse(
                source_sequence_id,
                graph_epoch,
                activity,
                confidence,
            )?;
            this.advance_body_state_ref()?;
            this.validate_contract()
        })
    }
    pub fn seal_cognitive_subsystems(
        &mut self,
        tick: Tick,
        brain_digest: [u64; 4],
        memory_digest: [u64; 4],
    ) -> ContractResult<()> {
        self.validate_contract()?;
        bail_if!(
            tick != self.biochemistry.tick || brain_digest == [0; 4] || memory_digest == [0; 4],
            ContractError::BrainOwnershipMismatch
        );
        let orig = self.state_graph.clone();
        let res = (|| {
            self.state_graph.transaction_revision =
                self.state_graph.transaction_revision.checked_add(1).ok_or(InvalidId)?;
            for (sub, d) in [(&mut self.state_graph.brain, brain_digest), (&mut self.state_graph.memory, memory_digest)]
            {
                sub.revision = sub.revision.checked_add(1).ok_or(InvalidId)?;
                sub.causal_tick = tick;
                sub.content_digest = d;
            }
            self.validate_contract()
        })();
        if res.is_err() {
            self.state_graph = orig;
        }
        res
    }
    pub fn advance_biology_once(&mut self, next_tick: Tick, event: BodyEventDelta) -> ContractResult<bool> {
        self.validate_contract()?;
        bail_if!(!self.lifecycle.is_alive(), InvalidId);
        if self.biochemistry.tick == next_tick {
            return Ok(false);
        }
        self.advance_biology(next_tick, event).map(|_| true).map_err(map_organism_error)
    }
    pub fn seal_sleep_phase(
        &mut self,
        phase: SleepPhase,
        cycle_id: u64,
        tick: Tick,
        work_units: u64,
    ) -> ContractResult<()> {
        self.validate_contract()?;
        bail_if!(
            !self.lifecycle.is_alive()
                || tick != self.biochemistry.tick
                || tick.raw() < self.sleep_phase_tick.raw()
                || (phase != SleepPhase::Awake && cycle_id == 0)
                || cycle_id < self.sleep_cycle_id,
            NonMonotonicTick,
        );
        let orig = (
            self.sleep_phase,
            self.sleep_phase_tick,
            self.sleep_cycle_id,
            self.sleep_work_units,
            self.state_graph.clone(),
        );
        self.sleep_phase = phase;
        self.sleep_phase_tick = tick;
        self.sleep_cycle_id = cycle_id;
        self.sleep_work_units = self.sleep_work_units.saturating_add(work_units);
        let res = self.advance_lifecycle_persistence_ref().and_then(|_| self.validate_contract());
        if res.is_err() {
            (self.sleep_phase, self.sleep_phase_tick, self.sleep_cycle_id, self.sleep_work_units, self.state_graph) =
                orig;
        }
        res
    }
    pub fn mark_dead(&mut self, death_tick: Tick) -> Result<(), OrganismRegistryError> {
        self.validate_contract()?;
        bail_if!(!self.lifecycle.is_alive(), OrganismRegistryError::AlreadyDead(self.organism_id));
        bail_if!(
            death_tick.raw() < self.birth_tick.raw() || death_tick.raw() < self.biochemistry.tick.raw(),
            OrganismRegistryError::InvalidDeathTick(self.organism_id)
        );
        let orig = (self.lifecycle, self.state_graph.clone(), self.pregnancy.take());
        self.lifecycle = OrganismLifecycle::Dead { death_tick };
        if let Err(error) = self.advance_lifecycle_persistence_ref().and_then(|_| self.validate_contract()) {
            (self.lifecycle, self.state_graph, self.pregnancy) = orig;
            return Err(error.into());
        }
        Ok(())
    }
    fn commit_archive_digest(
        &mut self,
        digest: Blake3Digest,
        set: impl FnOnce(&mut OrganismArchiveIdentity, Blake3Digest),
    ) -> Result<(), OrganismRegistryError> {
        let orig = (self.archive, self.state_graph.clone());
        set(&mut self.archive, digest);
        if let Err(error) = self.advance_lifecycle_persistence_ref().and_then(|_| self.validate_contract()) {
            (self.archive, self.state_graph) = orig;
            return Err(error.into());
        }
        Ok(())
    }
    pub fn link_birth_manifest(&mut self, digest: Blake3Digest) -> Result<(), OrganismRegistryError> {
        self.validate_contract()?;
        bail_if!(digest.bytes().iter().all(|&b| b == 0), OrganismRegistryError::InvalidRecord(InvalidId));
        if let Some(existing) = self.archive.birth_manifest_digest {
            bail_if!(existing != digest, OrganismRegistryError::BirthManifestAlreadyLinked(self.organism_id));
            return Ok(());
        }
        self.commit_archive_digest(digest, |a, d| a.birth_manifest_digest = Some(d))
    }
    pub fn link_life_manifest(&mut self, digest: Blake3Digest) -> Result<(), OrganismRegistryError> {
        self.validate_contract()?;
        bail_if!(digest.bytes().iter().all(|&b| b == 0), OrganismRegistryError::InvalidRecord(InvalidId));
        if let Some(existing) = self.archive.life_manifest_digest {
            bail_if!(existing != digest, OrganismRegistryError::LifeManifestAlreadyLinked(self.organism_id));
            return Ok(());
        }
        bail_if!(
            self.archive.birth_manifest_digest.is_none(),
            OrganismRegistryError::LifeManifestRequiresBirth(self.organism_id)
        );
        bail_if!(self.lifecycle.is_alive(), OrganismRegistryError::LifeManifestRequiresDead(self.organism_id));
        self.commit_archive_digest(digest, |a, d| a.life_manifest_digest = Some(d))
    }
}

fn map_organism_error(error: OrganismRegistryError) -> ContractError {
    match error {
        OrganismRegistryError::InvalidRecord(error) => error,
        _ => InvalidId,
    }
}

impl Validate for WorldOrganismRecord {
    fn validate_contract(&self) -> ContractResult<()> {
        WorldOrganismRecord::validate_contract(self)
    }
}

#[derive(Debug, Clone, Default)]
pub struct WorldOrganismRegistry {
    records_by_organism: HashMap<u64, RegisteredRecord>,
    organism_by_world_entity: HashMap<u64, OrganismId>,
}

macro_rules! fwd_record {
    ($($vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty;)*) => {
        $(
            #[allow(clippy::too_many_arguments)]
            $vis fn $name(&mut self, id: OrganismId $(, $arg: $ty)*) -> $ret {
                self.entry_mut(id)?.$name($($arg),*)
            }
        )*
    };
}

impl WorldOrganismRegistry {
    fn entry_mut(&mut self, id: OrganismId) -> Result<&mut RegisteredRecord, OrganismRegistryError> {
        self.records_by_organism.get_mut(&id.raw()).ok_or(OrganismRegistryError::UnknownOrganism(id))
    }
    pub(crate) fn from_exact_records<I: IntoIterator<Item = WorldOrganismRecord>>(
        records: I,
    ) -> Result<Self, OrganismRegistryError> {
        let mut registry = Self::default();
        for record in records {
            registry.insert(record)?;
        }
        registry.validate_contract()?;
        Ok(registry)
    }
    pub fn insert(&mut self, record: WorldOrganismRecord) -> Result<(), OrganismRegistryError> {
        record.validate_contract()?;
        let (oid, wid) = (record.organism_id, record.world_entity_id);
        bail_if!(self.records_by_organism.contains_key(&oid.raw()), OrganismRegistryError::DuplicateOrganism(oid));
        bail_if!(
            self.organism_by_world_entity.contains_key(&wid.raw()),
            OrganismRegistryError::DuplicateWorldEntity(wid)
        );
        self.records_by_organism.insert(oid.raw(), RegisteredRecord::new(record));
        self.organism_by_world_entity.insert(wid.raw(), oid);
        Ok(())
    }
    pub(crate) fn replace_existing_validated(
        &mut self,
        replacement: WorldOrganismRecord,
    ) -> Result<(), OrganismRegistryError> {
        let (oid, wid) = (replacement.organism_id, replacement.world_entity_id);
        let current = self.records_by_organism.get(&oid.raw()).ok_or(OrganismRegistryError::UnknownOrganism(oid))?;
        bail_if!(
            current.world_entity_id != wid || self.organism_by_world_entity.get(&wid.raw()) != Some(&oid),
            OrganismRegistryError::IndexMismatch
        );
        self.records_by_organism.insert(oid.raw(), RegisteredRecord::new(replacement));
        Ok(())
    }
    pub(crate) fn seal_cognitive_subsystems(
        &mut self,
        organism_id: OrganismId,
        tick: Tick,
        brain_digest: [u64; 4],
        memory_digest: [u64; 4],
    ) -> ContractResult<WorldEntityId> {
        let record = self.records_by_organism.get_mut(&organism_id.raw()).ok_or(InvalidId)?;
        let wid = record.world_entity_id;
        record.seal_cognitive_subsystems(tick, brain_digest, memory_digest)?;
        Ok(wid)
    }
    pub fn get(&self, organism_id: OrganismId) -> Option<&WorldOrganismRecord> {
        self.records_by_organism.get(&organism_id.raw()).map(|r| &**r)
    }
    /// Mutate an organism record in place, clearing its cached validation proof.
    pub fn get_mut(&mut self, organism_id: OrganismId) -> Option<&mut WorldOrganismRecord> {
        self.records_by_organism.get_mut(&organism_id.raw()).map(|r| &mut **r)
    }
    pub fn get_by_world_entity_id(&self, world_entity_id: WorldEntityId) -> Option<&WorldOrganismRecord> {
        self.organism_by_world_entity.get(&world_entity_id.raw()).and_then(|id| self.get(*id))
    }
    pub fn iter(&self) -> impl Iterator<Item = &WorldOrganismRecord> {
        self.records_by_organism.values().map(|r| &**r)
    }
    pub fn len(&self) -> usize {
        self.records_by_organism.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records_by_organism.is_empty()
    }
    pub fn with_biology_mut<R>(
        &mut self,
        organism_id: OrganismId,
        mutate: impl FnOnce(&mut BiochemistryState) -> Result<R, OrganismRegistryError>,
    ) -> Result<R, OrganismRegistryError> {
        let record = self.entry_mut(organism_id)?;
        bail_if!(!record.lifecycle.is_alive(), OrganismRegistryError::DeadOrganism(organism_id));
        record.validate_contract()?;
        let orig = (record.biochemistry, record.state_graph.clone());
        let rollback = |r: &mut RegisteredRecord, (bio, graph)| {
            r.biochemistry = bio;
            r.genetic_validation.biochemistry = OnceLock::new();
            r.state_graph = graph;
        };
        let value = match mutate(&mut record.biochemistry) {
            Ok(v) => v,
            Err(error) => {
                rollback(record, orig);
                return Err(error);
            }
        };
        if record.biochemistry.tick.raw() < orig.0.tick.raw() {
            rollback(record, orig);
            return Err(OrganismRegistryError::InvalidRecord(NonMonotonicTick));
        }
        if let Err(error) = record.advance_body_state_ref().and_then(|_| record.validate_contract()) {
            rollback(record, orig);
            return Err(error.into());
        }
        Ok(value)
    }
    fwd_record!(
        pub fn advance_biology(tick: Tick, event: BodyEventDelta) -> Result<(), OrganismRegistryError>;
        pub fn advance_biology_with_neural_emission(
            tick: Tick,
            event: BodyEventDelta,
            neural: &NeuralEmissionFrame,
        ) -> Result<(), OrganismRegistryError>;
        pub(crate) fn advance_biology_extended(
            tick: Tick,
            event: BodyEventDelta,
            neural: Option<&NeuralEmissionFrame>,
            thermal: alife_core::ThermalBalanceCandidate,
            age_organs: bool,
            defer_digest: bool,
        ) -> Result<(), OrganismRegistryError>;
        pub(crate) fn commit_cognitive_work_and_prediction_pulse(
            receipt: CognitiveWorkReceipt,
            policy: CognitiveWorkCostPolicy,
            seq: alife_core::ExperienceSequenceId,
            epoch: u64,
            activity: f32,
            confidence: f32,
        ) -> Result<f32, OrganismRegistryError>;
        pub(crate) fn commit_precomputed_cognitive_work_and_prediction_pulse(
            receipt: CognitiveWorkReceipt,
            applied_debit: f32,
            biochemistry: BiochemistryState,
            content_digest: [u64; 4],
        ) -> Result<(), OrganismRegistryError>;
        pub fn account_cognitive_work(
            receipt: CognitiveWorkReceipt,
            policy: CognitiveWorkCostPolicy,
        ) -> Result<f32, OrganismRegistryError>;
        pub fn mark_dead(death_tick: Tick) -> Result<(), OrganismRegistryError>;
        pub fn link_birth_manifest(digest: Blake3Digest) -> Result<(), OrganismRegistryError>;
        pub fn link_life_manifest(digest: Blake3Digest) -> Result<(), OrganismRegistryError>;
    );
    pub fn remove_dead(&mut self, organism_id: OrganismId) -> Result<WorldOrganismRecord, OrganismRegistryError> {
        let record = self
            .records_by_organism
            .get(&organism_id.raw())
            .cloned()
            .ok_or(OrganismRegistryError::UnknownOrganism(organism_id))?;
        record.validate_contract()?;
        bail_if!(record.lifecycle().is_alive(), OrganismRegistryError::LifeManifestRequiresDead(organism_id));
        bail_if!(
            record.archive().life_manifest_digest().is_none(),
            OrganismRegistryError::LifeManifestNotLinked(organism_id)
        );
        let wid = record.world_entity_id().raw();
        bail_if!(self.organism_by_world_entity.get(&wid) != Some(&organism_id), OrganismRegistryError::IndexMismatch);
        let removed_record = self
            .records_by_organism
            .remove(&organism_id.raw())
            .ok_or(OrganismRegistryError::UnknownOrganism(organism_id))?;
        let Some(removed_index) = self.organism_by_world_entity.remove(&wid) else {
            self.records_by_organism.insert(organism_id.raw(), removed_record);
            return Err(OrganismRegistryError::IndexMismatch);
        };
        if let Err(error) = self.validate_contract() {
            self.records_by_organism.insert(organism_id.raw(), removed_record);
            self.organism_by_world_entity.insert(wid, removed_index);
            return Err(error);
        }
        Ok(removed_record.into_inner())
    }
    pub(crate) fn write_canonical_signature(&self, digest: &mut CanonicalDigestBuilder) -> ContractResult<()> {
        self.validate_contract().map_err(map_organism_error)?;
        let mut records: Vec<_> = self.iter().collect();
        records.sort_unstable_by_key(|r| r.organism_id().raw());
        digest.write_u16(ORGANISM_REGISTRY_SIGNATURE_ENCODING_VERSION);
        digest.try_write_seq(&records, |d, record| {
            d.write_bytes(&serde_json::to_vec(record).map_err(|_| InvalidId)?);
            Ok(())
        })
    }
    pub fn validate_contract(&self) -> Result<(), OrganismRegistryError> {
        bail_if!(
            self.records_by_organism.len() != self.organism_by_world_entity.len(),
            OrganismRegistryError::IndexMismatch
        );
        for (&key, record) in &self.records_by_organism {
            record.validate_contract()?;
            bail_if!(
                key != record.organism_id().raw()
                    || self.organism_by_world_entity.get(&record.world_entity_id().raw())
                        != Some(&record.organism_id()),
                OrganismRegistryError::IndexMismatch
            );
        }
        for (&wid, &oid) in &self.organism_by_world_entity {
            bail_if!(
                self.records_by_organism.get(&oid.raw()).is_none_or(|r| r.world_entity_id().raw() != wid),
                OrganismRegistryError::IndexMismatch
            );
        }
        Ok(())
    }
}

use super::*;

use serde::{Deserialize, Deserializer, Serialize};
use std::cmp::Reverse;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MemoryBucketKey {
    pub(super) organism_id_raw: u64,
    pub(super) profile_id_raw: u16,
    pub(super) profile_schema_version: u16,
    pub(super) sensory_abi_version_raw: u16,
    pub(super) query_version_raw: u16,
    pub(super) tracked_object_id_raw: u64,
    pub(super) family_raw: u16,
    pub(super) other_action_id_raw: u32,
    pub(super) target_bins: [i8; CANDIDATE_FEATURE_COUNT],
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TargetMemoryBucketKey {
    pub(super) organism_id_raw: u64,
    pub(super) profile_id_raw: u16,
    pub(super) profile_schema_version: u16,
    pub(super) sensory_abi_version_raw: u16,
    pub(super) query_version_raw: u16,
    pub(super) tracked_object_id_raw: u64,
    pub(super) target_bins: [i8; CANDIDATE_FEATURE_COUNT],
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MemoryRecordIdentity {
    pub(super) organism_id_raw: u64,
    pub(super) profile_id_raw: u16,
    pub(super) profile_schema_version: u16,
    pub(super) sensory_abi_version_raw: u16,
    pub(super) query_version_raw: u16,
    pub(super) tracked_object_id_raw: u64,
    pub(super) family_raw: u16,
    pub(super) other_action_id_raw: u32,
    pub(super) exact_target_bins: [i8; CANDIDATE_FEATURE_COUNT],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct CandidateMemoryRecordV2 {
    pub(super) schema_version: u16,
    pub(super) memory_id: MemoryId,
    pub(super) organism_id_raw: u64,
    pub(super) source_sequence_id: ExperienceSequenceId,
    pub(super) first_tick: Tick,
    pub(super) last_tick: Tick,
    pub(super) profile_id_raw: u16,
    pub(super) profile_schema_version: u16,
    pub(super) sensory_abi_version_raw: u16,
    pub(super) query_version_raw: u16,
    pub(super) action_id_raw: u32,
    pub(super) action_kind_raw: u8,
    pub(super) family_raw: u16,
    pub(super) tracked_object_id_raw: u64,
    pub(super) query_features: Vec<f32>,
    pub(super) target_latent: [f32; MEMORY_LATENT_V1_COUNT],
    pub(super) family_value: [f32; MEMORY_VALUE_V1_COUNT],
    pub(super) confidence: f32,
    pub(super) salience_q16: u16,
    pub(super) observation_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) outcome_contact: Option<PhysicalContactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) joint_event: Option<joint_membership::CheckedJointEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) executed_actions_json: Option<executed_action::CheckedExecutionFacts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) predicted_drive_delta_bits: Option<Box<drive_memory::DriveBits>>,
}

impl CandidateMemoryRecordV2 {
    pub(super) fn same_outcome_scope(&self, other: &Self) -> bool {
        self.outcome_contact == other.outcome_contact
    }
    pub(super) fn consumption_supersedes_unknown(&self, older: &Self) -> bool {
        self.outcome_contact == Some(PhysicalContactKind::Consumed)
            && older.outcome_contact.is_none()
            && self.identity() == older.identity()
            && super::candidate_recall::family_similarity(&self.query_features, &older.query_features)
                >= super::MEMORY_MERGE_SIMILARITY
            && !super::candidate_recall::compatible_memory_consequences(self, older)
    }
    pub(super) fn outcome_scope_key(&self) -> u8 {
        match self.outcome_contact {
            None => 0,
            Some(PhysicalContactKind::None) => 1,
            Some(PhysicalContactKind::Touch) => 2,
            Some(PhysicalContactKind::Collision) => 3,
            Some(PhysicalContactKind::Blocked) => 4,
            Some(PhysicalContactKind::Consumed) => 5,
            Some(PhysicalContactKind::Moved) => 6,
        }
    }
    fn ingest_recall_priority(&self) -> u8 {
        if self.family_raw != u16::from(CandidateActionFamily::Ingest.raw()) || self.tracked_object_id_raw == 0 {
            return 0;
        }
        match self.outcome_contact {
            Some(PhysicalContactKind::Consumed) => 0,
            None => 1,
            Some(_) => 2,
        }
    }
    fn rank_key(&self) -> (Reverse<u16>, Reverse<u64>, Reverse<u64>, Reverse<u32>, u64) {
        (
            Reverse(self.salience_q16),
            Reverse(self.last_tick.raw()),
            Reverse(self.source_sequence_id.raw()),
            Reverse(self.observation_count),
            self.memory_id.raw(),
        )
    }
    pub(super) fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        let expected_schema =
            drive_memory::record_schema(self.joint_event.is_some(), self.predicted_drive_delta_bits.is_some())?;
        if let Some(raw) = self.predicted_drive_delta_bits.as_deref() {
            drive_memory::validate(raw)?;
        }
        if self.schema_version != expected_schema
            || self.organism_id_raw == 0
            || self.query_version_raw != crate::MemoryQueryVersion::StateActionTargetV2.raw()
            || self.query_features.len() != crate::MEMORY_QUERY_V2_FEATURE_COUNT
            || self
                .query_features
                .iter()
                .chain(self.target_latent.iter())
                .chain(self.family_value.iter())
                .any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v))
            || !self.confidence.is_finite()
            || !(0.0..=1.0).contains(&self.confidence)
            || self.observation_count == 0
            || self.first_tick.raw() > self.last_tick.raw()
            || (self.outcome_contact.is_some()
                && (self.tracked_object_id_raw == 0
                    || self.family_raw != u16::from(CandidateActionFamily::Ingest.raw())))
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        for fact in executed_action::cached(&self.executed_actions_json) {
            if fact.query.version().raw() != self.query_version_raw
                || fact.query.organism_id().raw() != self.organism_id_raw
                || fact.source_sequence_id.raw() > self.source_sequence_id.raw()
                || fact.query.tick().raw() < self.first_tick.raw()
                || fact.query.tick().raw() > self.last_tick.raw()
                || fact.query.profile().profile_id.raw() != self.profile_id_raw
                || fact.query.profile().profile_schema_version != self.profile_schema_version
                || fact.query.profile().sensory_abi_version != self.sensory_abi_version_raw
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        if let Some(event) = &self.joint_event {
            event.validate_owner(self)?;
        }
        self.memory_id.validate()?;
        self.source_sequence_id.validate()?;
        ActionId(self.action_id_raw).validate()?;
        let action_kind = ActionKind::try_from_raw(self.action_kind_raw)?;
        let family = CandidateActionFamily::try_from_raw(
            u8::try_from(self.family_raw).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?,
        )?;
        if !family.is_compatible_with(action_kind) {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        Ok(())
    }
    pub(super) fn identity(&self) -> MemoryRecordIdentity {
        MemoryRecordIdentity {
            organism_id_raw: self.organism_id_raw,
            profile_id_raw: self.profile_id_raw,
            profile_schema_version: self.profile_schema_version,
            sensory_abi_version_raw: self.sensory_abi_version_raw,
            query_version_raw: self.query_version_raw,
            tracked_object_id_raw: self.tracked_object_id_raw,
            family_raw: self.family_raw,
            other_action_id_raw: if self.family_raw == u16::from(CandidateActionFamily::Other.raw()) {
                self.action_id_raw
            } else {
                0
            },
            exact_target_bins: target_bins(&self.query_features),
        }
    }
    pub(super) fn family_key(&self) -> MemoryBucketKey {
        let id = self.identity();
        MemoryBucketKey {
            organism_id_raw: id.organism_id_raw,
            profile_id_raw: id.profile_id_raw,
            profile_schema_version: id.profile_schema_version,
            sensory_abi_version_raw: id.sensory_abi_version_raw,
            query_version_raw: id.query_version_raw,
            tracked_object_id_raw: id.tracked_object_id_raw,
            family_raw: id.family_raw,
            other_action_id_raw: id.other_action_id_raw,
            target_bins: id.exact_target_bins,
        }
    }
}

// Tracked namespaces use a nonzero object id. Category keys use zero and
// the observed cue bins. Exact queries are separate even when the id is zero.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RecallBucket {
    Exact(MemoryBucketKey, u8),
    Family(MemoryBucketKey),
    Target(TargetMemoryBucketKey),
}

impl RecallBucket {
    fn for_record(record: &CandidateMemoryRecordV2) -> impl Iterator<Item = Self> {
        let family = record.family_key();
        let target = TargetMemoryBucketKey {
            organism_id_raw: family.organism_id_raw,
            profile_id_raw: family.profile_id_raw,
            profile_schema_version: family.profile_schema_version,
            sensory_abi_version_raw: family.sensory_abi_version_raw,
            query_version_raw: family.query_version_raw,
            tracked_object_id_raw: family.tracked_object_id_raw,
            target_bins: family.target_bins,
        };
        let tracked = family.tracked_object_id_raw != 0;
        let cues = tracked && has_category_cues(&record.query_features);
        [
            tracked.then(|| Self::Family(family.namespace_key())),
            tracked.then(|| Self::Target(target.namespace_key())),
            cues.then(|| Self::Family(family.category_key(&record.query_features))),
            cues.then(|| Self::Target(target.category_key(&record.query_features))),
            Some(Self::Exact(family, record.outcome_scope_key())),
        ]
        .into_iter()
        .flatten()
    }

    fn prefers_consumption(&self) -> bool {
        matches!(self, Self::Family(k) if k.tracked_object_id_raw != 0)
    }
}

type RankedIds = smallvec::SmallVec<[MemoryId; 2]>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DigestCacheKey {
    capacity: usize,
    generation: u64,
    record_len: usize,
    next_memory_id: u64,
    merge_count: u64,
    eviction_count: u64,
}

#[derive(Debug, Default)]
pub(super) struct DigestCache(std::sync::OnceLock<(DigestCacheKey, [u64; 4])>);

impl Clone for DigestCache {
    fn clone(&self) -> Self {
        let next = std::sync::OnceLock::new();
        if let Some(&value) = self.0.get() {
            let _ = next.set(value);
        }
        Self(next)
    }
}

impl PartialEq for DigestCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl DigestCache {
    pub(super) fn clear(&mut self) {
        self.0 = std::sync::OnceLock::new();
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct CandidateMemoryStoreV2 {
    pub(super) generation: u64,
    pub(super) next_memory_id: u64,
    pub(super) merge_count: u64,
    pub(super) eviction_count: u64,
    pub(super) records: BTreeMap<u64, CandidateMemoryRecordV2>,
    // Derived alongside the existing indices. Admission of one experimental
    // format must never strand a bank containing the other at save time.
    #[serde(skip)]
    pub(super) joint_records: usize,
    #[serde(skip)]
    pub(super) drive_records: usize,
    #[serde(skip, default)]
    pub(super) digest_cache: DigestCache,
    #[serde(skip, default)]
    pub(super) joint_membership_index: Vec<(executed_action::ExecutionKey, u64, MemoryId)>,
    #[serde(skip, default)]
    pub(super) execution_index: Vec<(executed_action::ExecutionKey, u64, MemoryId)>,
    pub(super) last_sequence_by_organism: BTreeMap<u64, u64>,
    #[serde(skip, default)]
    pub(super) buckets: BTreeMap<RecallBucket, RankedIds>,
}

impl Default for CandidateMemoryStoreV2 {
    fn default() -> Self {
        Self {
            generation: 0,
            next_memory_id: 1,
            merge_count: 0,
            eviction_count: 0,
            records: BTreeMap::new(),
            joint_records: 0,
            drive_records: 0,
            digest_cache: DigestCache::default(),
            last_sequence_by_organism: BTreeMap::new(),
            joint_membership_index: Vec::new(),
            execution_index: Vec::new(),
            buckets: BTreeMap::new(),
        }
    }
}

impl<'de> Deserialize<'de> for CandidateMemoryStoreV2 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            generation: u64,
            next_memory_id: u64,
            merge_count: u64,
            eviction_count: u64,
            records: BTreeMap<u64, CandidateMemoryRecordV2>,
            last_sequence_by_organism: BTreeMap<u64, u64>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let highest_id = wire.records.keys().next_back().copied().unwrap_or(0);
        if wire.next_memory_id == 0
            || wire.next_memory_id <= highest_id
            || (wire.generation == 0 && !wire.records.is_empty())
            || wire.records.iter().any(|(raw_id, record)| *raw_id != record.memory_id.raw())
            || wire.last_sequence_by_organism.iter().any(|(organism, sequence)| *organism == 0 || *sequence == 0)
        {
            return Err(D::Error::custom("invalid candidate memory store identity"));
        }
        for record in wire.records.values() {
            record.validate_contract().map_err(D::Error::custom)?;
            let last_sequence = wire
                .last_sequence_by_organism
                .get(&record.organism_id_raw)
                .copied()
                .ok_or_else(|| D::Error::custom("candidate memory sequence guard missing"))?;
            if record.source_sequence_id.raw() > last_sequence {
                return Err(D::Error::custom("candidate memory sequence guard predates record"));
            }
        }
        let mut store = Self {
            generation: wire.generation,
            next_memory_id: wire.next_memory_id,
            merge_count: wire.merge_count,
            eviction_count: wire.eviction_count,
            records: wire.records,
            joint_records: 0,
            drive_records: 0,
            digest_cache: DigestCache::default(),
            last_sequence_by_organism: wire.last_sequence_by_organism,
            joint_membership_index: Vec::new(),
            execution_index: Vec::new(),
            buckets: BTreeMap::new(),
        };
        store.rebuild_indices();
        drive_memory::record_schema(store.joint_records != 0, store.drive_records != 0).map_err(D::Error::custom)?;
        Ok(store)
    }
}

impl CandidateMemoryStoreV2 {
    pub(super) fn validate_for_capacity(&self, capacity: usize) -> Result<(), ScaffoldContractError> {
        let highest_id = self.records.keys().next_back().copied().unwrap_or(0);
        if capacity == 0
            || capacity > MEMORY_BANK_MAX_CAPACITY
            || self.records.len() > capacity
            || self.next_memory_id == 0
            || self.next_memory_id <= highest_id
            || (self.generation == 0 && !self.records.is_empty())
            || self.records.iter().any(|(raw_id, record)| *raw_id != record.memory_id.raw())
            || self.last_sequence_by_organism.iter().any(|(organism, sequence)| *organism == 0 || *sequence == 0)
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let mut joint_events = std::collections::BTreeSet::new();
        for record in self.records.values() {
            record.validate_contract()?;
            if let Some(event) = &record.joint_event {
                if !joint_events.insert((record.organism_id_raw, event.sequence())) {
                    return Err(ScaffoldContractError::InvalidMemoryQuery);
                }
            }
            let last_sequence = self
                .last_sequence_by_organism
                .get(&record.organism_id_raw)
                .copied()
                .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
            if record.source_sequence_id.raw() > last_sequence {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        Ok(())
    }
    pub(super) fn invalidate_digest_cache(&mut self) {
        self.digest_cache.clear();
    }
    pub(super) fn digest_cached(&self, capacity: usize) -> Result<[u64; 4], ScaffoldContractError> {
        let key = DigestCacheKey {
            capacity,
            generation: self.generation,
            record_len: self.records.len(),
            next_memory_id: self.next_memory_id,
            merge_count: self.merge_count,
            eviction_count: self.eviction_count,
        };
        if let Some(&(cached_key, digest)) = self.digest_cache.0.get() {
            if cached_key == key {
                return Ok(digest);
            }
        }
        let digest = self.digest(capacity)?;
        let _ = self.digest_cache.0.set((key, digest));
        Ok(digest)
    }
    pub(super) fn digest(&self, capacity: usize) -> Result<[u64; 4], ScaffoldContractError> {
        self.validate_for_capacity(capacity)?;
        let mut digest = CanonicalDigestBuilder::new(CANDIDATE_MEMORY_BANK_DOMAIN);
        digest.write_u16(MEMORY_RECALL_SCHEMA_VERSION);
        digest.write_u64(capacity as u64);
        digest.write_u64(self.generation);
        digest.write_u64(self.next_memory_id);
        digest.write_u64(self.merge_count);
        digest.write_u64(self.eviction_count);
        digest.write_sequence_len(self.records.len());
        for (raw_id, record) in &self.records {
            digest.write_u64(*raw_id);
            digest.write_u16(record.schema_version);
            digest.write_u64(record.memory_id.raw());
            digest.write_u64(record.organism_id_raw);
            digest.write_u64(record.source_sequence_id.raw());
            digest.write_u64(record.first_tick.raw());
            digest.write_u64(record.last_tick.raw());
            digest.write_u16(record.profile_id_raw);
            digest.write_u16(record.profile_schema_version);
            digest.write_u16(record.sensory_abi_version_raw);
            digest.write_u16(record.query_version_raw);
            digest.write_u32(record.action_id_raw);
            digest.write_u8(record.action_kind_raw);
            digest.write_u16(record.family_raw);
            digest.write_u64(record.tracked_object_id_raw);
            digest.write_sequence_len(record.query_features.len());
            for value in &record.query_features {
                digest.write_f32(*value)?;
            }
            digest.write_sequence_len(record.target_latent.len());
            for value in record.target_latent {
                digest.write_f32(value)?;
            }
            digest.write_sequence_len(record.family_value.len());
            for value in record.family_value {
                digest.write_f32(value)?;
            }
            digest.write_f32(record.confidence)?;
            digest.write_u16(record.salience_q16);
            digest.write_u32(record.observation_count);
            write_outcome_provenance(&mut digest, record.outcome_contact);
            executed_action::write_cached_digest(&mut digest, &record.executed_actions_json);
            joint_membership::digest(&mut digest, &record.joint_event);
            drive_memory::write_digest(&mut digest, record.predicted_drive_delta_bits.as_deref())?;
        }
        digest.write_sequence_len(self.last_sequence_by_organism.len());
        for (organism, sequence) in &self.last_sequence_by_organism {
            digest.write_u64(*organism);
            digest.write_u64(*sequence);
        }
        Ok(digest.finish256())
    }
    pub(super) fn insert_record_into_indices(&mut self, memory_id: MemoryId) -> u64 {
        let record = self.records.get(&memory_id.raw()).expect("validated candidate memory record exists");
        self.joint_records += usize::from(record.joint_event.is_some());
        self.drive_records += usize::from(record.predicted_drive_delta_bits.is_some());
        executed_action::index_insert(&mut self.execution_index, record);
        let joint_work = joint_membership::index_insert(&mut self.joint_membership_index, record);
        for key in RecallBucket::for_record(record) {
            let prefer = key.prefers_consumption();
            let rank =
                |r: &CandidateMemoryRecordV2| (if prefer { r.ingest_recall_priority() } else { 0 }, r.rank_key());
            let ids = self.buckets.entry(key).or_default();
            if let Err(i) = ids.binary_search_by_key(&rank(record), |id| rank(&self.records[&id.raw()])) {
                ids.insert(i, memory_id);
            }
        }
        joint_work
    }

    pub(super) fn remove_record_from_indices(&mut self, record: &CandidateMemoryRecordV2) -> u64 {
        self.joint_records -= usize::from(record.joint_event.is_some());
        self.drive_records -= usize::from(record.predicted_drive_delta_bits.is_some());
        executed_action::index_remove(&mut self.execution_index, record);
        let joint_work = joint_membership::index_remove(&mut self.joint_membership_index, record);
        for key in RecallBucket::for_record(record) {
            if let std::collections::btree_map::Entry::Occupied(mut bucket) = self.buckets.entry(key) {
                bucket.get_mut().retain(|id| *id != record.memory_id);
                if bucket.get().is_empty() {
                    bucket.remove();
                }
            }
        }
        joint_work
    }

    pub(super) fn rebuild_indices(&mut self) {
        self.execution_index.clear();
        self.joint_membership_index.clear();
        self.buckets.clear();
        self.joint_records = 0;
        self.drive_records = 0;
        for record in self.records.values() {
            self.joint_records += usize::from(record.joint_event.is_some());
            self.drive_records += usize::from(record.predicted_drive_delta_bits.is_some());
            executed_action::index_insert(&mut self.execution_index, record);
            joint_membership::index_insert(&mut self.joint_membership_index, record);
            for key in RecallBucket::for_record(record) {
                self.buckets.entry(key).or_default().push(record.memory_id);
            }
        }
        for (key, ids) in &mut self.buckets {
            let prefer = key.prefers_consumption();
            ids.sort_unstable_by_key(|id| {
                let r = &self.records[&id.raw()];
                (if prefer { r.ingest_recall_priority() } else { 0 }, r.rank_key())
            });
        }
    }

    pub(super) fn lookup(&self, key: RecallBucket) -> &[MemoryId] {
        self.buckets.get(&key).map_or(&[], RankedIds::as_slice)
    }
    pub(super) fn family_exact_ids(&self, key: &MemoryBucketKey, scope: u8) -> impl Iterator<Item = MemoryId> + '_ {
        self.lookup(RecallBucket::Exact(key.clone(), scope)).iter().copied()
    }
    pub(super) fn has_family_exact(&self, key: &MemoryBucketKey, scope: u8) -> bool {
        !self.lookup(RecallBucket::Exact(key.clone(), scope)).is_empty()
    }
    pub(super) fn has_family_namespace(&self, key: &MemoryBucketKey) -> bool {
        !self.lookup(RecallBucket::Family(key.clone())).is_empty()
    }
    pub(super) fn target_namespace_ids(&self, key: &TargetMemoryBucketKey) -> impl Iterator<Item = MemoryId> + '_ {
        self.lookup(RecallBucket::Target(key.namespace_key())).iter().copied()
    }
}

pub(super) fn key_slice<'a>(
    index: &'a [(executed_action::ExecutionKey, u64, MemoryId)],
    key: &executed_action::ExecutionKey,
) -> &'a [(executed_action::ExecutionKey, u64, MemoryId)] {
    let start = index.partition_point(|(k, _, _)| k < key);
    let end = start + index[start..].partition_point(|(k, _, _)| k == key);
    &index[start..end]
}

impl MemoryBucketKey {
    pub(super) fn category_key(&self, features: &[f32]) -> Self {
        Self { tracked_object_id_raw: 0, target_bins: category_bins(features), ..self.clone() }
    }
    pub(super) fn namespace_key(&self) -> Self {
        Self { target_bins: [0; CANDIDATE_FEATURE_COUNT], ..self.clone() }
    }
    pub(super) fn receipt(&self) -> MemoryBucketReceiptKey {
        MemoryBucketReceiptKey {
            organism_id_raw: self.organism_id_raw,
            profile_id_raw: self.profile_id_raw,
            profile_schema_version: self.profile_schema_version,
            sensory_abi_version_raw: self.sensory_abi_version_raw,
            query_version_raw: self.query_version_raw,
            tracked_object_id_raw: self.tracked_object_id_raw,
            family_raw: self.family_raw,
            other_action_id_raw: self.other_action_id_raw,
            target_bins: self.target_bins,
        }
    }
}

impl TargetMemoryBucketKey {
    pub(super) fn category_key(&self, features: &[f32]) -> Self {
        Self { tracked_object_id_raw: 0, target_bins: category_bins(features), ..self.clone() }
    }
    pub(super) fn namespace_key(&self) -> Self {
        Self { target_bins: [0; CANDIDATE_FEATURE_COUNT], ..self.clone() }
    }
    pub(super) fn receipt(&self) -> TargetMemoryBucketReceiptKey {
        TargetMemoryBucketReceiptKey {
            organism_id_raw: self.organism_id_raw,
            profile_id_raw: self.profile_id_raw,
            profile_schema_version: self.profile_schema_version,
            sensory_abi_version_raw: self.sensory_abi_version_raw,
            query_version_raw: self.query_version_raw,
            tracked_object_id_raw: self.tracked_object_id_raw,
            target_bins: self.target_bins,
        }
    }
}

pub(super) fn target_bins(features: &[f32]) -> [i8; CANDIDATE_FEATURE_COUNT] {
    let mut bins = [0_i8; CANDIDATE_FEATURE_COUNT];
    for (output, value) in bins.iter_mut().zip(features[MEMORY_TARGET_RANGE].iter()) {
        *output = (value.clamp(-1.0, 1.0) * 7.0).round() as i8;
    }
    bins
}

pub(super) fn keys_for_query(query: &CandidateMemoryQueryV2) -> (TargetMemoryBucketKey, MemoryBucketKey) {
    let bins = target_bins(query.features());
    let tracked_object_id_raw = query.tracked_object_id().map_or(0, |id| id.raw());
    let target = TargetMemoryBucketKey {
        organism_id_raw: query.organism_id().raw(),
        profile_id_raw: query.profile().profile_id.raw(),
        profile_schema_version: query.profile().profile_schema_version,
        sensory_abi_version_raw: query.profile().sensory_abi_version,
        query_version_raw: query.version().raw(),
        tracked_object_id_raw,
        target_bins: bins,
    };
    let family = MemoryBucketKey {
        organism_id_raw: target.organism_id_raw,
        profile_id_raw: target.profile_id_raw,
        profile_schema_version: target.profile_schema_version,
        sensory_abi_version_raw: target.sensory_abi_version_raw,
        query_version_raw: target.query_version_raw,
        tracked_object_id_raw,
        family_raw: u16::from(query.action_family().raw()),
        other_action_id_raw: if query.action_family() == CandidateActionFamily::Other {
            query.action_id().raw()
        } else {
            0
        },
        target_bins: bins,
    };
    (target, family)
}

fn category_bins(features: &[f32]) -> [i8; CANDIDATE_FEATURE_COUNT] {
    let mut bins = [0; CANDIDATE_FEATURE_COUNT];
    for lane in (6..18).chain(std::iter::once(21)) {
        bins[lane] = (features[MEMORY_TARGET_RANGE.start + lane] * 4.0).round() as i8;
    }
    bins
}

pub(super) fn has_category_cues(features: &[f32]) -> bool {
    (6..18)
        .step_by(3)
        .filter(|lane| {
            features[MEMORY_TARGET_RANGE.start + lane..MEMORY_TARGET_RANGE.start + lane + 3]
                .iter()
                .any(|value| value.abs() >= 0.05)
        })
        .count()
        >= 2
}

pub(super) fn write_outcome_provenance(digest: &mut CanonicalDigestBuilder, contact: Option<PhysicalContactKind>) {
    if let Some(contact) = contact {
        digest.write_bytes(b"ALIFE-MEMORY-OUTCOME-PROVENANCE-V1");
        digest.write_u16(1);
        digest.write_u8(match contact {
            PhysicalContactKind::None => 0,
            PhysicalContactKind::Touch => 1,
            PhysicalContactKind::Collision => 2,
            PhysicalContactKind::Blocked => 3,
            PhysicalContactKind::Consumed => 4,
            PhysicalContactKind::Moved => 5,
        });
    }
}

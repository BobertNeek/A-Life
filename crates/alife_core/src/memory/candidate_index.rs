use super::*;

use serde::{Deserialize, Deserializer, Serialize};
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
    /// Exact representative physical outcome, when grounded by its channel and
    /// target. Absence is legacy/unknown, never inferred from consequence floats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) outcome_contact: Option<PhysicalContactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) joint_event: Option<joint_membership::CheckedJointEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) executed_actions_json: Option<executed_action::CheckedExecutionFacts>,
}

impl CandidateMemoryRecordV2 {
    pub(super) fn same_outcome_scope(&self, other: &Self) -> bool {
        self.outcome_contact == other.outcome_contact
    }

    /// A newly grounded meal may teach an old save without relabeling its
    /// unknown episodes. Preparations never gain this one-way privilege.
    pub(super) fn consumption_supersedes_unknown(&self, older: &Self) -> bool {
        self.outcome_contact == Some(PhysicalContactKind::Consumed)
            && older.outcome_contact.is_none()
            && self.identity() == older.identity()
            && super::candidate_recall::family_similarity(
                &self.query_features,
                &older.query_features,
            ) >= super::MEMORY_MERGE_SIMILARITY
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
        if self.family_raw != u16::from(CandidateActionFamily::Ingest.raw())
            || self.tracked_object_id_raw == 0
        {
            return 0;
        }
        match self.outcome_contact {
            Some(PhysicalContactKind::Consumed) => 0,
            None => 1,
            Some(_) => 2,
        }
    }
    pub(super) fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version
            != if self.joint_event.is_some() {
                joint_membership::RECORD_SCHEMA
            } else {
                MEMORY_RECALL_SCHEMA_VERSION
            }
            || self.organism_id_raw == 0
            || self.query_version_raw != crate::MemoryQueryVersion::StateActionTargetV2.raw()
            || self.query_features.len() != crate::MEMORY_QUERY_V2_FEATURE_COUNT
            || self
                .query_features
                .iter()
                .chain(self.target_latent.iter())
                .chain(self.family_value.iter())
                .any(|value| !value.is_finite() || !(-1.0..=1.0).contains(value))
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
        ActionKind::try_from_raw(self.action_kind_raw)?;
        let family = CandidateActionFamily::try_from_raw(
            u8::try_from(self.family_raw).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?,
        )?;
        if !family.is_compatible_with(ActionKind::try_from_raw(self.action_kind_raw)?) {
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
            other_action_id_raw: if self.family_raw == u16::from(CandidateActionFamily::Other.raw())
            {
                self.action_id_raw
            } else {
                0
            },
            exact_target_bins: target_bins(&self.query_features),
        }
    }

    pub(super) fn family_key(&self) -> MemoryBucketKey {
        let identity = self.identity();
        MemoryBucketKey {
            organism_id_raw: identity.organism_id_raw,
            profile_id_raw: identity.profile_id_raw,
            profile_schema_version: identity.profile_schema_version,
            sensory_abi_version_raw: identity.sensory_abi_version_raw,
            query_version_raw: identity.query_version_raw,
            tracked_object_id_raw: identity.tracked_object_id_raw,
            family_raw: identity.family_raw,
            other_action_id_raw: identity.other_action_id_raw,
            target_bins: identity.exact_target_bins,
        }
    }

    pub(super) fn target_key(&self) -> TargetMemoryBucketKey {
        let identity = self.identity();
        TargetMemoryBucketKey {
            organism_id_raw: identity.organism_id_raw,
            profile_id_raw: identity.profile_id_raw,
            profile_schema_version: identity.profile_schema_version,
            sensory_abi_version_raw: identity.sensory_abi_version_raw,
            query_version_raw: identity.query_version_raw,
            tracked_object_id_raw: identity.tracked_object_id_raw,
            target_bins: identity.exact_target_bins,
        }
    }
}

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
    #[serde(skip, default)]
    pub(super) digest_cache: DigestCache,
    #[serde(skip, default)]
    pub(super) joint_membership_index:
        BTreeMap<executed_action::ExecutionKey, Vec<(u64, MemoryId)>>,
    #[serde(skip, default)]
    pub(super) execution_index: BTreeMap<executed_action::ExecutionKey, Vec<(u64, MemoryId)>>,
    pub(super) last_sequence_by_organism: BTreeMap<u64, u64>,
    #[serde(skip, default)]
    pub(super) family_index: BTreeMap<(MemoryBucketKey, u8), Vec<MemoryId>>,
    #[serde(skip, default)]
    pub(super) target_index: BTreeMap<TargetMemoryBucketKey, Vec<MemoryId>>,
    // Derived retrieval indices keep transient sensory bins out of the lookup
    // namespace. Exact indices above still own merge identity.
    #[serde(skip, default)]
    pub(super) family_namespace_index: BTreeMap<MemoryBucketKey, Vec<MemoryId>>,
    #[serde(skip, default)]
    pub(super) target_namespace_index: BTreeMap<TargetMemoryBucketKey, Vec<MemoryId>>,
    #[serde(skip, default)]
    pub(super) family_category_index: BTreeMap<MemoryBucketKey, Vec<MemoryId>>,
    #[serde(skip, default)]
    pub(super) target_category_index: BTreeMap<TargetMemoryBucketKey, Vec<MemoryId>>,
}

impl Default for CandidateMemoryStoreV2 {
    fn default() -> Self {
        Self {
            generation: 0,
            next_memory_id: 1,
            merge_count: 0,
            eviction_count: 0,
            records: BTreeMap::new(),
            digest_cache: DigestCache::default(),
            last_sequence_by_organism: BTreeMap::new(),
            joint_membership_index: BTreeMap::new(),
            execution_index: BTreeMap::new(),
            family_index: BTreeMap::new(),
            target_index: BTreeMap::new(),
            family_namespace_index: BTreeMap::new(),
            target_namespace_index: BTreeMap::new(),
            family_category_index: BTreeMap::new(),
            target_category_index: BTreeMap::new(),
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
            || wire
                .records
                .iter()
                .any(|(raw_id, record)| *raw_id != record.memory_id.raw())
            || wire
                .last_sequence_by_organism
                .iter()
                .any(|(organism, sequence)| *organism == 0 || *sequence == 0)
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
                return Err(D::Error::custom(
                    "candidate memory sequence guard predates record",
                ));
            }
        }
        let mut store = Self {
            generation: wire.generation,
            next_memory_id: wire.next_memory_id,
            merge_count: wire.merge_count,
            eviction_count: wire.eviction_count,
            records: wire.records,
            digest_cache: DigestCache::default(),
            last_sequence_by_organism: wire.last_sequence_by_organism,
            joint_membership_index: BTreeMap::new(),
            execution_index: BTreeMap::new(),
            family_index: BTreeMap::new(),
            target_index: BTreeMap::new(),
            family_namespace_index: BTreeMap::new(),
            target_namespace_index: BTreeMap::new(),
            family_category_index: BTreeMap::new(),
            target_category_index: BTreeMap::new(),
        };
        store.rebuild_indices();
        Ok(store)
    }
}

impl CandidateMemoryStoreV2 {
    pub(super) fn validate_for_capacity(
        &self,
        capacity: usize,
    ) -> Result<(), ScaffoldContractError> {
        let highest_id = self.records.keys().next_back().copied().unwrap_or(0);
        if capacity == 0
            || capacity > MEMORY_BANK_MAX_CAPACITY
            || self.records.len() > capacity
            || self.next_memory_id == 0
            || self.next_memory_id <= highest_id
            || (self.generation == 0 && !self.records.is_empty())
            || self
                .records
                .iter()
                .any(|(raw_id, record)| *raw_id != record.memory_id.raw())
            || self
                .last_sequence_by_organism
                .iter()
                .any(|(organism, sequence)| *organism == 0 || *sequence == 0)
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
        }
        digest.write_sequence_len(self.last_sequence_by_organism.len());
        for (organism, sequence) in &self.last_sequence_by_organism {
            digest.write_u64(*organism);
            digest.write_u64(*sequence);
        }
        Ok(digest.finish256())
    }

    pub(super) fn insert_record_into_indices(&mut self, memory_id: MemoryId) -> u64 {
        let record = self
            .records
            .get(&memory_id.raw())
            .expect("validated candidate memory record exists");
        executed_action::index_insert(&mut self.execution_index, record);
        let joint_work = joint_membership::index_insert(&mut self.joint_membership_index, record);
        let family_key = record.family_key();
        let target_key = record.target_key();
        let category_features = record.query_features.clone();
        let tracked = record.tracked_object_id_raw != 0;
        if record.tracked_object_id_raw != 0 {
            let family_namespace = family_key.namespace_key();
            let target_namespace = target_key.namespace_key();
            let mut family_ids = self
                .family_namespace_index
                .remove(&family_namespace)
                .unwrap_or_default();
            let mut target_ids = self
                .target_namespace_index
                .remove(&target_namespace)
                .unwrap_or_default();
            if !family_ids.contains(&memory_id) {
                family_ids.push(memory_id);
            }
            if !target_ids.contains(&memory_id) {
                target_ids.push(memory_id);
            }
            self.rank_scoped_index_ids(&mut family_ids, true);
            self.rank_index_ids(&mut target_ids);
            self.family_namespace_index
                .insert(family_namespace, family_ids);
            self.target_namespace_index
                .insert(target_namespace, target_ids);
        }
        if tracked && has_category_cues(&category_features) {
            let family_category = family_key.category_key(&category_features);
            let target_category = target_key.category_key(&category_features);
            let mut family_ids = self
                .family_category_index
                .remove(&family_category)
                .unwrap_or_default();
            let mut target_ids = self
                .target_category_index
                .remove(&target_category)
                .unwrap_or_default();
            if !family_ids.contains(&memory_id) {
                family_ids.push(memory_id);
            }
            if !target_ids.contains(&memory_id) {
                target_ids.push(memory_id);
            }
            self.rank_index_ids(&mut family_ids);
            self.rank_index_ids(&mut target_ids);
            self.family_category_index
                .insert(family_category, family_ids);
            self.target_category_index
                .insert(target_category, target_ids);
        }
        self.insert_family_index_id(family_key, memory_id);
        self.insert_target_index_id(target_key, memory_id);
        joint_work
    }

    fn insert_family_index_id(&mut self, family_key: MemoryBucketKey, memory_id: MemoryId) {
        let key = (
            family_key,
            self.records[&memory_id.raw()].outcome_scope_key(),
        );
        let mut ids = self.family_index.remove(&key).unwrap_or_default();
        if !ids.contains(&memory_id) {
            ids.push(memory_id);
        }
        self.rank_index_ids(&mut ids);
        self.family_index.insert(key, ids);
    }

    fn insert_target_index_id(&mut self, target_key: TargetMemoryBucketKey, memory_id: MemoryId) {
        let mut ids = self.target_index.remove(&target_key).unwrap_or_default();
        if !ids.contains(&memory_id) {
            ids.push(memory_id);
        }
        self.rank_index_ids(&mut ids);
        self.target_index.insert(target_key, ids);
    }

    fn rank_index_ids(&self, ids: &mut [MemoryId]) {
        self.rank_scoped_index_ids(ids, false);
    }

    fn rank_scoped_index_ids(&self, ids: &mut [MemoryId], prefer_meal: bool) {
        ids.sort_by(|left, right| {
            let left_record = &self.records[&left.raw()];
            let right_record = &self.records[&right.raw()];
            let scope_order = if prefer_meal {
                left_record
                    .ingest_recall_priority()
                    .cmp(&right_record.ingest_recall_priority())
            } else {
                std::cmp::Ordering::Equal
            };
            scope_order
                .then_with(|| right_record.salience_q16.cmp(&left_record.salience_q16))
                .then_with(|| {
                    right_record
                        .last_tick
                        .raw()
                        .cmp(&left_record.last_tick.raw())
                })
                .then_with(|| {
                    right_record
                        .source_sequence_id
                        .raw()
                        .cmp(&left_record.source_sequence_id.raw())
                })
                .then_with(|| {
                    right_record
                        .observation_count
                        .cmp(&left_record.observation_count)
                })
                .then_with(|| left.raw().cmp(&right.raw()))
        });
    }

    pub(super) fn remove_record_from_indices(&mut self, record: &CandidateMemoryRecordV2) -> u64 {
        executed_action::index_remove(&mut self.execution_index, record);
        let joint_work = joint_membership::index_remove(&mut self.joint_membership_index, record);
        let family_key = record.family_key();
        let category = family_key.category_key(&record.query_features);
        if let Some(ids) = self.family_category_index.get_mut(&category) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.family_category_index.remove(&category);
            }
        }
        let category = record.target_key().category_key(&record.query_features);
        if let Some(ids) = self.target_category_index.get_mut(&category) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.target_category_index.remove(&category);
            }
        }
        let family_namespace = family_key.namespace_key();
        if let Some(ids) = self.family_namespace_index.get_mut(&family_namespace) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.family_namespace_index.remove(&family_namespace);
            }
        }
        let scoped_key = (family_key, record.outcome_scope_key());
        if let Some(ids) = self.family_index.get_mut(&scoped_key) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.family_index.remove(&scoped_key);
            }
        }
        let target_key = record.target_key();
        let target_namespace = target_key.namespace_key();
        if let Some(ids) = self.target_namespace_index.get_mut(&target_namespace) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.target_namespace_index.remove(&target_namespace);
            }
        }
        if let Some(ids) = self.target_index.get_mut(&target_key) {
            ids.retain(|id| *id != record.memory_id);
            if ids.is_empty() {
                self.target_index.remove(&target_key);
            }
        }
        joint_work
    }

    pub(super) fn rebuild_indices(&mut self) {
        self.execution_index.clear();
        self.joint_membership_index.clear();
        self.family_index.clear();
        self.target_index.clear();
        self.family_namespace_index.clear();
        self.target_namespace_index.clear();
        self.family_category_index.clear();
        self.target_category_index.clear();
        let ids = self
            .records
            .keys()
            .copied()
            .map(MemoryId)
            .collect::<Vec<_>>();
        for memory_id in ids {
            self.insert_record_into_indices(memory_id);
        }
    }
}

impl MemoryBucketKey {
    pub(super) fn category_key(&self, features: &[f32]) -> Self {
        Self {
            tracked_object_id_raw: 0,
            target_bins: category_bins(features),
            ..self.clone()
        }
    }

    pub(super) fn namespace_key(&self) -> Self {
        Self {
            target_bins: [0; CANDIDATE_FEATURE_COUNT],
            ..self.clone()
        }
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
        Self {
            tracked_object_id_raw: 0,
            target_bins: category_bins(features),
            ..self.clone()
        }
    }

    pub(super) fn namespace_key(&self) -> Self {
        Self {
            target_bins: [0; CANDIDATE_FEATURE_COUNT],
            ..self.clone()
        }
    }
}

impl TargetMemoryBucketKey {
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

pub(super) fn keys_for_query(
    query: &CandidateMemoryQueryV2,
) -> (TargetMemoryBucketKey, MemoryBucketKey) {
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

// Observable appearance/material/shape/chemistry and temperature describe a
// conservative perceptual category. Position, motion, contact, proprioception,
// and object identities cannot become shared category knowledge.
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

// Unknown emits no bytes: legacy record and bank digest streams stay exact.
// Known provenance is a versioned extension, authenticated by both portable and
// active-bank digests and therefore by the enclosing private-state seal.
pub(super) fn write_outcome_provenance(
    digest: &mut CanonicalDigestBuilder,
    contact: Option<PhysicalContactKind>,
) {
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

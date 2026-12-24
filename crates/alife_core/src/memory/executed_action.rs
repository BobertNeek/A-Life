//! Separate factual execution recall. Never relabels scalar bundle consequences.
use super::*;
use crate::experience::ChannelPhysicalOutcome;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutedActionMemoryV1 {
    pub query: CandidateMemoryQueryV2,
    pub source_sequence_id: ExperienceSequenceId,
    pub event_tick: Tick,
    pub bundle_digest: [u64; 4],
    pub receipt: ChannelPhysicalOutcome,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutedActionRecallV1 {
    pub candidate_index: u16,
    pub memory_id: MemoryId,
    pub evidence: ExecutedActionMemoryV1,
}
/// Read-only offboard result. This diagnostic work metric is not a brain debit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionEvidenceInspectionV1 {
    pub rows: Vec<Option<ExecutedActionRecallV1>>,
    pub diagnostic_work_units: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExecutionKey(u64, u16, u16, u16, u64, u8, u32, u16);
pub(super) fn key(q: &CandidateMemoryQueryV2) -> Option<ExecutionKey> {
    let p = q.profile();
    Some(ExecutionKey(
        q.organism_id().raw(),
        p.profile_id.raw(),
        p.profile_schema_version,
        p.sensory_abi_version,
        q.tracked_object_id()?.raw(),
        q.action_family().raw(),
        q.action_id().raw(),
        q.version().raw(),
    ))
}
/// Internal immutable pair. Bytes and validated decoded facts can only be
/// constructed together; serde preserves the original byte-array wire exactly.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CheckedExecutionFacts {
    bytes: Vec<u8>,
    facts: Vec<ExecutedActionMemoryV1>,
}
impl CheckedExecutionFacts {
    pub(super) fn from_bytes(bytes: Vec<u8>) -> Result<Self, ScaffoldContractError> {
        let facts = decode_bytes(&bytes)?;
        Ok(Self { bytes, facts })
    }
    fn from_facts(facts: Vec<ExecutedActionMemoryV1>) -> Result<Self, ScaffoldContractError> {
        validate_facts(&facts)?;
        let bytes = serde_json::to_vec(&facts).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
        if bytes.len() > 65_536 {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        Ok(Self { bytes, facts })
    }
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub(super) fn facts(&self) -> &[ExecutedActionMemoryV1] {
        &self.facts
    }
}
impl Serialize for CheckedExecutionFacts {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.bytes.serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for CheckedExecutionFacts {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        Self::from_bytes(bytes).map_err(serde::de::Error::custom)
    }
}
fn decode_bytes(bytes: &[u8]) -> Result<Vec<ExecutedActionMemoryV1>, ScaffoldContractError> {
    if bytes.len() > 65_536 {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }
    let facts: Vec<ExecutedActionMemoryV1> =
        serde_json::from_slice(bytes).map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
    validate_facts(&facts)?;
    Ok(facts)
}
fn validate_facts(facts: &[ExecutedActionMemoryV1]) -> Result<(), ScaffoldContractError> {
    if facts.is_empty() || facts.len() > crate::MAX_MOTOR_CHANNELS {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }
    for (i, fact) in facts.iter().enumerate() {
        fact.query.validate_contract()?;
        fact.source_sequence_id.validate()?;
        fact.receipt.validate_contract()?;
        let evidence = fact.receipt.execution_evidence.as_ref().ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
        if fact.bundle_digest == [0; 4]
            || evidence.primitive != fact.query.action_id()
            || fact.event_tick.raw() < fact.query.tick().raw()
            || facts[..i].iter().any(|other| other.receipt.channel == fact.receipt.channel)
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
    }
    Ok(())
}
pub(super) fn cached(value: &Option<CheckedExecutionFacts>) -> &[ExecutedActionMemoryV1] {
    value.as_ref().map_or(&[], CheckedExecutionFacts::facts)
}
pub(super) fn from_patch(patch: &ExperiencePatch) -> Result<Option<CheckedExecutionFacts>, ScaffoldContractError> {
    let Some(bundle) = patch.selected_bundle() else {
        return Ok(None);
    };
    let Some(joint) = patch.outcome().joint.as_ref() else {
        return Ok(None);
    };
    from_execution(
        patch.pre_action().perception(),
        bundle,
        joint,
        patch.header().sequence_id,
        patch.outcome().outcome_tick,
    )
}

pub(super) fn from_execution(
    frame: &PerceptionFrame,
    bundle: &crate::MotorCommandBundle,
    joint: &crate::JointPhysicalOutcome,
    sequence: ExperienceSequenceId,
    event_tick: Tick,
) -> Result<Option<CheckedExecutionFacts>, ScaffoldContractError> {
    let mut facts = Vec::new();
    for receipt in &joint.channel_outcomes {
        let Some(evidence) = receipt.execution_evidence.as_ref() else {
            continue;
        };
        let command = bundle
            .channels
            .iter()
            .find(|c| c.channel == receipt.channel)
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if command.primitive != evidence.primitive || command.target.and_then(|t| t.entity) != evidence.command_target {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let mut matches = frame.candidates().iter().filter(|candidate| {
            candidate.action_id == command.primitive
                && candidate.target.entity == evidence.command_target
                && candidate
                    .to_command(frame.organism_id(), command.confidence)
                    .ok()
                    .and_then(|action| crate::channel_command_for_action(receipt.channel, &action).ok())
                    .is_some_and(|expected| expected.target == command.target)
        });
        let candidate = matches.next().ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if matches.next().is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let query = MemoryQueryEncoderV2::encode_from_frame(frame, candidate)?;
        facts.push(ExecutedActionMemoryV1 {
            query,
            source_sequence_id: sequence,
            event_tick,
            bundle_digest: bundle.canonical_digest()?,
            receipt: *receipt,
        });
    }
    if facts.is_empty() {
        return Ok(None);
    }
    Ok(Some(CheckedExecutionFacts::from_facts(facts)?))
}
pub(super) fn write_digest(
    digest: &mut CanonicalDigestBuilder,
    bytes: &Option<Vec<u8>>,
) -> Result<(), ScaffoldContractError> {
    if let Some(bytes) = bytes {
        decode_bytes(bytes)?;
        digest.write_bytes(b"ALIFE-MEMORY-EXECUTED-ACTIONS-V1");
        digest.write_sequence_len(bytes.len());
        digest.write_bytes(bytes);
    }
    Ok(())
}
/// Internal cache is already checked; authenticate original bytes without reparsing.
pub(super) fn write_cached_digest(digest: &mut CanonicalDigestBuilder, value: &Option<CheckedExecutionFacts>) {
    if let Some(value) = value {
        digest.write_bytes(b"ALIFE-MEMORY-EXECUTED-ACTIONS-V1");
        digest.write_sequence_len(value.bytes().len());
        digest.write_bytes(value.bytes());
    }
}
pub(super) fn index_insert(index: &mut Vec<(ExecutionKey, u64, MemoryId)>, record: &CandidateMemoryRecordV2) {
    for fact in cached(&record.executed_actions_json) {
        if let Some(key) = key(&fact.query) {
            let seq = fact.source_sequence_id.raw();
            let start = index.partition_point(|(k, _, _)| k < &key);
            let end = start + index[start..].partition_point(|(k, _, _)| k == &key);
            if !index[start..end].iter().any(|(_, _, id)| *id == record.memory_id) {
                let offset = index[start..end].binary_search_by_key(&seq, |(_, s, _)| *s).unwrap_or_else(|i| i);
                index.insert(start + offset, (key, seq, record.memory_id));
            }
        }
    }
}
pub(super) fn index_remove(index: &mut Vec<(ExecutionKey, u64, MemoryId)>, record: &CandidateMemoryRecordV2) {
    if !cached(&record.executed_actions_json).is_empty() {
        index.retain(|(_, _, id)| *id != record.memory_id);
    }
}
pub(super) fn recall(
    store: &CandidateMemoryStoreV2,
    queries: &[CandidateMemoryQueryV2],
) -> Result<(Vec<Option<ExecutedActionRecallV1>>, u64), ScaffoldContractError> {
    if store.execution_index.is_empty() {
        return Ok((vec![None; queries.len()], 0));
    }
    let mut work = 0u64;
    let rows = queries
        .iter()
        .map(|query| {
            let best = latest(store, query, None, &mut work);
            Ok(best.map(|(memory_id, fact)| {
                work += 1; // Final selected factual projection; no per-record clone.
                ExecutedActionRecallV1 { candidate_index: query.candidate_index(), memory_id, evidence: fact.clone() }
            }))
        })
        .collect::<Result<Vec<_>, ScaffoldContractError>>()?;
    Ok((rows, work))
}

// Grounded candidate features begin with bearing sine, cosine, and distance.
fn unchanged_position_context(query: &CandidateMemoryQueryV2) -> Option<[i8; 3]> {
    if !matches!(query.action_kind(), ActionKind::Move | ActionKind::Interact | ActionKind::Hold)
        || query.tracked_object_id().is_none()
    {
        return None;
    }
    let features = query.features();
    let mut bins = candidate_index::target_bins(features).into_iter();
    let context = [bins.next()?, bins.next()?, bins.next()?];
    (context[0] != 0 || context[1] != 0).then_some(context)
}

fn latest<'a>(
    store: &'a CandidateMemoryStoreV2,
    query: &CandidateMemoryQueryV2,
    context: Option<[i8; 3]>,
    work: &mut u64,
) -> Option<(MemoryId, &'a ExecutedActionMemoryV1)> {
    let lookup = key(query)?;
    *work += 1; // Exact execution-index lookup.
    let mut best: Option<(MemoryId, &ExecutedActionMemoryV1)> = None;
    let mut ambiguous = false;
    for (_, _, id) in
        candidate_index::key_slice(&store.execution_index, &lookup).iter().rev().take(MEMORY_FAMILY_SEARCH_CAP)
    {
        let stored = &store.records[&id.raw()].executed_actions_json;
        // Checked immutable facts are decoded only at admission/cold load.
        // Explicit lookup charges record access and factual comparisons;
        // offboard callers report these units without a biological debit.
        *work += 1;
        for fact in cached(stored) {
            *work += 1;
            if key(&fact.query) != Some(lookup.clone())
                || match context {
                    Some(bins) => {
                        unchanged_position_context(&fact.query) != Some(bins)
                            || candidate_recall::family_similarity(query.features(), fact.query.features())
                                < MEMORY_MIN_SIMILARITY
                    }
                    None => fact.event_tick.raw() > query.tick().raw(),
                }
            {
                continue;
            }
            if best.as_ref().is_none_or(|b| fact.source_sequence_id.raw() > b.1.source_sequence_id.raw()) {
                best = Some((*id, fact));
                ambiguous = false;
            } else if let Some(previous) = &best {
                if fact.source_sequence_id == previous.1.source_sequence_id
                    && (fact.receipt.physical != previous.1.receipt.physical
                        || fact.receipt.execution_evidence != previous.1.receipt.execution_evidence)
                {
                    ambiguous = true;
                }
            }
        }
    }
    if ambiguous {
        None
    } else {
        best
    }
}

fn blocked(fact: &ExecutedActionMemoryV1) -> bool {
    let failed_targeted = fact
        .receipt
        .execution_evidence
        .is_some_and(|evidence| evidence.command_target.is_some() && !evidence.succeeded);
    if !failed_targeted {
        return false;
    }
    match fact.receipt.channel {
        crate::MotorChannel::Locomotion => {
            fact.receipt.physical.contact == PhysicalContactKind::Blocked
                && fact.receipt.physical.displacement == crate::Vec3f::new(0.0, 0.0, 0.0)
        }
        crate::MotorChannel::Manipulation => fact.receipt.physical.contact != PhysicalContactKind::Consumed,
        _ => false,
    }
}

fn latest_block<'a>(
    store: &'a CandidateMemoryStoreV2,
    query: &CandidateMemoryQueryV2,
    work: &mut u64,
) -> Option<(MemoryId, &'a ExecutedActionMemoryV1, u32)> {
    let bins = unchanged_position_context(query)?;
    let lookup = key(query)?;
    *work += 1;
    let mut best: Option<(MemoryId, &ExecutedActionMemoryV1)> = None;
    let mut ambiguous = false;
    let mut matching_blocked_count: u32 = 0;
    for (_, _, id) in
        candidate_index::key_slice(&store.execution_index, &lookup).iter().rev().take(MEMORY_FAMILY_SEARCH_CAP)
    {
        let stored = &store.records[&id.raw()].executed_actions_json;
        *work += 1;
        for fact in cached(stored) {
            *work += 1;
            if key(&fact.query) != Some(lookup.clone())
                || unchanged_position_context(&fact.query) != Some(bins)
                || candidate_recall::family_similarity(query.features(), fact.query.features()) < MEMORY_MIN_SIMILARITY
            {
                continue;
            }
            if best.as_ref().is_none_or(|b| fact.source_sequence_id.raw() > b.1.source_sequence_id.raw()) {
                best = Some((*id, fact));
                ambiguous = false;
            } else if let Some(previous) = &best {
                if fact.source_sequence_id == previous.1.source_sequence_id
                    && (fact.receipt.physical != previous.1.receipt.physical
                        || fact.receipt.execution_evidence != previous.1.receipt.execution_evidence)
                {
                    ambiguous = true;
                }
            }
            if fact.event_tick.raw() <= query.tick().raw() && blocked(fact) {
                matching_blocked_count = matching_blocked_count.saturating_add(1);
            }
        }
    }
    if ambiguous {
        return None;
    }
    let hit = best?;
    (hit.1.event_tick.raw() <= query.tick().raw() && blocked(hit.1)).then_some((
        hit.0,
        hit.1,
        matching_blocked_count.max(1),
    ))
}

pub(super) fn blockage_support(store: &CandidateMemoryStoreV2, queries: &[CandidateMemoryQueryV2]) -> (Vec<f32>, u64) {
    let mut work = 0;
    let rows = queries
        .iter()
        .map(|query| {
            if store.execution_index.is_empty() {
                return 0.0;
            }
            let Some((id, fact, fact_count)) = latest_block(store, query, &mut work) else {
                return 0.0;
            };
            work += 1; // Read and project the selected retained episode.
            let episode = &store.records[&id.raw()];
            let (_, family) = candidate_index::keys_for_query(&fact.query);
            let episode_count = if episode.family_key() == family
                && episode.action_id_raw == fact.query.action_id().raw()
                && episode.family_value[1] == 0.0
            {
                episode.observation_count
            } else {
                1
            };
            let count = episode_count.max(fact_count) as f32;
            let similarity = candidate_recall::family_similarity(query.features(), fact.query.features());
            let retention = candidate_recall::low_value_retention(fact.event_tick, query.tick());
            (similarity * episode.confidence * retention * (count / (count + 1.0))).clamp(0.0, 1.0)
        })
        .collect();
    (rows, work)
}

pub(super) fn reversed_block(
    store: &CandidateMemoryStoreV2,
    observation: &CandidateMemoryRecordV2,
) -> Option<MemoryId> {
    let succeeded = cached(&observation.executed_actions_json).iter().find(|fact| {
        let ok = fact
            .receipt
            .execution_evidence
            .is_some_and(|evidence| evidence.command_target.is_some() && evidence.succeeded);
        if !ok {
            return false;
        }
        match fact.receipt.channel {
            crate::MotorChannel::Locomotion => fact.receipt.physical.displacement != crate::Vec3f::new(0.0, 0.0, 0.0),
            crate::MotorChannel::Manipulation => true,
            _ => false,
        }
    })?;
    let mut work = 0;
    let (id, blocked, _) = latest_block(store, &succeeded.query, &mut work)?;
    (blocked.source_sequence_id.raw() < succeeded.source_sequence_id.raw()).then_some(id)
}

pub(super) fn validate_blockage_support(rows: Option<&[f32]>, count: usize) -> Result<(), ScaffoldContractError> {
    if rows.is_some_and(|rows| rows.len() != count || rows.iter().any(|p| !(0.0..=1.0).contains(p))) {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }
    Ok(())
}

pub(super) fn validate_projection(
    rows: &[Option<ExecutedActionRecallV1>],
    queries: &[&CandidateMemoryQueryV2],
) -> Result<(), ScaffoldContractError> {
    if rows.len() != queries.len() {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }
    for (row, query) in rows.iter().zip(queries) {
        if let Some(row) = row {
            if row.candidate_index != query.candidate_index()
                || key(&row.evidence.query) != key(query)
                || key(query).is_none()
                || row.evidence.event_tick.raw() > query.tick().raw()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
    }
    Ok(())
}

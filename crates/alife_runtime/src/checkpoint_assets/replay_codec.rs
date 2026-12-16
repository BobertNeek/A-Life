//! Lossless conversion between physical GPU replay rings and compact portable rows.

use alife_core::{
    ActionId, CandidateActionFamily, CandidateFeatureDigest, ExperienceSequenceId, NeuromodulatorSample,
    NeuromodulatoryFrame, PerceptionFrameDigest, PhenotypeHash, ReplayEligibilitySample, ReplaySynapseSpan,
    ScaffoldContractError, SleepReplayEvent, Tick,
};
use alife_gpu_backend::{
    pack_replay_eligibility_sample, unpack_replay_eligibility_sample, GpuReplayEventRecord, GpuReplaySynapseSpanRecord,
};
use alife_world::persistence::{PortableReplayJournalV1, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION};

use super::state_codec::PhysicalReplayParts;

const ERR: ScaffoldContractError = ScaffoldContractError::ConsolidationGenerationMismatch;
fn conv<T, U: TryFrom<T>>(v: T) -> Result<U, ScaffoldContractError> {
    U::try_from(v).map_err(|_| ERR)
}
const fn split64(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}
const fn join64(v: [u32; 2]) -> u64 {
    v[0] as u64 | ((v[1] as u64) << 32)
}
const fn split4(v: [u64; 4]) -> [u32; 8] {
    [
        v[0] as u32,
        (v[0] >> 32) as u32,
        v[1] as u32,
        (v[1] >> 32) as u32,
        v[2] as u32,
        (v[2] >> 32) as u32,
        v[3] as u32,
        (v[3] >> 32) as u32,
    ]
}
const fn join4(v: [u32; 8]) -> [u64; 4] {
    [join64([v[0], v[1]]), join64([v[2], v[3]]), join64([v[4], v[5]]), join64([v[6], v[7]])]
}
const fn split2(v: [u64; 2]) -> [u32; 4] {
    [v[0] as u32, (v[0] >> 32) as u32, v[1] as u32, (v[1] >> 32) as u32]
}
const fn join2(v: [u32; 4]) -> [u64; 2] {
    [join64([v[0], v[1]]), join64([v[2], v[3]])]
}

const ZERO_EVENT: GpuReplayEventRecord = GpuReplayEventRecord {
    sequence_id: [0; 2],
    originating_tick: [0; 2],
    frame_digest: [0; 8],
    candidate_feature_digest: [0; 4],
    action_id: 0,
    family: 0,
    prediction_residual: 0.0,
    pain: 0.0,
    homeostatic_improvement: 0.0,
    frustration: 0.0,
    novelty: 0.0,
    social_consequence: 0.0,
    biochemical_appetitive: 0.0,
    biochemical_aversive: 0.0,
    reserved: [0; 2],
};

pub(crate) fn encode_portable_replay(
    phenotype_hash: PhenotypeHash,
    replay_capture_plan_digest: [u64; 4],
    generation: u64,
    cursor: u32,
    event_count: u32,
    physical: &PhysicalReplayParts,
) -> Result<PortableReplayJournalV1, ScaffoldContractError> {
    let (cap, count, cur) = (physical.events.len(), conv::<_, usize>(event_count)?, conv::<_, usize>(cursor)?);
    if cap == 0 || count > cap || cur >= cap || physical.samples.len() != cap.saturating_mul(physical.spans.len()) {
        return Err(ERR);
    }
    let oldest = if count == cap { cur } else { 0 };
    let phys_at = |offset: usize| (oldest + offset) % cap;
    let events = (0..count).map(|o| decode_event(physical.events[phys_at(o)])).collect::<Result<Vec<_>, _>>()?;
    if physical.events[count..].iter().any(|e| *e != ZERO_EVENT) {
        return Err(ERR);
    }

    let mut compact_spans = Vec::with_capacity(physical.spans.len());
    let mut compact_samples = Vec::with_capacity(count.saturating_mul(physical.spans.len()));
    let mut prev_synapse = None;
    for (capture_index, span) in physical.spans.iter().enumerate() {
        let phys_start = capture_index.checked_mul(cap).ok_or(ERR)?;
        if usize::try_from(span.sample_start).ok() != Some(phys_start)
            || usize::try_from(span.sample_count).ok() != Some(count)
            || span.reserved != 0
            || prev_synapse.is_some_and(|p| p >= span.local_synapse_id)
        {
            return Err(ERR);
        }
        prev_synapse = Some(span.local_synapse_id);
        let compact_start = conv::<_, u32>(compact_samples.len())?;
        for logical in 0..count {
            let phys_ev = phys_at(logical);
            let (sample_ev, eligibility_q15) = unpack_replay_eligibility_sample(physical.samples[phys_start + phys_ev]);
            if usize::from(sample_ev) != phys_ev || eligibility_q15 == i16::MIN {
                return Err(ERR);
            }
            compact_samples.push(ReplayEligibilitySample { event_index: conv(logical)?, eligibility_q15 });
        }
        if physical.samples[phys_start + count..phys_start + cap].iter().any(|&s| s != 0) {
            return Err(ERR);
        }
        compact_spans.push(ReplaySynapseSpan {
            local_synapse_id: span.local_synapse_id,
            sample_start: compact_start,
            sample_count: event_count,
            reserved: 0,
        });
    }

    let mut portable = PortableReplayJournalV1 {
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        phenotype_hash,
        replay_capture_plan_digest,
        generation,
        cursor,
        event_count,
        event_capacity: conv(cap)?,
        sample_capacity: conv(physical.samples.len())?,
        events,
        synapse_spans: compact_spans,
        eligibility_samples: compact_samples,
        canonical_digest: [0; 4],
    };
    portable.canonical_digest = portable.recompute_canonical_digest()?;
    portable.validate()?;
    Ok(portable)
}

pub(crate) fn decode_physical_replay(
    portable: &PortableReplayJournalV1,
) -> Result<PhysicalReplayParts, ScaffoldContractError> {
    portable.validate()?;
    let (cap, count, cur) = (
        conv::<_, usize>(portable.event_capacity)?,
        conv::<_, usize>(portable.event_count)?,
        conv::<_, usize>(portable.cursor)?,
    );
    let oldest = if count == cap { cur } else { 0 };
    let phys_at = |offset: usize| (oldest + offset) % cap;
    let mut events = vec![ZERO_EVENT; cap];
    for (o, &event) in portable.events.iter().enumerate() {
        events[phys_at(o)] = encode_event(event)?;
    }

    let mut spans = Vec::with_capacity(portable.synapse_spans.len());
    let mut samples = vec![0_u32; conv::<_, usize>(portable.sample_capacity)?];
    for (capture_index, compact_span) in portable.synapse_spans.iter().enumerate() {
        let phys_start = capture_index.checked_mul(cap).ok_or(ERR)?;
        let c_start = conv::<_, usize>(compact_span.sample_start)?;
        let c_end = c_start.checked_add(count).ok_or(ERR)?;
        let compact_samples = portable.eligibility_samples.get(c_start..c_end).ok_or(ERR)?;
        for (logical, sample) in compact_samples.iter().enumerate() {
            if usize::from(sample.event_index) != logical || sample.eligibility_q15 == i16::MIN {
                return Err(ERR);
            }
            let phys_ev = phys_at(logical);
            samples[phys_start + phys_ev] = pack_replay_eligibility_sample(conv(phys_ev)?, sample.eligibility_q15);
        }
        spans.push(GpuReplaySynapseSpanRecord {
            local_synapse_id: compact_span.local_synapse_id,
            sample_start: conv(phys_start)?,
            sample_count: portable.event_count,
            reserved: 0,
        });
    }
    Ok(PhysicalReplayParts { events, spans, samples })
}

fn decode_event(r: GpuReplayEventRecord) -> Result<SleepReplayEvent, ScaffoldContractError> {
    let modulator = NeuromodulatorSample::from_frame(NeuromodulatoryFrame::try_new([
        r.prediction_residual,
        r.pain,
        r.homeostatic_improvement,
        r.frustration,
        r.novelty,
        r.social_consequence,
        r.biochemical_appetitive,
        r.biochemical_aversive,
    ])?);
    if r.reserved != [0; 2] {
        return Err(ERR);
    }
    Ok(SleepReplayEvent {
        sequence_id: ExperienceSequenceId(join64(r.sequence_id)),
        originating_tick: Tick::new(join64(r.originating_tick)),
        frame_digest: PerceptionFrameDigest(join4(r.frame_digest)),
        candidate_feature_digest: CandidateFeatureDigest(join2(r.candidate_feature_digest)),
        action_id: ActionId(r.action_id),
        family: CandidateActionFamily::try_from_raw(conv(r.family)?)?,
        modulator,
    })
}

fn encode_event(e: SleepReplayEvent) -> Result<GpuReplayEventRecord, ScaffoldContractError> {
    e.sequence_id.validate()?;
    e.action_id.validate()?;
    let frame = e.modulator.frame();
    let lanes = frame.lanes();
    Ok(GpuReplayEventRecord {
        sequence_id: split64(e.sequence_id.raw()),
        originating_tick: split64(e.originating_tick.raw()),
        frame_digest: split4(e.frame_digest.0),
        candidate_feature_digest: split2(e.candidate_feature_digest.0),
        action_id: e.action_id.raw(),
        family: u32::from(e.family.raw()),
        prediction_residual: e.modulator.prediction_residual(),
        pain: e.modulator.pain(),
        homeostatic_improvement: e.modulator.homeostatic_improvement(),
        frustration: e.modulator.frustration(),
        novelty: e.modulator.novelty(),
        social_consequence: lanes[5],
        biochemical_appetitive: lanes[6],
        biochemical_aversive: lanes[7],
        reserved: [0; 2],
    })
}

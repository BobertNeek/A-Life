//! Lossless conversion between physical GPU replay rings and compact portable rows.

use alife_core::{ContractError, PhenotypeHash, ReplayEligibilitySample, ReplaySynapseSpan, SleepReplayEvent};
use alife_gpu_backend::{
    pack_replay_eligibility_sample, unpack_replay_eligibility_sample, GpuReplayEventRecord, GpuReplaySynapseSpanRecord,
};
use alife_world::persistence::{PortableReplayJournalV1, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION};

use super::state_codec::PhysicalReplayParts;
use crate::bail_if;

type Sce = ContractError;
const ERR: Sce = Sce::ConsolidationGenerationMismatch;
fn conv<T, U: TryFrom<T>>(v: T) -> Result<U, Sce> {
    U::try_from(v).map_err(|_| ERR)
}
pub(crate) fn encode_portable_replay(
    phenotype_hash: PhenotypeHash,
    replay_capture_plan_digest: [u64; 4],
    generation: u64,
    cursor: u32,
    event_count: u32,
    physical: &PhysicalReplayParts,
) -> alife_core::ContractResult<PortableReplayJournalV1> {
    let (cap, count, cur) = (physical.events.len(), conv::<_, usize>(event_count)?, conv::<_, usize>(cursor)?);
    bail_if!(
        cap == 0 || count > cap || cur >= cap || physical.samples.len() != cap.saturating_mul(physical.spans.len()),
        ERR
    );
    let oldest = if count == cap { cur } else { 0 };
    let phys_at = |o: usize| (oldest + o) % cap;
    let events =
        (0..count).map(|o| SleepReplayEvent::try_from(physical.events[phys_at(o)])).collect::<Result<Vec<_>, _>>()?;
    bail_if!(physical.events[count..].iter().any(|e| *e != GpuReplayEventRecord::default()), ERR);

    let (mut synapse_spans, mut eligibility_samples, mut prev_synapse) = (
        Vec::with_capacity(physical.spans.len()),
        Vec::with_capacity(count.saturating_mul(physical.spans.len())),
        None,
    );
    for (capture_index, span) in physical.spans.iter().enumerate() {
        let phys_start = capture_index.checked_mul(cap).ok_or(ERR)?;
        bail_if!(
            usize::try_from(span.sample_start).ok() != Some(phys_start)
                || usize::try_from(span.sample_count).ok() != Some(count)
                || span.reserved != 0
                || prev_synapse.is_some_and(|p| p >= span.local_synapse_id),
            ERR
        );
        prev_synapse = Some(span.local_synapse_id);
        let sample_start = conv::<_, u32>(eligibility_samples.len())?;
        for logical in 0..count {
            let phys_ev = phys_at(logical);
            let (sample_ev, eligibility_q15) = unpack_replay_eligibility_sample(physical.samples[phys_start + phys_ev]);
            bail_if!(usize::from(sample_ev) != phys_ev || eligibility_q15 == i16::MIN, ERR);
            eligibility_samples.push(ReplayEligibilitySample { event_index: conv(logical)?, eligibility_q15 });
        }
        bail_if!(physical.samples[phys_start + count..phys_start + cap].iter().any(|&s| s != 0), ERR);
        synapse_spans.push(ReplaySynapseSpan {
            local_synapse_id: span.local_synapse_id,
            sample_start,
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
        synapse_spans,
        eligibility_samples,
        canonical_digest: [0; 4],
    };
    portable.canonical_digest = portable.recompute_canonical_digest()?;
    portable.validate()?;
    Ok(portable)
}

pub(crate) fn decode_physical_replay(
    portable: &PortableReplayJournalV1,
) -> alife_core::ContractResult<PhysicalReplayParts> {
    portable.validate()?;
    let (cap, count, cur) = (
        conv::<_, usize>(portable.event_capacity)?,
        conv::<_, usize>(portable.event_count)?,
        conv::<_, usize>(portable.cursor)?,
    );
    let oldest = if count == cap { cur } else { 0 };
    let phys_at = |o: usize| (oldest + o) % cap;
    let mut events = vec![GpuReplayEventRecord::default(); cap];
    for (o, &event) in portable.events.iter().enumerate() {
        event.sequence_id.validate()?;
        event.action_id.validate()?;
        events[phys_at(o)] = event.into();
    }

    let mut spans = Vec::with_capacity(portable.synapse_spans.len());
    let mut samples = vec![0_u32; conv::<_, usize>(portable.sample_capacity)?];
    for (capture_index, compact_span) in portable.synapse_spans.iter().enumerate() {
        let phys_start = capture_index.checked_mul(cap).ok_or(ERR)?;
        let c_start = conv::<_, usize>(compact_span.sample_start)?;
        let compact_samples =
            portable.eligibility_samples.get(c_start..c_start.checked_add(count).ok_or(ERR)?).ok_or(ERR)?;
        for (logical, sample) in compact_samples.iter().enumerate() {
            bail_if!(usize::from(sample.event_index) != logical || sample.eligibility_q15 == i16::MIN, ERR);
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

//! Explicit training-boundary captures. No neural state advances on the host.
use super::*;
use crate::training_rollout::GpuTrainingStateSnapshot as Snapshot;
use alife_core::ContractResult;
use alife_core::Tick;
use std::ops::Range;

// Bound transient staging, independently of resident class arenas.
const TRAINING_CAPTURE_STAGING_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GpuTrainingCaptureMetrics {
    pub batch_captures: u64,
    pub captured_rows: u64,
    pub readback_submissions: u64,
    pub bytes_copied: u64,
}

#[derive(Clone)]
struct CopyRow {
    handle: GpuBrainHandle,
    buffer: usize,
    words: Range<u32>,
}

fn structural_ranges(ranges: &GpuFixedSlotRanges, rec: &crate::GpuBrainSlotRecord) -> (Range<u32>, Range<u32>) {
    (
        ranges.layout.target_offset_words.start..ranges.layout.route_index_words.start + rec.recurrent_synapse_count,
        ranges.layout.genetic_weight_words.start..ranges.layout.alpha_words.start + rec.synapse_count,
    )
}

fn packets(sizes: &[u64], limit: u64) -> ContractResult<Vec<Range<usize>>> {
    let mut result = Vec::new();
    let (mut start, mut used) = (0, 0u64);
    for (index, bytes) in sizes.iter().copied().enumerate() {
        bail_if!(bytes == 0 || bytes % 4 != 0 || bytes > limit, ERR_UNAVAIL);
        if used.checked_add(bytes).is_none_or(|n| n > limit) {
            result.push(start..index);
            start = index;
            used = 0;
        }
        used += bytes;
    }
    if start < sizes.len() {
        result.push(start..sizes.len());
    }
    Ok(result)
}

impl GpuClosedLoopBackend {
    pub fn training_capture_metrics(&self) -> GpuTrainingCaptureMetrics {
        self.training_capture_metrics
    }

    pub fn capture_training_states(&mut self, requests: &[(GpuBrainHandle, Tick)]) -> ContractResult<Vec<Snapshot>> {
        self.require_production()?;
        self.ensure_ready()?;
        let mut identities = BTreeSet::new();
        for &(handle, tick) in requests {
            bail_if!(
                !identities.insert(handle.organism_id().raw()) || requests.first().is_some_and(|r| r.1 != tick),
                ERR_OWN
            );
            self.validate_handle_backend(handle)?;
            self.resident(handle)?;
        }
        let mut rows = Vec::with_capacity(requests.len());
        let mut copies = Vec::new();
        for &(handle, tick) in requests {
            let (mut snapshot, ranges) = self.training_snapshot_metadata(handle, tick)?;
            let mutable = copies.len();
            copies.push(CopyRow { handle, buffer: 6, words: ranges.mutable_state_words.clone() });
            let structural = if self.training_structural_needed(&mut snapshot) {
                let start = copies.len();
                let (plan_w, weight_w) = structural_ranges(&ranges, snapshot.brain_slot.record());
                copies.push(CopyRow { handle, buffer: 2, words: plan_w });
                copies.push(CopyRow { handle, buffer: 3, words: weight_w });
                Some(start)
            } else {
                None
            };
            rows.push((snapshot, ranges, mutable, structural));
        }
        let sizes: Vec<_> = copies.iter().map(|c| u64::from(c.words.end - c.words.start) * 4).collect();
        let packets = packets(&sizes, self.device.limits().max_buffer_size.min(TRAINING_CAPTURE_STAGING_BYTES))?;
        let mut words = vec![None; copies.len()];
        let before = self.mutable_slot_readback_counters.snapshot();
        for packet in packets {
            let sources = copies[packet.clone()]
                .iter()
                .map(|c| Ok((self.bucket_for_handle(c.handle)?.buffers.neural_buffers()[c.buffer], c.words.clone())))
                .collect::<Result<Vec<_>, ContractError>>()?;
            let captured = crate::closed_loop_sleep::read_gpu_word_ranges(
                &self.device,
                &self.queue,
                &sources,
                "training-population-readback",
                Some(&self.mutable_slot_readback_counters),
                &self.readback_staging_pool,
            )?;
            for (index, row) in packet.zip(captured) {
                words[index] = Some(row);
            }
        }
        let mut result = Vec::with_capacity(rows.len());
        for (mut snapshot, ranges, mutable, structural) in rows {
            snapshot.mutable_words = words[mutable].take().ok_or(ERR_UNAVAIL)?;
            ranges.capture_vnext_kv(&snapshot.mutable_words, &mut snapshot.v11).map_err(map_gpu_contract_error)?;
            if let Some(i) = structural {
                let plan = words[i].as_ref().ok_or(ERR_UNAVAIL)?;
                let weights = words[i + 1].as_ref().ok_or(ERR_UNAVAIL)?;
                self.attach_training_structural(&mut snapshot, &ranges, plan, weights)?;
            }
            result.push(snapshot);
        }
        let after = self.mutable_slot_readback_counters.snapshot();
        self.training_capture_metrics.batch_captures += u64::from(!requests.is_empty());
        self.training_capture_metrics.captured_rows += result.len() as u64;
        self.training_capture_metrics.readback_submissions += after.calls - before.calls;
        self.training_capture_metrics.bytes_copied += after.bytes - before.bytes;
        Ok(result)
    }

    pub fn capture_training_state(&mut self, handle: GpuBrainHandle, tick: Tick) -> ContractResult<Snapshot> {
        self.require_production()?;
        let (mut snapshot, ranges) = self.training_snapshot_metadata(handle, tick)?;
        snapshot.mutable_words = self.read_slot_mutable_words(handle, &ranges)?;
        ranges.capture_vnext_kv(&snapshot.mutable_words, &mut snapshot.v11).map_err(map_gpu_contract_error)?;
        if self.training_structural_needed(&mut snapshot) {
            let neural = self.bucket_for_handle(handle)?.buffers.neural_buffers();
            let (plan_w, weight_w) = structural_ranges(&ranges, snapshot.brain_slot.record());
            let mut captured = crate::closed_loop_sleep::read_gpu_word_ranges(
                &self.device,
                &self.queue,
                &[(neural[2], plan_w), (neural[3], weight_w)],
                "training-structural-readback",
                None,
                &self.readback_staging_pool,
            )?;
            let weights = captured.pop().ok_or(ERR_UNAVAIL)?;
            let plan = captured.pop().ok_or(ERR_UNAVAIL)?;
            self.attach_training_structural(&mut snapshot, &ranges, &plan, &weights)?;
        }
        Ok(snapshot)
    }

    fn training_snapshot_metadata(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> ContractResult<(Snapshot, GpuFixedSlotRanges)> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let bucket = self.bucket_for_handle_mut(handle)?;
        let side = bucket.pipelines.slot_active_side(handle.slot, handle.generation).map_err(map_gpu_contract_error)?;
        let resident = bucket.slots[handle.slot as usize].as_mut().ok_or(ERR_OWN)?;
        let snap = Snapshot {
            handle,
            tick: tick.raw(),
            logical_dispatch_generation: resident.logical_dispatch_generation,
            active_activation_side: side,
            active_weight_generation: resident.banks.active_weight_generation,
            active_weight_bank: resident.banks.active_weight_bank,
            phenotype: shared_training_phenotype(&mut resident.training_phenotype, handle, &resident.phenotype),
            brain_slot: resident.brain_slot.clone(),
            v11: resident.v11.checkpoint(),
            mutable_word_base: resident.ranges.mutable_state_words.start,
            mutable_words: Vec::new(),
            structural_synapses: Vec::new(),
        };
        Ok((snap, resident.ranges.clone()))
    }

    fn training_structural_needed(&self, snapshot: &mut Snapshot) -> bool {
        if snapshot.brain_slot.record().synapse_count as usize <= snapshot.phenotype.synapses().len() {
            return false;
        }
        let h = snapshot.handle;
        let key = (h.class_id.raw(), h.slot, h.generation, h.organism_id.raw());
        if let Some(cached) = self.training_structural_cache.get(&key) {
            if cached.slot == snapshot.brain_slot && cached.structural == snapshot.v11.structural {
                snapshot.structural_synapses = cached.synapses.clone();
                return false;
            }
        }
        true
    }

    fn attach_training_structural(
        &mut self,
        snapshot: &mut Snapshot,
        ranges: &GpuFixedSlotRanges,
        plan: &[u32],
        weights: &[u32],
    ) -> ContractResult<()> {
        let h = snapshot.handle;
        let (inherited, live) =
            (snapshot.phenotype.synapses().len(), snapshot.brain_slot.record().synapse_count as usize);
        let key = (h.class_id.raw(), h.slot, h.generation, h.organism_id.raw());
        let (plan_base, weight_base) =
            (ranges.layout.target_offset_words.start, ranges.layout.genetic_weight_words.start);
        let recurrent = snapshot.brain_slot.record().recurrent_synapse_count;
        let get_plan =
            |w: u32| usize::try_from(w - plan_base).ok().and_then(|i| plan.get(i).copied()).ok_or(ERR_UNAVAIL);
        let get_wt = |w: u32| weights.get((w - weight_base) as usize).copied().ok_or(ERR_UNAVAIL);
        for target in 0..snapshot.brain_slot.record().neuron_count {
            let begin = get_plan(ranges.layout.target_offset_words.start + target)?;
            let end = get_plan(ranges.layout.target_offset_words.start + target + 1)?;
            bail_if!(end > recurrent || begin > end, ERR_UNAVAIL);
            for cursor in begin..end {
                let alpha = get_wt(ranges.layout.alpha_words.start + cursor)?;
                if alpha != (-0.0_f32).to_bits() {
                    continue;
                }
                snapshot.structural_synapses.push(crate::training_rollout::GpuTrainingStructuralSynapse {
                    slot_index: cursor,
                    source: get_plan(ranges.layout.source_index_words.start + cursor)?,
                    target,
                    route: get_plan(ranges.layout.route_index_words.start + cursor)?,
                    genetic_weight: f32::from_bits(get_wt(ranges.layout.genetic_weight_words.start + cursor)?),
                    alpha: f32::from_bits(alpha),
                });
            }
        }
        bail_if!(snapshot.structural_synapses.len() != live - inherited, ERR_UNAVAIL);
        self.training_structural_cache.insert(
            key,
            TrainingStructuralCache {
                slot: snapshot.brain_slot.clone(),
                structural: snapshot.v11.structural.clone(),
                synapses: snapshot.structural_synapses.clone(),
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packets_keep_all_fifty_rows_in_order_and_split_only_for_bytes() {
        assert_eq!(packets(&[4; 50], 256).unwrap(), vec![0..50]);
        assert_eq!(packets(&[4; 50], 128).unwrap(), vec![0..32, 32..50]);
        assert_eq!(packets(&[4, 8, 12, 4], 16).unwrap(), vec![0..2, 2..4]);
        assert!(packets(&[], 16).unwrap().is_empty());
        for bytes in [0, 3, 20, u64::MAX] {
            assert!(packets(&[bytes], 16).is_err());
        }
        assert!(packets(&[4], 0).is_err());
    }
}

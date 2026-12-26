//! Detach the local packing from the logical IDs before transporting a sealed
//! snapshot. Structural insertions sit at the end of each target's CSR row.
use super::{ensure, Result};
use alife_core::{BrainPhenotype, PhenotypeGrowthMigration};
use alife_gpu_backend::{
    GpuBrainCheckpointParts, GpuBrainCheckpointSnapshot, GpuLiveTopologyCheckpointV1, GpuPhenotypeUpload,
    GpuReplayEventRecord, GpuReplaySynapseSpanRecord,
};
use bytemuck::Zeroable;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedBrain {
    pub canonical_digest: [u64; 4],
    pub topology_digest: [u64; 4],
    // The native physical plan digest intentionally omits v11 causal state.
    pub v11_sha256: String,
    pub parts: GpuBrainCheckpointParts,
}

impl SealedBrain {
    /// Bind an already detached snapshot to its original N2048 execution
    /// plan. Recompile before accepting physical row numbers from that plan.
    pub fn from_snapshot(
        snapshot: GpuBrainCheckpointSnapshot,
        source: &BrainPhenotype,
        topology: &GpuLiveTopologyCheckpointV1,
    ) -> Result<Self> {
        let canonical = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(source, topology.v11_checkpoint.clone())?;
        ensure(
            source.brain_class_id() == alife_core::BrainCapacityClass::N2048_ID && canonical == *topology,
            "snapshot topology differs from the source plan",
        )?;
        Self::seal(snapshot, &Layout::new(source, canonical)?)
    }

    fn seal(snapshot: GpuBrainCheckpointSnapshot, layout: &Layout) -> Result<Self> {
        let sealed = Self {
            canonical_digest: snapshot.canonical_digest(),
            topology_digest: layout.topology.canonical_digest,
            v11_sha256: super::sha256(&serde_json::to_vec(&layout.topology.v11_checkpoint)?),
            parts: snapshot.into_parts(),
        };
        sealed.open(layout)?;
        Ok(sealed)
    }

    fn open(&self, layout: &Layout) -> Result<GpuBrainCheckpointSnapshot> {
        let p = &self.parts;
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(p.clone())?;
        ensure(
            self.canonical_digest == snapshot.canonical_digest()
                && self.topology_digest == layout.topology.canonical_digest
                && self.v11_sha256 == super::sha256(&serde_json::to_vec(&layout.topology.v11_checkpoint)?)
                && p.pending_eligibility.is_none()
                && p.phenotype_hash == layout.brain.phenotype_hash()
                && p.activation_a_bits.len() == layout.brain.neuron_count() as usize
                && p.recurrent_eligibility_bank_0_bits.len() == layout.topology.recurrent_synapse_count as usize
                && p.lifetime_bank_0_bits.len() == layout.topology.total_synapse_count as usize
                && p.replay_events.len() == layout.brain.replay_capture_plan().event_capacity() as usize
                && p.replay_spans.iter().map(|s| s.local_synapse_id).eq(layout.capture.iter().copied()),
            "snapshot digest, bank shape, replay addresses or transaction boundary invalid",
        )?;
        Ok(snapshot)
    }
}

pub(super) struct Layout<'a> {
    pub brain: &'a BrainPhenotype,
    pub topology: GpuLiveTopologyCheckpointV1,
    pub local: Vec<usize>,
    pub structural: Vec<usize>,
    pub capture: Vec<u32>,
}

impl<'a> Layout<'a> {
    pub fn new(brain: &'a BrainPhenotype, topology: GpuLiveTopologyCheckpointV1) -> Result<Self> {
        // A physical slot can hold more branches than the genome allows.
        // Match the native restore_v11 boundary even in a detached plan.
        ensure(
            topology.v11_checkpoint.dendritic_branches.branches().len()
                <= usize::from(brain.cognitive_architecture().dendritic_branch_capacity()),
            "expressed branches exceed the inherited allowance",
        )?;
        let upload = GpuPhenotypeUpload::try_from(brain)?;
        let mut packed = Vec::with_capacity(brain.synapses().len());
        let mut structural = Vec::new();
        for (old, new) in upload.target_offsets.windows(2).zip(topology.target_offsets.windows(2)) {
            let end = new[0].checked_add(old[1] - old[0]).ok_or("CSR offset overflow")?;
            ensure(end <= new[1], "lost a recurrent row")?;
            packed.extend(new[0]..end);
            structural.extend((end..new[1]).map(|id| id as usize));
        }
        packed.extend(topology.recurrent_synapse_count..topology.total_synapse_count);
        ensure(
            packed.len() == brain.synapses().len()
                && structural.len() == topology.v11_checkpoint.structural.connection_count(),
            "unexpected physical topology shape",
        )?;
        let local: Vec<_> = upload.canonical_to_local_synapse.iter().map(|&i| packed[i as usize] as usize).collect();
        for (row, &id) in brain.synapses().iter().zip(&local) {
            ensure(
                row.genetic_weight().to_bits() == topology.genetic_weight_bits[id]
                    && row.alpha().to_bits() == topology.alpha_bits[id],
                "packed foundation bits changed",
            )?;
        }
        let capture = upload.replay_capture_local_synapse_ids.iter().map(|&i| packed[i as usize]).collect();
        Ok(Self { brain, topology, local, structural, capture })
    }

    // A device-free template models the zero state before first dispatch. It
    // is never submitted to a GPU or presented as an actual device capture.
    pub fn empty_parts(&self, organism_id: alife_core::OrganismId, tick: alife_core::Tick) -> GpuBrainCheckpointParts {
        let n = self.brain.neuron_count() as usize;
        let r = self.topology.recurrent_synapse_count as usize;
        let d = self.topology.decoder_synapse_count as usize;
        let count = self.brain.replay_capture_plan().event_capacity();
        GpuBrainCheckpointParts {
            schema_version: alife_gpu_backend::GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
            organism_id,
            phenotype_hash: self.brain.phenotype_hash(),
            checkpoint_tick: tick,
            active_activation_side: 0,
            logical_dispatch_generation: 1,
            activation_a_bits: vec![0; n],
            activation_b_bits: vec![0; n],
            neuron_homeostasis_bits: vec![0; 2 * n],
            active_weight_generation: 1,
            active_weight_bank: 0,
            lifetime_bank_0_bits: vec![0; r + d],
            lifetime_bank_1_bits: vec![0; r + d],
            fast_bank_0_bits: vec![0; r + d],
            fast_bank_1_bits: vec![0; r + d],
            active_eligibility_generation: 1,
            inactive_eligibility_generation: 0,
            active_eligibility_bank: 0,
            learning_transaction_generation: 1,
            recurrent_eligibility_bank_0_bits: vec![0; r],
            recurrent_eligibility_bank_1_bits: vec![0; r],
            decoder_eligibility_bank_0_bits: vec![0; d],
            decoder_eligibility_bank_1_bits: vec![0; d],
            replay_journal_generation: 1,
            replay_journal_cursor: 0,
            replay_journal_event_count: 0,
            replay_events: vec![GpuReplayEventRecord::zeroed(); count as usize],
            replay_spans: self
                .capture
                .iter()
                .enumerate()
                .map(|(i, &id)| GpuReplaySynapseSpanRecord {
                    local_synapse_id: id,
                    sample_start: i as u32 * count,
                    sample_count: 0,
                    reserved: 0,
                })
                .collect(),
            replay_samples: vec![0; self.capture.len() * count as usize],
            last_learning_replay_key: None,
            pending_eligibility: None,
        }
    }

    pub fn transport(
        &self,
        snapshot: &SealedBrain,
        next: &Layout,
        migration: &PhenotypeGrowthMigration,
    ) -> Result<SealedBrain> {
        let old = snapshot.open(self)?;
        let template = GpuBrainCheckpointSnapshot::try_from_parts(
            next.empty_parts(snapshot.parts.organism_id, snapshot.parts.checkpoint_tick),
        )?;
        let result = old.transport_growth_anchors(
            &template,
            &migration.receipt,
            self.brain,
            next.brain,
            &self.topology,
            &next.topology,
        )?;
        let grown = SealedBrain::seal(result, next)?;
        // Independent check using the logical inverse, including both inactive
        // banks, newly inserted structural rows and the physical replay journal.
        let a = &snapshot.parts;
        let b = &grown.parts;
        let mut physical = vec![usize::MAX; a.lifetime_bank_0_bits.len()];
        for (i, &j) in migration.receipt.source_to_target_synapses.iter().enumerate() {
            physical[self.local[i]] = next.local[j as usize];
        }
        for (&i, &j) in self.structural.iter().zip(&next.structural) {
            physical[i] = j;
        }
        let map = &migration.receipt.source_to_target_neurons;
        let neurons: Vec<_> = map.iter().map(|&id| id as usize).collect();
        let homeostasis: Vec<_> = neurons.iter().flat_map(|i| [2 * i, 2 * i + 1]).collect();
        let (recurrent, decoder) = physical.split_at(self.topology.recurrent_synapse_count as usize);
        let decoder: Vec<_> = decoder
            .iter()
            .map(|id| {
                id.checked_sub(next.topology.recurrent_synapse_count as usize)
                    .ok_or("decoder mapped into a recurrent row")
            })
            .collect::<std::result::Result<_, _>>()?;
        macro_rules! check {
            ($indices:expr, $($field:ident),+) => {$(
                ensure(scattered(&a.$field, $indices, b.$field.len())? == b.$field, stringify!($field))?;
            )+};
        }
        check!(&neurons, activation_a_bits, activation_b_bits);
        check!(&homeostasis, neuron_homeostasis_bits);
        check!(&physical, lifetime_bank_0_bits, lifetime_bank_1_bits, fast_bank_0_bits, fast_bank_1_bits);
        check!(recurrent, recurrent_eligibility_bank_0_bits, recurrent_eligibility_bank_1_bits);
        check!(&decoder, decoder_eligibility_bank_0_bits, decoder_eligibility_bank_1_bits);
        let count = a.replay_events.len();
        for old in &a.replay_spans {
            let id = physical[old.local_synapse_id as usize] as u32;
            let i = next.capture.binary_search(&id).map_err(|_| "replay lost its synapse")?;
            let new = b.replay_spans[i];
            let (x, y) = (old.sample_start as usize, new.sample_start as usize);
            ensure(
                old.sample_count == new.sample_count
                    && a.replay_samples[x..x + count] == b.replay_samples[y..y + count],
                "replay sample mismatch",
            )?;
        }
        ensure(
            a.replay_events == b.replay_events
                && a.active_weight_bank == b.active_weight_bank
                && a.active_eligibility_bank == b.active_eligibility_bank
                && a.active_activation_side == b.active_activation_side
                && a.active_weight_generation == b.active_weight_generation
                && a.active_eligibility_generation == b.active_eligibility_generation
                && a.inactive_eligibility_generation == b.inactive_eligibility_generation
                && a.checkpoint_tick == b.checkpoint_tick
                && a.organism_id == b.organism_id
                && a.last_learning_replay_key.map(|k| (k.organism_id, k.sequence_id))
                    == b.last_learning_replay_key.map(|k| (k.organism_id, k.sequence_id))
                && a.learning_transaction_generation == b.learning_transaction_generation
                && a.replay_journal_generation == b.replay_journal_generation
                && a.replay_journal_cursor == b.replay_journal_cursor
                && a.replay_journal_event_count == b.replay_journal_event_count
                && a.logical_dispatch_generation == b.logical_dispatch_generation,
            "clock or bank selection changed",
        )?;
        Ok(grown)
    }
}

pub(super) fn scattered<T: Copy + Default>(source: &[T], map: &[usize], len: usize) -> Result<Vec<T>> {
    ensure(map.len() == source.len(), "mismatched plane length")?;
    let mut output = vec![T::default(); len];
    let mut seen = vec![false; len];
    for (&index, &value) in map.iter().zip(source) {
        ensure(index < len && !std::mem::replace(&mut seen[index], true), "invalid or aliased growth anchor")?;
        output[index] = value;
    }
    Ok(output)
}

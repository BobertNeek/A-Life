//! Read-only, device-free structural census of sealed world snapshots.
//!
//! cargo run --locked -j 1 -p alife_runtime --example structural_development -- [--probe-retained] SNAPSHOT_DIR ...
//! One JSON line per resident per snapshot. Compare by world, birth and organism,
//! never by packed slot. The optional probe replays a *copy* of the structural
//! graph and checks a subsequent empty phase. It does not simulate sleep.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::Path,
};

use alife_core::{
    BoundedReplayBatch, BrainCapacityClass, BrainPhenotype, CoactivationEvidence, LobeKind,
    BOUNDED_REPLAY_BATCH_SCHEMA_VERSION,
};
use alife_gpu_backend::{GpuLiveTopologyCheckpointV1, GpuSynapseLearningMetadata, GpuV11CausalState, GpuV11Checkpoint};
use alife_runtime::{GpuCheckpointAssetStore, GpuDurableSaveManifest};
use alife_world::persistence::{
    AssetManifest, GpuBrainAssetRef, GpuBrainSaveState, PortableActivationBanksV1, PortableAssetDigest,
    PortableDualWeightBankV1, PortableReplayJournalV1, GPU_BRAIN_WEIGHT_LAYER_FAST, GPU_BRAIN_WEIGHT_LAYER_LIFETIME,
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Assets<'a> {
    root: &'a Path,
    manifest: &'a AssetManifest,
}

impl Assets<'_> {
    fn read<T: DeserializeOwned>(&self, reference: &GpuBrainAssetRef) -> Result<T> {
        let entry = self.manifest.entries.iter().find(|e| e.asset_id == reference.asset_id).ok_or("missing asset")?;
        let bytes = fs::read(self.root.join(&entry.relative_path))?;
        if entry.digest != reference.digest || PortableAssetDigest::for_bytes(&bytes) != reference.digest {
            return Err(format!("changed asset {}", entry.asset_id).into());
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn weights(&self, brain: &GpuBrainSaveState, count: u32, layer: u16) -> Result<Vec<u32>> {
        let reference = match layer {
            GPU_BRAIN_WEIGHT_LAYER_FAST => &brain.fast_weights,
            GPU_BRAIN_WEIGHT_LAYER_LIFETIME => &brain.lifetime_weights,
            _ => return Err("unknown layer".into()),
        };
        let bank: PortableDualWeightBankV1 = self.read(reference)?;
        bank.validate()?;
        if bank.phenotype_hash != brain.phenotype_hash
            || bank.layer_raw != layer
            || bank.synapse_count != count
            || bank.active_generation != brain.active_weight_generation
            || bank.active_bank != brain.active_weight_bank
        {
            return Err("weight bank does not belong to this checkpoint".into());
        }
        Ok(if bank.active_bank == 0 { bank.bank_0_bits } else { bank.bank_1_bits })
    }
}

#[derive(Deserialize)]
struct Replay {
    journal: PortableReplayJournalV1,
}

fn replay_batch(
    journal: PortableReplayJournalV1,
    brain: &GpuBrainSaveState,
    phenotype: &BrainPhenotype,
    synapses: u32,
) -> Result<BoundedReplayBatch> {
    journal.validate()?;
    let plan = phenotype.replay_capture_plan();
    if journal.phenotype_hash != brain.phenotype_hash
        || journal.replay_capture_plan_digest != plan.canonical_digest()
        || journal.generation != brain.replay_journal_generation
        || journal.event_count != brain.replay_journal_event_count
        || journal.cursor != brain.replay_journal_cursor
        || journal.event_capacity != plan.event_capacity()
        || journal.sample_capacity != plan.sample_capacity()
    {
        return Err("replay does not belong to this checkpoint".into());
    }
    // Portable journals already contain chronological, compact spans.
    let mut batch = BoundedReplayBatch {
        schema_version: BOUNDED_REPLAY_BATCH_SCHEMA_VERSION,
        events: journal.events,
        synapse_spans: journal.synapse_spans,
        eligibility_samples: journal.eligibility_samples,
        canonical_digest: [0; 4],
    };
    batch.canonical_digest = batch.recompute_canonical_digest()?;
    batch.validate_contract(plan.event_capacity(), plan.sample_capacity(), synapses)?;
    Ok(batch)
}

fn endpoints(words: &[u32], index: usize) -> Result<(u32, u32)> {
    const STRIDE: usize = size_of::<GpuSynapseLearningMetadata>() / size_of::<u32>();
    let row = GpuSynapseLearningMetadata::from_words(
        words.get(index * STRIDE..(index + 1) * STRIDE).ok_or("missing metadata")?,
    )?;
    if row.global_synapse_id as usize != index {
        return Err("shifted live replay address".into());
    }
    Ok((row.source_neuron, row.target_neuron))
}

// Only inserted recurrent synapses carry the negative-zero alpha marker.
// Matching the target and source alone could credit a parallel genetic slot.
fn structural_slots(live: &GpuLiveTopologyCheckpointV1) -> Result<BTreeSet<usize>> {
    let v11 = &live.v11_checkpoint;
    let slots: BTreeSet<_> =
        (0..live.recurrent_synapse_count as usize).filter(|&i| live.alpha_bits[i] == (-0.0_f32).to_bits()).collect();
    let physical = slots
        .iter()
        .map(|&i| {
            let (src, dst) = endpoints(&live.synapse_learning_metadata_words, i)?;
            Ok((src, dst, live.route_indices[i], live.genetic_weight_bits[i]))
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let spans: BTreeSet<_> = v11
        .sparse_spans
        .iter()
        .flat_map(|s| &s.edges)
        .map(|e| (e.source, e.target, e.route, e.weight.to_bits()))
        .collect();
    let expected: BTreeSet<_> = v11.structural.connections().map(|(s, t, w)| (s, t, w.to_bits())).collect();
    if physical != spans
        || slots.len() != expected.len()
        || slots.len() != v11.sparse_spans.iter().map(|s| s.edges.len()).sum::<usize>()
        || spans.iter().map(|&(s, t, _, w)| (s, t, w)).collect::<BTreeSet<_>>() != expected
    {
        return Err("core, sparse spans and live structural slots disagree".into());
    }
    Ok(slots)
}

fn replay_counts(
    phenotype: &BrainPhenotype,
    live: &GpuLiveTopologyCheckpointV1,
    slots: &BTreeSet<usize>,
    batch: &BoundedReplayBatch,
) -> Result<(Value, Vec<CoactivationEvidence>)> {
    let reserve =
        phenotype.lobe_layout().region(LobeKind::FlexibleReserve).filter(|r| r.enabled).ok_or("no reserve")?;
    let mut addresses = BTreeMap::new();
    let mut sampled = 0;
    let mut reserve_pairs = BTreeSet::new();
    let mut nonzero_spans = 0;
    let mut nonzero_samples = 0;
    for span in &batch.synapse_spans {
        let index = span.local_synapse_id as usize;
        let pair = endpoints(&live.synapse_learning_metadata_words, index)?;
        addresses.insert(index, pair);
        sampled += usize::from(slots.contains(&index) && span.sample_count > 0);
        let start = span.sample_start as usize;
        let samples = &batch.eligibility_samples[start..start + span.sample_count as usize];
        let count = samples.iter().filter(|s| s.eligibility_q15 != 0).count();
        if count > 0 {
            nonzero_spans += 1;
            nonzero_samples += count;
            if reserve.contains_neuron(pair.1) {
                reserve_pairs.insert(pair);
            }
        }
    }
    // Match apply_v11_sleep_structural_phase_with_reserve_scope: filtering
    // targets before pairing is different from counting reserve destinations.
    let all = batch.structural_evidence(phenotype, true, |i| addresses.get(&i).copied());
    let scoped = batch.structural_evidence(phenotype, false, |i| {
        addresses.get(&i).copied().filter(|&(_, t)| reserve.contains_neuron(t))
    });
    let counts = json!({
        "events": batch.events.len(), "spans": batch.synapse_spans.len(),
        "nonzero_spans": nonzero_spans, "nonzero_samples": nonzero_samples,
        "directly_sampled_structural_slots": sampled, "nonzero_reserve_pairs": reserve_pairs,
        "proposals": all.len(), "proposals_to_reserve": all.iter().filter(|e| reserve.contains_neuron(e.target)).count(),
        "reserve_only_proposals": scoped.len(),
    });
    Ok((counts, all))
}

fn probe(
    phenotype: &BrainPhenotype,
    checkpoint: &GpuV11Checkpoint,
    evidence: &[CoactivationEvidence],
) -> Result<Value> {
    let mut state = GpuV11CausalState::restore(checkpoint.clone())?;
    let mut phases = Vec::new();
    for proposals in [evidence, &[]] {
        let work = state.apply_structural_phase(proposals)?.structural;
        let mut copy = state.checkpoint();
        let pending = copy.pending_lifetime_synapse.take();
        let plan = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(phenotype, copy.clone())?;
        let slots = structural_slots(&plan)?;
        phases.push(
            json!({"proposals": proposals.len(), "accepted": pending, "work": work, "compiled_slots": slots.len()}),
        );
        if work.candidates_kept == 0 {
            break;
        }
        state = GpuV11CausalState::restore(copy)?;
    }
    Ok(json!(phases))
}

fn snapshot(dir: &Path, probe_retained: bool) -> Result<()> {
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(dir.join("save.json"), dir.join("assets"))?;
    let save = &loaded.save;
    let records = save.world.organism_records.as_ref().ok_or("missing developmental records")?;
    let assets = Assets { root: manifest.asset_root(), manifest: &save.assets };
    let store = GpuCheckpointAssetStore::new(assets.root)?;
    for creature in &save.creatures {
        let Some(brain) = &creature.gpu_brain else { continue };
        let life = records.iter().find(|r| r.organism_id() == creature.organism_id).ok_or("missing resident")?;
        let exact = store.read_exact_cognitive_state(
            assets.manifest,
            brain.exact_cognitive_state.as_ref().ok_or("missing exact cognition")?,
        )?;
        let phenotype: BrainPhenotype = assets.read(&brain.immutable_phenotype)?;
        let live: GpuLiveTopologyCheckpointV1 =
            assets.read(brain.live_structural_topology.as_ref().ok_or("missing live topology")?)?;
        let capacity = BrainCapacityClass::production_for_id(brain.capacity_class_id)?;
        live.validate_for_capacity(&capacity)?;
        let v11 = &live.v11_checkpoint;
        if exact.organism_id != creature.organism_id
            || brain.organism_id != creature.organism_id
            || exact.checkpoint_tick != brain.checkpoint_tick
            || brain.checkpoint_tick != save.world.tick
            || exact.sleep_state != brain.sleep
            || phenotype.phenotype_hash() != brain.phenotype_hash
            || live.phenotype_hash != brain.phenotype_hash
            || exact.structural_plasticity != v11.structural
            || exact.dendritic_branches != v11.dendritic_branches
        {
            return Err("inconsistent resident checkpoint".into());
        }
        let slots = structural_slots(&live)?;
        let batch = replay_batch(
            assets.read::<Replay>(&brain.replay_journal)?.journal,
            brain,
            &phenotype,
            live.total_synapse_count,
        )?;
        let reserve =
            phenotype.lobe_layout().region(LobeKind::FlexibleReserve).filter(|r| r.enabled).ok_or("no reserve")?;
        let (replay, proposals) = replay_counts(&phenotype, &live, &slots, &batch)?;
        let activation: PortableActivationBanksV1 = assets.read(&brain.activation_state)?;
        activation.validate()?;
        if activation.phenotype_hash != brain.phenotype_hash || activation.neuron_count != phenotype.neuron_count() {
            return Err("activation does not belong to this checkpoint".into());
        }
        let active =
            if activation.active_side == 0 { activation.activation_a_bits } else { activation.activation_b_bits };
        let nonzero_activation = active
            .iter()
            .enumerate()
            .filter(|&(i, &b)| reserve.contains_neuron(i as u32) && f32::from_bits(b) != 0.0)
            .count();
        let mut reserve_targets = BTreeSet::new();
        let mut reserve_sources = BTreeSet::new();
        let mut reserve_incoming = Vec::new();
        for i in 0..live.recurrent_synapse_count as usize {
            let (source, target) = endpoints(&live.synapse_learning_metadata_words, i)?;
            if reserve.contains_neuron(source) {
                reserve_sources.insert(source);
            }
            if reserve.contains_neuron(target) {
                reserve_targets.insert(target);
                reserve_incoming.push(i);
            }
        }
        let weights = |layer| -> Result<Value> {
            let bits = assets.weights(brain, live.total_synapse_count, layer)?;
            let nonzero = |&&i: &&usize| f32::from_bits(bits[i]) != 0.0;
            Ok(json!({
                "nonzero": bits.iter().filter(|&&b| f32::from_bits(b) != 0.0).count(),
                "reserve_incoming_nonzero": reserve_incoming.iter().filter(nonzero).count(),
                "structural_nonzero": slots.iter().filter(nonzero).count(),
            }))
        };
        let birth = GpuV11Checkpoint::canonical_for_phenotype(&phenotype)?;
        let mut row = json!({
            "world_seed": save.world.seed, "tick": save.world.tick, "organism": brain.organism_id,
            "genome": creature.genome_id, "birth_tick": life.birth_tick(),
            "development": life.biochemistry().development,
            "sleep": brain.sleep, "sleep_work_units": life.sleep_work_units(),
            "structural": {
                "limits": v11.structural.config(), "candidates": v11.structural.candidate_count(),
                "slots": slots.len(), "physical_capacity": capacity.execution().max_total_synapses() - phenotype.budgets().global.total_synapses,
                "spans": v11.sparse_spans, "last_work": v11.work.structural,
                "edit_receipts": exact.structural_edit_receipts.len(),
                "reserve_targets": v11.structural.connections().filter(|&(_, t, _)| reserve.contains_neuron(t)).count(),
            },
            "branches": {"limit": phenotype.cognitive_architecture().dendritic_branch_capacity(),
                "count": v11.dendritic_branches.branches().len(), "matches_birth": birth.dendritic_branches == v11.dendritic_branches},
            "inherited_sparse_edges_match": birth.vnext_sparse_edges == v11.vnext_sparse_edges,
            "reserve": {"neurons": reserve.len, "wired_targets": reserve_targets.len(), "incoming": reserve_incoming.len(),
                "wired_sources": reserve_sources.len(), "nonzero_activation": nonzero_activation,
                "branches": v11.dendritic_branches.branches().iter().filter(|b| reserve.contains_neuron(b.target)).count()},
            "fast": weights(GPU_BRAIN_WEIGHT_LAYER_FAST)?, "lifetime": weights(GPU_BRAIN_WEIGHT_LAYER_LIFETIME)?,
            "replay": replay,
        });
        if probe_retained && !proposals.is_empty() {
            row["offline_replay_then_empty_phase"] = probe(&phenotype, v11, &proposals)?;
        }
        println!("{row}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    let probe_retained = args.next_if(|arg| arg == "--probe-retained").is_some();
    if args.peek().is_none() {
        return Err("expected [--probe-retained] SNAPSHOT_DIR ...".into());
    }
    for dir in args {
        let path = Path::new(&dir);
        snapshot(path, probe_retained).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick};

    #[test]
    fn count_only_inserted_slots_and_reject_a_missing_route() {
        let capacity = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(211, capacity.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &dev, SensorProfile::GroundedTerrainVisionV1).unwrap();
        let birth = GpuV11Checkpoint::canonical_for_phenotype(&phenotype).unwrap();
        let base = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&phenotype, birth.clone()).unwrap();
        assert!(structural_slots(&base).unwrap().is_empty());
        let proposal = |source, target| CoactivationEvidence {
            region: 0,
            source,
            target,
            coactivation: 1,
            eligibility: 100,
            concept_gap_support: 0,
        };
        let evidence = [proposal(0, 1072), proposal(256, 1776)];
        let phases = probe(&phenotype, &birth, &evidence).unwrap();
        assert_eq!(phases[0]["compiled_slots"], 1);
        assert_eq!(phases[1]["compiled_slots"], 2);
        assert_eq!(phases[1]["proposals"], 0);
        assert_eq!(phases[1]["work"]["pruned_edges"], 0);
        assert!(birth.sparse_spans.is_empty());
        let mut state = GpuV11CausalState::restore(birth).unwrap();
        state.apply_structural_phase(&evidence[..1]).unwrap();
        let mut checkpoint = state.checkpoint();
        checkpoint.pending_lifetime_synapse = None;
        let mut grown = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&phenotype, checkpoint).unwrap();
        let slots = structural_slots(&grown).unwrap();
        let slot = *slots.first().unwrap();
        assert_eq!(endpoints(&grown.synapse_learning_metadata_words, slot).unwrap(), (0, 1072));
        assert!(slots.iter().all(|&i| i < grown.recurrent_synapse_count as usize));
        assert_eq!(grown.total_synapse_count, base.total_synapse_count + 1);
        let mut retained_weights = grown.genetic_weight_bits.clone();
        retained_weights.remove(slot);
        assert_eq!(retained_weights, base.genetic_weight_bits);
        grown.v11_checkpoint.sparse_spans.clear();
        assert!(structural_slots(&grown).is_err());
    }
}

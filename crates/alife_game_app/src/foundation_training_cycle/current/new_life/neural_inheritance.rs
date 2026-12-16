//! Explicit acquired-neural inheritance. Live coordinates are copied exactly;
//! global Adam stays in its existing canonical coordinates.
use super::*;
use alife_core::BrainPhenotype;
use alife_gpu_backend::GpuLiveTopologyCheckpointV1;
use alife_training::{CurrentLifeCheckpointV1, NewLifeNeuralInheritanceV1};
use alife_world::{persistence::*, PortableSaveFile};

fn read_asset(
    life: &CurrentLifeCheckpointV1,
    save: &PortableSaveFile,
    reference: &GpuBrainAssetRef,
) -> Result<Vec<u8>> {
    let mut entries = save.assets.entries.iter().filter(|e| e.asset_id == reference.asset_id);
    let entry = entries.next().ok_or("retained-neural asset missing")?;
    check!(
        entries.next().is_none() && entry.digest == reference.digest && entry.presence == AssetPresence::Required,
        "retained-neural asset identity is ambiguous or changed"
    );
    let bytes = life.asset_bytes(&entry.relative_path)?;
    check!(
        PortableAssetDigest::for_bytes(&bytes) == reference.digest && entry.size_bytes == Some(bytes.len() as u64),
        "retained-neural asset bytes differ from manifest"
    );
    Ok(bytes)
}

pub(super) struct RetainedNeural {
    topology_bytes: Vec<u8>,
    lifetime_bytes: Vec<u8>,
    fast_bytes: Vec<u8>,
    pub(super) topology: GpuLiveTopologyCheckpointV1,
    pub(super) exact: ExactCognitiveCheckpointState,
    lifetime: PortableDualWeightBankV1,
    fast: PortableDualWeightBankV1,
}

impl RetainedNeural {
    pub(super) fn read(source: &CurrentTrainingCheckpointV1) -> Result<Self> {
        let life = source.life.as_ref().ok_or("retained-neural source private state missing")?;
        let save = PortableSaveFile::from_json_str(&life.world_json)?;
        check!(save.creatures.len() == 1, "retained-neural source must have one individual");
        let brain = save.creatures[0].gpu_brain.as_ref().ok_or("retained-neural GPU checkpoint missing")?;
        check!(
            brain.schema_version == GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION
                && brain.pending_eligibility.is_none()
                && brain.pending_experience_transaction.is_none()
                && brain.memory.retained_learning.is_none(),
            "retained-neural transfer requires a current sealed checkpoint with no pending outcome credit; preserve the source"
        );
        let topology_bytes =
            read_asset(life, &save, brain.live_structural_topology.as_ref().ok_or("retained live topology missing")?)?;
        let topology: GpuLiveTopologyCheckpointV1 = serde_json::from_slice(&topology_bytes)?;
        let phenotype = source.handoff.clone().admit()?.phenotype;
        validate_topology(&topology, &phenotype)?;
        let exact = ExactCognitiveCheckpointState::decode(&read_asset(
            life,
            &save,
            brain.exact_cognitive_state.as_ref().ok_or("exact source cognition missing")?,
        )?)?;
        check!(
            exact.organism_id == brain.organism_id
                && exact.checkpoint_tick == brain.checkpoint_tick
                && exact.dendritic_branches == topology.v11_checkpoint.dendritic_branches
                && exact.structural_plasticity == topology.v11_checkpoint.structural,
            "source cognitive structure differs from live topology"
        );
        let lifetime_bytes = read_asset(life, &save, &brain.lifetime_weights)?;
        let fast_bytes = read_asset(life, &save, &brain.fast_weights)?;
        let lifetime: PortableDualWeightBankV1 = serde_json::from_slice(&lifetime_bytes)?;
        let fast: PortableDualWeightBankV1 = serde_json::from_slice(&fast_bytes)?;
        lifetime.validate()?;
        fast.validate()?;
        let ok_bank = |b: &PortableDualWeightBankV1, layer| {
            b.layer_raw == layer
                && b.phenotype_hash == topology.phenotype_hash
                && b.synapse_count == topology.total_synapse_count
                && b.active_generation == brain.active_weight_generation
                && b.active_bank == brain.active_weight_bank
        };
        check!(
            ok_bank(&lifetime, GPU_BRAIN_WEIGHT_LAYER_LIFETIME) && ok_bank(&fast, GPU_BRAIN_WEIGHT_LAYER_FAST),
            "source neural weight banks do not match exact live coordinates"
        );
        Ok(Self { topology_bytes, lifetime_bytes, fast_bytes, topology, exact, lifetime, fast })
    }

    fn proof(&self, source: &CurrentTrainingCheckpointV1) -> Result<NewLifeNeuralInheritanceV1> {
        Ok(NewLifeNeuralInheritanceV1 {
            schema: 1,
            kind: "exact-live-order-global-adam-neural-inheritance-v1".into(),
            canonical_actor_coordinates: source.handoff.actor.weights.len(),
            live_synapse_count: self.topology.total_synapse_count,
            live_recurrent_count: self.topology.recurrent_synapse_count,
            live_decoder_count: self.topology.decoder_synapse_count,
            source_topology_sha256: sha(&self.topology_bytes),
            source_lifetime_sha256: sha(&self.lifetime_bytes),
            source_fast_sha256: sha(&self.fast_bytes),
            source_predictor_sha256: sha(&serde_json::to_vec(&self.exact.predictor)?),
        })
    }
}

fn validate_topology(topology: &GpuLiveTopologyCheckpointV1, phenotype: &BrainPhenotype) -> Result<()> {
    topology.validate_for_capacity(&BrainCapacityClass::n2048())?;
    let compiled = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(phenotype, topology.v11_checkpoint.clone())?;
    check!(
        serde_json::to_vec(topology)? == serde_json::to_vec(&compiled)?,
        "retained-neural topology differs from exact native compiler coordinates"
    );
    Ok(())
}

fn put(
    life: &mut CurrentLifeCheckpointV1,
    save: &mut PortableSaveFile,
    kind: &str,
    bytes: &[u8],
) -> Result<GpuBrainAssetRef> {
    let digest = PortableAssetDigest::for_bytes(bytes);
    let suffix = digest.0.strip_prefix("fnv1a64:").ok_or("invalid neural content digest")?;
    let id = format!("gpu-brain.{kind}.{suffix}");
    let relative = format!("gpu-brain/{kind}-{suffix}.json");
    if let Some(old) = save.assets.entries.iter().find(|e| e.asset_id == id) {
        check!(
            old.relative_path == relative && life.asset_bytes(&relative)? == bytes,
            "neural inheritance asset collision"
        );
    } else {
        save.assets.entries.push(AssetManifestEntry {
            asset_id: id.clone(),
            kind: AssetKind::Other,
            relative_path: relative.clone(),
            digest: digest.clone(),
            presence: AssetPresence::Required,
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            size_bytes: Some(bytes.len() as u64),
            provenance: Some(format!("gpu-checkpoint:{kind}")),
        });
        life.insert_asset(relative, bytes);
    }
    Ok(GpuBrainAssetRef { asset_id: id, digest })
}

pub(super) fn inherit(
    source: &CurrentTrainingCheckpointV1,
    mut life: CurrentLifeCheckpointV1,
) -> Result<(CurrentLifeCheckpointV1, NewLifeNeuralInheritanceV1)> {
    let retained = RetainedNeural::read(source)?;
    let proof = retained.proof(source)?;
    let mut save = PortableSaveFile::from_json_str(&life.world_json)?;
    check!(
        save.world.tick.raw() == 0 && save.creatures.len() == 1,
        "retained-neural target must be an undispatched newborn"
    );
    let mut brain = save.creatures[0].gpu_brain.clone().ok_or("newborn GPU state missing")?;
    check!(
        brain.organism_id != retained.exact.organism_id
            && brain.phenotype_hash == retained.topology.phenotype_hash
            && brain.pending_eligibility.is_none()
            && brain.replay_journal_event_count == 0,
        "retained-neural target identity or boundary mismatch"
    );
    let mut exact = ExactCognitiveCheckpointState::decode(&read_asset(
        &life,
        &save,
        brain.exact_cognitive_state.as_ref().ok_or("newborn exact cognition missing")?,
    )?)?;
    check!(
        exact.checkpoint_tick.raw() == 0
            && exact.organism_id == brain.organism_id
            && exact.selected_motor_bundle.is_none()
            && exact.cognitive_work == alife_core::CognitiveWorkReceipt::zero(),
        "retained-neural target contains prior world activity"
    );
    exact.dendritic_branches = retained.exact.dendritic_branches.clone();
    exact.structural_plasticity = retained.exact.structural_plasticity.clone();
    exact.predictor = retained.exact.predictor.clone();
    exact.validate()?;
    let mut elig: PortableEligibilityBanksV1 = serde_json::from_slice(&read_asset(&life, &save, &brain.eligibility)?)?;
    elig.validate()?;
    check!(
        elig.recurrent_bank_0_bits
            .iter()
            .chain(&elig.recurrent_bank_1_bits)
            .chain(&elig.decoder_bank_0_bits)
            .chain(&elig.decoder_bank_1_bits)
            .all(|w| *w == 0),
        "newborn eligibility is not fresh"
    );
    let (rc, dc) = (retained.topology.recurrent_synapse_count, retained.topology.decoder_synapse_count);
    (elig.recurrent_count, elig.decoder_count) = (rc, dc);
    (elig.recurrent_bank_0_bits, elig.recurrent_bank_1_bits) = (vec![0; rc as usize], vec![0; rc as usize]);
    (elig.decoder_bank_0_bits, elig.decoder_bank_1_bits) = (vec![0; dc as usize], vec![0; dc as usize]);
    elig.canonical_digest = elig.recompute_canonical_digest()?;
    elig.validate()?;
    brain.live_structural_topology =
        Some(put(&mut life, &mut save, "live-structural-topology", &retained.topology_bytes)?);
    brain.lifetime_weights = put(&mut life, &mut save, "lifetime", &retained.lifetime_bytes)?;
    brain.fast_weights = put(&mut life, &mut save, "fast", &retained.fast_bytes)?;
    brain.active_weight_generation = retained.lifetime.active_generation;
    brain.active_weight_bank = retained.fast.active_bank;
    brain.eligibility = put(&mut life, &mut save, "eligibility", &serde_json::to_vec(&elig)?)?;
    brain.exact_cognitive_state = Some(put(&mut life, &mut save, "exact-cognitive-state", &exact.encode()?)?);
    brain.validate()?;
    save.creatures[0].gpu_brain = Some(brain);
    alife_runtime::retain_current_gpu_checkpoint_manifest_entries(&mut save);
    let closure: std::collections::BTreeSet<_> = save.assets.entries.iter().map(|e| e.relative_path.clone()).collect();
    life.assets_base64.retain(|path, _| closure.contains(path));
    life.world_json = serde_json::to_string(&save)?;
    check!(save.world.tick == alife_core::Tick::ZERO, "only an undispatched newborn can receive an empty journal");
    let anchor = PortableAssetDigest::for_bytes(&serde_json::to_vec_pretty(&save)?);
    life.sleep_journal_json = serde_json::to_string(&alife_runtime::GpuSleepTransactionJournalV2::try_new(
        anchor.0,
        save.world.tick,
        Vec::new(),
    )?)?;
    verify(&retained, &life)?;
    Ok((life, proof))
}

pub(super) fn verify(retained: &RetainedNeural, life: &CurrentLifeCheckpointV1) -> Result<()> {
    let save = PortableSaveFile::from_json_str(&life.world_json)?;
    let brain = save.creatures[0].gpu_brain.as_ref().ok_or("inherited GPU state missing")?;
    let top_ref = brain.live_structural_topology.as_ref().ok_or("inherited topology missing")?;
    check!(
        read_asset(life, &save, top_ref)? == retained.topology_bytes
            && read_asset(life, &save, &brain.lifetime_weights)? == retained.lifetime_bytes
            && read_asset(life, &save, &brain.fast_weights)? == retained.fast_bytes,
        "inherited neural coordinates or weight bits changed"
    );
    let exact_ref = brain.exact_cognitive_state.as_ref().ok_or("inherited cognition missing")?;
    let exact = ExactCognitiveCheckpointState::decode(&read_asset(life, &save, exact_ref)?)?;
    check!(
        serde_json::to_vec(&exact.predictor)? == serde_json::to_vec(&retained.exact.predictor)?
            && serde_json::to_vec(&exact.dendritic_branches)?
                == serde_json::to_vec(&retained.exact.dendritic_branches)?
            && serde_json::to_vec(&exact.structural_plasticity)?
                == serde_json::to_vec(&retained.exact.structural_plasticity)?,
        "inherited learned cognition changed"
    );
    Ok(())
}

pub(super) fn inspect(source: &CurrentTrainingCheckpointV1) -> Result<Value> {
    let r = RetainedNeural::read(source)?;
    let v11 = &r.topology.v11_checkpoint;
    Ok(json!({
        "kind":"retained-neural-preflight-v1","schema":r.topology.schema_version,
        "neuron_count":r.topology.neuron_count,
        "canonical_actor_coordinates":source.handoff.actor.weights.len(),
        "live_synapses":r.topology.total_synapse_count,
        "recurrent_synapses":r.topology.recurrent_synapse_count,
        "decoder_synapses":r.topology.decoder_synapse_count,
        "sparse_spans":v11.sparse_spans.len(),
        "acquired_edges":v11.sparse_spans.iter().map(|s| s.edges.len()).sum::<usize>(),
        "structural_connections":v11.structural.connection_count(),
        "structural_candidates":v11.structural.candidate_count(),
        "dendritic_branches":v11.dendritic_branches.branches().len(),
        "pending_lifetime_synapse":false,"source_unchanged":true,
        "gpu_initialization":false,"seeds_consumed":0
    }))
}

#[cfg(test)]
pub(super) mod tests;

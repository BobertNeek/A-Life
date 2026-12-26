//! Synthetic quiescent lab state. No save, survivor or optimizer is opened.
use super::*;
use alife_core::{
    CoactivationEvidence, CompiledSynapseKind, DecoderHeadKind, ExperienceSequenceId, FoundationWeightAsset,
    OrganismId, OutcomeCreditReplayKey, Tick, TrainingStageManifest,
};
use alife_gpu_backend::{pack_replay_eligibility_sample, GpuReplayEventRecord};
use bytemuck::Zeroable;

pub fn rich_fixture() -> Result<ResearchSource> {
    let r86 = r86_source()?;
    let inputs = &r86.compiler_inputs;
    let cap = BrainCapacityClass::n2048();
    let architecture = inputs
        .genome()
        .cognitive_architecture()
        .with_grounded_orientation_v3(3)?
        .with_memory_candidate_bound_v4(0.3125)?
        .with_grip_proprioception_v5()?;
    let mut genome = inputs.genome().clone().with_cognitive_architecture(architecture)?;
    let mut wiring = r86.v11_checkpoint;
    wiring.vnext_config.consequence_rollout_enabled = true;
    wiring.vnext_config.consequence_rollout_gain = 0.625;
    wiring.vnext_config.ponder_conflict_margin = 0.0;
    wiring.vnext_config.kv_write_gate_neuron = 1648;
    wiring.vnext_config.kv_reset_gate_neuron = 1649;
    genome.inherited_wiring = Some(
        InheritedNeuralWiring {
            dendritic_branches: wiring.dendritic_branches,
            vnext_config: wiring.vnext_config,
            vnext_sparse_edges: wiring.vnext_sparse_edges,
        }
        .into(),
    );
    genome.neural_allocation.association = -2;
    genome.neural_allocation.working_context = 1;
    genome.neural_allocation.recurrent_edges = -5;
    let development = inputs.development().clone();
    let profile = inputs.sensor_profile();
    let procedural = PhenotypeCompiler::compile_validated(
        &PhenotypeCompilerInputs::try_new(genome.clone(), &cap, development.clone(), profile)?,
        &cap,
    )?;
    // The new bound changes the decoder ABI, so bind a distinct synthetic
    // asset with the same bits. Never relabel the certified source manifest.
    let asset = FoundationWeightAsset::from_trained_weights(
        &procedural,
        inputs.n2048_candidate_asset().ok_or("missing R86 asset")?.weights().to_vec(),
        TrainingStageManifest::bootstrap(),
    )?;
    let compiler_inputs =
        PhenotypeCompilerInputs::try_new_with_n2048_candidate(genome, &cap, development, profile, asset)?;
    let p = PhenotypeCompiler::compile_validated(&compiler_inputs, &cap)?;
    let mut state = GpuV11CausalState::for_phenotype(&p)?;
    state.set_vnext_kv_scratchpad(
        (0..alife_core::VNEXT_KV_LEN).map(|i| ((i as i32 % 41) - 20) as f32 / 32.).collect(),
    )?;
    let evidence = [(1001, 1769), (1103, 1859), (1133, 1821)]
        .into_iter()
        .enumerate()
        .map(|(i, (source, target))| CoactivationEvidence {
            source,
            target,
            region: 5,
            coactivation: 31 - i as u32,
            eligibility: 5,
            concept_gap_support: 3,
        })
        .collect::<Vec<_>>();
    state.apply_structural_phase(&evidence)?;
    let mut v11_checkpoint = state.checkpoint();
    // Materialize this synthetic accepted edge in the physical plan below.
    // External snapshots with a pending edit are always rejected.
    ensure(v11_checkpoint.pending_lifetime_synapse.take().is_some(), "fixture did not add a structural edge")?;
    let topology = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&p, v11_checkpoint.clone())?;
    let layout = Layout::new(&p, topology)?;
    let mut parts = layout.empty_parts(OrganismId(91), Tick::new(1000));
    parts.active_activation_side = 1;
    parts.active_weight_bank = 1;
    parts.active_weight_generation = 101;
    parts.active_eligibility_bank = 1;
    parts.active_eligibility_generation = 103;
    parts.learning_transaction_generation = 105;
    parts.logical_dispatch_generation = 109;
    for (bank, plane) in [
        &mut parts.activation_a_bits,
        &mut parts.activation_b_bits,
        &mut parts.neuron_homeostasis_bits,
        &mut parts.lifetime_bank_0_bits,
        &mut parts.lifetime_bank_1_bits,
        &mut parts.fast_bank_0_bits,
        &mut parts.fast_bank_1_bits,
        &mut parts.recurrent_eligibility_bank_0_bits,
        &mut parts.recurrent_eligibility_bank_1_bits,
        &mut parts.decoder_eligibility_bank_0_bits,
        &mut parts.decoder_eligibility_bank_1_bits,
    ]
    .into_iter()
    .enumerate()
    {
        for (i, value) in plane.iter_mut().enumerate() {
            *value = (((i * 37 + bank * 17) % 257) as f32 / 65536.).to_bits();
        }
    }
    // Signed zero is invalid in the native checkpoint. Use a negative,
    // exactly representable fast weight as a bit-preservation witness.
    parts.fast_bank_1_bits[51] = (-1.0_f32 / 512.).to_bits();
    parts.replay_journal_generation = 71;
    parts.replay_journal_event_count = 2;
    parts.replay_journal_cursor = 2;
    for (i, event) in parts.replay_events[..2].iter_mut().enumerate() {
        *event = GpuReplayEventRecord {
            sequence_id: [89 + i as u32, 0],
            originating_tick: [986 + i as u32, 0],
            frame_digest: [1; 8],
            candidate_feature_digest: [7; 4],
            action_id: 1,
            family: 3,
            prediction_residual: -0.125,
            pain: 0.0625,
            ..GpuReplayEventRecord::zeroed()
        };
    }
    parts.last_learning_replay_key = Some(OutcomeCreditReplayKey {
        organism_id: parts.organism_id,
        phenotype_hash: p.phenotype_hash(),
        sequence_id: ExperienceSequenceId(90),
    });
    for (i, span) in parts.replay_spans.iter_mut().enumerate() {
        span.sample_count = 2;
        for k in 0..2 {
            parts.replay_samples[span.sample_start as usize + k] =
                pack_replay_eligibility_sample(k as u16, (i % 997) as i16 + k as i16 - 7);
        }
    }
    let mut mask = FrameworkMask::empty();
    for region in p.lobe_layout().iter_regions() {
        mask.protected_neurons.insert(format!("{:?}", region.kind), vec![region.start, region.end() - 1]);
    }
    mask.protected_neurons.insert("motor_protected".into(), vec![1776]);
    mask.protected_neurons.insert("all_protected_ids".into(), vec![288, 303, 1600, 1648, 1776, 1777, 1790, 2016]);
    let mut weights: Vec<_> = p.synapses().iter().map(|s| s.genetic_weight()).collect();
    let mut moments = vec![0.; weights.len()];
    let mut ages = vec![0; weights.len()];
    for head in [
        None,
        Some(DecoderHeadKind::ActionCandidate),
        Some(DecoderHeadKind::SpeechPayload),
        Some(DecoderHeadKind::MemoryContext),
    ] {
        let (i, row) = p
            .synapses()
            .iter()
            .enumerate()
            .rev()
            .find(|(_, s)| match s.kind() {
                CompiledSynapseKind::Recurrent => head.is_none(),
                CompiledSynapseKind::Decoder(c) => head == Some(c.head()),
            })
            .ok_or("missing fixture head")?;
        mask.protected_decoder_edits.push(ProtectedEdit {
            index: i as u32,
            lock: Some("freeze".into()),
            source: Some(row.source()),
            target: Some(row.target()),
        });
        weights[i] += 0.03125;
        moments[i] = -0.125;
        ages[i] = 16_777_217;
    }
    let trainer_checkpoint = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: p.phenotype_hash(),
        source_foundation_digest: compiler_inputs.n2048_candidate_asset().ok_or("missing synthetic asset")?.digest(),
        optimizer_step: 16_777_219,
        config: Default::default(),
        stage_mask: mask.permissions(&p, false)?,
        weights,
        second_moment: moments.iter().map(|v| v * v).collect(),
        first_moment: moments,
        update_ages: ages,
    };
    Ok(ResearchSource {
        schema: SOURCE_SCHEMA.into(),
        compiler_inputs,
        external_inherited_wiring: None,
        v11_checkpoint,
        framework_mask: Some(mask),
        sealed_brain: Some(SealedBrain::from_snapshot(
            alife_gpu_backend::GpuBrainCheckpointSnapshot::try_from_parts(parts)?,
            &p,
            &layout.topology,
        )?),
        trainer_checkpoint: Some(trainer_checkpoint),
    })
}

use super::super::tests::{game, metadata_life, terminal};
use super::*;
use alife_core::*;

fn learned_topology(p: &BrainPhenotype) -> GpuLiveTopologyCheckpointV1 {
    for source in 0..16 {
        let mut st = alife_gpu_backend::GpuV11CausalState::for_phenotype(p).unwrap();
        let mut branches = st.dendritic_branches().branches().to_vec();
        branches[0].output_gain *= 0.75;
        st.set_dendritic_branches(DendriticBranchSet::new(branches).unwrap()).unwrap();
        st.apply_structural_phase(&[CoactivationEvidence {
            region: 0,
            source,
            target: 1,
            coactivation: 32,
            eligibility: 16,
            concept_gap_support: 1,
        }])
        .unwrap();
        let mut ckpt = st.checkpoint();
        ckpt.pending_lifetime_synapse = None;
        ckpt.structural
            .discover_candidates(&[CoactivationEvidence {
                region: 0,
                source: 20,
                target: 2,
                coactivation: 1,
                eligibility: 1,
                concept_gap_support: 0,
            }])
            .unwrap();
        if let Ok(top) = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(p, ckpt) {
            if top.total_synapse_count == p.synapses().len() as u32 + 1 {
                return top;
            }
        }
    }
    panic!("no valid disposable learned edge");
}

pub(crate) fn complete_neural_metadata(
    mut life: CurrentLifeCheckpointV1,
    p: &BrainPhenotype,
    learned: bool,
) -> CurrentLifeCheckpointV1 {
    let mut save = PortableSaveFile::from_json_str(&life.world_json).unwrap();
    let mut brain = save.creatures[0].gpu_brain.clone().unwrap();
    let old_pkt: Value =
        serde_json::from_slice(&read_asset(&life, &save, brain.exact_cognitive_state.as_ref().unwrap()).unwrap())
            .unwrap();
    let top = if learned {
        learned_topology(p)
    } else {
        GpuLiveTopologyCheckpointV1::recompile_for_phenotype(
            p,
            alife_gpu_backend::GpuV11Checkpoint::canonical_for_phenotype(p).unwrap(),
        )
        .unwrap()
    };
    let exact = ExactCognitiveCheckpointState {
        schema_version: V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
        organism_id: brain.organism_id,
        checkpoint_tick: Tick::ZERO,
        cognitive_context: CognitiveContextFrame::empty(brain.organism_id, ExperienceSequenceId(1), Tick::ZERO)
            .unwrap(),
        predictor: Default::default(),
        selected_motor_bundle: None,
        cognitive_work: CognitiveWorkReceipt::zero(),
        sleep_state: SleepState::awake_at(Tick::ZERO),
        last_sleep_work: None,
        dendritic_branches: top.v11_checkpoint.dendritic_branches.clone(),
        structural_plasticity: top.v11_checkpoint.structural.clone(),
        structural_edit_receipts: Vec::new(),
        last_sleep_report: None,
        runtime_cognition: None,
        private_semantic_prior: None,
        private_training_sampling: Some(serde_json::from_value(old_pkt["private_training_sampling"].clone()).unwrap()),
    };
    brain.schema_version = GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION;
    brain.live_structural_topology =
        Some(put(&mut life, &mut save, "live-structural-topology", &serde_json::to_vec(&top).unwrap()).unwrap());
    brain.exact_cognitive_state =
        Some(put(&mut life, &mut save, "exact-cognitive-state", &exact.encode().unwrap()).unwrap());
    for (layer, name) in [(GPU_BRAIN_WEIGHT_LAYER_LIFETIME, "lifetime"), (GPU_BRAIN_WEIGHT_LAYER_FAST, "fast")] {
        let n = top.total_synapse_count as usize;
        let (mut b0, mut b1) = (vec![0; n], vec![0; n]);
        if learned {
            for i in 0..n {
                b0[i] = ((i % 19) as f32 * 0.001).to_bits();
                b1[i] = (-((i % 17 + 1) as f32) * 0.002).to_bits();
            }
            (b0[0], b1[n - 1]) = (0, 1);
        }
        let mut bank = PortableDualWeightBankV1 {
            schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
            layer_raw: layer,
            phenotype_hash: p.phenotype_hash(),
            synapse_count: top.total_synapse_count,
            active_generation: if learned { 71 } else { 1 },
            active_bank: u8::from(learned),
            bank_0_bits: b0,
            bank_1_bits: b1,
            canonical_digest: [0; 4],
        };
        bank.canonical_digest = bank.recompute_canonical_digest().unwrap();
        bank.validate().unwrap();
        let r = put(&mut life, &mut save, name, &serde_json::to_vec(&bank).unwrap()).unwrap();
        if layer == GPU_BRAIN_WEIGHT_LAYER_LIFETIME {
            brain.lifetime_weights = r;
        } else {
            brain.fast_weights = r;
        }
        (brain.active_weight_generation, brain.active_weight_bank) = (bank.active_generation, bank.active_bank);
    }
    let (rc, dc) = (top.recurrent_synapse_count as usize, top.decoder_synapse_count as usize);
    let mut elig = PortableEligibilityBanksV1 {
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        phenotype_hash: p.phenotype_hash(),
        recurrent_count: top.recurrent_synapse_count,
        decoder_count: top.decoder_synapse_count,
        active_generation: 1,
        inactive_generation: 0,
        active_bank: 0,
        recurrent_bank_0_bits: vec![0; rc],
        recurrent_bank_1_bits: vec![0; rc],
        decoder_bank_0_bits: vec![0; dc],
        decoder_bank_1_bits: vec![0; dc],
        canonical_digest: [0; 4],
    };
    elig.canonical_digest = elig.recompute_canonical_digest().unwrap();
    elig.validate().unwrap();
    brain.eligibility = put(&mut life, &mut save, "eligibility", &serde_json::to_vec(&elig).unwrap()).unwrap();
    save.creatures[0].gpu_brain = Some(brain);
    life.world_json = serde_json::to_string(&save).unwrap();
    life
}

fn fixture() -> (CurrentTrainingCheckpointV1, CurrentLifeCheckpointV1) {
    let mut src = terminal();
    let ev = src.terminal_disposition.take().unwrap();
    let p = src.handoff.clone().admit().unwrap().phenotype;
    let life = complete_neural_metadata(src.life.take().unwrap(), &p, true);
    src.same_individual.as_mut().unwrap().private_life_sha256 = sha(&serde_json::to_vec(&life).unwrap());
    src.life = Some(life);
    let src = src
        .with_terminal_disposition(&ev.baseline_current_sha256, &ev.request_sha256, ev.session_nonce, ev.terminal_event)
        .unwrap();
    let nb = game(8000, 2, src.handoff.compiler_inputs.n2048_candidate_asset().unwrap());
    let birth = complete_neural_metadata(metadata_life(&nb, &src.handoff, 88), &p, false);
    (src, birth)
}

#[test]
fn retained_neural_round_trip_preserves_structure_all_banks_and_canonical_adam() {
    let (source, birth) = fixture();
    let orig = source.encode().unwrap();
    let (life, proof) = inherit(&source, birth).unwrap();
    assert_eq!(proof.live_synapse_count as usize, proof.canonical_actor_coordinates + 1);
    let imported = source.seal_new_life_with_retained_neural(&orig, 8000, 2, life, proof).unwrap();
    let decoded = CurrentTrainingCheckpointV1::decode(&imported.encode().unwrap()).unwrap();
    assert_eq!(serde_json::to_vec(&decoded.handoff).unwrap(), serde_json::to_vec(&source.handoff).unwrap());
    let sn = RetainedNeural::read(&source).unwrap();
    verify(&sn, decoded.life.as_ref().unwrap()).unwrap();
    assert_eq!(
        (
            sn.topology.v11_checkpoint.structural.connection_count(),
            sn.topology.v11_checkpoint.structural.candidate_count()
        ),
        (1, 1)
    );
    let saved = PortableSaveFile::from_json_str(&decoded.life.as_ref().unwrap().world_json).unwrap();
    let world = saved.restore_headless_world().unwrap();
    let rec = world.organism_registry().iter().next().unwrap();
    assert_eq!((rec.organism_id(), world.tick()), (OrganismId(2), Tick::ZERO));
    assert!(rec.biochemistry().body.energy > 0.5);
    assert_eq!(saved.creatures[0].gpu_brain.as_ref().unwrap().memory.summary.record_count, 0);
    assert_eq!(source.encode().unwrap(), orig);
    #[cfg(feature = "cpu-training")]
    {
        use alife_training::{cpu::*, CriticResidualRow};
        let p = source.handoff.clone().admit().unwrap().phenotype;
        let asset = source.handoff.compiler_inputs.n2048_candidate_asset().unwrap();
        let mut b =
            CpuFoundationTrainer::from_checkpoint(p.clone(), asset.clone(), source.handoff.actor.clone()).unwrap();
        let mut a = CpuFoundationTrainer::from_checkpoint(p, asset.clone(), decoded.handoff.actor.clone()).unwrap();
        let grad = vec![0.001; source.handoff.actor.weights.len()];
        b.apply_gradients(&grad).unwrap();
        a.apply_gradients(&grad).unwrap();
        assert_eq!(serde_json::to_vec(&b.checkpoint()).unwrap(), serde_json::to_vec(&a.checkpoint()).unwrap());
        let mut cb = CpuValueHead::from_checkpoint(source.handoff.value.clone()).unwrap();
        let mut ca = CpuValueHead::from_checkpoint(decoded.handoff.value.clone()).unwrap();
        let feats = vec![
            vec![0.1; source.handoff.value.feature_count as usize],
            vec![0.2; source.handoff.value.feature_count as usize],
        ];
        let rows = [CriticResidualRow { current: 0, next: 1, reward: 0.3, discount: 0.9 }];
        cb.residual_step(&feats, &rows, source.handoff.actor.config, 0.5, source.handoff.policy_version + 1).unwrap();
        ca.residual_step(&feats, &rows, source.handoff.actor.config, 0.5, source.handoff.policy_version + 1).unwrap();
        assert_eq!(serde_json::to_vec(&cb.checkpoint()).unwrap(), serde_json::to_vec(&ca.checkpoint()).unwrap());
    }
}

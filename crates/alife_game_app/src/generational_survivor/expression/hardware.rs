//! Controlled one-decision probe on the production hardware backend.
//! Each run starts from the same unplayed island and empty lifetime state.
use super::*;
use alife_core::{
    factorized_motor_bundle_for_candidates_with_speech_flags, speech_prompt_flags_for_frame, CognitiveWorkReceipt,
    DecisionSnapshot, ExperiencePatch,
    ExperienceSequenceId, HysteresisState, JointMotorCondition, LanguageGroundingLedger, MeasuredPhysiologyTransition,
    MemorySidecarState, NeuralReceptorEffects, NeuralReceptorPhenotype, NormalizedScalar, PostActionOutcome,
    PreActionSnapshot, PredictionTargetReceipt, SensorProfileIdentity, SensoryAbiVersion, SignedValence,
    TopologicalMapConfig, TopologySidecar,
};
use alife_gpu_backend::{GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput};
use alife_runtime::canonical_preparation::{
    bound_alias_evidence, build_prediction_evidence, grounded_semantic_state_from_frame, grounded_successor_state,
    prepare_canonical_frame, ActiveContextLimits, CanonicalPreparationInput,
};

struct Sample {
    activations: Vec<f32>,
    fast: Vec<f32>,
    after_sleep: Vec<f32>,
    lifetime: Vec<f32>,
    replay_l1: f32,
    promoted_l1: f32,
    withdrawn: usize,
    logit: f32,
    action: u16,
    motors: [u16; 6],
    enabled_channels: u32,
    branches: u32,
    foci: usize,
    predicted: Vec<f32>,
    sleep_updates: u32,
    retained_episodes: usize,
    effects: NeuralReceptorEffects,
    forecast_error: [f64; 2],
    waking_credit: [f32; 8],
    recurrent_l1: f64,
    microsteps: u8,
    logits: Vec<f32>,
    keys: Vec<Value>,
    kv: Vec<f32>,
    memory: MemorySidecarState,
    recalled_candidates: usize,
}

fn observe(backend: &mut GpuClosedLoopBackend, birth: &Newborn) -> ResultOf<Sample> {
    observe_in(backend, birth, birth.world(true)?)
}

fn observe_in(backend: &mut GpuClosedLoopBackend, birth: &Newborn, world: HeadlessWorld) -> ResultOf<Sample> {
    observe_conditioned(backend, birth, world, false, None)
}

fn observe_conditioned(
    backend: &mut GpuClosedLoopBackend,
    birth: &Newborn,
    mut world: HeadlessWorld,
    wiring_probe: bool,
    prior: Option<&MemorySidecarState>,
) -> ResultOf<Sample> {
    let id = OrganismId(1);
    let sequence = ExperienceSequenceId(1);
    let brain = &birth.brain;
    let genome = &birth.expressed.brain_genome;
    let record = world.organism_registry().get(id).unwrap();
    let entity = record.world_entity_id();
    let start = world.tick();
    let development = birth.expressed.development_state_at(record.age_at(start)?)?;
    let bio = *record.biochemistry();
    let receptors = bio.neural_receptor_frame(&birth.expressed)?;
    let effects = NeuralReceptorEffects::from_frame(&receptors, &NeuralReceptorPhenotype::compile(brain)?)?;
    let (draft, candidate_binding) =
        world.perception_frame_draft_with_bindings(id, start, brain.sensor_profile(), bio.homeostasis)?;
    let policy = attention_selection_policy_for(brain);
    let profile = SensorProfileIdentity {
        profile_id: brain.sensor_profile().into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    };
    let mut predictor = predictor_for_phenotype(brain)?;
    let mut memory = MemorySidecarState::new_profiled(id, profile, MemoryBankConfig::for_newborn(brain)?)?;
    let mut topology = TopologySidecar::new_profiled(id, profile, TopologicalMapConfig::default())?;
    let prepared = prepare_canonical_frame(
        &CanonicalPreparationInput {
            lookahead_enabled: false,
            alias_evidence: bound_alias_evidence(&draft, &LanguageGroundingLedger::default()),
            draft,
            candidate_binding,
            sequence_id: sequence,
            homeostasis: bio.homeostasis,
            hysteresis: HysteresisState {
                previous_identity: None,
                retained_ticks: 0,
                switch_margin: policy.hysteresis_margin,
            },
            policy,
            context_limits: ActiveContextLimits::for_brain(brain),
            neural_receptors: receptors.clone(),
            receptor_effects: effects,
        },
        // A matched prior is a recall stimulus only. Each trial writes
        // and replays its own independent one-decision journal.
        prior.unwrap_or(&memory),
        &topology,
        &predictor,
        false,
    )
    .result?;
    let frame = &prepared.frame;
    let recalled_candidates = prepared
        .memory_recall
        .context()
        .candidates
        .iter()
        .filter(|c| c.target_source_count > 0 || c.family_source_count > 0)
        .count();
    let context = prepared.memory_recall.cognitive_context().unwrap();
    let handle = backend.insert_brain(id, brain.clone())?;
    // A real admission must already carry the inherited wiring. A manual
    // topology install here would hide broken births.
    assert!(backend.checkpoint_v11(handle)? == birth.state.checkpoint(), "GPU admission changed the birth template");
    if wiring_probe && birth.state.vnext_config().kv_scratchpad_enabled {
        // Seed a known, nonzero *acquired* memory after verifying blank
        // admission. Never put this stimulus in a parent's DNA.
        let mut state = backend.checkpoint_v11(handle)?;
        state.vnext_kv_scratchpad = vec![0.125; alife_core::VNEXT_KV_LEN];
        backend.restore_v11(handle, state)?;
        let staged = backend.checkpoint_live_topology(handle)?.v11_checkpoint;
        assert!(staged.vnext_kv_scratchpad.iter().all(|&v| v == 0.125));
    }
    backend.set_developmental_plasticity(handle, &development, genome.plasticity_parameters())?;
    let enabled_channels = backend.training_enabled_motor_channels(handle)?;
    let upload = backend
        .prepare_memory_context_upload(handle, frame, &prepared.memory_recall)?
        .bind_neural_receptor_effects(effects)
        .map_err(|e| format!("receptor upload {e:?}"))?;
    let input = GpuClosedLoopMemoryTickInput::try_new(handle, frame, &upload)?;
    let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input])?;
    let tick = backend.tick_memory_batch(&batch)?.pop().unwrap();
    let logits = backend.candidate_logits_for_evidence(handle, frame, tick.pending_eligibility.identity())?.logits;
    let action = tick.selection.candidate_index;
    let candidate = &frame.candidates()[usize::from(action)];
    let command = candidate.to_command(id, tick.selection.confidence)?;
    let speech_flags = speech_prompt_flags_for_frame(id, frame);
    let bundle = factorized_motor_bundle_for_candidates_with_speech_flags(
        id,
        sequence,
        start,
        frame,
        tick.factorized_motor_candidates,
        &brain.candidate_decoder().factorized_motor_channels(brain)?,
        &command,
        action,
        tick.speech_payload.as_ref(),
        speech_flags,
    )?;
    tick.pending_eligibility.identity().joint_selection().unwrap().validate_bundle(&bundle)?;
    let pre = PreActionSnapshot::from_neural_frame(
        sequence,
        handle.class_id(),
        handle.phenotype_hash(),
        genome.id,
        genome.schema_version,
        development,
        frame.clone(),
    )?;
    let decision = DecisionSnapshot::from_neural_selection(
        sequence,
        handle.phenotype_hash(),
        tick.dispatch_generation,
        tick.active_activation_side,
        frame,
        tick.selection,
        command,
    )?
    .with_finalized_memory_recall(frame, &prepared.memory_recall, action)?;
    let source = grounded_semantic_state_from_frame(frame, &predictor)?;
    let condition = JointMotorCondition::from_bundle(&bundle)?;
    let mut forecast = predictor.predict(&source, &condition)?;
    forecast.source_digest = frame.frame_digest().0;
    let receipt =
        world.apply_registered_motor_bundle(&bundle, entity).map_err(|e| format!("motor transaction {e:?}"))?;
    let successor =
        grounded_successor_state(&world, entity, &receipt.biology_after, brain.sensor_profile(), &predictor)?;
    let target = PredictionTargetReceipt::for_successor(
        id,
        sequence,
        candidate.action_id,
        start,
        frame.frame_digest().0,
        source.clone(),
        condition.clone(),
        successor,
    )?;
    let prediction = predictor.observe_frozen(&target, &forecast)?;
    let (_, error) = build_prediction_evidence(
        &context.prediction,
        &target,
        &prediction.error,
        prediction.prediction.category_coverage,
    )?;
    let predicted = predictor.predict(&source, &condition)?.predicted_successor;
    let actual = &target.target_state.values;
    let forecast_error = [
        difference(&forecast.predicted_successor, actual) / actual.len() as f64,
        difference(&predicted, actual) / actual.len() as f64,
    ];
    let measured = MeasuredPhysiologyTransition::new(receipt.biology_before, receipt.biology_after)?;
    let work = CognitiveWorkReceipt::zero();
    let succeeded = alife_core::experience::representative_joint_succeeded(
        &decision.selected_action,
        &receipt.joint,
        receipt.succeeded,
    );
    let mut outcome = PostActionOutcome::new(
        id,
        sequence,
        receipt.outcome_tick,
        succeeded,
        receipt.joint.execution,
        measured.homeostatic_delta,
        SignedValence::ZERO,
        NormalizedScalar::new(if succeeded { 0. } else { 1. })?,
        NormalizedScalar::new(measured.aversive_harm())?,
        measured.energy_delta,
        NormalizedScalar::new(error)?,
    )?
    .with_measured_physiology(measured)?;
    outcome.contradiction_observed = !succeeded;
    let patch = ExperiencePatch::new_v12_with_decision(
        pre,
        decision,
        bundle,
        outcome.with_v12_joint(receipt.joint, work)?,
        target,
        work,
        context.clone(),
    )?;
    let credit = alife_core::OutcomeCreditPacket::from_sealed_patch(&patch)?
        .with_biochemical_receptors(&receptors)?
        .modulator()
        .frame();
    backend.apply_sealed_outcome(handle, &patch, &receptors)?;
    let captured = backend.capture_training_state(handle, receipt.outcome_tick)?;
    let activations = crate::foundation_training::snapshot_activation(&captured)?;
    let fast = backend.read_active_fast_weights_for_test(handle)?;
    let rows = birth.upload.synapse_learning_metadata_words.as_chunks::<8>().0.iter();
    let withdrawn = rows.clone().filter(|r| r[7] != 0).count();
    let recurrent_l1 = rows.clone().zip(&fast).filter(|(r, _)| r[6] == u32::MAX).map(|(_, w)| f64::from(w.abs())).sum();
    // Submit the actual replay events and use a fresh cycle, never the
    // historical checkpoint's sleep transaction or weight banks.
    let replay = backend.build_sleep_replay_batch(handle)?;
    memory.observe_sealed_patch(&patch)?;
    // Resume both sidecars at the boundary between waking experience and
    // sleep. The sealed identity must join a real GPU replay event, including
    // when a descendant has a much smaller bank than the replay journal.
    let active = serde_json::to_vec(&memory.export_active_bank()?)?;
    let mut restored = MemorySidecarState::restore_portable(
        profile,
        *memory.compaction_checkpoint(),
        serde_json::from_slice(&active)?,
        None,
    )?;
    let mut restored_predictor = serde_json::from_slice(&serde_json::to_vec(&predictor)?)?;
    assert_eq!(predictor, restored_predictor);
    let mut pressure = bio.homeostasis;
    pressure.hormones.sleep_pressure = 1.;
    let evidence = alife_core::sleep::SleepReplayEvidence::new(
        replay.clone(),
        vec![patch.prediction_target().ok_or("missing replay target")?.clone()],
    )?;
    let work = restored.run_bounded_sleep_transaction(
        &alife_core::SleepConsolidator::new(sleep_consolidation_config_for(brain)?)?,
        &pressure,
        receipt.outcome_tick,
        &evidence,
        &mut restored_predictor,
        &mut topology,
    )?;
    assert_eq!(work.predictor_update_count, 1);
    assert_eq!(work.promoted_memory_ids.len(), 1);
    let retained_episodes = restored.bank().len();
    assert_eq!(retained_episodes, 1);
    let frozen = brain.cognitive_architecture().predictor_learning_rate() == 0.;
    assert_eq!(restored_predictor == predictor, frozen);
    let request =
        backend.prepare_sleep_consolidation(handle, alife_core::ConsolidationIntent { cycle_id: 1 }, &replay)?;
    let job = backend.submit_sleep_consolidation(handle, &request, &replay)?;
    let staged = backend.poll_sleep_consolidation(handle, job)?.ok_or("sleep staging unavailable")?;
    let sleep = backend.commit_sleep_consolidation(handle, &request, &staged.staged)?;
    let lifetime = backend.read_active_lifetime_weights_for_test(handle)?;
    let after_sleep = backend.read_active_fast_weights_for_test(handle)?;
    let genetic = backend.read_immutable_genetic_weights_for_test(handle)?;
    assert_eq!(genetic.len(), birth.upload.genetic_weight_bits.len());
    assert!(genetic.iter().zip(&birth.upload.genetic_weight_bits).all(|(w, bits)| w.to_bits() == *bits));
    for (i, row) in rows.enumerate() {
        if row[7] != 0 {
            assert_eq!((fast[i], lifetime[i], after_sleep[i]), (0., 0., 0.), "disabled synapse {i}");
        }
    }
    let kv = if wiring_probe {
        backend.checkpoint_live_topology(handle)?.v11_checkpoint.vnext_kv_scratchpad
    } else {
        Vec::new()
    };
    backend.remove_brain(handle)?;
    Ok(Sample {
        activations,
        fast,
        lifetime,
        after_sleep,
        replay_l1: sleep.replay_induced_fast_l1,
        promoted_l1: sleep.promoted_fast_l1,
        withdrawn,
        logit: tick.selection.logit,
        action,
        motors: tick.factorized_motor_candidates,
        enabled_channels,
        branches: tick.v11_work.dendritic.branches_evaluated,
        foci: context.attention.focal_targets.len(),
        predicted,
        sleep_updates: work.predictor_update_count,
        retained_episodes,
        effects,
        forecast_error,
        waking_credit: *credit.lanes(),
        recurrent_l1,
        microsteps: tick.throttle.microsteps,
        logits,
        keys: frame.candidates().iter().map(|c| json!([c.action_id, c.family, c.kind, c.target])).collect(),
        kv,
        memory: restored,
        recalled_candidates,
    })
}

fn difference(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| f64::from((a - b).abs())).sum()
}

impl Sample {
    fn fast_l1(&self) -> f64 {
        self.fast.iter().map(|x| f64::from(x.abs())).sum()
    }

    fn choices(&self) -> Vec<Option<&Value>> {
        std::iter::once(self.keys.get(usize::from(self.action)))
            .chain(
                self.motors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.enabled_channels & (1 << i) != 0)
                    .map(|(_, idx)| idx.checked_sub(1).and_then(|k| self.keys.get(usize::from(k)))),
            )
            .collect()
    }

    // Addresses always refer to the trained map. A recruited relay is
    // counted where its activation lives, even when another region uses it.
    fn regions(&self, birth: &Newborn, control: &Self) -> Value {
        let brain = &birth.brain;
        let map = brain.lobe_layout();
        let mask = alife_core::phenotype::RecurrentExpression::for_brain(brain);
        let mut regions = BTreeMap::new();
        let mut total = 0;
        for r in map.enabled_regions() {
            let mut inputs = 0;
            let mut outputs = 0;
            for (i, synapse) in brain.synapses().iter().enumerate() {
                if matches!(synapse.kind(), alife_core::CompiledSynapseKind::Recurrent) && !mask.withdrawn(i) {
                    inputs += u32::from(r.contains_neuron(synapse.target()));
                    outputs += u32::from(r.contains_neuron(synapse.source()));
                }
            }
            let slots = r.start as usize..(r.start + r.len) as usize;
            let actual = &self.activations[slots.clone()];
            let baseline = &control.activations[slots];
            let branches = birth.state.dendritic_branches().branches();
            let edges = birth.state.vnext_sparse_edges();
            let functional = brain.functional_region_len(r.kind);
            total += functional;
            let row = json!({
                "start":r.start,"coordinates":r.len,"functional_sites":functional,
                "recurrent_in":inputs,"recurrent_out":outputs,
                "branch_count":branches.iter().filter(|b|r.contains_neuron(b.target)).count(),
                "branch_inputs_out":branches.iter().flat_map(|b|&b.inputs).filter(|i|r.contains_neuron(i.source)).count(),
                "sparse_in":edges.iter().filter(|e|r.contains_neuron(e.target)).count(),
                "sparse_out":edges.iter().filter(|e|r.contains_neuron(e.source)).count(),
                "nonzero_units":actual.iter().filter(|x|**x!=0.).count(),
                "changed_units":actual.iter().zip(baseline).filter(|(a,b)|a!=b).count(),
                "activation_l1_delta":difference(actual,baseline)
            });
            regions.insert(r.kind, row);
        }
        assert_eq!(regions.len(), 9);
        assert_eq!(total, 2048);
        json!(regions)
    }

    fn summary(&self, control: &Self) -> Value {
        // A new focus can change both the length and the ordering of the
        // candidate list. Only compare logits for the same actions.
        let same_candidates = self.keys == control.keys;
        json!({"activation_l1_delta":difference(&self.activations,&control.activations),
            "fast_weight_l1_delta":difference(&self.fast,&control.fast),
            "post_sleep_fast_l1_delta":difference(&self.after_sleep,&control.after_sleep),
            "lifetime_weight_l1_delta":difference(&self.lifetime,&control.lifetime),
            "withdrawn_connections":self.withdrawn,
            "same_candidates":same_candidates,
            "action_changed":self.choices()!=control.choices(),
            "logit_l1_delta":same_candidates.then(||difference(&self.logits,&control.logits)),
            "microsteps":self.microsteps, "recalled_candidates":self.recalled_candidates,
            "replay_l1":self.replay_l1,"promoted_l1":self.promoted_l1,
            "fast_weight_l1":self.fast_l1(),"recurrent_fast_l1":self.recurrent_l1,
            "credit_lanes":self.waking_credit,"prediction_mae_before_after":self.forecast_error,
            "enabled_channels":self.enabled_channels,"selected_motors":self.motors,
            "choice":self.action,"logit":self.logit,"branches_evaluated":self.branches,
            "focal_targets":self.foci,"forecast_dimensions":self.predicted.len(),
            "replayed_observations":self.sleep_updates,"retained_episodes":self.retained_episodes,
            "nonzero_forecasts":self.predicted.iter().filter(|x|**x!=0.).count()})
    }
}

// An edit to a silent lane can still change the denominator of the
// normalized projection. Preserve the magnitude and flip only the sign.
// Test all eight basis inputs on a receptor assigned to actual synapses.
fn isolated_responses(birth: &Newborn) -> ResultOf<[f32; 8]> {
    let upload = alife_gpu_backend::GpuPhenotypeUpload::try_from(&birth.brain)?;
    let expected = birth.expressed.brain_genome.plasticity_parameters().receptor_profile();
    let row = upload
        .synapse_learning_metadata
        .iter()
        .find_map(|synapse| {
            let encoded = &upload.plasticity_receptors[synapse.receptor_index as usize];
            (synapse.reserved == 0 && encoded.learning_rate > 0. && &encoded.receptor_weights == expected.weights())
                .then_some(encoded)
        })
        .ok_or("inherited learning profile is unassigned")?;
    let profile = alife_core::PlasticityReceptorProfile::try_new(row.receptor_weights)?;
    let mut responses = [0.; 8];
    for (i, response) in responses.iter_mut().enumerate() {
        let mut lanes = [0.; 8];
        lanes[i] = 1.;
        *response = profile.project(&alife_core::NeuromodulatoryFrame::try_new(lanes)?)?;
    }
    Ok(responses)
}

#[test]
#[ignore = "physical GPU and ALIFE_EXPRESSION_CHECKPOINT required"]
fn r83_gpu_expression() -> ResultOf<()> {
    let f = Fixture::load()?;
    let original = f.construct(f.founder(1).clone())?;
    let mut gpu = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let control = observe(&mut gpu, &original)?;
    let repeated = observe(&mut gpu, &original)?;
    assert_eq!(control.activations, repeated.activations);
    assert_eq!(control.fast, repeated.fast);
    assert_eq!(control.logits, repeated.logits);
    assert_eq!(control.lifetime, repeated.lifetime);
    assert_eq!(control.after_sleep, repeated.after_sleep);
    let mut rows = BTreeMap::new();
    rows.insert("control".to_string(), control.summary(&control));
    rows.insert("repeat".to_string(), repeated.summary(&control));
    let mut regions = BTreeMap::from([("control".to_string(), control.regions(&original, &control))]);
    let mut failures = Vec::new();
    let mut cases = interventions();
    cases.extend([
        ("sensory_lobe_ratio", json!(0.)),
        ("working_memory_ratio", json!(0.)),
        ("association_lobe_ratio", json!(0.)),
        ("connectivity_density", json!(0.)),
        ("motor_head_width", json!(1)),
        ("episodic_capacity", json!(4)),
        ("predictor_capacity", json!(8)),
        ("predictor_learning_rate", json!(0.)),
        ("sleep_consolidation_rate", json!(0.)),
        ("learning.sleep_staging_rate", json!(0.)),
        ("sleep_replay_rate", json!(0.)),
        ("learning.sleep_replay_rate", json!(0.)),
        ("learning.fast_min", json!(-0.00000001)),
        ("learning.fast_max", json!(0.00000001)),
        ("learning.sleep_weight_limit", json!(0.00000001)),
    ]);
    for (name, value) in cases {
        eprintln!("GPU probe {name}");
        let birth = f.construct(intervene(f.founder(1).clone(), name, &value)?)?;
        let probe = observe(&mut gpu, &birth).map_err(|e| format!("{name} at {value}: {e}"))?;
        let mut record = probe.summary(&control);
        record["allele"] = value.clone();
        let key = if rows.contains_key(name) { format!("{name}.low") } else { name.to_string() };
        eprintln!("{record}");
        if matches!(
            name,
            "sensory_lobe_ratio"
                | "association_lobe_ratio"
                | "working_memory_ratio"
                | "connectivity_density"
                | "motor_head_width"
                | "dendritic_branch_capacity"
        ) {
            regions.insert(key.clone(), probe.regions(&birth, &control));
        }
        let ok = match name {
            "sensory_lobe_ratio"
            | "association_lobe_ratio"
            | "working_memory_ratio"
            | "connectivity_density"
            | "receptor_sensitivity" => probe.activations != control.activations,
            "motor_head_width" => {
                probe.activations != control.activations && (!key.ends_with(".low") || probe.withdrawn > 0)
            }
            "dendritic_branch_capacity" => {
                probe.branches > control.branches && probe.activations != control.activations
            }
            "attention_capacity" => probe.foci > control.foci,
            "motor_head_count" | "motor_layout_v2" | "motor_layout_v3" => {
                probe.enabled_channels != control.enabled_channels
            }
            "predictor_capacity" if key.ends_with(".low") => {
                probe.predicted.len() == control.predicted.len()
                    && probe.predicted.iter().filter(|x| **x != 0.).count() <= 8
            }
            "predictor_capacity" => {
                probe.predicted.len() > control.predicted.len()
                    && probe.predicted[control.predicted.len()..].iter().any(|x| *x != 0.)
            }
            "predictor_learning_rate" if key.ends_with(".low") => {
                probe.predicted.iter().all(|x| *x == 0.) && probe.predicted != control.predicted
            }
            "predictor_learning_rate" => {
                probe.forecast_error[0] == control.forecast_error[0]
                    && probe.forecast_error[1] < control.forecast_error[1]
            }
            "plasticity" => probe.recurrent_l1 == 0. && control.recurrent_l1 > 0.,
            "learning.base_learning_rate" => {
                probe.waking_credit == control.waking_credit && probe.fast_l1() > control.fast_l1()
            }
            "learning.eligibility_decay" | "learning.normalization_rate" => probe.fast != control.fast,
            "decoder_lifetime_rate_policy" => probe.fast != control.fast,
            _ if name.starts_with("receptor.") => {
                let lane = name["receptor.".len()..].parse::<usize>()?;
                let opposite = json!(-value.as_f64().unwrap());
                let reversed = f.construct(intervene(f.founder(1).clone(), name, &opposite)?)?;
                let positive = isolated_responses(&birth)?;
                let negative = isolated_responses(&reversed)?;
                let mut expected = positive;
                expected[lane] = -expected[lane];
                let matched = observe(&mut gpu, &reversed)?;
                let signal = probe.waking_credit[lane];
                record["sign_control"] = json!({"basis_positive":positive,"basis_negative":negative,
                    "credit":signal,"fast_l1_delta":difference(&probe.fast,&matched.fast)});
                positive[lane] > 0.
                    && negative == expected
                    && probe.waking_credit == matched.waking_credit
                    && probe.activations == matched.activations
                    && (probe.fast != matched.fast) == (signal != 0.)
                    && probe.fast != control.fast
            }
            "sleep_replay_rate" | "learning.sleep_replay_rate" => {
                probe.after_sleep != control.after_sleep && probe.fast == control.fast
            }
            "learning.sleep_fast_decay_rate" => {
                probe.after_sleep != control.after_sleep && probe.lifetime == control.lifetime
            }
            "sleep_consolidation_rate" | "learning.sleep_staging_rate" => {
                probe.lifetime != control.lifetime && probe.fast == control.fast
            }
            "learning.sleep_weight_limit" if key.ends_with(".low") => probe.lifetime != control.lifetime,
            "learning.fast_min" | "learning.fast_max" if key.ends_with(".low") => probe.fast != control.fast,
            "motor_learning_rate" | "attention_learning_rate" | "concept_learning_rate" => probe.fast != control.fast,
            "genetic_weight_variation" | "procedural_distance_gain" => probe.activations == control.activations,
            // No target-specific claim from a single observation when the
            // stimulus is absent or the mechanism has its own focused test.
            _ => {
                record["check"] = json!("observation_only");
                rows.insert(key, record);
                continue;
            }
        };
        record["check"] = json!(if ok { "passed" } else { "failed" });
        if !ok {
            failures.push(key.clone());
        }
        rows.insert(key, record);
    }
    // The two named credit profiles differ on memory and cognitive
    // readouts. A blank bank gives them no recall evidence to learn from.
    let with_recall = |gpu: &mut GpuClosedLoopBackend, birth: &Newborn| -> ResultOf<Sample> {
        let mut world = birth.world(true)?;
        world.try_advance_tick()?;
        world.try_advance_tick()?;
        observe_conditioned(gpu, birth, world, false, Some(&control.memory))
    };
    let remembered = with_recall(&mut gpu, &original)?;
    assert!(remembered.recalled_candidates > 0, "the conditioning episode was not retrieved");
    rows.insert("recall.control".to_owned(), remembered.summary(&remembered));
    for (name, value) in
        [("action_candidate_credit_profile", json!("SignedConsequences")), ("memory_candidate_bound", json!(0.))]
    {
        let birth = f.construct(intervene(f.founder(1).clone(), name, &value)?)?;
        let sample = with_recall(&mut gpu, &birth)?;
        assert_eq!(sample.recalled_candidates, remembered.recalled_candidates);
        assert_eq!(sample.keys, remembered.keys);
        let ok = if name == "memory_candidate_bound" {
            sample.logits != remembered.logits
        } else {
            sample.logits == remembered.logits && sample.fast != remembered.fast
        };
        let key = format!("recall.{name}");
        let mut record = sample.summary(&remembered);
        record["allele"] = value;
        record["check"] = json!(if ok { "passed" } else { "failed" });
        eprintln!("GPU probe {key} {record}");
        if !ok {
            failures.push(key.clone());
        }
        rows.insert(key, record);
    }
    // Innate salience is zero at ordinary drive levels. Check the scores
    // of matching opportunities after crossing the relevant threshold.
    use alife_core::{CandidateActionFamily as Family, ChemicalOverrides};
    for (name, drive, family) in [
        ("reflex_strength", "fatigue", Family::Rest),
        ("food_attraction", "hunger", Family::Approach),
        ("hazard_aversion", "pain", Family::Avoid),
    ] {
        let level: ChemicalOverrides = serde_json::from_value(json!({(drive):0.98}))?;
        let challenge = |gpu: &mut GpuClosedLoopBackend, birth: &Newborn| -> ResultOf<Sample> {
            let mut world = birth.world(true)?;
            world.apply_organism_chemical_overrides(OrganismId(1), &level)?;
            observe_in(gpu, birth, world)
        };
        let reference = challenge(&mut gpu, &original)?;
        let birth = f.construct(intervene(f.founder(1).clone(), name, &json!(0.))?)?;
        let sample = challenge(&mut gpu, &birth)?;
        assert_eq!(reference.keys, sample.keys);
        let mut record = sample.summary(&reference);
        let gain = reference
            .keys
            .iter()
            .enumerate()
            .filter(|(_, key)| key[1] == json!(family))
            .map(|(i, _)| reference.logits[i] - sample.logits[i])
            .max_by(f32::total_cmp)
            .ok_or_else(|| format!("missing {family:?} opportunity"))?;
        let key = format!("urgent.{name}");
        record["control"] = reference.summary(&reference);
        record["allele"] = json!(0.);
        record["drive"] = json!(drive);
        record["family"] = json!(family);
        record["founder_advantage"] = json!(gain);
        record["check"] = json!(if gain > 0. { "passed" } else { "failed" });
        eprintln!("GPU probe {key} {record}");
        if gain <= 0. {
            failures.push(key.clone());
        }
        rows.insert(key, record);
    }
    report(
        "r83-hardware.json",
        &json!({"checkpoint":f.source.sha256,"hardware":gpu.hardware_receipt(),"observations":rows,"regions":regions,"failed":failures}),
    )?;
    assert!(failures.is_empty(), "no measured effect for {failures:?}");
    Ok(())
}

/// Additional probes on fresh lives. The body and brain genes are fixed
/// within each pair. The adult workbench study uses the original live
/// checkpoint instead and includes both dose controls and mirrored rooms.
#[test]
#[ignore = "physical GPU and ALIFE_EXPRESSION_CHECKPOINT required"]
fn r83_gpu_expression_chemical_routes() -> ResultOf<()> {
    use alife_core::ChemicalOverrides;
    let fixture = Fixture::load()?;
    let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut observations = BTreeMap::new();
    let mut failures = Vec::new();
    for variant in ["founder", "sensitive", "full"] {
        let mut genome = fixture.founder(1).clone();
        if variant != "founder" {
            genome = intervene(genome, "receptor_sensitivity", &json!(1.0))?;
        }
        if variant == "full" {
            genome.body.sensory_acuity = ContinuousLocus::mean(1., 1.)?;
        }
        let brain = fixture.construct(genome)?;
        brain.world(false)?;
        let subject = OrganismId(1);
        let mut base = brain.world(true)?;
        for level in [0.1, 0.9] {
            let mut young = base.clone();
            young.apply_organism_chemical_overrides(
                subject,
                &ChemicalOverrides { reproductive_drive: Some(level), ..Default::default() },
            )?;
            let bio = young.organism_registry().get(subject).unwrap().biochemistry();
            assert!(!bio.development.puberty_reached);
            assert_eq!(bio.homeostasis.drives.reproductive_drive, 0.0);
        }
        base.start_with_adult_founders()?;
        for (name, index) in [
            ("hunger", 0),
            ("fatigue", 1),
            ("fear", 2),
            ("pain", 3),
            ("loneliness", 4),
            ("curiosity", 5),
            ("brain_atp", 6),
            ("temperature_stress", 7),
            ("reproductive_drive", 8),
            ("boredom", 9),
            ("adrenaline", 11),
            ("cortisol", 12),
            ("dopamine", 13),
            ("oxytocin", 14),
            ("serotonin", 15),
            ("acetylcholine", 16),
            ("learning_modulator", 17),
            ("developmental_hormone", 18),
            ("sleep_pressure", 19),
            ("praise", 20),
            ("endo_ext1", 21),
        ] {
            let mut samples = Vec::new();
            let mut reference = None;
            let low = if name == "brain_atp" { 0.30_f32 } else { 0.10 };
            for level in [low, 0.9] {
                let mut world = base.clone();
                let input: ChemicalOverrides = serde_json::from_value(json!({(name):level}))?;
                world.apply_organism_chemical_overrides(subject, &input)?;
                let bio = world.organism_registry().get(subject).unwrap().biochemistry();
                assert!(bio.development.puberty_reached);
                let mut lanes = [bio.homeostasis.drives.to_array(), bio.homeostasis.hormones.to_array()].concat();
                assert_eq!(lanes.remove(index), level);
                assert_eq!(reference.get_or_insert_with(|| lanes.clone()), &lanes);
                samples.push(
                    observe_in(&mut backend, &brain, world).map_err(|e| format!("{variant}.{name} {level}: {e}"))?,
                );
            }
            let [lo, hi] = samples.as_slice() else { unreachable!() };
            let label = format!("{variant}.{name}");
            let mut evidence = hi.summary(lo);
            let wired = brain.brain.sensor_encoder().assignments().iter().any(|a| {
                a.source_group() == alife_core::SensorEncoderSourceGroup::Homeostasis
                    && usize::from(a.source_index()) == index
            });
            let modulator = match name {
                "adrenaline" => Some((lo.effects.regional_excitability, hi.effects.regional_excitability)),
                "cortisol" => Some((lo.effects.plasticity_aversive, hi.effects.plasticity_aversive)),
                "dopamine" => Some((lo.effects.plasticity_appetitive, hi.effects.plasticity_appetitive)),
                "serotonin" => Some((lo.effects.consolidation_gate, hi.effects.consolidation_gate)),
                "acetylcholine" => Some((lo.effects.attention_gain, hi.effects.attention_gain)),
                "sleep_pressure" => Some((lo.effects.sleep_gate, hi.effects.sleep_gate)),
                _ => None,
            };
            evidence["doses"] = json!([low, 0.9]);
            evidence["direct_input"] = json!(wired);
            evidence["modulation"] = json!(modulator);
            if (wired && lo.activations == hi.activations)
                || (matches!(name, "dopamine" | "cortisol") && lo.fast == hi.fast)
                || modulator.is_some_and(|(low, high)| high <= low)
                || (variant != "founder" && !wired)
                || (name == "endo_ext1" && !wired && (lo.activations != hi.activations || lo.fast != hi.fast))
            {
                failures.push(label.clone());
            }
            observations.insert(label, evidence);
        }
    }
    report(
        "r83-chemical-routes.json",
        &json!({
            "checkpoint":fixture.source.sha256, "hardware":backend.hardware_receipt(),
            "observations":observations, "failed":failures, "juvenile_gate":true
        }),
    )?;
    assert!(failures.is_empty(), "chemical routes {failures:?}");
    Ok(())
}

/// Some conditional circuits are usually quiet in an empty room. Hold a
/// stimulus constant for the whole series. Only the named template field
/// changes per pair. This is a mechanism test, not a natural behavior score.
#[test]
#[ignore = "physical GPU and ALIFE_EXPRESSION_CHECKPOINT required"]
fn r83_gpu_expression_inherited_circuits() -> ResultOf<()> {
    use alife_core::{DendriticBranch, DendriticBranchSet, DendriticInputRef, LanguageTokenId};
    let f = Fixture::load()?;
    let mut gpu = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut stimulus = f.founder(1).clone();
    let wiring = std::sync::Arc::make_mut(stimulus.brain.construction.inherited_wiring.as_mut().unwrap());
    // Drive one vocal cell, one association cue, a key, a value, a
    // query, a write gate, and a quiet reset gate. In particular the
    // lexical mirror is only active when the vocal input exceeds 0.55.
    let mut branches = wiring.dendritic_branches.branches().to_vec();
    for (index, (target, gain)) in [
        (1856, 8.),
        (384, 2.),
        (1600, 1.),
        (1616, 1.),
        (1632, 0.35),
        (1648, 8.),
        (1649, -8.),
        (944, 1.),
        (945, 1.),
        (946, 1.),
    ]
    .into_iter()
    .enumerate()
    {
        branches[index] = DendriticBranch::new(
            target,
            -1.,
            gain,
            vec![DendriticInputRef::new(41, 0.125)?, DendriticInputRef::new(42, 0.125)?],
        )?;
    }
    wiring.dendritic_branches = DendriticBranchSet::new(branches)?;
    wiring.vnext_config.consequence_rollout_enabled = true;
    wiring.vnext_config.consequence_rollout_gain = 4.;
    wiring.vnext_config.ponder_conflict_margin = 1.0e6;
    wiring.vnext_config.kv_write_gain = 0.3;
    let reference = serde_json::to_value(wiring.vnext_config)?;
    let cases = [
        ("gated_only_dendritic_atp", json!(false)),
        ("max_ponder_microsteps", json!(4)),
        ("ponder_conflict_margin", json!(0.00001)),
        ("silent_inner_speech", json!(false)),
        ("inner_speech_gain", json!(0.)),
        ("kv_scratchpad_enabled", json!(false)),
        ("kv_decay", json!(0.)),
        ("kv_write_gain", json!(0.)),
        ("kv_read_gain", json!(0.)),
        ("kv_write_gate_neuron", json!(1649)),
        ("kv_reset_gate_neuron", json!(1648)),
        ("consequence_rollout_enabled", json!(false)),
        ("consequence_rollout_gain", json!(0.)),
        ("semantic_role_summary_enabled", json!(false)),
        ("semantic_role_gain", json!(0.)),
        ("lexical_mirror_enabled", json!(false)),
        ("lexical_mirror_gain", json!(0.)),
    ];
    assert_eq!(cases.len(), reference.as_object().unwrap().len());
    let original = f.construct(stimulus.clone())?;
    let probe = |gpu: &mut GpuClosedLoopBackend, birth: &Newborn| -> ResultOf<Sample> {
        let mut world = birth.world(true)?;
        let id = OrganismId(1);
        let entity = world.organism_registry().get(id).unwrap().world_entity_id();
        let pos = world.entity(entity).unwrap().position;
        world.emit_player_tokens(
            Some(id),
            pos,
            // The summary is intentionally silent for starter-only speech.
            vec![LanguageTokenId::new(1)?, LanguageTokenId::new(2)?, LanguageTokenId::new(52)?],
        )?;
        observe_conditioned(gpu, birth, world, true, None)
    };
    let control = probe(&mut gpu, &original)?;
    let repeat = probe(&mut gpu, &original)?;
    assert_eq!(control.microsteps, 6);
    assert_eq!(control.activations, repeat.activations);
    assert_eq!(control.logits, repeat.logits);
    assert_eq!(control.kv, repeat.kv);
    let mut rows = BTreeMap::new();
    let mut failures = Vec::new();
    for (name, value) in cases.into_iter().chain([("branch_output_gain", json!(0.)), ("sparse_edge_weight", json!(0.))])
    {
        eprintln!("wiring probe {name}");
        let mut genome = stimulus.clone();
        let w = std::sync::Arc::make_mut(genome.brain.construction.inherited_wiring.as_mut().unwrap());
        match name {
            "branch_output_gain" => {
                let mut b = w.dendritic_branches.branches().to_vec();
                b.iter_mut().find(|b| b.target == 1856 && b.threshold == -1.).unwrap().output_gain = 0.;
                w.dendritic_branches = DendriticBranchSet::new(b)?;
            }
            "sparse_edge_weight" => {
                for e in &mut w.vnext_sparse_edges {
                    e.weight = 0.;
                }
            }
            _ => {
                let mut settings = reference.clone();
                let field = settings.get_mut(name).unwrap();
                assert_ne!(field, &value);
                *field = value.clone();
                w.vnext_config = serde_json::from_value(settings)?;
            }
        }
        let birth = f.construct(serde_json::from_slice(&serde_json::to_vec(&genome)?)?)?;
        assert_eq!(original.upload.genetic_weight_bits, birth.upload.genetic_weight_bits);
        assert_eq!(original.upload.source_indices, birth.upload.source_indices);
        assert_ne!(original.brain.phenotype_hash(), birth.brain.phenotype_hash());
        let sample = probe(&mut gpu, &birth).map_err(|e| format!("{name}: {e}"))?;
        let ok = match name {
            "gated_only_dendritic_atp" => {
                sample.branches > control.branches && sample.activations == control.activations
            }
            "max_ponder_microsteps" => sample.microsteps == 4 && sample.activations != control.activations,
            "kv_scratchpad_enabled" => sample.kv.is_empty() && sample.activations != control.activations,
            "kv_reset_gate_neuron" => sample.kv.iter().all(|&v| v == 0.) && sample.kv != control.kv,
            "kv_decay" | "kv_write_gain" | "kv_write_gate_neuron" => sample.kv != control.kv,
            "ponder_conflict_margin" | "consequence_rollout_enabled" | "consequence_rollout_gain" => {
                sample.logits != control.logits && sample.activations == control.activations
            }
            "semantic_role_summary_enabled" | "semantic_role_gain" => {
                sample.activations[2016..] != control.activations[2016..]
            }
            "silent_inner_speech" | "inner_speech_gain" | "lexical_mirror_enabled" | "lexical_mirror_gain" => {
                sample.activations[1632..1648] != control.activations[1632..1648]
            }
            "kv_read_gain" => sample.activations[1664..1680] != control.activations[1664..1680],
            _ => sample.activations != control.activations,
        };
        let mut row = sample.summary(&control);
        row["value"] = value;
        row["kv_l1"] = json!(sample.kv.iter().map(|x| x.abs()).sum::<f32>());
        row["check"] = json!(if ok { "passed" } else { "failed" });
        eprintln!("{row}");
        if !ok {
            failures.push(name);
        }
        rows.insert(name, row);
    }
    report(
        "r83-inherited-circuits.json",
        &json!({"checkpoint":f.source.sha256,"hardware":gpu.hardware_receipt(),"control":control.summary(&control),"config":reference,"observations":rows,"failed":failures}),
    )?;
    assert!(failures.is_empty(), "no measured effect for {failures:?}");
    Ok(())
}

/// Exercise the ordinary save and resume path with multiple expressed
/// settings together. The source brain remains read-only.
#[test]
#[ignore = "local R83 checkpoint and Vulkan hardware required"]
fn r83_gpu_expression_save_resume() -> ResultOf<()> {
    const SEED: u64 = 21419;
    let f = Fixture::load()?;
    let mut genome = f.founder(1).clone();
    for (name, value) in [
        ("attention_capacity", json!(4)),
        ("working_memory_ratio", json!(1.)),
        ("connectivity_density", json!(0.)),
        ("motor_head_width", json!(24)),
        ("dendritic_branch_capacity", json!(768)),
        ("episodic_capacity", json!(512)),
        ("predictor_capacity", json!(32)),
    ] {
        genome = intervene(genome, name, &value)?;
    }
    let birth = f.construct(genome)?;
    let game = birth.game(true)?;
    let tier = BrainScaleTier::Standard2048;
    let mut config = alife_world::RuntimeConfig::deterministic_default(SEED, tier);
    config.features.gpu_backend_enabled = true;
    let base = PortableSaveFile::from_headless_world(
        "r83-expression-resume",
        &game.world,
        config,
        alife_world::AssetManifest::empty(),
        game.creatures,
    )?;
    let tmp = alife_storage::TemporaryDirectory::new()?;
    let save = tmp.path().join("world.json");
    let assets = tmp.path().join("assets");
    fs::create_dir(&assets)?;
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut live = GpuLiveBrainRuntime::new_profiled(backend, game.world, SEED, tier, birth.brain.sensor_profile())?;
    live.disable_semantic_prior();
    live.attach_durable_checkpoint_boundary(&save, &assets, base)?;
    for _ in 0..4 {
        assert!(live.tick()?.iter().all(|s| s.patch_sealed));
    }
    let exact = live.capture_portable_checkpoint()?;
    crate::GpuDurableSaveManifest::publish_snapshot(&save, &assets, &exact)?;
    live.rebind_durable_checkpoint_boundary(&save, &assets, &exact)?;
    let mut resumed = live.restored_clone_from_durability_for_test()?;
    resumed.disable_semantic_prior();
    assert_eq!(resumed.live_world().tick(), live.live_world().tick());
    let mut learned = Vec::new();
    for id in [OrganismId(1), OrganismId(2)] {
        let original = live.active_fast_weights_for_test(id)?;
        assert!(original.iter().any(|&v| v != 0.));
        assert_eq!(original, resumed.active_fast_weights_for_test(id)?);
        assert_eq!(live.active_lifetime_weights_for_test(id)?, resumed.active_lifetime_weights_for_test(id)?);
        assert_eq!(live.memory_sidecar_for_test(id), resumed.memory_sidecar_for_test(id));
        assert_eq!(resumed.memory_sidecar_for_test(id).unwrap().bank().capacity(), 512);
        let record = resumed.live_world().organism_registry().get(id).unwrap();
        assert_eq!(record.genome(), live.live_world().organism_registry().get(id).unwrap().genome());
        assert_eq!(record.phenotype().brain_genome.inherited_wiring.as_deref(), f.source.germline_v11.as_ref());
        learned.push(original.iter().filter(|&&v| v != 0.).count());
    }
    let recaptured = resumed.capture_portable_checkpoint()?;
    assert!(recaptured.creatures == exact.creatures, "resumed checkpoint changed a creature asset");
    let first = live.tick()?;
    let second = resumed.tick()?;
    assert_eq!(first.len(), 2);
    assert_eq!(second.len(), first.len());
    for (a, b) in first.iter().zip(&second) {
        assert!(a.patch_sealed && b.patch_sealed);
        assert_eq!(a.organism_id, b.organism_id);
        assert_eq!(a.selected_action_id, b.selected_action_id);
    }
    report(
        "r83-save-resume.json",
        &json!({"checkpoint":f.source.sha256,
        "hardware":live.live_hardware_receipt(),"ticks":exact.world.tick.raw(),
        "matched_actions":second.iter().map(|s|s.selected_action_id).collect::<Vec<_>>(),
        "nonzero_fast_weights":learned, "episodic_capacity":512,
        "branch_count":birth.state.dendritic_branches().branches().len(),
        "sparse_edges":birth.state.vnext_sparse_edges().len(),
        "allocation":birth.brain.cognitive_architecture().allocation()}),
    )
}

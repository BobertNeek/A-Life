//! Cross the first two ordinary player utterances with the third. No player
//! feedback, retries, sleep or grading. The only intervention is whether to speak.
use super::*;
use alife_world::AudibleUtterance;

fn check_hearing(patch: &alife_core::ExperiencePatch, prompt: Option<&AudibleUtterance>) {
    let sensory = patch.pre_action().sensory();
    assert!(sensory.semantic_context.is_none());
    let mut heard = sensory
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .filter(|t| t.source_kind != UtteranceSourceKind::Creature);
    if let Some(p) = prompt {
        assert_eq!(p.emitted_tick, patch.header().world_tick);
        assert_eq!(p.source_kind, UtteranceSourceKind::Player);
        assert_eq!(p.addressee, Some(LEARNER));
        assert!(p.speaker_id.is_none() && p.teacher_channel.is_none());
        assert_eq!(p.tokens.len(), 2);
        for (i, id) in [8, 1].into_iter().enumerate() {
            let t = heard.next().expect("missing player token");
            assert_eq!(u32::from(p.tokens[i].raw()), id);
            assert_eq!((t.utterance_id, usize::from(t.sequence_position), t.token_id), (p.utterance_id, i, id));
            assert_eq!(
                (t.source_kind, t.addressee, t.source_position),
                (p.source_kind, p.addressee, p.source_position)
            );
            assert!(t.speaker_id.is_none() && t.source_entity.is_none() && t.teacher_channel.is_none());
            assert!(t.confidence.raw() > 0.0);
        }
    }
    assert!(heard.next().is_none(), "unexpected external speech");
}

// The standard GPU test build records the sealed global choice and every actual
// channel. The optional native trace adds movement and leading global alternatives,
// which need not include both manipulation scores. Never replay a live decision.
fn observed_step(rt: &mut Runtime, trace: bool) -> (LiveBrainTickSummary, Value) {
    #[cfg(all(feature = "world-epoch", not(feature = "foundation-training")))]
    if trace {
        let (row, mut capture) = rt.capture_step_choices(true, step);
        assert!(capture.capacity_failure.is_none() && capture.rows.len() == 1);
        let detail = capture.rows.remove(&LEARNER.raw()).unwrap();
        assert_eq!(detail["tick"], row.world_tick_before.raw());
        let decision = rt.latest_sealed_patch_for(LEARNER).unwrap().decision().neural_evidence().unwrap();
        assert_eq!(detail["frame"], json!(decision.frame_digest));
        assert_eq!(detail["global"], decision.candidate_index);
        return (row, detail);
    }
    assert!(!trace, "selector trace requires world-epoch without foundation-training");
    (step(rt), Value::Null)
}

fn record_execution(rt: &Runtime, row: &LiveBrainTickSummary, observation: &mut Value) {
    let patch = rt.latest_sealed_patch_for(LEARNER).unwrap();
    let bundle = patch.selected_bundle().unwrap();
    let actual = row.motor_execution.as_ref().unwrap();
    let outcomes = &patch.outcome().joint.as_ref().unwrap().channel_outcomes;
    assert_eq!(bundle.channels, actual.requested_channels);
    assert_eq!(bundle.channels.len(), actual.channel_receipts.len());
    assert_eq!(actual.channel_receipts.len(), outcomes.len());
    let receipts: Vec<_> = actual
        .channel_receipts
        .iter()
        .zip(outcomes)
        .map(|(r, sealed)| {
            let execution = sealed.execution_evidence.unwrap();
            assert_eq!(r.command.target.and_then(|t| t.entity), execution.command_target);
            assert_eq!(
                (r.command.channel, r.command.primitive, r.physical),
                (sealed.channel, execution.primitive, sealed.physical)
            );
            let transfers: Vec<_> = r
                .grip_transfers
                .iter()
                .map(|g| {
                    json!({
                        "kind": format!("{:?}", g.kind), "object":g.object,
                        "previous_owner":g.previous_owner, "new_owner":g.new_owner,
                        "previous_position":g.previous_position, "new_position":g.new_position,
                    })
                })
                .collect();
            json!({"command":r.command, "phase":format!("{:?}", r.phase), "physical":r.physical,
               "execution":execution, "observation":r.observation, "eat_failure":r.eat_failure,
               "grip_transfers":transfers, "play_stimulation":r.play_stimulation, "investigation":r.investigation})
        })
        .collect();
    let actor = rt.world.organism_registry().get(LEARNER).unwrap().world_entity_id();
    let body = rt.world.entity(actor).unwrap();
    observation["pose_after"] = json!({"position":body.position, "heading":body.body_yaw});
    observation["requested_bundle"] = json!(bundle);
    observation["channel_receipts"] = Value::Array(receipts);
    observation["global_choice"] = json!(patch.decision().neural_evidence().unwrap());
    observation["causal_digest"] = json!(patch.causal_digest().unwrap());
    observation["grab_candidates"] = json!(patch
        .pre_action()
        .perception()
        .candidates()
        .iter()
        .filter(|c| c.action_id == HeadlessActionIds::GRAB)
        .collect::<Vec<_>>());
}

fn episode(rt: &mut Runtime, start_red: bool, history: bool, third: bool, trace: bool) -> Value {
    let mut trials = Vec::new();
    let mut before_third = Value::Null;
    let mut authority = Vec::new();
    for (i, spoken) in [history, history, third].into_iter().enumerate() {
        if i == 2 {
            before_third = state(rt);
        }
        let (red, offered, prompt) = serve_tasting(rt, i, start_red, spoken);
        let id = offered[0].id;
        let food = rt.world.entity(id).unwrap();
        assert_eq!(red, [start_red, !start_red, !start_red][i]);
        assert_eq!(food.position, position(&rt.world, [-0.32, 0.32, -0.32][i], 0.48));
        assert_eq!(food.grounded_physical.color, if red { [0.92, 0.15, 0.12] } else { [0.12, 0.15, 0.92] });
        assert_eq!((food.nutrition, food.hazard_pain), (0.002, 0.0));
        assert_eq!(prompt.is_some(), spoken);
        if let Some(p) = &prompt {
            assert_eq!(p.source_position, position(&rt.world, 0.0, 0.5));
        }
        let mut steps = Vec::new();
        for j in 0..3 {
            let tick = (3 * i + j) as u64;
            assert_eq!(rt.world.tick().raw(), tick);
            let before = (tick == 6).then(|| rt.world.clone());
            let (row, selector) = observed_step(rt, trace && matches!(tick, 5 | 6));
            assert!(row.patch_sealed && rt.world.last_player_care(LEARNER).is_none());
            assert_eq!((row.world_tick_before.raw(), row.world_tick_after.raw()), (tick, tick + 1));
            assert_eq!(row.patch_sequence_id, Some(tick + 1));
            let patch = rt.latest_sealed_patch_for(LEARNER).unwrap();
            assert_eq!(patch.header().sensor_profile.profile, SensorProfile::GroundedTerrainVisionV1);
            assert!(matches!(patch.decision().evidence, alife_core::DecisionEvidence::NeuralClosedLoopGpu(_)));
            let receipt = &rt.last_gpu_authority_receipts()[0];
            receipt.validate().unwrap();
            assert!(matches!(
                receipt.evidence(),
                alife_gpu_backend::GpuAuthorityCommitEvidenceV1::LearningCommitted { .. }
            ));
            // These digests include backend-local generations. Keep them outside the paired observations.
            authority.push(receipt.receipt_digest());
            check_hearing(patch, prompt.as_ref().filter(|_| j == 0));
            let input = rt.semantic_prior_metrics().unwrap().decision_inputs.back().unwrap();
            assert_eq!(
                (input.tick, input.sequence, input.frame_digest),
                (tick, tick + 1, patch.pre_action().perception().frame_digest())
            );
            assert_eq!((input.nonzero_prior_lanes, input.nonzero_encoded_prior_lanes), (0, 0));
            let mut observation = describe(rt, &row, &offered);
            observation["outcome_tick"] = json!(row.world_tick_after);
            observation["selector"] = selector;
            observation["prior_input"] = json!(input);
            observation["carried_by_after"] = json!(rt.world.entity(id).and_then(|item| item.carried_by));
            record_execution(rt, &row, &mut observation);
            if let Some(before) = before {
                // Consult the physical oracle only after this decision is sealed.
                opportunity::food_availability(&before, rt, &row, [id]).record(&mut observation);
            }
            steps.push(observation);
        }
        trials.push(json!({"trial":i,"red":red,"offered_physical":offered[0],"prompt":prompt,"steps":steps}));
        remove(rt, id);
    }
    assert_eq!(rt.world.tick().raw(), 9);
    let prior = rt.semantic_prior_metrics().unwrap();
    assert_eq!((prior.requests, prior.delivered_frames, prior.decision_frames_with_prior), (0, 0, 0));
    json!({"trials":trials, "before_third":before_third, "authority_digests":authority,
           "brain_class":rt.brain_class, "sensor":rt.sensor_profile, "prior_backend":prior.backend})
}

#[test]
#[ignore = "private R86 GPU diagnostic, requires a fresh QUALIA_CARE_ONSET_DIR"]
fn run_prompt_onset() {
    for (key, value) in [
        ("ALIFE_SLM_PRIOR", "off"),
        ("ALIFE_SLM_PRIOR_BACKEND", "off"),
        ("ALIFE_GPU_BACKEND", "vulkan"),
        ("ALIFE_AUDIO", "off"),
        ("ALIFE_NO_AUDIO", "1"),
    ] {
        assert_eq!(std::env::var(key).as_deref(), Ok(value), "{key}");
    }
    let trace = std::env::var_os("QUALIA_CARE_ONSET_TRACE").is_some_and(|v| {
        assert_eq!(v, "1");
        #[cfg(all(feature = "world-epoch", not(feature = "foundation-training")))]
        {
            true
        }
        #[cfg(not(all(feature = "world-epoch", not(feature = "foundation-training"))))]
        panic!("selector trace requires world-epoch without foundation-training")
    });
    let root = std::path::PathBuf::from(std::env::var_os("QUALIA_CARE_ONSET_DIR").unwrap());
    assert!(root.is_absolute());
    fs::create_dir(&root).expect("use a new private directory under an existing parent");
    let mut hardware = None;
    let mut arms = Vec::new();
    // Each schedule occupies each run-order position once across the four
    // seed × color blocks. Both members of a history pair are fresh lives.
    for (seed, first_history) in [(155485, false), (840933, true)] {
        let mut initial = None;
        for start_red in [false, true] {
            for history in [first_history, !first_history] {
                let first_third = start_red ^ history;
                let [a, b] = [first_third, !first_third].map(|third| {
                    let name = format!("{seed}-red{start_red}-history{history}-third{third}");
                    let dir = root.join(&name);
                    fs::create_dir(&dir).unwrap();
                    let mut rt = new_life(&dir, seed);
                    assert_eq!(rt.brain_class, BrainScaleTier::Standard2048);
                    assert_eq!(rt.sensor_profile, SensorProfile::GroundedTerrainVisionV1);
                    assert_eq!(rt.semantic_prior_metrics().unwrap().backend, "off");
                    assert!(rt.authority_telemetry().authoritative);
                    let mut gpu = json!(rt.backend.hardware_receipt());
                    // Generation belongs to this backend instance. Keep it in each private gpu.json.
                    gpu.as_object_mut().unwrap().remove("generation").unwrap();
                    assert_eq!(gpu["backend_api"], "vulkan");
                    assert_eq!(hardware.get_or_insert_with(|| gpu.clone()), &gpu);
                    let start = ["start.json", "place-setting.json", "schedule.json"]
                        .map(|file| fs::read(dir.join(file)).unwrap());
                    assert!(initial.get_or_insert_with(|| start.clone()) == &start, "initial state drift for {seed}");
                    let mut arm = episode(&mut rt, start_red, history, third, trace);
                    arm["directory"] = json!(name);
                    arm["seed"] = json!(seed);
                    arm["start_red"] = json!(start_red);
                    arm["history"] = json!(history);
                    arm["third"] = json!(third);
                    arm
                });
                for i in 0..2 {
                    assert!(a["trials"][i] == b["trials"][i], "pre-prompt drift in trial {i}, seed {seed}");
                }
                assert!(a["before_third"] == b["before_third"], "pre-prompt state drift for {seed}");
                assert_eq!(a["trials"][2]["offered_physical"], b["trials"][2]["offered_physical"]);
                arms.extend([a, b]);
            }
        }
    }
    assert_eq!(arms.len(), 16);
    let report = json!({"schema":"r86-care-prompt-onset-v1","trace":trace,"hardware":hardware,"arms":arms});
    publish_resume(&root, "onset.json", &serde_json::to_string(&report).unwrap());
}

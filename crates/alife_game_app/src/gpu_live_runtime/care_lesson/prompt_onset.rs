//! Cross the first two ordinary player utterances with the third. No player
//! feedback, retries, sleep or grading. The only intervention is whether to speak.
use super::*;
use alife_core::CanonicalDigestBuilder;
use alife_world::{AudibleUtterance, HeadlessWorldSignatureDigest};

const REQUIRED_PRE_PROMPT_KEYS: &[&str] = &[
    "founder",
    "source_sha256",
    "tick",
    "id",
    "genome",
    "pos",
    "heading",
    "homeostasis",
    "health",
    "sleep",
    "generation",
    "replay_events",
    "sleep_work",
    "checkpoint",
    "phenotype",
    "topology",
    "topology_sidecar",
    "world",
    "world_semantic",
    "lifetime",
    "fast",
];

fn live_brain_authority_digest(receipt_digest: [u64; 4], topology_digest: [u64; 4]) -> [u64; 4] {
    let mut brain_authority = CanonicalDigestBuilder::new(b"alife.live-brain-authority.v4");
    for word in receipt_digest {
        brain_authority.write_u64(word);
    }
    for word in topology_digest {
        brain_authority.write_u64(word);
    }
    brain_authority.finish256()
}

fn semantic_brain_digest(checkpoint_digest: [u64; 4], topology_digest: [u64; 4]) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(b"alife.care-onset.semantic-brain.v1");
    for word in checkpoint_digest {
        digest.write_u64(word);
    }
    for word in topology_digest {
        digest.write_u64(word);
    }
    digest.finish256()
}

// Each fresh GPU backend increments a process-global `hardware_receipt_generation`,
// which enters `world`'s `state_graph.brain.content_digest` via the live authority
// receipt after tick 0. Verify the live seal matches this arm's own authority receipt,
// then re-seal ONLY `state_graph.brain.content_digest` on a disposable world clone
// using the instance-independent neural checkpoint + topology sidecar digest.
fn semantic_world_digest(
    world: &HeadlessWorld,
    expected_live_brain: [u64; 4],
    semantic_brain: [u64; 4],
) -> Result<HeadlessWorldSignatureDigest, String> {
    let record = world.organism_registry().get(LEARNER).ok_or_else(|| "missing learner record".to_string())?;
    let tick = world.tick();
    if record.biochemistry().tick != tick {
        return Err(format!(
            "learner biochemistry tick {} != world tick {}",
            record.biochemistry().tick.raw(),
            tick.raw()
        ));
    }
    let graph = record.state_graph();
    if graph.brain.causal_tick != tick {
        return Err(format!("stale brain state-graph causal_tick {} != {}", graph.brain.causal_tick.raw(), tick.raw()));
    }
    if graph.memory.causal_tick != tick {
        return Err(format!(
            "stale memory state-graph causal_tick {} != {}",
            graph.memory.causal_tick.raw(),
            tick.raw()
        ));
    }
    if graph.brain.content_digest != expected_live_brain {
        return Err(format!(
            "world brain seal {:?} != expected live authority {:?}",
            graph.brain.content_digest, expected_live_brain
        ));
    }
    let memory_digest = graph.memory.content_digest;
    let mut normalized = world.clone();
    normalized
        .seal_cognitive_subsystems_in_place(LEARNER, tick, semantic_brain, memory_digest)
        .map_err(|err| format!("failed to re-seal disposable world copy: {err}"))?;
    normalized.canonical_signature_digest().map_err(|err| format!("failed to digest normalized world copy: {err}"))
}

fn capture_before_third(rt: &mut Runtime) -> Value {
    let mut snap = state(rt);
    assert_eq!(rt.last_gpu_authority_receipts().len(), 1);
    let receipt = &rt.last_gpu_authority_receipts()[0];
    receipt.validate().unwrap();
    let topology_sidecar = rt.topologies.get(&LEARNER.raw()).unwrap().diagnostics().canonical_digest;
    let expected_live_brain = live_brain_authority_digest(receipt.receipt_digest(), topology_sidecar);
    let checkpoint: [u64; 4] = serde_json::from_value(snap["checkpoint"].clone()).unwrap();
    let semantic_brain = semantic_brain_digest(checkpoint, topology_sidecar);
    let world_semantic = semantic_world_digest(&rt.world, expected_live_brain, semantic_brain)
        .unwrap_or_else(|err| panic!("failed to normalize pre-prompt world digest: {err}"));
    snap["topology_sidecar"] = json!(topology_sidecar);
    snap["world_semantic"] = json!(world_semantic);
    snap
}

fn collect_json_diffs(path: &str, a: &Value, b: &Value, diffs: &mut Vec<String>) {
    if a == b {
        return;
    }
    match (a, b) {
        (Value::Object(ma), Value::Object(mb)) => {
            let mut keys: Vec<&String> = ma.keys().chain(mb.keys()).collect();
            keys.sort_unstable();
            keys.dedup();
            for key in keys {
                let child = if path.is_empty() { key.clone() } else { format!("{path}.{key}") };
                match (ma.get(key), mb.get(key)) {
                    (Some(va), Some(vb)) => collect_json_diffs(&child, va, vb, diffs),
                    (Some(va), None) => diffs.push(format!("{child}: only in a ({va})")),
                    (None, Some(vb)) => diffs.push(format!("{child}: only in b ({vb})")),
                    (None, None) => unreachable!(),
                }
            }
        }
        (Value::Array(aa), Value::Array(ab))
            if aa.len() == ab.len() && aa.iter().chain(ab.iter()).any(|v| v.is_object() || v.is_array()) =>
        {
            for (idx, (va, vb)) in aa.iter().zip(ab.iter()).enumerate() {
                let child = format!("{path}[{idx}]");
                collect_json_diffs(&child, va, vb, diffs);
            }
        }
        _ => {
            let label = if path.is_empty() { "<root>" } else { path };
            diffs.push(format!("{label}: a={a} != b={b}"));
        }
    }
}

fn format_json_diff(a: &Value, b: &Value) -> String {
    let mut diffs = Vec::new();
    collect_json_diffs("", a, b, &mut diffs);
    diffs.join("\n")
}

fn compare_pre_prompt_state(a: &Value, b: &Value) -> Result<(), String> {
    let (Some(ma), Some(mb)) = (a.as_object(), b.as_object()) else {
        return Err(format!("pre-prompt state must be JSON objects: a={a}, b={b}"));
    };
    let mut diffs = Vec::new();
    for &key in REQUIRED_PRE_PROMPT_KEYS {
        if !ma.contains_key(key) {
            diffs.push(format!("{key}: missing from a"));
        }
        if !mb.contains_key(key) {
            diffs.push(format!("{key}: missing from b"));
        }
    }
    let mut keys: Vec<&String> = ma.keys().chain(mb.keys()).collect();
    keys.sort_unstable();
    keys.dedup();
    for key in keys {
        match (ma.get(key), mb.get(key)) {
            (Some(va), Some(vb)) if key == "world" => {
                // `world` embeds per-backend `hardware_receipt_generation` via `state_graph.brain`.
                // Full semantic world equivalence is enforced strictly by `world_semantic`.
                match (
                    serde_json::from_value::<HeadlessWorldSignatureDigest>(va.clone()),
                    serde_json::from_value::<HeadlessWorldSignatureDigest>(vb.clone()),
                ) {
                    (Ok(wa), Ok(wb)) => {
                        if wa.schema_version != wb.schema_version {
                            diffs.push(format!(
                                "world.schema_version: a={} != b={}",
                                wa.schema_version, wb.schema_version
                            ));
                        }
                        if wa.words == [0; 4] || wb.words == [0; 4] {
                            diffs.push(format!("world.words: zero digest (a={va}, b={vb})"));
                        }
                    }
                    _ => diffs.push(format!("world: invalid digest object (a={va}, b={vb})")),
                }
            }
            (Some(va), Some(vb)) => collect_json_diffs(key, va, vb, &mut diffs),
            (Some(va), None) => diffs.push(format!("{key}: only in a ({va})")),
            (None, Some(vb)) => diffs.push(format!("{key}: only in b ({vb})")),
            (None, None) => unreachable!(),
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(diffs.join("\n"))
    }
}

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
            before_third = capture_before_third(rt);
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
                    if a["trials"][i] != b["trials"][i] {
                        let diff = format_json_diff(&a["trials"][i], &b["trials"][i]);
                        panic!(
                            "pre-prompt drift in trial {i}, seed {seed} ({} vs {}):\n{diff}",
                            a["directory"], b["directory"]
                        );
                    }
                }
                if let Err(diff) = compare_pre_prompt_state(&a["before_third"], &b["before_third"]) {
                    panic!("pre-prompt state drift for {seed} ({} vs {}):\n{diff}", a["directory"], b["directory"]);
                }
                assert_eq!(a["trials"][2]["offered_physical"], b["trials"][2]["offered_physical"]);
                arms.extend([a, b]);
            }
        }
    }
    assert_eq!(arms.len(), 16);
    let report = json!({"schema":"r86-care-prompt-onset-v1","trace":trace,"hardware":hardware,"arms":arms});
    publish_resume(&root, "onset.json", &serde_json::to_string(&report).unwrap());
}

#[test]
fn pre_prompt_state_ignores_instance_hardware_generation_but_catches_real_drift() {
    let authority_digest = |hardware_generation: u64| {
        let mut digest = CanonicalDigestBuilder::new(b"alife.gpu.authority-receipt.test.v1");
        digest.write_u64(hardware_generation);
        digest.finish256()
    };
    let topology_sidecar = [11_u64, 22, 33, 44];
    let checkpoint = [55_u64, 66, 77, 88];
    let memory_digest = [99_u64, 100, 101, 102];
    let live_brain_a = live_brain_authority_digest(authority_digest(1), topology_sidecar);
    let live_brain_b = live_brain_authority_digest(authority_digest(2), topology_sidecar);
    assert_ne!(live_brain_a, live_brain_b);

    let mut world_a = super::tests::world();
    let mut world_b = world_a.clone();
    world_a.seal_cognitive_subsystems_in_place(LEARNER, Tick::ZERO, live_brain_a, memory_digest).unwrap();
    world_b.seal_cognitive_subsystems_in_place(LEARNER, Tick::ZERO, live_brain_b, memory_digest).unwrap();

    // Two separate backend instances with generation 1 vs 2 diverge in raw world digest.
    let raw_a = world_a.canonical_signature_digest().unwrap();
    let raw_b = world_b.canonical_signature_digest().unwrap();
    assert_ne!(raw_a, raw_b);

    let semantic_brain = semantic_brain_digest(checkpoint, topology_sidecar);
    let sem_a = semantic_world_digest(&world_a, live_brain_a, semantic_brain).unwrap();
    let sem_b = semantic_world_digest(&world_b, live_brain_b, semantic_brain).unwrap();
    assert_eq!(sem_a, sem_b);
    // Disposable normalization must never mutate either live world.
    assert_eq!(world_a.canonical_signature_digest().unwrap(), raw_a);
    assert_eq!(world_b.canonical_signature_digest().unwrap(), raw_b);

    // Unaccounted brain seal mismatch fails closed.
    let wrong_seal = semantic_world_digest(&world_b, live_brain_a, semantic_brain).unwrap_err();
    assert!(wrong_seal.contains("world brain seal"), "{wrong_seal}");

    let make_state = |world: &HeadlessWorld, raw: HeadlessWorldSignatureDigest, sem: HeadlessWorldSignatureDigest| {
        let record = world.organism_registry().get(LEARNER).unwrap();
        let body = world.entity(record.world_entity_id()).unwrap();
        json!({
            "founder": "standard-n2048-r86",
            "source_sha256": "deadbeef",
            "tick": world.tick().raw(),
            "id": LEARNER.raw(),
            "genome": record.genome().id,
            "pos": body.position,
            "heading": body.body_yaw,
            "homeostasis": record.biochemistry().homeostasis,
            "health": record.biochemistry().body.health,
            "sleep": {"phase": "Awake", "cycles_completed": 0},
            "generation": 7,
            "replay_events": 6,
            "sleep_work": Value::Null,
            "checkpoint": checkpoint,
            "phenotype": [1_u64, 2, 3, 4],
            "topology": [5_u64, 6, 7, 8],
            "topology_sidecar": topology_sidecar,
            "world": raw,
            "world_semantic": sem,
            "lifetime": {"len": 32768, "nonzero": 0, "abs_sum": 0.0, "blake3": "aa"},
            "fast": {"len": 32768, "nonzero": 12, "abs_sum": 0.25, "blake3": "bb"},
        })
    };

    let state_a = make_state(&world_a, raw_a, sem_a);
    let state_b = make_state(&world_b, raw_b, sem_b);
    compare_pre_prompt_state(&state_a, &state_b).unwrap();

    // Real world object drift is caught via `world_semantic`.
    let mut drifted_world = world_b.clone();
    offer(&mut drifted_world, Vec3f::new(0.4, 0.0, 0.2), FoodVariety::Sunberry, true, 0.0);
    let drifted_sem = semantic_world_digest(&drifted_world, live_brain_b, semantic_brain).unwrap();
    let mut drifted = state_b.clone();
    drifted["world_semantic"] = json!(drifted_sem);
    let err = compare_pre_prompt_state(&state_a, &drifted).unwrap_err();
    assert!(err.contains("world_semantic.words"), "{err}");

    // Real memory subsystem drift is caught via `world_semantic`.
    let mut mem_world = super::tests::world();
    mem_world.seal_cognitive_subsystems_in_place(LEARNER, Tick::ZERO, live_brain_b, [199, 100, 101, 102]).unwrap();
    let mem_sem = semantic_world_digest(&mem_world, live_brain_b, semantic_brain).unwrap();
    let mut mem_drifted = state_b.clone();
    mem_drifted["world_semantic"] = json!(mem_sem);
    let err = compare_pre_prompt_state(&state_a, &mem_drifted).unwrap_err();
    assert!(err.contains("world_semantic.words"), "{err}");

    // Real neural checkpoint, fast-weight, and chemistry drift each report their exact field path.
    let mut neural_drifted = state_b.clone();
    neural_drifted["checkpoint"] = json!([55_u64, 66, 77, 89]);
    let err = compare_pre_prompt_state(&state_a, &neural_drifted).unwrap_err();
    assert!(err.contains("checkpoint:"), "{err}");

    let mut fast_drifted = state_b.clone();
    fast_drifted["fast"]["blake3"] = json!("cc");
    let err = compare_pre_prompt_state(&state_a, &fast_drifted).unwrap_err();
    assert!(err.contains("fast.blake3:"), "{err}");

    let mut chem_drifted = state_b.clone();
    chem_drifted["homeostasis"]["drives"]["hunger"] = json!(0.75);
    let err = compare_pre_prompt_state(&state_a, &chem_drifted).unwrap_err();
    assert!(err.contains("homeostasis.drives.hunger:"), "{err}");

    // Extra state-graph revision on world_b is still caught even when content digests match.
    let mut rev_world = world_b.clone();
    rev_world.seal_cognitive_subsystems_in_place(LEARNER, Tick::ZERO, live_brain_b, memory_digest).unwrap();
    let rev_sem = semantic_world_digest(&rev_world, live_brain_b, semantic_brain).unwrap();
    assert_ne!(rev_sem, sem_a);
}

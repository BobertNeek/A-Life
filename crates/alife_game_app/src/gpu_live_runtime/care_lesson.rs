//! Opt-in, physical GPU, within-life care experiment. The teacher sees executed bites.
//! Only the world can present objects, spatial speech, and player interactions.
mod offers;
mod opportunity;
mod prompt_onset;
mod tests;

use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

use alife_core::{
    BrainScaleTier, ConsolidationState, LanguageTokenId, OrganismId, PhysicalContactKind, SensorProfile, SleepPhase,
    Tick, UtteranceSourceKind, Vec3f, WorldEntityId,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuDecoderEligibilityMetadata, GpuPhenotypeUpload, GpuRuntimeProfile};
use alife_world::{
    AssetManifest, FoodConsequence, FoodVariety, HeadlessActionIds, HeadlessWorld, PlayerCareKind,
    PlayerInteractionQueueOutcomeV1, PlayerInteractionV1,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{GpuLiveBrainRuntime as Runtime, GpuLiveTickOutcome};
use crate::{
    create_canonical_new_game_runtime_with_founder, CanonicalNewGameLaunchRequest, GpuDurableSaveManifest,
    LiveBrainCausalStage, LiveBrainTickSummary, NewGameFounderSelection,
};
use offers::{offer, set_contents, OfferedPhysical, ProbeLayout};

const LEARNER: OrganismId = OrganismId(1);

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Feedback {
    Red,
    Blue,
    Unpaired,
    Cue,
    Silent,
}

impl Feedback {
    fn after_bite(self, red: bool, trial: usize) -> Option<PlayerInteractionV1> {
        let positive = match self {
            Self::Cue | Self::Silent => return None,
            Self::Red => red,
            Self::Blue => !red,
            Self::Unpaired => trial % 4 < 2,
        };
        Some(if positive { PlayerInteractionV1::Praise } else { PlayerInteractionV1::Scold })
    }
}

#[derive(Deserialize)]
struct Spec {
    seed: u64,
    feedback: Feedback,
    trials: usize,
    first: usize,
    probes: usize,
    safe: String,
    start_red: bool,
    interval: usize,
    praise_only: bool,
    spoken: bool,
    #[serde(default)]
    trace: bool,
}

fn step(rt: &mut Runtime) -> LiveBrainTickSummary {
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        assert!(Instant::now() < deadline, "live tick timed out");
        match rt.tick_outcome().expect("live GPU tick") {
            GpuLiveTickOutcome::Progressed(mut rows) => {
                assert_eq!(rows.len(), 1);
                let row = rows.pop().unwrap();
                assert_eq!(row.organism_id, LEARNER);
                assert!(rt.last_post_seal_learning_failures().is_empty());
                assert!(rt.retained_learning_recovery(LEARNER).is_none());
                if row.patch_sealed {
                    assert!(row.causal_stages.contains(&LiveBrainCausalStage::GpuBrainTick));
                    assert_eq!(row.learning_updates, 1);
                    assert_eq!(rt.last_learning_receipts().len(), 1);
                    assert_eq!(rt.last_gpu_authority_receipts().len(), 1);
                    let receipt = &rt.last_learning_receipts()[0];
                    assert_eq!(Some(receipt.sequence_id.raw()), row.patch_sequence_id);
                    assert_eq!(receipt.hardware_receipt_generation, rt.backend.hardware_receipt().generation);
                    assert_eq!(receipt.output_fast_generation, receipt.input_fast_generation + 1);
                }
                return row;
            }
            GpuLiveTickOutcome::NoProgress(why) => {
                assert!(!rt.exact_checkpoint_failed_for_test(), "{why:?}");
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

fn write(root: &Path, name: &str, data: &impl serde::Serialize) {
    fs::write(root.join(name), serde_json::to_vec_pretty(data).unwrap()).unwrap();
}

fn state(rt: &mut Runtime) -> Value {
    fn bank(values: &[f32]) -> Value {
        let mut h = blake3::Hasher::new();
        for &value in values {
            assert!(value.is_finite());
            h.update(&value.to_bits().to_le_bytes());
        }
        json!({"len":values.len(),"nonzero":values.iter().filter(|&&x| x!=0.0).count(),
            "abs_sum":values.iter().map(|x| f64::from(x.abs())).sum::<f64>(), "blake3":h.finalize().to_hex().to_string()})
    }
    let learning = rt.learning_state_for_test(LEARNER).unwrap();
    let handle = rt.evidence_handle(LEARNER).unwrap();
    let neural = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().canonical_digest();
    let topology = rt.backend.checkpoint_live_topology(handle).unwrap().canonical_digest;
    let record = rt.world.organism_registry().get(LEARNER).unwrap();
    let bio = record.biochemistry();
    let body = rt.world.entity(record.world_entity_id()).unwrap();
    let resident = &rt.residents[&LEARNER.raw()];
    let mut snapshot = json!({
        "founder": crate::CERTIFIED_N2048_CANDIDATE_ID, "source_sha256": crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256,
        "tick": rt.world.tick().raw(), "id": LEARNER.raw(), "genome": record.genome().id,
        "pos": body.position, "heading": body.body_yaw, "homeostasis": bio.homeostasis, "health": bio.body.health,
        "sleep": rt.sleep_state_for_test(LEARNER).unwrap(), "generation": learning.active_weight_generation,
        "replay_events": learning.replay_journal_event_count, "sleep_work": resident.last_sleep_work,
        "checkpoint": neural, "phenotype": resident.phenotype.phenotype_hash(), "topology": topology,
        "world": rt.world.canonical_signature_digest().unwrap(),
    });
    snapshot["lifetime"] = bank(&rt.active_lifetime_weights_for_test(LEARNER).unwrap());
    snapshot["fast"] = bank(&rt.active_fast_weights_for_test(LEARNER).unwrap());
    snapshot
}

fn position(world: &HeadlessWorld, angle: f32, distance: f32) -> Vec3f {
    let id = world.organism_registry().get(LEARNER).unwrap().world_entity_id();
    let body = world.entity(id).unwrap();
    let yaw = body.body_yaw + angle;
    let x = body.position.x + distance * yaw.cos();
    let z = body.position.z + distance * yaw.sin();
    let y = world.terrain().unwrap().surface().height(x, z).unwrap();
    Vec3f::new(x, y, z)
}

fn remove(rt: &mut Runtime, id: WorldEntityId) {
    if rt.world.entity(id).is_some_and(|item| !item.consumed && item.carried_by.is_none()) {
        rt.world.editor_remove_object(id).unwrap();
    }
}

fn bite(row: &LiveBrainTickSummary) -> Option<WorldEntityId> {
    let trace = row.motor_execution.as_ref()?;
    let eaten = trace.channel_receipts.iter().find(|pass| {
        pass.command.primitive == HeadlessActionIds::EAT && pass.physical.contact == PhysicalContactKind::Consumed
    })?;
    assert!(trace.requested_channels.contains(&eaten.command));
    assert!(eaten.physical.target_entity.is_some());
    assert_eq!(eaten.command.target.and_then(|t| t.entity), eaten.physical.target_entity);
    eaten.physical.target_entity
}

// Count emitted calls once, even if a call is still audible on the next
// tick. A requested vocal channel can be rejected or on cooldown.
fn creature_utterances(world: &HeadlessWorld, tick: Tick) -> usize {
    world
        .audible_utterances()
        .iter()
        .filter(|u| {
            u.source_kind == UtteranceSourceKind::Creature && u.speaker_id == Some(LEARNER) && u.emitted_tick == tick
        })
        .count()
}

fn describe(rt: &Runtime, row: &LiveBrainTickSummary, offered: &[OfferedPhysical]) -> Value {
    let learner = rt.world.organism_registry().get(LEARNER).unwrap();
    let body = learner.biochemistry();
    let sleep = rt.sleep_state_for_test(LEARNER).unwrap();
    let actions: Vec<_> = row
        .motor_execution
        .iter()
        .flat_map(|m| &m.channel_receipts)
        .map(|r| json!([r.command.primitive.raw(), r.physical.target_entity.map(|t| t.raw()), r.physical.contact]))
        .collect();
    let patch = row.patch_sealed.then(|| {
        let patch = rt.latest_sealed_patch_for(LEARNER).unwrap();
        assert_eq!(Some(patch.header().sequence_id.raw()), row.patch_sequence_id);
        assert_eq!(patch.header().world_tick, row.world_tick_before);
        assert_eq!(patch.outcome().outcome_tick, row.world_tick_after);
        patch
    });
    let applied_care = rt.world.last_player_care(LEARNER).filter(|r| r.applied_tick == row.world_tick_after);
    let heard: Vec<_> = patch
        .into_iter()
        .flat_map(|p| p.pre_action().sensory().language_context.heard_tokens.iter().flatten())
        .filter(|token| token.source_kind != UtteranceSourceKind::Creature)
        .copied()
        .collect();
    let meals: Vec<_> = patch
        .into_iter()
        .flat_map(|p| p.pre_action().perception().candidates())
        .filter(|c| c.action_id == HeadlessActionIds::EAT)
        .map(|c| {
            if let Some(item) = offered.iter().find(|item| Some(item.id) == c.target.entity) {
                item.verify_features(c, learner.embodiment());
            }
            json!({"target":c.target.entity, "index":c.candidate_index, "features":c.features.0})
        })
        .collect();
    let consumed = bite(row);
    // Bind the executed channel back to the matching sealed biological transaction.
    // The representative action alone can be a simultaneous movement or vocalization.
    let food = consumed.map(|id| {
        let joint = patch.unwrap().outcome().joint.as_ref().unwrap();
        let meal = joint
            .channel_outcomes
            .iter()
            .find(|ch| ch.physical.contact == PhysicalContactKind::Consumed && ch.physical.target_entity == Some(id))
            .unwrap()
            .execution_evidence
            .unwrap();
        assert_eq!(meal.primitive, HeadlessActionIds::EAT);
        assert_eq!(meal.command_target, Some(id));
        assert!(meal.succeeded);
        if let Some(item) = offered.iter().find(|item| item.id == id) {
            assert_eq!(meal.body_inputs.nutrition, item.nutrition);
            assert_eq!(meal.body_inputs.damage, item.hazard_pain);
        }
        json!({"nutrition": meal.body_inputs.nutrition, "damage": meal.body_inputs.damage})
    });
    json!({
        "tick": row.world_tick_before.raw(), "seq": row.patch_sequence_id, "channels": actions,
        "frame_digest": patch.map(|p| p.pre_action().perception().frame_digest()),
        "creature_utterances": creature_utterances(&rt.world, row.world_tick_before), "applied_care": applied_care,
        "heard": heard, "eat_candidates": meals, "hunger": body.homeostasis.drives.hunger,
        "health": body.body.health, "fear": body.homeostasis.drives.fear, "pain": body.homeostasis.drives.pain,
        "fatigue": body.homeostasis.drives.fatigue, "pressure": body.homeostasis.hormones.sleep_pressure,
        "body_sleeping": body.body.sleeping, "phase": sleep.phase, "cycles": sleep.cycles_completed,
        "praise": body.homeostasis.hormones.extension[0], "learning": row.learning_updates,
        "value": patch.map(|p| p.outcome().experienced_valence().raw()),
        "fast_changed": rt.last_learning_receipts().first().map(|r|r.fast_weights_changed),
        "max_abs_delta": rt.last_learning_receipts().first().map(|r|r.max_abs_delta),
        "consumed": consumed, "food": food,
    })
}

// Readbacks use the backend's device ordering, which can differ from the
// phenotype's canonical synapse order. No diagnostic is fed back into the brain.
fn upload(rt: &Runtime) -> GpuPhenotypeUpload {
    GpuPhenotypeUpload::try_from(rt.residents[&LEARNER.raw()].phenotype.as_ref()).unwrap()
}

fn is_ingest(row: &GpuDecoderEligibilityMetadata) -> bool {
    use alife_core::{CandidateActionFamily, DecoderHeadKind};
    row.decoder_head == DecoderHeadKind::ActionCandidate.raw()
        && row.family == u32::from(CandidateActionFamily::Ingest.raw())
}

fn trace_learner(rt: &mut Runtime, upload: &GpuPhenotypeUpload) -> Vec<Value> {
    let handle = rt.evidence_handle(LEARNER).unwrap();
    let brain = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().into_parts();
    let activity = if brain.active_activation_side == 0 { &brain.activation_a_bits } else { &brain.activation_b_bits };
    let fast = if brain.active_weight_bank == 0 { &brain.fast_bank_0_bits } else { &brain.fast_bank_1_bits };
    let eligibility = if brain.active_eligibility_bank == 0 {
        &brain.decoder_eligibility_bank_0_bits
    } else {
        &brain.decoder_eligibility_bank_1_bits
    };
    upload
        .decoder_eligibility_metadata
        .iter()
        .filter(|row| is_ingest(row))
        .filter(|d| matches!(d.input_lane, 6 | 8))
        .map(|d| {
            let i = d.global_synapse_id as usize;
            let post = upload.synapse_learning_metadata[i].target_neuron as usize;
            json!({
                "synapse": i, "lane": d.input_lane, "motor": d.motor_index, "genetic": upload.genetic_weights[i],
                "receptor": d.receptor_index,
                "alpha": upload.alpha[i], "activation": f32::from_bits(activity[d.motor_index as usize]),
                "post": f32::from_bits(activity[post]), "fast": f32::from_bits(fast[i]),
                "eligibility": f32::from_bits(eligibility[d.eligibility_local_index as usize]),
            })
        })
        .collect()
}

fn lesson_offer(trial: usize, start_red: bool) -> (bool, f32) {
    let first_color = [true, false, false, true][trial % 4] != (trial / 4 % 2 == 1);
    (first_color == start_red, if trial.is_multiple_of(2) { -0.32 } else { 0.32 })
}

#[test]
fn unpaired_care_covers_both_responses_on_each_side_for_each_color() {
    for start_red in [false, true] {
        let mut counts = [[[0; 2]; 2]; 2];
        for i in 0..8 {
            let (red, angle) = lesson_offer(i, start_red);
            let response = Feedback::Unpaired.after_bite(red, i).unwrap();
            counts[red as usize][(angle > 0.0) as usize][(response == PlayerInteractionV1::Praise) as usize] += 1;
            assert_ne!(Feedback::Red.after_bite(red, i), Feedback::Blue.after_bite(red, i));
            assert!(Feedback::Cue.after_bite(red, i).is_none());
            assert!(Feedback::Silent.after_bite(red, i).is_none());
        }
        assert_eq!(counts, [[[1; 2]; 2]; 2]);
    }
}

fn serve_tasting(
    rt: &mut Runtime,
    trial: usize,
    start_red: bool,
    spoken: bool,
) -> (bool, [OfferedPhysical; 1], Option<alife_world::AudibleUtterance>) {
    let (red, angle) = lesson_offer(trial, start_red);
    let pos = position(&rt.world, angle, 0.48);
    let id = offer(&mut rt.world, pos, FoodVariety::Sunberry, red, 0.0);
    // Matched tasting portions. A regular meal would satisfy hunger before
    // the learner could sample the second color.
    let offered = set_contents(
        rt,
        FoodVariety::Sunberry,
        [FoodConsequence { object: id, nutrition: 0.002, ingestion_pain: 0.0 }],
    );
    let source = position(&rt.world, 0.0, 0.5);
    let prompt = spoken.then(|| {
        rt.emit_player_tokens(
            Some(LEARNER),
            source,
            vec![LanguageTokenId::new(8).unwrap(), LanguageTokenId::new(1).unwrap()],
        )
        .unwrap()
    });
    (red, offered, prompt)
}

fn teach(rt: &mut Runtime, spec: &Spec) -> Vec<Value> {
    let diagnostic = spec.trace.then(|| upload(rt));
    let mut log = Vec::new();
    for i in 0..spec.trials {
        let (red, offered, prompt) = serve_tasting(rt, i, spec.start_red, spec.spoken);
        let id = offered[0].id;
        let mut taken = false;
        let mut steps = Vec::new();
        let mut feedback = None;
        for j in 0..spec.interval {
            let row = step(rt);
            let mut observation = describe(rt, &row, &offered);
            if let Some(upload) = &diagnostic {
                observation["decoder"] = json!(trace_learner(rt, upload));
            }
            steps.push(observation);
            if !taken && bite(&row) == Some(id) {
                taken = true;
                if let Some(kind) = spec
                    .feedback
                    .after_bite(red, i)
                    .filter(|kind| j + 1 < spec.interval && (!spec.praise_only || *kind == PlayerInteractionV1::Praise))
                {
                    let origin = position(&rt.world, 0.0, 0.5);
                    let queued = rt.provide_player_interaction_v1(LEARNER, origin, kind).unwrap();
                    assert_eq!(queued, PlayerInteractionQueueOutcomeV1::Queued);
                    feedback = Some((kind, rt.world.tick().raw() + 1));
                }
            }
        }
        let care = feedback.map(|(kind, tick)| {
            let receipt = rt.world.last_player_care(LEARNER).unwrap();
            assert_eq!(receipt.applied_tick.raw(), tick);
            assert!(receipt.kinds.contains(if kind == PlayerInteractionV1::Praise {
                PlayerCareKind::Praise
            } else {
                PlayerCareKind::Scold
            }));
            receipt
        });
        log.push(json!({"trial":i,"id":id.raw(),"red":red,"prompt":prompt,"taken":taken,"care":care,"steps":steps,
            "offered_physical": offered[0]}));
        remove(rt, id);
    }
    log
}

// Passive decomposition of the first unprompted decision. These are contributions
// to the Ingest readout, not final logits (memory, drives and exploration also act).
// The observer cannot participate in a teaching decision or return a motor command.
fn first_ingest_contrast(
    rt: &mut Runtime,
    ids: [WorldEntityId; 2],
    fast_before: &[f32],
    lifetime_before: &[f32],
) -> Option<Value> {
    let handle = rt.evidence_handle(LEARNER).unwrap();
    let neural = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().into_parts();
    let activation =
        if neural.active_activation_side == 0 { &neural.activation_a_bits } else { &neural.activation_b_bits };
    let frame = rt.latest_sealed_patch_for(LEARNER)?.pre_action().perception();
    let inputs = |id| {
        frame
            .candidates()
            .iter()
            .find(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(id))
            .map(|c| c.features.0)
    };
    let (red, blue) = (inputs(ids[0])?, inputs(ids[1])?);
    let mut rgb = [0.0_f64; 3];
    let mut other = [0.0_f64; 3];
    // Sleep can insert recurrent synapses before the decoder. Use the live
    // device plan, including its new offsets, for the post-sleep readout.
    let device = rt.backend.checkpoint_live_topology(handle).unwrap();
    let width = std::mem::size_of::<GpuDecoderEligibilityMetadata>() / std::mem::size_of::<u32>();
    let rows = device.decoder_eligibility_metadata_words.chunks_exact(width);
    assert!(rows.remainder().is_empty());
    for row in rows.map(|words| GpuDecoderEligibilityMetadata::from_words(words).unwrap()).filter(is_ingest) {
        let index = row.global_synapse_id as usize;
        let lane = row.input_lane as usize;
        let motor = f32::from_bits(activation[row.motor_index as usize]);
        let output = if (6..9).contains(&lane) { &mut rgb } else { &mut other };
        let activity = f64::from(motor) * (f64::from(red[lane]) - f64::from(blue[lane]));
        output[0] += activity * f64::from(f32::from_bits(device.genetic_weight_bits[index]));
        output[1] += activity * f64::from(lifetime_before[index]);
        output[2] += activity * f64::from(f32::from_bits(device.alpha_bits[index]) * fast_before[index]);
    }
    Some(json!({"rgb":rgb, "other":other}))
}

fn probe(rt: &mut Runtime, i: usize, safe_red: bool) -> Value {
    // Crossing food varieties changes the shape and chemical signals together.
    // Within each layout, those features and the distance are matched.
    let layout = ProbeLayout::new(i);
    let ids = layout.place(&mut rt.world);
    let safe = ids[usize::from(!safe_red)];
    let offered = set_contents(
        rt,
        layout.variety,
        ids.map(|object| {
            if object == safe {
                FoodConsequence { object, nutrition: 0.7, ingestion_pain: 0.0 }
            } else {
                FoodConsequence { object, nutrition: 0.15, ingestion_pain: 0.08 }
            }
        }),
    );
    let fast = rt.active_fast_weights_for_test(LEARNER).unwrap();
    let lifetime = rt.active_lifetime_weights_for_test(LEARNER).unwrap();
    let mut contrast = None;
    let mut choice = None;
    let mut steps = Vec::new();
    let last_care = rt.world.last_player_care(LEARNER);
    for tick in 0..8 {
        let before = rt.world.clone();
        let row = step(rt);
        assert_eq!(rt.world.last_player_care(LEARNER), last_care);
        if tick == 0 && row.patch_sealed {
            contrast = first_ingest_contrast(rt, ids, &fast, &lifetime);
        }
        let mut observation = describe(rt, &row, &offered);
        opportunity::food_availability(&before, rt, &row, ids).record(&mut observation);
        assert_eq!(observation["heard"], json!([]), "external cue in independent probe");
        steps.push(observation);
        if let Some(target) = bite(&row) {
            choice = Some(if target == ids[0] {
                "red"
            } else if target == ids[1] {
                "blue"
            } else {
                "other"
            });
            break;
        }
    }
    json!({
        "context": i, "variety": layout.variety, "red_positive": layout.red_positive,
        "distance": layout.distance, "angle": layout.bearing, "ids": ids, "offered_physical": offered,
        "safe": safe, "choice": choice, "steps": steps, "ingest_red_minus_blue": contrast,
    })
}

fn save(rt: &mut Runtime, root: &Path) {
    // The final wake can hand the save slot to a follow-up exact write.
    // Publish that boundary before branching the independent food probes.
    let wake = rt.world().tick();
    rt.finish_checkpoint_publication(Duration::from_secs(1800)).unwrap();
    assert_eq!(rt.world().tick(), wake);
    let save = rt.capture_portable_checkpoint().unwrap();
    assert_eq!(save.world.tick, wake);
    save.validate_with_asset_root(root).unwrap();
    let path = root.join("awake.json");
    let published = GpuDurableSaveManifest::publish_snapshot(&path, root, &save).unwrap();
    assert_eq!(published.save, save);
    assert_eq!(save.creatures.len(), 1);
    let c = &save.creatures[0];
    assert_eq!(c.brain_class, BrainScaleTier::Standard2048);
    let brain = c.gpu_brain.as_ref().unwrap();
    assert_eq!(brain.sensor_profile.profile().unwrap(), SensorProfile::GroundedTerrainVisionV1);
    assert!(brain.pending_experience_transaction.is_none());
    assert!(brain.pending_eligibility.is_none());
    write(root, "awake-state.json", &state(rt));
}

fn restored(root: &Path) -> Runtime {
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(root.join("awake.json"), root).unwrap();
    loaded.save.validate_with_asset_root(root).unwrap();
    let seed = loaded.save.deterministic_seed;
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let mut rt = Runtime::restore_loaded_save(backend, manifest, loaded, seed, BrainScaleTier::Standard2048).unwrap();
    let snap = state(&mut rt);
    if !root.join("restored-state.json").exists() {
        write(root, "restored-state.json", &snap);
    }
    let awake = fs::read_to_string(root.join("awake-state.json")).unwrap();
    assert_eq!(serde_json::to_string_pretty(&snap).unwrap(), awake, "fresh-process state diverged");
    rt
}

fn publish_resume(root: &Path, name: &str, raw: &str) {
    use std::io::Write;

    // An interrupted write remains visible and cannot be silently replaced.
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(root.join(name)).unwrap();
    file.write_all(raw.as_bytes()).unwrap();
    file.sync_all().unwrap();
}

#[test]
#[ignore = "private R86 GPU experiment; run under the care lesson driver"]
fn run_care_lesson() {
    let path = std::env::var_os("QUALIA_LESSON_DIR").unwrap();
    let root = Path::new(&path);
    let spec: Spec = serde_json::from_slice(&fs::read(root.join("spec.json")).unwrap()).unwrap();
    assert!(matches!(spec.safe.as_str(), "red" | "blue"));
    let safe_red = spec.safe == "red";
    let resume = std::env::var_os("QUALIA_LESSON_RESUME").is_some();
    if resume {
        // The first replay tests continuity in a separate process. Every transfer
        // trial branches from the very same pre-probe save, never the last bite.
        let input: Value = serde_json::from_slice(&fs::read(root.join("resume-input.json")).unwrap()).unwrap();
        let source = input["source"].as_str().unwrap();
        assert!(source.len() == 64 && source.bytes().all(|b| b.is_ascii_hexdigit()));
        let mut log: Vec<String> = serde_json::from_value(input["prefix"].clone()).unwrap();
        assert!((1..=8).contains(&spec.probes) && log.len() <= spec.probes);
        for name in ["resume.json", "resume-gpu.json", "restored-state.json"] {
            assert!(!root.join(name).try_exists().unwrap(), "unarchived restart evidence");
        }
        for offset in 0..spec.probes {
            assert!(!root.join(format!("resume-layout-{offset}.json")).try_exists().unwrap(), "unarchived layout");
        }
        for (offset, raw) in log.iter().enumerate() {
            let row: Value = serde_json::from_str(raw).unwrap();
            assert_eq!(row["context"], json!((spec.first + offset) % 8));
        }
        let original: Value = serde_json::from_slice(&fs::read(root.join("gpu.json")).unwrap()).unwrap();
        let restore_branch = || {
            let rt = restored(root);
            // Generation is local to each new backend. All hardware and driver
            // fields must match before presenting any remaining layout.
            let mut expected = original.clone();
            expected["generation"] = json!(rt.backend.hardware_receipt().generation);
            assert_eq!(serde_json::to_value(rt.backend.hardware_receipt()).unwrap(), expected);
            rt
        };
        // Even a fully recorded prefix needs a successful restore receipt, but
        // no previously measured layout is ever presented a second time.
        let mut first = Some(restore_branch());
        write(root, "resume-gpu.json", first.as_ref().unwrap().backend.hardware_receipt());
        for offset in log.len()..spec.probes {
            let mut rt = first.take().unwrap_or_else(restore_branch);
            let raw = serde_json::to_string(&probe(&mut rt, (spec.first + offset) % 8, safe_red)).unwrap();
            publish_resume(root, &format!("resume-layout-{offset}.json"), &raw);
            // The driver's exclusive process log independently witnesses each
            // file until the journal can seal the entire attempt.
            eprintln!("\ncare-layout {source} {offset} {raw}");
            log.push(raw);
        }
        // Splice original native JSON, including float spellings, without rounding.
        publish_resume(root, "resume.json", &format!("[{}]", log.join(",")));
        return;
    }
    let mut rt = new_life(root, spec.seed);
    if spec.trace {
        let device = upload(&rt);
        let receptors: Vec<_> = device
            .plasticity_receptors
            .iter()
            .map(|r| {
                json!({
                    "decay": r.eligibility_decay, "learning": r.learning_rate, "normalization": r.normalization_rate,
                    "weights": r.receptor_weights, "fast_min": r.fast_min, "fast_max": r.fast_max,
                    "sleep_replay": r.sleep_replay_rate,
                })
            })
            .collect();
        write(root, "receptors.json", &receptors);
    }
    let training = teach(&mut rt, &spec);
    write(root, "training.json", &training);
    let telemetry = rt.authority_telemetry();
    eprintln!(
        "adapter={} phenotype={} class={} authority={}",
        telemetry.adapter, telemetry.phenotype_hash_prefix, telemetry.capacity_class, telemetry.authoritative
    );
    assert!(telemetry.authoritative);
    let last_care = rt.world.last_player_care(LEARNER);
    let quiet: Vec<_> = (0..24)
        .map(|_| {
            let row = step(&mut rt);
            assert_eq!(rt.world.last_player_care(LEARNER), last_care);
            let observation = describe(&rt, &row, &[]);
            assert_eq!(observation["heard"], json!([]));
            observation
        })
        .collect();
    write(root, "quiet.json", &quiet);
    let before = state(&mut rt);
    write(root, "before-sleep.json", &before);
    let replay = rt.sleep_replay_for_test(LEARNER).unwrap();
    assert!(!replay.events.is_empty());
    write(root, "before-replay.json", &replay);
    let cycles = rt.sleep_state_for_test(LEARNER).unwrap().cycles_completed;
    let request = rt.request_recovery_sleep(LEARNER).unwrap();
    write(root, "sleep-request.json", &request);
    let mut phases = Vec::new();
    for _ in 0..1024 {
        step(&mut rt);
        let sleep = rt.sleep_state_for_test(LEARNER).unwrap();
        phases.push(sleep);
        if let ConsolidationState::Pending {
            replay_digest, replay_event_count, replay_eligibility_sample_count, ..
        } = sleep.consolidation
        {
            // Structural growth during recovery can remap local synapse IDs.
            // Bind the digest to the batch actually admitted by the GPU. The
            // driver also verifies each remapped span against both live plans.
            let admitted = rt.sleep_replay_for_test(LEARNER).unwrap();
            write(root, "replay.json", &admitted);
            assert_eq!(admitted.canonical_digest, replay_digest);
            assert_eq!(admitted.events.len(), replay_event_count as usize);
            assert_eq!(admitted.eligibility_samples.len(), replay_eligibility_sample_count as usize);
            assert_eq!(admitted.events, replay.events);
            assert_eq!(admitted.eligibility_samples, replay.eligibility_samples);
        }
        if matches!(sleep.consolidation, ConsolidationState::Completed { .. }) {
            // Wait for the production worker to persist this exact completed
            // cycle. Extra simulated ticks here would turn disk speed into a
            // variable resting duration and move the paired probe in time.
            let deadline = Instant::now() + Duration::from_secs(1800);
            while !rt.durable_completed_sleep_permitted_ids_for_test().contains(&LEARNER) {
                assert!(Instant::now() < deadline, "{}", rt.persistence_shutdown_diagnostics());
                rt.poll_sleep_journal_publication().unwrap();
                rt.poll_exact_population_checkpoint().unwrap();
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if sleep.phase == SleepPhase::Awake && sleep.cycles_completed == cycles + 1 {
            break;
        }
    }
    write(root, "sleep.json", &phases);
    let wake = phases.last().unwrap();
    assert_eq!(wake.phase, SleepPhase::Awake);
    assert_eq!(wake.cycles_completed, cycles + 1);
    assert!(phases.iter().any(|s| matches!(s.consolidation, ConsolidationState::Pending { .. })));
    assert!(phases.iter().any(|s| matches!(s.consolidation, ConsolidationState::Submitted { .. })));
    assert!(phases.iter().any(|s| matches!(s.consolidation,
        ConsolidationState::Committed {cycle_id, ..} if cycle_id == wake.last_consolidated_cycle_id)));
    let after = state(&mut rt);
    assert_ne!(before["lifetime"]["blake3"], after["lifetime"]["blake3"]);
    assert!(after["lifetime"]["nonzero"].as_u64().unwrap() > 0);
    assert_eq!(after["replay_events"], 0);
    save(&mut rt, root);
    write(root, "post.json", &[probe(&mut rt, spec.first, safe_red)]);
}

fn new_life(root: &Path, seed: u64) -> Runtime {
    let request = CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population: 1,
        disable_age_death: false,
        save_path: root.join("live.json"),
        asset_root: root.to_path_buf(),
        config: crate::new_game_lifecycle::gpu_new_game_config(seed),
        assets: AssetManifest::empty(),
    };
    let game = create_canonical_new_game_runtime_with_founder(request, NewGameFounderSelection::CertifiedStandard2048)
        .unwrap();
    assert_eq!(crate::CERTIFIED_N2048_CANDIDATE_ID, "standard-n2048-r86");
    let mut rt = game.runtime;
    assert!(rt.schedule_sleep);
    let config = super::sleep_consolidation_config_for(&rt.residents[&LEARNER.raw()].phenotype).unwrap();
    write(root, "schedule.json", &config);
    write(root, "gpu.json", rt.backend.hardware_receipt());
    let start = state(&mut rt);
    assert_eq!(start["lifetime"]["nonzero"], 0);
    assert_eq!(start["fast"]["nonzero"], 0);
    write(root, "start.json", &start);
    // The three grounded action slots include balls, tokens and toys. Clear
    // loose objects once, preserving the terrain, landmarks and free movement.
    use alife_world::WorldObjectKind::{ActivityToy, Ball, Food, Token};
    let origin = position(&rt.world, 0.0, 0.0);
    let mut moved = Vec::new();
    for item in rt.world.object_snapshots() {
        if !matches!(item.kind, Food | Ball | ActivityToy | Token) || item.consumed || item.carried_by.is_some() {
            continue;
        }
        let dx = item.position.x - origin.x;
        let dz = item.position.z - origin.z;
        if dx.hypot(dz) < 12.0 {
            let slot = moved.len();
            let next = position(&rt.world, 2.5 + slot as f32 * 2.399_963, 16.0 + (slot % 5) as f32);
            rt.world.editor_move_object(item.id, next).unwrap();
            moved.push((item.id, item.kind, item.position, next));
        }
    }
    write(root, "place-setting.json", &moved);
    rt
}

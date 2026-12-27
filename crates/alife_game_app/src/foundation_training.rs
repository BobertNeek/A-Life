//! Offline training and evaluation through the game runtime and shared trainer.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    f32::consts::{PI, TAU},
    io::{BufWriter, Read, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

use alife_core::{
    ActionCandidate, ActionCommand, ActionId, ActionKind, ActionTarget, ArchiveLearnedCapturePolicy as CapPolicy,
    BiochemistryState, Blake3Digest, BrainCapacityClass, BrainGenome, BrainPhenotype, BrainScaleTier,
    CandidateActionFamily as Fam, CandidateObservationRef, CompiledSynapseKind, Confidence, DecoderHeadKind,
    DendriticBranchSet, DevelopmentState, DurationTicks, ExperiencePatch, FoundationWeightAsset, Intensity,
    LanguageTokenId, MeasuredPhysiologyTransition, MotorChannel as Chan, MotorCommandBundle, NormalizedScalar,
    OrganismId, OutcomeCreditPacket, PerceptionFrame, PhenotypeCompiler, PhenotypeHash, PhysicalActionOutcome,
    PhysicalContactKind as Contact, PostActionOutcome, ScaffoldContractError, SensorEncoderSourceGroup, SensorProfile,
    Tick, UtteranceSourceKind as UtterSrc, Validate, Vec3f, WorldEntityId, FOUNDATION_LESSON_VOCABULARY,
    MAX_STRUCTURAL_EDGES,
};
use alife_gpu_backend::{
    closed_loop_buffers::GpuPhenotypeUpload, training_rollout::GpuTrainingStateSnapshot as Snap, GpuBrainSlot,
    GpuClosedLoopBackend, GpuRuntimeProfile, GpuTrainingBehaviorKind as BehKind, GpuTrainingDemonstratorAction,
    GpuTrainingRolloutReceipt, GpuTrainingSamplingConfig,
};
use alife_training::{
    AdamWConfig, FoundationTrainer, ReplaySpeechTarget, StageTrainableMask, TrainingFrozenSynapse,
    TrainingInitialState, TrainingReplayCandidate, TrainingReplayEvaluation, TrainingReplayTick, TrainingSequence,
};
use alife_world::{
    CanonicalNewGameConfig as NewGameCfg, FoodVariety, HeadlessActionIds as Id, HeadlessWorld, WorldObjectKind,
};
use serde_json::json;

use crate::{
    gpu_live_runtime::{FoundationActivityEvidence, SemanticPriorMetrics},
    FoundationTrainingStep, GpuLiveBrainRuntime,
};
use FoundationEvaluationStopReason as Stop;
use FoundationTeacherLesson as Lesson;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Step = FoundationTrainingStep;
type RecRef = FoundationReplayRecordRef;
type Rec = FoundationReplayRecord;
type ReplaySrc = FoundationReplaySource;
type Budget = FoundationReplayBudget;
type Opts = FoundationPilotOptions;

mod cohort_replay;
pub(crate) use cohort_replay::CohortReplayWriter;
mod replay_worker;
pub use cohort_replay::{
    inspect_foundation_cohort_replay, FoundationCohortReplayCommit, FoundationCohortReplayLocation,
    FoundationCohortReplayRecovery,
};
pub(crate) use replay_worker::FoundationReplayWorker;
mod comparison_identity;
pub(crate) mod diagnostics;
pub use comparison_identity::{FoundationCheckpointAssessmentIdentityV1, FoundationProbeComparisonIdentityV1};
mod evaluation_observation;
pub(crate) mod food_outcome;
pub use evaluation_observation::{
    FoundationEvaluationObservation, FoundationEvaluationOutcome, FoundationEvaluationStopReason,
};
mod food_need;
mod initial_asset;
pub use food_need::{FoodNeedState, FoundationFoodNeedCondition, FoundationFoodNeedInitialization};
mod lesson_trace;
mod play_assessment;
mod recovery;
pub(crate) mod relocated_food;
pub use food_outcome::{FoodOwnershipSnapshot, FoundationFeedingFoodReceipt, FoundationFoodOutcome};
pub use play_assessment::{assess_foundation_play, FoundationPlayAssessment, FoundationPlayBoredomObservation};
pub use relocated_food::{
    FoundationFoodRelocationAssessment, FoundationFoodRelocationEvent, FoundationFoodRelocationReceipt,
};
mod maze;
pub use diagnostics::{FoundationLessonBudget, FoundationSpeechBehaviorDiagnostics};

fn invalid() -> ScaffoldContractError {
    ScaffoldContractError::InvalidDecisionEvidence
}
fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
fn chk_v(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid().into())
    }
}
fn write_json(path: PathBuf, v: &impl serde::Serialize, pretty: bool) -> Result<()> {
    let b = if pretty { serde_json::to_vec_pretty(v)? } else { serde_json::to_vec(v)? };
    alife_storage::write(path, b)?;
    Ok(())
}
fn is_manip(l: Option<Lesson>) -> bool {
    matches!(l, Some(Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::GrabFood))
}

pub(crate) fn prime_foundation_lesson_prior(
    runtime: &mut GpuLiveBrainRuntime,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    if is_manip(lesson) {
        runtime.require_foundation_rich_information()?;
    }
    runtime.prime_foundation_semantic_prior()?;
    Ok(())
}

pub(crate) fn validate_foundation_lesson_prior(
    runtime: &GpuLiveBrainRuntime,
    output: &Path,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    write_foundation_lesson_prior_readiness(runtime.semantic_prior_metrics(), output, lesson)
}

pub(crate) fn write_foundation_lesson_prior_readiness(
    metrics: Option<&SemanticPriorMetrics>,
    output: &Path,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    if !is_manip(lesson) {
        return Ok(());
    }
    let ok = metrics.is_some_and(|m| {
        m.decision_frames > 0
            && m.decision_frames_without_prior == 0
            && m.decision_frames_with_prior == m.decision_frames
    });
    let doc = json!({
        "lesson": lesson, "rich_information_complete": ok,
        "failure_policy": "log_and_continue_without_prior", "semantic_prior": metrics,
    });
    write_json(output.join("semantic-prior-readiness.json"), &doc, true)?;
    if !ok {
        eprintln!("warning: lesson continued with unaided decisions; see semantic-prior-readiness.json");
    }
    Ok(())
}

fn snapshot_words(s: &Snap, range: Range<u32>) -> Result<&[u32]> {
    let a = range.start.checked_sub(s.mutable_word_base).ok_or_else(invalid)? as usize;
    let b = range.end.checked_sub(s.mutable_word_base).ok_or_else(invalid)? as usize;
    s.mutable_words.get(a..b).ok_or_else(|| invalid().into())
}
fn snapshot_values(s: &Snap, range: Range<u32>) -> Result<Vec<f32>> {
    let v: Vec<f32> = snapshot_words(s, range)?.iter().map(|w| f32::from_bits(*w)).collect();
    chk_v(v.iter().all(|x| x.is_finite()))?;
    Ok(v)
}
fn activation_range(s: &Snap) -> Result<Range<u32>> {
    let r = s.brain_slot.word_ranges();
    match s.active_activation_side {
        0 => Ok(r.activation_a_words.clone()),
        1 => Ok(r.activation_b_words.clone()),
        _ => Err(invalid().into()),
    }
}
fn act_words(s: &Snap) -> Result<&[u32]> {
    snapshot_words(s, activation_range(s)?)
}
fn homeo_words(s: &Snap) -> Result<&[u32]> {
    snapshot_words(s, s.brain_slot.word_ranges().homeostasis_words.clone())
}
pub(crate) fn snapshot_activation(snapshot: &Snap) -> Result<Vec<f32>> {
    snapshot_values(snapshot, activation_range(snapshot)?)
}
fn split_homeostasis(s: &Snap) -> Result<(Vec<f32>, Vec<f32>)> {
    let h = snapshot_values(s, s.brain_slot.word_ranges().homeostasis_words.clone())?;
    let (c, _) = h.as_chunks::<2>();
    Ok((c.iter().map(|r| r[0]).collect(), c.iter().map(|r| r[1]).collect()))
}
fn active_weight_ranges(s: &Snap) -> Result<(Range<u32>, Range<u32>)> {
    let r = s.brain_slot.word_ranges();
    let (l, f) = match s.active_weight_bank {
        0 => (r.lifetime_weight_words.clone(), r.fast_weight_words.clone()),
        1 => (r.lifetime_weight_bank_1_words.clone(), r.fast_weight_bank_1_words.clone()),
        _ => return Err(invalid().into()),
    };
    let n = s.brain_slot.record().synapse_count;
    chk_v(n <= l.end - l.start && n <= f.end - f.start)?;
    Ok((l.start..l.start + n, f.start..f.start + n))
}
fn active_weights(s: &Snap) -> Result<(&[u32], &[u32])> {
    let (l, f) = active_weight_ranges(s)?;
    Ok((snapshot_words(s, l)?, snapshot_words(s, f)?))
}
fn recurrent_synapse_count(p: &BrainPhenotype) -> usize {
    p.synapses().iter().filter(|s| s.kind() == CompiledSynapseKind::Recurrent).count()
}
fn max_non_speech_decoder_lane(p: &BrainPhenotype) -> Option<usize> {
    p.synapses()
        .iter()
        .filter_map(|s| match s.kind() {
            CompiledSynapseKind::Decoder(c) if c.head() != DecoderHeadKind::SpeechPayload => {
                Some(usize::from(c.input_lane()))
            }
            _ => None,
        })
        .max()
}

fn validate_snapshot_topology_with_recurrent(s: &Snap, rec_n: usize) -> Result<()> {
    let p = &s.phenotype;
    chk(s.v11.pending_lifetime_synapse.is_none(), "replay cannot capture an uncommitted structural synapse")?;
    let (rec, c, n, add) =
        (s.brain_slot.record(), s.brain_slot.typed_counts(), p.neuron_count(), s.structural_synapses.len());
    let edges_ok = s.structural_synapses.iter().enumerate().all(|(i, e)| {
        e.slot_index < rec.recurrent_synapse_count
            && e.source < n
            && e.target < n
            && (e.route as usize) < p.projections().len()
            && e.genetic_weight.is_finite()
            && e.alpha.to_bits() == (-0.0_f32).to_bits()
            && (i == 0 || s.structural_synapses[i - 1].slot_index < e.slot_index)
    });
    chk(
        add <= MAX_STRUCTURAL_EDGES
            && rec.synapse_count as usize == p.synapses().len() + add
            && rec.recurrent_synapse_count as usize == rec_n + add
            && edges_ok,
        "captured structural synapses do not match the live GPU slot",
    )?;
    let stride = u32::from(p.candidate_decoder().flattened_input_lane_count());
    let topo_ok = s.handle.phenotype_hash() == p.phenotype_hash()
        && s.handle.class_id() == p.brain_class_id()
        && rec.class_id == u32::from(p.brain_class_id().raw())
        && rec.slot == s.handle.slot()
        && rec.slot_generation == s.handle.generation()
        && rec.neuron_count == n
        && rec.microstep_count == u32::from(p.microstep_count())
        && c.source_indices == rec_n + add
        && c.route_indices == rec_n + add
        && c.target_offsets == n as usize + 1
        && c.neuron_dynamics == n as usize
        && c.projections == p.projections().len()
        && c.route_metadata == p.projections().len()
        && s.v11.neuron_count == n
        && s.brain_slot.decoder_input_stride() == stride;
    chk(topo_ok, "captured GPU topology does not match the compiled replay phenotype")?;
    s.v11.dendritic_branches.validate_for_neuron_count(n)?;
    let (act, hom) = (act_words(s)?, homeo_words(s)?);
    chk_v(act.len() == n as usize && act.iter().all(|w| f32::from_bits(*w).is_finite()))?;
    chk_v(hom.len() == n as usize * 2 && hom.iter().all(|w| (0.0..=1.0).contains(&f32::from_bits(*w))))
}

fn validate_recurrent_continuity(prev: &Snap, next: &Snap) -> Result<()> {
    let ok = prev.handle == next.handle
        && prev.brain_slot == next.brain_slot
        && prev.logical_dispatch_generation == next.logical_dispatch_generation
        && prev.active_activation_side == next.active_activation_side
        && prev.v11.dendritic_branches == next.v11.dendritic_branches
        && next.active_weight_generation >= prev.active_weight_generation
        && act_words(prev)? == act_words(next)?
        && homeo_words(prev)? == homeo_words(next)?;
    chk(ok, "replay must split at sleep, reset, topology, or recurrent/homeostasis state discontinuity")?;
    if prev.active_weight_generation == next.active_weight_generation {
        let ((pl, pf), (nl, nf)) = (active_weights(prev)?, active_weights(next)?);
        chk(
            prev.active_weight_bank == next.active_weight_bank && pl == nl && pf == nf,
            "replay weight state changed without a recorded generation",
        )?;
    }
    Ok(())
}

pub fn foundation_replay_sequence(steps: &[Step], burn_in_ticks: usize) -> Result<TrainingSequence> {
    let p = &steps.first().ok_or_else(invalid)?.before.phenotype;
    let up = GpuPhenotypeUpload::try_from(p.as_ref())?;
    foundation_replay_sequence_with_invariants(
        steps,
        burn_in_ticks,
        &up,
        recurrent_synapse_count(p),
        max_non_speech_decoder_lane(p),
    )
}

fn foundation_replay_sequence_with_invariants(
    steps: &[Step],
    burn_in_ticks: usize,
    up: &GpuPhenotypeUpload,
    rec_n: usize,
    max_lane: Option<usize>,
) -> Result<TrainingSequence> {
    let first = steps.first().ok_or_else(invalid)?;
    let p = &first.before.phenotype;
    let (activity_ema, metabolic_load) = split_homeostasis(&first.before)?;
    let initial = TrainingInitialState {
        activations: snapshot_activation(&first.before)?,
        activity_ema,
        metabolic_load,
        dendrites: first.before.v11.dendritic_branches.clone(),
    };
    let exp_stride = usize::from(p.candidate_decoder().flattened_input_lane_count());
    let mut ticks = Vec::with_capacity(steps.len());
    for (idx, step) in steps.iter().enumerate() {
        step.patch.validate_contract()?;
        validate_snapshot_topology_with_recurrent(&step.before, rec_n)?;
        validate_snapshot_topology_with_recurrent(&step.after_inference, rec_n)?;
        if idx > 0 {
            validate_recurrent_continuity(&steps[idx - 1].after_inference, &step.before)?;
        }
        let (b, a, beh, f) = (&step.before, &step.after_inference, &step.behavior, &step.frame);
        let same_p = |x: &Arc<BrainPhenotype>| Arc::ptr_eq(x, p) || *x == *p;
        let id_ok = same_p(&b.phenotype)
            && same_p(&a.phenotype)
            && f.sensor_profile() == p.sensor_profile()
            && f.organism_id() == first.frame.organism_id()
            && Some(f.tick().raw()) == first.frame.tick().raw().checked_add(idx as u64)
            && b.handle == first.before.handle
            && a.handle == b.handle
            && b.brain_slot == a.brain_slot
            && b.structural_synapses == a.structural_synapses
            && b.handle.organism_id() == f.organism_id()
            && b.tick == f.tick().raw()
            && a.tick == f.tick().raw()
            && beh.tick == f.tick().raw()
            && beh.organism_id == f.organism_id().raw()
            && a.logical_dispatch_generation == beh.dispatch_generation
            && b.logical_dispatch_generation <= a.logical_dispatch_generation
            && b.active_weight_generation == beh.active_weight_generation
            && a.active_weight_generation == b.active_weight_generation
            && a.active_weight_bank == b.active_weight_bank
            && a.active_activation_side == (b.active_activation_side ^ (step.throttle.microsteps & 1))
            && beh.frame_digest == f.frame_digest()
            && step.patch.pre_action().perception().frame_digest() == f.frame_digest()
            && beh.dispatch_generation == step.work.dispatch_generation
            && b.v11.dendritic_branches == initial.dendrites
            && a.v11.dendritic_branches == initial.dendrites
            && beh.decoder_input_stride == exp_stride
            && (24..=54).contains(&beh.decoder_input_stride)
            && beh.decoder_inputs.len() == f.candidates().len() * beh.decoder_input_stride
            && beh.logits.len() == f.candidates().len();
        if !id_ok {
            return Err(format!(
                "capture identity mismatch at row {idx}: tick/frame/before/after/behavior={}/{}/{}/{}, dispatch(before/after/receipt)={}/{}/{}, weights(before/after/receipt)={}/{}/{}, activation(before/after)/microsteps={}/{}/{}, stride/expected={},{}; logits/candidates={}/{}",
                f.tick().raw(), b.tick, a.tick, beh.tick,
                b.logical_dispatch_generation, a.logical_dispatch_generation, beh.dispatch_generation,
                b.active_weight_generation, a.active_weight_generation, beh.active_weight_generation,
                b.active_activation_side, a.active_activation_side, step.throttle.microsteps,
                beh.decoder_input_stride, exp_stride, beh.logits.len(), f.candidates().len()
            ).into());
        }
        let ((lw, fw), (alw, afw)) = (active_weights(b)?, active_weights(a)?);
        chk(lw == alw && fw == afw, "weights changed inside the captured forward dispatch")?;
        chk_v(
            lw.len() == p.synapses().len() + b.structural_synapses.len()
                && fw.len() == lw.len()
                && lw.iter().chain(fw).all(|w| f32::from_bits(*w).is_finite()),
        )?;
        let g_slots = if b.structural_synapses.is_empty() {
            None
        } else {
            let mut ids = Vec::with_capacity(p.synapses().len());
            let mut add = b.structural_synapses.iter().peekable();
            for slot in 0..lw.len() {
                if add.peek().is_some_and(|e| e.slot_index as usize == slot) {
                    add.next();
                } else {
                    ids.push(slot);
                }
            }
            chk(ids.len() == p.synapses().len() && add.next().is_none(), "live structural slot mapping is incomplete")?;
            Some(ids)
        };
        let eff = step.memory_upload.neural_receptor_effects().ok_or_else(invalid)?;
        eff.validate_contract()?;
        chk_v(eff.source_tick == f.tick())?;
        let mut enabled_routes = vec![false; p.projections().len()];
        for &rt in &step.throttle.enabled_route_ids {
            let slot = enabled_routes.get_mut(usize::from(rt)).ok_or_else(invalid)?;
            chk_v(!*slot)?;
            *slot = true;
        }
        chk(max_lane.is_none_or(|l| l < beh.decoder_input_stride), "captured decoder lanes omit a compiled head")?;
        let dec = p.candidate_decoder();
        let candidates = f
            .candidates()
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                let s = ci * beh.decoder_input_stride;
                let inp = beh.decoder_inputs.get(s..s + beh.decoder_input_stride).ok_or_else(invalid)?;
                let mut di = [0.0; 54];
                di[..inp.len()].copy_from_slice(inp);
                let fam = dec.families().iter().find(|x| x.family() == c.family).ok_or_else(invalid)?;
                let bias = fam.innate_contribution(f.homeostasis().drives, c.features);
                Ok(TrainingReplayCandidate {
                    memory_readout: None,
                    family: c.family,
                    decoder_inputs: di,
                    innate_bias: bias,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = p
            .synapses()
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let loc = up.canonical_to_local_synapse[i] as usize;
                let sl = g_slots.as_ref().map_or(loc, |x| x[loc]);
                f32::from_bits(lw[sl]) + s.alpha() * f32::from_bits(fw[sl])
            })
            .collect();
        let structs = b
            .structural_synapses
            .iter()
            .map(|e| {
                let sl = e.slot_index as usize;
                let cad = u32::from(p.projections()[e.route as usize].update_cadence().raw());
                let w = e.genetic_weight + f32::from_bits(lw[sl]) + e.alpha * f32::from_bits(fw[sl]);
                TrainingFrozenSynapse {
                    source: e.source,
                    target: e.target,
                    route: e.route,
                    cadence: cad,
                    effective_weight: w,
                }
            })
            .collect();
        ticks.push(TrainingReplayTick {
            encoded_inputs: snapshot_values(a, a.brain_slot.word_ranges().encoded_input_words.clone())?,
            projection_gain: eff.projection_gain,
            local_threshold_shift: eff.local_threshold_shift,
            microstep_count: u32::from(step.throttle.microsteps),
            enabled_routes,
            effective_weight_offsets: offsets,
            structural_synapses: structs,
            candidates,
        });
    }
    let seq = TrainingSequence {
        phenotype_hash: p.phenotype_hash(),
        initial,
        ticks,
        burn_in_ticks,
        memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0.0, |c| c.max_candidate_gain()),
    };
    seq.validate_for(p)?;
    Ok(seq)
}

pub fn initial_n2048_care_asset(seed: u64) -> Result<FoundationWeightAsset> {
    initial_n2048_care_asset_for_profile(seed, SensorProfile::GroundedTerrainVisionV1)
}

/// Profile selection is a birth operation. Both compiler passes start from the
/// procedural genome. There is no input asset, optimizer state or transfer path.
pub(crate) fn initial_n2048_care_asset_for_profile(seed: u64, profile: SensorProfile) -> Result<FoundationWeightAsset> {
    initial_asset::for_canonical_founder(seed, profile)
}

pub fn parse_fresh_care_sensor_profile(name: &str) -> Result<SensorProfile> {
    match name {
        "grounded-terrain-vision-v1" => Ok(SensorProfile::GroundedTerrainVisionV1),
        "grounded-terrain-motion-v3" => Ok(SensorProfile::GroundedTerrainMotionV3),
        _ => Err("fresh care sensor profile must be grounded-terrain-vision-v1 or grounded-terrain-motion-v3".into()),
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationPilotReceipt {
    pub seed: u64,
    pub founder_seed_base: u64,
    pub ticks: usize,
    pub collection_seconds: f64,
    pub replay_seconds: f64,
    pub maximum_logit_error: f32,
    pub maximum_activation_error: f32,
    pub maximum_activity_ema_error: f32,
    pub maximum_metabolic_error: f32,
    pub source_asset_digest: String,
    pub teacher_mode: bool,
    #[serde(default)]
    pub initial_sampling: Option<GpuTrainingSamplingConfig>,
    pub consumed_events: u64,
    #[serde(default)]
    pub blocked_actions: usize,
    pub demonstration_replay_records: usize,
    pub food_position: Option<[f32; 2]>,
    pub initial_food_distance: Option<f32>,
    pub final_food_distance: Option<f32>,
    pub lesson: Option<FoundationTeacherLesson>,
    pub lesson_completed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_observation: Option<FoundationEvaluationObservation>,
    #[serde(default)]
    pub vocabulary_token: Option<u16>,
    #[serde(default)]
    pub initial_world_signature: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_comparison_identity: Option<FoundationProbeComparisonIdentityV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_checkpoint_assessment_identity: Option<FoundationCheckpointAssessmentIdentityV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_need_initialization: Option<FoundationFoodNeedInitialization>,
    #[serde(default)]
    pub silent_request: bool,
    #[serde(default)]
    pub request_target: Option<WorldEntityId>,
    #[serde(default)]
    pub request_responses: Vec<FoundationRequestResponse>,
    #[serde(default)]
    pub semantic_prior: Option<SemanticPriorMetrics>,
    #[serde(default)]
    pub heard_word_frames: usize,
    #[serde(default)]
    pub teacher_cue_frames: usize,
    #[serde(default)]
    pub teacher_cue_tokens: Vec<u16>,
    #[serde(default)]
    pub held_food_setup: Option<FoundationHeldFoodSetup>,
    #[serde(default)]
    pub grab_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub reachable_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub grab_food_acquisitions: Vec<crate::FoundationGrabAcquisition>,
    #[serde(default)]
    pub food_outcome: Option<FoundationFoodOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_relocation: Option<FoundationFoodRelocationReceipt>,
    #[serde(default)]
    pub held_food_consumption_events: usize,
    #[serde(default)]
    pub held_food_possession_frames: Vec<u64>,
    #[serde(default)]
    pub held_food_terminal_death_tick: Option<u64>,
    #[serde(default)]
    pub held_food_terminal_biology: Option<BiochemistryState>,
    #[serde(default)]
    pub vocabulary_target_actions: usize,
    #[serde(default)]
    pub literal_word_matches: usize,
    #[serde(default)]
    pub correct_utterances: usize,
    #[serde(default)]
    pub unprompted_correct_utterances: usize,
    #[serde(default)]
    pub speech_opportunities: usize,
    #[serde(default)]
    pub speech_behavior: Option<FoundationSpeechBehaviorDiagnostics>,
    #[serde(default)]
    pub maze_nodes_reached: usize,
    #[serde(default)]
    pub maze_route_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationTeacherLesson {
    Feeding,
    HazardAvoidance,
    ObstacleNavigation,
    Recovery,
    VisionSearch,
    MazeNavigation,
    VocabularyReception,
    VocabularyProduction,
    EatHeldFood,
    EatReachableFood,
    GrabFood,
    RelocatedFood,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationHeldFoodSetup {
    pub target: WorldEntityId,
    pub organism: OrganismId,
    pub setup_tick: u64,
    pub grab_command: ActionCommand,
    pub grab_physical: PhysicalActionOutcome,
    pub initial_energy: f32,
    pub initial_hunger: f32,
    pub initial_health: f32,
    pub initial_sleeping: bool,
    #[serde(default)]
    pub sampling_seed: u64,
    #[serde(default)]
    pub sampling_attempts: u32,
    #[serde(default)]
    pub realized_body_position: Option<Vec3f>,
    #[serde(default)]
    pub realized_body_yaw: Option<f32>,
    #[serde(default)]
    pub realized_grip_position: Option<Vec3f>,
}

#[derive(Debug, Clone, Copy)]
pub struct FoundationEvaluationRequest {
    pub token: u16,
    pub silent: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationRequestResponse {
    pub tick: u64,
    pub action: u32,
    pub target: Option<WorldEntityId>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoundationEvaluationConfig {
    pub food_need_condition: FoundationFoodNeedCondition,
    pub food_position: Option<[f32; 2]>,
    pub sampling_temperature: f32,
    pub silent_request: bool,
}

impl Default for FoundationEvaluationConfig {
    fn default() -> Self {
        Self {
            food_need_condition: FoundationFoodNeedCondition::default(),
            food_position: None,
            sampling_temperature: 1.0,
            silent_request: false,
        }
    }
}

impl FoundationEvaluationConfig {
    pub fn validate(self) -> Result<()> {
        foundation_pilot_sampling(0, self.sampling_temperature).map(|_| ())
    }
}

struct FoundationPilotOptions {
    teacher_mode: bool,
    food_position: Option<[f32; 2]>,
    lesson: Option<Lesson>,
    asset_override: Option<FoundationWeightAsset>,
    silent_request: bool,
    food_need_condition: FoundationFoodNeedCondition,
    request: Option<FoundationEvaluationRequest>,
    sampling_temperature: f32,
}

impl Default for FoundationPilotOptions {
    fn default() -> Self {
        Self {
            teacher_mode: false,
            food_position: None,
            lesson: None,
            asset_override: None,
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
            request: None,
            sampling_temperature: 1.0,
        }
    }
}

fn foundation_pilot_sampling(seed: u64, temp: f32) -> Result<GpuTrainingSamplingConfig> {
    chk(
        temp.is_finite() && (1.0e-4..=3.402823e38_f32).contains(&temp),
        "evaluation sampling temperature must be finite within GPU bounds 0.0001..=3.402823e38",
    )?;
    let s = GpuTrainingSamplingConfig { seed: seed as u32, counter: 0, temperature: temp, demonstrator: None };
    s.validate()?;
    Ok(s)
}

pub fn run_foundation_training_pilot(output: &Path, seed: u64, tick_count: usize) -> Result<FoundationPilotReceipt> {
    run_pilot(output, seed, seed, tick_count, Opts::default())
}
pub fn run_foundation_teacher_pilot(output: &Path, seed: u64, tick_count: usize) -> Result<FoundationPilotReceipt> {
    run_pilot(output, seed, seed, tick_count, Opts { teacher_mode: true, ..Default::default() })
}
pub fn run_foundation_teacher_pilot_with_scenario(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    food_position: Option<[f32; 2]>,
) -> Result<FoundationPilotReceipt> {
    let o = Opts { teacher_mode: true, food_position, ..Default::default() };
    run_pilot(output, world_seed, founder_seed_base, tick_count, o)
}
pub fn run_foundation_teacher_pilot_with_lesson(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    food_position: Option<[f32; 2]>,
) -> Result<FoundationPilotReceipt> {
    let o = Opts { teacher_mode: true, food_position, lesson: Some(lesson), ..Default::default() };
    run_pilot(output, world_seed, founder_seed_base, tick_count, o)
}
pub fn run_adapted_foundation_teacher_pilot(
    source: &Path,
    output: &Path,
    seed: u64,
    ticks: usize,
    lesson: FoundationTeacherLesson,
) -> Result<FoundationPilotReceipt> {
    let r: crate::FoundationAdaptationReceipt =
        serde_json::from_slice(&std::fs::read(source.join("adaptation.json"))?)?;
    let a = FoundationWeightAsset::decode_canonical(&std::fs::read(source.join("trained.alife-foundation"))?)?;
    chk(
        a.digest().to_string() == r.adapted_asset_digest
            && a.manifest().sensor_profile() == SensorProfile::GroundedTerrainVisionV1,
        "teacher source is not the sealed terrain adaptation",
    )?;
    let o = Opts { teacher_mode: true, lesson: Some(lesson), asset_override: Some(a), ..Default::default() };
    run_pilot(output, seed, r.founder_seed_base, ticks, o)
}
pub fn run_foundation_request_evaluation(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    asset: FoundationWeightAsset,
    request: FoundationEvaluationRequest,
) -> Result<FoundationPilotReceipt> {
    chk(
        matches!(request.token, 1 | 2 | 9 | 13 | 15 | 16),
        "controlled request supports food/toy, get/play, and root/fruit pairs",
    )?;
    let o = Opts {
        lesson: Some(Lesson::VocabularyReception),
        asset_override: Some(asset),
        request: Some(request),
        ..Default::default()
    };
    run_pilot(output, world_seed, founder_seed_base, tick_count, o)
}
pub fn run_foundation_evaluation_pilot(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    food_position: Option<[f32; 2]>,
    asset: FoundationWeightAsset,
) -> Result<FoundationPilotReceipt> {
    let cfg = FoundationEvaluationConfig { food_position, ..Default::default() };
    run_foundation_evaluation_pilot_with_config(output, world_seed, founder_seed_base, tick_count, lesson, cfg, asset)
}
pub fn run_foundation_evaluation_pilot_with_config(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    evaluation: FoundationEvaluationConfig,
    asset: FoundationWeightAsset,
) -> Result<FoundationPilotReceipt> {
    evaluation.validate()?;
    evaluation.food_need_condition.validate_lesson(Some(lesson))?;
    chk(
        !evaluation.silent_request
            || matches!(lesson, Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::Feeding),
        "silent care evaluation requires a care lesson",
    )?;
    let o = Opts {
        food_position: evaluation.food_position,
        lesson: Some(lesson),
        asset_override: Some(asset),
        silent_request: evaluation.silent_request,
        food_need_condition: evaluation.food_need_condition,
        sampling_temperature: evaluation.sampling_temperature,
        ..Default::default()
    };
    run_pilot(output, world_seed, founder_seed_base, tick_count, o)
}

fn wrap_angle(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}
fn frame_yaw(f: &PerceptionFrame) -> f32 {
    let r = f.body().pose.rotation;
    2.0 * r.y.atan2(r.w)
}
fn steer_action(err: f32, tol: f32) -> ActionId {
    if err > tol {
        Id::TURN_LEFT
    } else if err < -tol {
        Id::TURN_RIGHT
    } else {
        Id::STEP_FORWARD
    }
}
fn slot_metrics(f: &PerceptionFrame, c: &ActionCandidate) -> Option<(f32, f32, [f32; 2])> {
    let CandidateObservationRef::ObjectSlot(idx) = c.observation else {
        return None;
    };
    f.grounded_object_slots().iter().find(|s| s.slot_index == idx).map(|s| (s.distance, s.contact, s.bearing))
}
fn action_motor_slot(k: ActionKind) -> Option<usize> {
    match k {
        ActionKind::Move => Some(0),
        ActionKind::Look => Some(1),
        ActionKind::Interact | ActionKind::Write => Some(2),
        ActionKind::Vocalize => Some(3),
        ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect => Some(4),
        ActionKind::Idle | ActionKind::Gesture => None,
    }
}
fn vocab_family(word: Option<u32>) -> Fam {
    match word {
        Some(1..=5 | 14..=18) => Fam::Inspect,
        Some(6) => Fam::Approach,
        Some(7) => Fam::Avoid,
        Some(8 | 11) => Fam::Ingest,
        Some(9) => Fam::Contact,
        Some(10 | 12) => Fam::Rest,
        Some(13) => Fam::Other,
        _ => Fam::Idle,
    }
}
fn vocab_cand_ok(c: &ActionCandidate, tok: Option<u16>, tgt: Option<WorldEntityId>, req_some: bool) -> bool {
    (tok != Some(9) || c.action_id == Id::GRAB)
        && (tok != Some(13) || c.action_id == Id::PLAY)
        && (matches!(tok, Some(10 | 12)) || (c.target.entity == tgt && (!req_some || c.target.entity.is_some())))
}

#[derive(Clone)]
struct TeacherActionReceipt {
    patch: ExperiencePatch,
    activity: Option<FoundationActivityEvidence>,
}

#[derive(Default)]
struct GroundedNavigationTeacher {
    maze: maze::MazeTeacher,
    vocabulary_target: Option<WorldEntityId>,
    vocabulary_position: Option<Vec3f>,
    vocabulary_word: Option<u32>,
    vocabulary_noun: Option<u16>,
    last_speech_tick: Option<u64>,
    previous_receipt: Arc<Mutex<Option<TeacherActionReceipt>>>,
    remembered_food: Option<Vec3f>,
    search_phase: u8,
    detour_side: f32,
    clear_steps: u8,
}

impl GroundedNavigationTeacher {
    fn choose<'a>(&mut self, f: &'a PerceptionFrame, food: WorldEntityId) -> Option<&'a ActionCandidate> {
        let act = |id| f.candidates().iter().find(|c| c.action_id == id);
        let fc = f.candidates().iter().find(|c| c.target.entity == Some(food) && c.family == Fam::Approach);
        let slot = fc.and_then(|c| slot_metrics(f, c));
        let gaze = frame_yaw(f);
        if let Some(off) = &mut self.remembered_food {
            off.x -= f.body().velocity.linear.x;
            off.z -= f.body().velocity.linear.z;
        }
        if let Some((dist, ct, brg)) = slot {
            let h = gaze + brg[0].atan2(brg[1]);
            let r = dist * alife_world::HEADLESS_VISION_RADIUS;
            self.remembered_food = Some(Vec3f::new(r * h.cos(), 0.0, r * h.sin()));
            if ct >= 0.5 {
                return f.candidates().iter().find(|c| c.target.entity == Some(food) && c.family == Fam::Ingest);
            }
        }
        if self.remembered_food.is_none() {
            let id = match self.search_phase % 7 {
                0 | 1 => Id::LOOK_LEFT,
                2..=4 => Id::LOOK_RIGHT,
                5 => Id::LOOK_CENTER,
                _ => Id::TURN_LEFT,
            };
            self.search_phase = self.search_phase.wrapping_add(1);
            return act(id);
        }
        if self.search_phase != 0 {
            self.search_phase = 0;
            return act(Id::LOOK_CENTER);
        }
        let fan = &f.sensory().channels.visual_affordance;
        if fan[7].min(fan[8]) < 0.14 {
            if self.detour_side == 0.0 {
                let (l, r): (f32, f32) = (fan[10..13].iter().sum(), fan[3..6].iter().sum());
                self.detour_side = if l >= r { 1.0 } else { -1.0 };
            }
            self.clear_steps = 0;
            return act(if self.detour_side > 0.0 { Id::TURN_LEFT } else { Id::TURN_RIGHT });
        }
        if self.detour_side != 0.0 && self.clear_steps < 3 {
            self.clear_steps += 1;
            return act(Id::STEP_FORWARD);
        }
        let rem = self.remembered_food?;
        let err = wrap_angle(rem.z.atan2(rem.x) - gaze);
        if slot.is_some() {
            self.detour_side = 0.0;
        }
        if err.abs() > 0.22 {
            act(if err > 0.0 { Id::TURN_LEFT } else { Id::TURN_RIGHT })
        } else if slot.is_some() {
            fc
        } else {
            act(Id::STEP_FORWARD)
        }
    }
}

#[derive(Clone, Copy)]
struct GroundedLessonTargets {
    food: WorldEntityId,
    hazard: WorldEntityId,
    waypoint: WorldEntityId,
}

fn grounded_lesson_teacher(
    f: &PerceptionFrame,
    enabled: u32,
    lesson: Lesson,
    wp_passed: &mut bool,
    t: GroundedLessonTargets,
    nav: &mut GroundedNavigationTeacher,
) -> std::result::Result<GpuTrainingDemonstratorAction, ScaffoldContractError> {
    let err = ScaffoldContractError::InvalidActionDecision;
    let by_id = |id| f.candidates().iter().find(|c| c.action_id == id && c.target.entity == Some(t.food));
    let by_t = |e, fam| f.candidates().iter().find(|c| c.target.entity == Some(e) && c.family == fam);
    let by_f = |fam| f.candidates().iter().find(|c| c.family == fam);
    if lesson == Lesson::GrabFood {
        return assemble_grounded_teacher(f, enabled, by_id(Id::GRAB).ok_or(err)?);
    }
    if matches!(lesson, Lesson::EatHeldFood | Lesson::EatReachableFood) {
        return assemble_grounded_teacher(f, enabled, by_id(Id::EAT).ok_or(err)?);
    }
    if lesson == Lesson::MazeNavigation {
        return assemble_grounded_teacher(f, enabled, nav.maze.choose(f, t.food).ok_or(err)?);
    }
    if matches!(lesson, Lesson::VocabularyReception | Lesson::VocabularyProduction) {
        let tw: Vec<_> = f
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|h| h.source_kind == UtterSrc::Teacher)
            .collect();
        if let Some(w) = tw
            .iter()
            .find(|h| (5..=10).contains(&h.token_id) || h.token_id == 13)
            .or_else(|| tw.last())
            .map(|h| h.token_id)
        {
            nav.vocabulary_word = Some(w);
        }
        let act = if lesson == Lesson::VocabularyProduction && !tw.is_empty() {
            by_f(Fam::Idle)
        } else {
            vocabulary_reception_choice(f, nav.vocabulary_word, nav.vocabulary_target, nav.vocabulary_position)
        }
        .ok_or(err)?;
        let speak = {
            let pr = nav.previous_receipt.lock().unwrap();
            let (p, a) = (pr.as_ref().map(|r| &r.patch), pr.as_ref().and_then(|r| r.activity.as_ref()));
            grounded_speech_label(
                f,
                nav.vocabulary_word.map(|w| w as u16),
                nav.vocabulary_noun,
                nav.vocabulary_target,
                p,
                a,
                lesson == Lesson::VocabularyProduction,
            )
            .is_some_and(|l| l.token.is_some())
        };
        let cool = nav
            .last_speech_tick
            .is_none_or(|at| f.tick().raw().saturating_sub(at) >= alife_world::SPONTANEOUS_SPEECH_COOLDOWN_TICKS);
        if speak && cool {
            if let Some(v) = f.candidates().iter().find(|c| c.kind == ActionKind::Vocalize) {
                nav.last_speech_tick = Some(f.tick().raw());
                let mut demo = assemble_grounded_teacher(f, enabled, v)?;
                let slot = match act.kind {
                    ActionKind::Move => 0,
                    ActionKind::Look => 1,
                    ActionKind::Interact => 2,
                    _ => 4,
                };
                if enabled & (1 << slot) != 0 && act.kind != ActionKind::Idle {
                    demo.motor_indices[slot] = act.candidate_index;
                }
                return Ok(demo);
            }
        }
        return assemble_grounded_teacher(f, enabled, act);
    }
    let terrain = f.sensor_profile().uses_terrain_vision_v1_layout();
    if terrain
        && matches!(lesson, Lesson::Feeding | Lesson::ObstacleNavigation | Lesson::VisionSearch | Lesson::Recovery)
    {
        let ch = if lesson == Lesson::Recovery && f.homeostasis().drives.fatigue >= 0.12 {
            by_f(Fam::Rest)
        } else {
            nav.choose(f, t.food)
        };
        return assemble_grounded_teacher(f, enabled, ch.ok_or(err)?);
    }
    let food_ct = f
        .candidates()
        .iter()
        .any(|c| c.target.entity == Some(t.food) && slot_metrics(f, c).is_some_and(|(_, ct, _)| ct >= 0.5));
    if by_t(t.waypoint, Fam::Approach).and_then(|c| slot_metrics(f, c)).is_some_and(|(d, ct, _)| ct >= 0.5 || d <= 0.25)
    {
        *wp_passed = true;
    }
    let haz_near = by_t(t.hazard, Fam::Avoid).and_then(|c| slot_metrics(f, c)).is_some_and(|(d, _, _)| d < 0.75);
    if terrain && lesson == Lesson::HazardAvoidance {
        let ch = if haz_near { by_t(t.hazard, Fam::Avoid) } else { nav.choose(f, t.food) };
        return assemble_grounded_teacher(f, enabled, ch.ok_or(err)?);
    }
    let food_fam = if food_ct { Fam::Ingest } else { Fam::Approach };
    let ch = match lesson {
        Lesson::HazardAvoidance if haz_near => by_t(t.hazard, Fam::Avoid),
        Lesson::ObstacleNavigation if !*wp_passed => by_t(t.waypoint, Fam::Approach),
        Lesson::Recovery if f.homeostasis().drives.fatigue >= 0.12 => by_f(Fam::Rest),
        Lesson::Feeding | Lesson::ObstacleNavigation | Lesson::HazardAvoidance | Lesson::Recovery => {
            by_t(t.food, food_fam)
        }
        _ => nav.choose(f, t.food),
    }
    .ok_or(err)?;
    assemble_grounded_teacher(f, enabled, ch)
}

fn assemble_grounded_teacher(
    f: &PerceptionFrame,
    enabled: u32,
    chosen: &ActionCandidate,
) -> std::result::Result<GpuTrainingDemonstratorAction, ScaffoldContractError> {
    let forced = action_motor_slot(chosen.kind).unwrap_or(4);
    let mut motors = [u16::MAX; 6];
    let noop = [(0, Id::NO_LOCOMOTION), (1, Id::HOLD_GAZE), (2, Id::NO_MANIPULATION), (4, Id::NO_POSTURE)];
    for c in f.candidates() {
        if let Some(sl) = action_motor_slot(c.kind) {
            if enabled & (1 << sl) != 0 && (motors[sl] == u16::MAX || noop.contains(&(sl, c.action_id))) {
                motors[sl] = c.candidate_index;
            }
        }
    }
    motors[forced] = chosen.candidate_index;
    if std::env::var_os("ALIFE_FOUNDATION_TEACHER_TRACE").is_some() {
        let sl: Vec<_> = f.grounded_object_slots().iter().map(|s| (s.slot_index, s.distance, s.contact)).collect();
        let cs: Vec<_> = f.candidates().iter().map(|c| (c.candidate_index, c.kind, c.family)).collect();
        eprintln!(
            "teacher tick={} enabled={enabled:#08b} representative={} kind={:?} family={:?} motors={motors:?} slots={sl:?} candidates={cs:?}",
            f.tick().raw(), chosen.candidate_index, chosen.kind, chosen.family
        );
    }
    Ok(GpuTrainingDemonstratorAction { representative_index: chosen.candidate_index, motor_indices: motors })
}

fn vocabulary_reception_choice(
    f: &PerceptionFrame,
    word: Option<u32>,
    tgt: Option<WorldEntityId>,
    known: Option<Vec3f>,
) -> Option<&ActionCandidate> {
    let fam = vocab_family(word);
    let met = f.candidates().iter().find(|c| c.target.entity == tgt).and_then(|c| slot_metrics(f, c));
    let range = met.map(|(d, _, _)| d * alife_world::HEADLESS_VISION_RADIUS);
    let act = |id| f.candidates().iter().find(|c| c.action_id == id);
    let idle = || f.candidates().iter().find(|c| c.family == Fam::Idle);
    let appr = || f.candidates().iter().find(|c| c.target.entity == tgt && c.family == Fam::Approach);
    if range.is_none() && !matches!(fam, Fam::Rest | Fam::Idle | Fam::Avoid) {
        if let Some(p) = known {
            let t = f.body().pose.translation;
            return act(steer_action(wrap_angle((p.z - t.z).atan2(p.x - t.x) - frame_yaw(f)), 0.18));
        }
    }
    if word == Some(9) && f.sensory().channels.tactile_contact[2] > 0.5 {
        return idle();
    }
    if matches!(word, Some(8 | 9 | 11 | 13)) && !met.is_some_and(|(_, ct, _)| ct >= 0.5) {
        return appr();
    }
    let ret = range.or_else(|| {
        let t = f.body().pose.translation;
        known.map(|p| (p.x - t.x).hypot(p.z - t.z))
    });
    if (fam == Fam::Avoid && ret.is_some_and(|r| r > 4.0)) || (fam == Fam::Approach && range.is_some_and(|r| r <= 1.5))
    {
        return idle();
    }
    if fam == Fam::Avoid && range.is_none() && ret.is_some_and(|r| r <= 4.0) {
        if let Some(p) = known {
            let t = f.body().pose.translation;
            let err = wrap_angle((t.z - p.z).atan2(t.x - p.x) - frame_yaw(f));
            if err.abs() > 0.18 {
                return act(if err > 0.0 { Id::TURN_LEFT } else { Id::TURN_RIGHT });
            }
        }
        return act(Id::STEP_FORWARD);
    }
    f.candidates()
        .iter()
        .filter(|c| {
            c.family == fam
                && c.kind != ActionKind::Vocalize
                && (word != Some(9) || c.action_id == Id::GRAB)
                && (word != Some(13) || c.action_id == Id::PLAY)
                && (matches!(fam, Fam::Idle | Fam::Rest) || c.target.entity == tgt)
        })
        .min_by(|a, b| a.features.0[2].total_cmp(&b.features.0[2]))
        .or_else(appr)
        .or_else(idle)
}

pub(crate) fn care_meal_completed(
    summary: Option<&FoundationFoodOutcome>,
    organism: OrganismId,
    target: WorldEntityId,
) -> bool {
    summary.is_some_and(|s| s.organism == organism && s.target == target && s.nourished_meal_events > 0)
}

fn completed_language_activity(
    p: &ExperiencePatch,
    ev: Option<&FoundationActivityEvidence>,
    word: u16,
    tgt: Option<WorldEntityId>,
) -> bool {
    match word {
        8 | 11 => tgt
            .is_some_and(|t| selected_eat_consumed(&p.decision().selected_action, p.selected_bundle(), p.outcome(), t)),
        13 => ev.is_some_and(|e| e.completed_play(p, tgt)),
        _ => true,
    }
}

pub(crate) fn grounded_speech_label(
    frame: &PerceptionFrame,
    word: Option<u16>,
    noun: Option<u16>,
    target: Option<WorldEntityId>,
    previous: Option<&ExperiencePatch>,
    activity_evidence: Option<&FoundationActivityEvidence>,
    production: bool,
) -> Option<ReplaySpeechTarget> {
    let word = word?;
    let ready = production && frame.sensory().language_context.heard_tokens.iter().all(Option::is_none);
    let mut label = ReplaySpeechTarget {
        token: ready.then_some(word),
        continuation: [0; 5],
        act: alife_core::SpeechActKind::Declare,
        weight: if ready { 1.0 } else { 0.25 },
    };
    if !ready {
        return Some(label);
    }
    let d = frame.homeostasis().drives;
    let need = match word {
        11 if d.hunger >= 0.12 => Some((11, 1)),
        12 if d.fatigue >= 0.12 => Some((12, 10)),
        _ => None,
    };
    let acted = previous.is_some_and(|p| {
        if matches!(word, 8 | 13) {
            return completed_language_activity(p, activity_evidence, word, target);
        }
        p.outcome().success
            && !matches!(p.outcome().physical.contact, Contact::Blocked | Contact::Collision)
            && p.pre_action().perception().candidates().iter().any(|c| {
                let exp = match word {
                    1..=5 | 14..=18 => c.family == Fam::Inspect,
                    6 => c.family == Fam::Approach,
                    7 => c.family == Fam::Avoid,
                    9 => c.action_id == Id::GRAB && frame.sensory().channels.tactile_contact[2] > 0.5,
                    10 => c.family == Fam::Rest,
                    13 => c.action_id == Id::PLAY,
                    _ => false,
                };
                exp && (word == 10 || c.target.entity == target)
                    && p.decision().selected_bundle.as_ref().is_some_and(|b| {
                        b.channels.iter().any(|ch| {
                            ch.primitive == c.action_id && (word == 10 || ch.target.and_then(|t| t.entity) == target)
                        })
                    })
            })
    });
    if let Some((a, b)) = need {
        label.token = Some(a);
        label.continuation[0] = b;
    } else if acted {
        if matches!(word, 5..=9 | 13) {
            label.continuation[0] = noun.unwrap_or(1);
        }
    } else {
        label.token = None;
        label.weight = 0.25;
    }
    Some(label)
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct DemonstrationSpeechLabels {
    pub source: FoundationReplaySource,
    pub record_digests: Vec<[u8; 32]>,
    pub targets: Vec<Option<ReplaySpeechTarget>>,
}

fn apply_evaluation_request(
    w: &mut HeadlessWorld,
    sc: &mut FoundationScenarioSetup,
    req: FoundationEvaluationRequest,
) -> Result<()> {
    let tgt = match req.token {
        1 => Some(sc.food),
        2 | 9 | 13 => w.entity_id("vocabulary-toy"),
        15 | 16 => {
            let n = FoodVariety::from_seed(u64::from(req.token - 15)).nutrition();
            w.object_snapshots()
                .iter()
                .find(|o| o.kind == WorldObjectKind::Food && (o.nutrition - n).abs() < 0.0001)
                .map(|o| o.id)
        }
        _ => None,
    }
    .ok_or("controlled request has no physical referent in this scene")?;
    chk(
        !matches!(req.token, 9 | 13) || w.entity(tgt).is_some_and(|o| o.kind == WorldObjectKind::Ball),
        "get/play comparison needs the same movable ball scene",
    )?;
    sc.vocabulary_token = Some(req.token);
    sc.vocabulary_target = Some(tgt);
    sc.vocabulary_noun = Some(if matches!(req.token, 2 | 9 | 13) { 14 } else { req.token });
    sc.silent_request = req.silent;
    let org = w.entity(w.organism_entity_ids()[0].1).ok_or("comparison subject missing")?.position;
    let pos = Vec3f::new(org.x - 2.0, org.y, org.z + 0.5);
    let raw = w.organism_entity_ids().iter().map(|(id, _)| id.raw()).max().unwrap_or(0) + 2;
    if let Some(t) = w.entity_id("nursery-teacher") {
        w.editor_move_object(t, pos)?;
    } else {
        w.spawn_social_agent("nursery-teacher", OrganismId(raw), pos, 0.75)?;
    }
    sc.fixed_speaker_position = Some(pos);
    Ok(())
}

fn export_teacher_replay(
    output: &Path,
    trainer: &FoundationTrainer,
    asset: &FoundationWeightAsset,
    steps: &[Step],
    sc: &FoundationScenarioSetup,
    prod: bool,
) -> Result<()> {
    let ckpt = serde_json::to_vec(&trainer.checkpoint()?)?;
    let src = foundation_replay_source(&steps[0].before.phenotype, asset, 0, &ckpt)?;
    write_json(output.join("replay-source.json"), &src, true)?;
    let p = steps[0].before.phenotype.as_ref().clone();
    let mut wr = FoundationReplayWriter::new(&output.join("replay"), src.clone(), p, asset, Budget::default())?;
    let refs: Vec<_> = steps.iter().map(|s| wr.append(s)).collect::<Result<_>>()?;
    write_json(output.join("replay-manifest.json"), &refs, false)?;
    alife_storage::write(output.join("actor-checkpoint.json"), ckpt)?;
    let targets = steps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let pr = i.checked_sub(1).map(|k| &steps[k]);
            grounded_speech_label(
                &s.frame,
                sc.vocabulary_token,
                sc.vocabulary_noun,
                sc.vocabulary_target,
                pr.map(|p| &p.patch),
                pr.and_then(|p| p.activity_evidence.as_ref()),
                prod,
            )
        })
        .collect();
    let labels =
        DemonstrationSpeechLabels { source: src, record_digests: refs.iter().map(|r| r.digest).collect(), targets };
    write_json(output.join("speech-labels.json"), &labels, false)
}

fn evaluate_pilot_replay(trainer: &mut FoundationTrainer, steps: &[Step]) -> Result<(f64, [f32; 4])> {
    let started = Instant::now();
    let mut r = TrainingReplayEvaluation {
        candidate_logits: Vec::new(),
        final_activations: Vec::new(),
        final_activity_ema: Vec::new(),
        final_metabolic_load: Vec::new(),
    };
    for chunk in steps.chunks(256) {
        let seq = foundation_replay_sequence(chunk, 0).map_err(|e| format!("pilot replay conversion: {e}"))?;
        let mut w = trainer.evaluate_replay(&seq).map_err(|e| format!("pilot trainer replay: {e}"))?;
        r.candidate_logits.append(&mut w.candidate_logits);
        r.final_activations.append(&mut w.final_activations);
        r.final_activity_ema.append(&mut w.final_activity_ema);
        r.final_metabolic_load.append(&mut w.final_metabolic_load);
    }
    let secs = started.elapsed().as_secs_f64();
    let lens =
        [r.candidate_logits.len(), r.final_activations.len(), r.final_activity_ema.len(), r.final_metabolic_load.len()];
    chk_v(lens.into_iter().all(|n| n == steps.len()))?;
    let mut max_e = [0.0_f32; 4];
    for (i, step) in steps.iter().enumerate() {
        let e = verify_replay_tick(i, step, &r)?;
        for k in 0..4 {
            max_e[k] = max_e[k].max(e[k]);
        }
    }
    Ok((secs, max_e))
}

fn run_pilot(output: &Path, seed: u64, founder: u64, ticks: usize, o: Opts) -> Result<FoundationPilotReceipt> {
    let sampling = foundation_pilot_sampling(seed, o.sampling_temperature)?;
    chk_v((1..=2048).contains(&ticks) && seed != 0 && founder != 0)?;
    chk(
        !(o.teacher_mode && o.lesson == Some(Lesson::RelocatedFood)),
        "relocated-food collection requires on-policy actions without a demonstrator",
    )?;
    std::fs::create_dir(output)?;
    let asset = match o.asset_override {
        Some(a) => a,
        None => initial_n2048_care_asset(founder)?,
    };
    alife_storage::write(output.join("initial.alife-foundation"), asset.encode_canonical()?)?;
    let mut cfg = NewGameCfg::phase3(seed, 1)?;
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.founder_seed_base = founder;
    cfg.sensor_profile = asset.manifest().sensor_profile();
    let mut game = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &asset)?;
    game.world.set_age_death_disabled_for_new_game(true)?;
    let sl = o.lesson.or_else(|| o.teacher_mode.then_some(Lesson::Feeding));
    let mut sc = configure_foundation_scenario_with_food_need(
        &mut game.world,
        seed,
        sl,
        o.food_position,
        true,
        o.food_need_condition,
    )?;
    let mut reloc = (sl == Some(Lesson::RelocatedFood))
        .then(|| relocated_food::RelocatedFoodCollector::new(&game.world, &sc, seed))
        .transpose()?;
    if !o.teacher_mode {
        configure_care_evaluation_condition(&mut sc, sl, o.silent_request);
    }
    sc.repeat_vocabulary = o.teacher_mode && sl != Some(Lesson::VocabularyProduction);
    sc.training_language_feedback = o.teacher_mode && !is_manip(sl);
    if let Some(req) = o.request {
        apply_evaluation_request(&mut game.world, &mut sc, req)?;
    }
    let init_world_sig = format!("{:?}", game.world.canonical_signature_digest()?);
    let (bound_pol, assess_id) = comparison_identity::initial_identities(&game.world, &asset)?;
    let (food, hazard, waypoint) = (sc.food, sc.hazard, sc.waypoint);
    let food_pos = sl.map(|_| {
        let p = game.world.entity(food).expect("scenario food exists").position;
        [p.x, p.z]
    });
    let learner = game.world.organism_entity_ids()[0].0;
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut rt = GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        game.world,
        seed,
        BrainScaleTier::Standard2048,
        cfg.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(output.join("lineage")),
        format!("n2048-training-pilot-{seed}"),
        CapPolicy::GeneticOnly,
        sampling,
    )
    .map_err(|e| format!("pilot runtime admission: {e}"))?;
    let t_prev = Arc::new(Mutex::new(None));
    if o.teacher_mode {
        let mut nav = GroundedNavigationTeacher {
            vocabulary_target: sc.vocabulary_target,
            vocabulary_noun: sc.vocabulary_noun,
            vocabulary_position: sc.vocabulary_target.and_then(|id| rt.world().entity(id)).map(|x| x.position),
            previous_receipt: t_prev.clone(),
            ..Default::default()
        };
        nav.maze.route = sc.demonstration_route.clone();
        let l = sl.ok_or("teacher lesson is missing")?;
        let mut wp = false;
        let tgts = GroundedLessonTargets { food, hazard, waypoint };
        rt.set_foundation_demonstrator(move |f, ch| grounded_lesson_teacher(f, ch, l, &mut wp, tgts, &mut nav))?;
    }
    let init_dist = if let Some(org) = sc.food_setup_org(sl) {
        held_food_learner_distance(rt.world(), food, org)
    } else {
        sl.is_some().then(|| teacher_food_distance(&rt)).transpose()?
    };
    close_foundation_navigation_gate(&mut rt, &sc)?;
    prime_foundation_lesson_prior(&mut rt, sl)?;
    let started = Instant::now();
    let mut steps = Vec::with_capacity(ticks);
    let mut held_frames = Vec::new();
    let mut care_before = BTreeMap::new();
    let care_sub = sc.care_food_subject();
    let mut grab_acqs = Vec::new();
    let food_sub = sc.food_subject(sl, learner);
    let mut food_out = food_sub.map(|(org, tgt)| FoundationFoodOutcome::new(org, tgt));
    let mut food_obs = Vec::with_capacity(usize::from(food_sub.is_some()) * ticks);
    let mut held_term_bio = None;
    let (mut corr_utt, mut unprompt_utt, mut speech_opps) = (0, 0, 0);
    let mut speech_beh = FoundationSpeechBehaviorDiagnostics::default();
    let mut eval_obs = FoundationEvaluationObservation::new(ticks, learner);
    let is_prod = sl == Some(Lesson::VocabularyProduction);
    for tick in 0..ticks {
        if tick != 0 {
            close_foundation_navigation_gate(&mut rt, &sc)?;
            if is_manip(sl) {
                prime_foundation_lesson_prior(&mut rt, sl)?;
            }
        }
        let r_before = reloc.as_mut().map(|c| c.before_step(rt.world_mut())).transpose()?;
        if let Some(s) = care_sub {
            let own = s.ownership(rt.world());
            care_before.insert(rt.world().tick().raw(), own);
            if s.is_held(rt.world()) {
                held_frames.push(rt.world().tick().raw());
            }
        }
        let g_before =
            sc.grab_food_setup.as_ref().and_then(|s| crate::foundation_grab_food::food_ownership(rt.world(), s.target));
        let f_before = food_sub.map(|(_, t)| (rt.world().tick(), food_outcome::ownership(rt.world(), t)));
        eval_obs.before_tick(rt.world());
        let summaries = rt.tick().map_err(|e| format!("pilot production tick {tick}: {e}"))?;
        let f_obs = food_sub.zip(f_before).map(|((organism, target), (decision_tick, before))| {
            food_outcome::FoodOutcomeObservation {
                organism,
                target,
                decision_tick,
                outcome_tick: rt.world().tick(),
                before,
                after: food_outcome::ownership(rt.world(), target),
            }
        });
        if let Some(term) = sc.held_food_setup.as_ref().and_then(|s| rt.take_foundation_terminal_biology(s.organism)) {
            held_term_bio = Some(term);
        }
        let mut got = rt.take_foundation_training_steps();
        if got.is_empty() && !o.teacher_mode {
            eval_obs.stop_reason = Stop::MissingWakingCapture;
            break;
        }
        if got.len() != 1 {
            return Err(format!("pilot tick {tick}: expected one waking capture, got {}", got.len()).into());
        }
        let st = &got[0];
        if let (Some(c), Some(b)) = (reloc.as_mut(), r_before) {
            c.observe_step(rt.world(), b, st, &summaries)?;
        }
        drop(summaries);
        if let Some(obs) = f_obs {
            if obs.matches_step(st) {
                if let Some(sum) = food_out.as_mut() {
                    sum.observe(obs, &st.patch);
                }
            }
            food_obs.push(obs);
        }
        if let Some(setup) = sc.grab_food_setup.as_ref() {
            if let Some(acq) =
                crate::foundation_grab_food::observe_grab_acquisition(setup, g_before, rt.world(), st, steps.len())?
            {
                grab_acqs.push(acq);
            }
        }
        let sp_lbl = grounded_speech_label(
            &st.frame,
            sc.vocabulary_token,
            sc.vocabulary_noun,
            sc.vocabulary_target,
            steps.last().map(|s: &Step| &s.patch),
            steps.last().and_then(|s| s.activity_evidence.as_ref()),
            is_prod,
        );
        let b = &st.behavior;
        let (av, sel) = diagnostics::vocalize_action_evidence(
            &b.forced_motor_slots,
            b.representative_index,
            &b.motor_indices,
            b.representative_mask | b.motor_masks[3],
        );
        let (val, mch) = diagnostics::speech_output_evidence(
            &rt.world().audible_utterances(),
            st.frame.organism_id(),
            st.frame.tick(),
            sp_lbl,
        );
        let pos_lbl = sp_lbl.is_some_and(|l| l.token.is_some());
        speech_beh.observe(av, sel, pos_lbl, val, mch);
        if pos_lbl {
            speech_opps += 1;
            if mch {
                corr_utt += 1;
                if st.frame.tick().raw().saturating_sub(sc.start_tick) >= 16 {
                    unprompt_utt += 1;
                }
            }
        }
        let consumed_l = sl.is_some_and(|l| {
            (matches!(l, Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::Feeding)
                && food_sub.is_some_and(|(o, t)| care_meal_completed(food_out.as_ref(), o, t)))
                || (matches!(
                    l,
                    Lesson::ObstacleNavigation | Lesson::VisionSearch | Lesson::MazeNavigation | Lesson::Recovery
                ) && teacher_step_consumed(st))
                || (o.teacher_mode
                    && matches!(sc.vocabulary_token, Some(8 | 11))
                    && teacher_step_consumed(st)
                    && teacher_step_targets(st, food))
        });
        *t_prev.lock().unwrap() =
            Some(TeacherActionReceipt { patch: st.patch.clone(), activity: st.activity_evidence.clone() });
        let prod_prev = o.teacher_mode && is_prod && steps.last().is_some_and(teacher_step_consumed);
        steps.append(&mut got);
        let haz_done = o.teacher_mode
            && sl == Some(Lesson::HazardAvoidance)
            && steps.last().is_some_and(|s| teacher_step_consumed(s) && teacher_step_targets(s, food));
        if (consumed_l && !is_prod) || prod_prev || haz_done || !grab_acqs.is_empty() {
            eval_obs.stop_reason = Stop::LessonBoundary;
            break;
        }
    }
    let coll_secs = started.elapsed().as_secs_f64();
    let w = rt.world();
    let final_dist = if let Some(org) = sc.food_setup_org(sl) {
        held_food_learner_distance(w, food, org)
    } else {
        sl.and_then(|_| held_food_learner_distance(w, food, learner))
    };
    let held_death = sc.held_food_setup.as_ref().and_then(|s| {
        w.organism_registry()
            .get(s.organism)
            .and_then(|r| r.lifecycle().death_tick())
            .or_else(|| rt.archive_retirement_receipt(s.organism).map(|r| r.death_tick))
            .map(Tick::raw)
    });
    let consumed_events = steps.iter().filter(|s| teacher_step_consumed(s)).count() as u64;
    let blocked = steps.iter().filter(|s| teacher_step_blocked(s)).count();
    let food_consumed = steps.iter().any(|s| teacher_step_consumed(s) && teacher_step_targets(s, food));
    let v_u32 = sc.vocabulary_token.map(u32::from);
    let heard_frames = steps
        .iter()
        .filter(|s| s.frame.sensory().language_context.heard_tokens.iter().flatten().any(|h| Some(h.token_id) == v_u32))
        .count();
    let cue_frames = steps.iter().filter(|s| heard_foundation_teacher_cue(&s.frame, &sc.teacher_cue_tokens)).count();
    let held_cons = steps
        .iter()
        .filter(|s| {
            care_sub.is_some_and(|sub| sub.step_consumed(s, care_before.get(&s.frame.tick().raw()).copied().flatten()))
        })
        .count();
    let exp_fam = vocab_family(v_u32);
    let vocab_acts = steps
        .iter()
        .filter(|s| {
            let ok = |c: &ActionCandidate| {
                c.family == exp_fam && vocab_cand_ok(c, sc.vocabulary_token, sc.vocabulary_target, true)
            };
            !teacher_step_blocked(s)
                && (s.frame.candidates().get(s.behavior.representative_index as usize).is_some_and(ok)
                    || s.behavior.motor_indices.iter().filter_map(|&i| s.frame.candidates().get(i as usize)).any(ok))
        })
        .count();
    let req_resp = if o.request.is_some() {
        steps
            .iter()
            .filter(|s| !teacher_step_blocked(s))
            .flat_map(|s| {
                s.behavior
                    .motor_indices
                    .iter()
                    .chain(std::iter::once(&s.behavior.representative_index))
                    .filter_map(|&i| s.frame.candidates().get(i as usize))
                    .filter(|c| match sc.vocabulary_token {
                        Some(9 | 13) => matches!(c.action_id, Id::GRAB | Id::PLAY),
                        _ => c.family == Fam::Inspect,
                    })
                    .map(|c| FoundationRequestResponse {
                        tick: s.frame.tick().raw(),
                        action: c.action_id.raw(),
                        target: c.target.entity,
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    } else {
        Vec::new()
    };
    let lit_words = steps
        .iter()
        .filter(|s| s.frame.sensory().language_context.vocalized_token.is_some_and(|v| Some(v.token_id) == v_u32))
        .count();
    let mut maze_nodes = 0;
    for s in &steps {
        let pos = s.frame.body().pose.translation;
        while sc.demonstration_route.get(maze_nodes).is_some_and(|t| (pos.x - t.x).hypot(pos.z - t.z) <= 0.24) {
            maze_nodes += 1;
        }
    }
    let food_reloc = reloc.map(|c| c.finish_assessment(steps.len())).transpose()?;
    let done = sl.map(|l| match l {
        Lesson::GrabFood => !grab_acqs.is_empty(),
        Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::Feeding => {
            food_sub.is_some_and(|(org, t)| care_meal_completed(food_out.as_ref(), org, t))
        }
        Lesson::RelocatedFood => food_reloc.as_ref().and_then(|e| e.assessment.as_ref()).is_some_and(|a| a.completed),
        Lesson::VisionSearch => food_consumed,
        Lesson::MazeNavigation => {
            food_consumed
                && (!o.teacher_mode || maze_nodes == sc.demonstration_route.len())
                && steps.iter().any(|s| !s.frame.candidates().iter().any(|c| c.target.entity == Some(food)))
                && blocked == 0
        }
        Lesson::VocabularyReception | Lesson::VocabularyProduction => {
            let carried = || {
                sc.vocabulary_token != Some(9)
                    || sc
                        .vocabulary_target
                        .and_then(|id| w.entity(id))
                        .is_some_and(|x| x.carried_by == Some(steps[0].frame.organism_id()))
            };
            heard_frames > 0
                && if o.teacher_mode {
                    vocab_acts > 0 && carried() && blocked == 0
                } else if is_prod {
                    corr_utt > 0 && unprompt_utt > 0
                } else {
                    vocab_acts > 0 && carried()
                }
        }
        Lesson::ObstacleNavigation if cfg.sensor_profile.uses_terrain_vision_v1_layout() => {
            let obs = steps.iter().map(|s| {
                (
                    s.frame.candidates().iter().any(|c| c.target.entity == Some(food)),
                    teacher_step_blocked(s),
                    teacher_outcome_moved(s.patch.outcome()),
                )
            });
            grounded_navigation_completed(food_consumed, obs)
        }
        Lesson::ObstacleNavigation => {
            food_consumed
                && blocked == 0
                && steps.iter().position(|s| teacher_step_targets(s, food)).is_some_and(|i| {
                    i > 0
                        && steps[..i].iter().all(|s| teacher_step_targets(s, waypoint))
                        && steps[i..].iter().all(|s| teacher_step_targets(s, food))
                })
        }
        Lesson::HazardAvoidance => {
            let init = sc.initial_hazard_distance.unwrap_or(f32::INFINITY);
            let ok = w
                .entity(w.organism_entity_ids()[0].1)
                .zip(w.entity(hazard))
                .is_some_and(|(a, b)| (a.position.x - b.position.x).hypot(a.position.z - b.position.z) > init + 0.5);
            ok && food_consumed
                && steps.iter().any(|s| teacher_step_targets(s, hazard))
                && blocked == 0
                && steps.iter().all(|s| s.patch.outcome().physical.contact != Contact::Collision)
        }
        Lesson::Recovery => recovery::lesson_completed(food, steps.iter().map(|s| &s.patch)),
    });
    eval_obs.finish(w, rt.archive_retirement_receipt(learner).map(|r| r.death_tick.raw()), steps.len(), done);
    if let Some(sum) = food_out.as_mut() {
        sum.explicit_grab_acquisition_events = grab_acqs.len();
    }
    if sl.is_some() || steps.is_empty() {
        let trace: Vec<_> = steps
            .iter()
            .enumerate()
            .map(|(row, s)| {
                let obs = food_obs.get(row).copied().filter(|x| x.matches_step(s));
                let mut t = lesson_trace::serialize_step(
                    &s.frame,
                    &s.behavior,
                    s.patch.decision(),
                    s.patch.selected_bundle(),
                    s.patch.outcome(),
                    obs.and_then(|x| x.held_before()),
                );
                if let Some(x) = obs {
                    x.decorate_trace(&mut t);
                }
                if let Some(a) = sc.vocabulary_target.and_then(|tgt| {
                    let org = w.organism_registry().get(s.patch.header().organism_id)?;
                    assess_foundation_play(org.phenotype(), &s.patch, s.activity_evidence.as_ref(), tgt)
                }) {
                    t["play_assessment"] =
                        serde_json::to_value(a).expect("Play assessment contains only finite measured values");
                }
                t
            })
            .collect();
        let lanes = |g| {
            steps.first().map(|s| {
                s.before.phenotype.sensor_encoder().assignments().iter().filter(|a| a.source_group() == g).count()
            })
        };
        evaluation_observation::write_lesson_receipt(
            output,
            &eval_obs,
            json!({
                "lesson": sl, "lesson_completed": done, "food_outcome": food_out, "food_relocation": food_reloc,
                "initial_sampling": sampling, "consumed_events": consumed_events, "blocked_actions": blocked,
                "silent_request": sc.silent_request, "initial_food_distance": init_dist, "final_food_distance": final_dist,
                "steps": trace, "maze_demonstration_route": sc.demonstration_route, "maze_nodes_reached": maze_nodes,
                "vocabulary_token": sc.vocabulary_token, "teacher_cue_tokens": sc.teacher_cue_tokens,
                "teacher_cue_frames": cue_frames, "teacher_cue_kind": "contextual_request_not_completed_action_narration",
                "grab_food_setup": sc.grab_food_setup, "reachable_food_setup": sc.reachable_food_setup,
                "grab_food_acquisitions": grab_acqs, "held_food_setup": sc.held_food_setup,
                "held_food_consumption_events": held_cons, "held_food_possession_frames": held_frames,
                "held_food_terminal_death_tick": held_death, "held_food_terminal_biology": held_term_bio,
                "semantic_prior": rt.semantic_prior_metrics(), "vocabulary_target": sc.vocabulary_target,
                "language_praises": sc.language_praise_count.get(),
                "heard_language_encoder_lanes": lanes(SensorEncoderSourceGroup::HeardLanguage),
                "semantic_prior_encoder_lanes": lanes(SensorEncoderSourceGroup::SemanticPrior),
            }),
        )?;
    }
    validate_foundation_lesson_prior(&rt, output, sl)?;
    chk(!(done == Some(false) && o.teacher_mode), "teacher lesson did not complete its measured world outcome")?;
    if steps.is_empty() {
        return Err(format!(
            "pilot captured no waking decisions: {:?}; see lesson-diagnostic.json",
            eval_obs.stop_reason
        )
        .into());
    }
    let pheno = steps[0].before.phenotype.as_ref().clone();
    let mask = StageTrainableMask::all(&pheno)?;
    let sess = alife_runtime::GpuAuthoritativeSession::new(
        rt.new_staging_like_live()?,
        alife_runtime::GpuSessionConsumerKind::Training,
    );
    let mut trainer = FoundationTrainer::from_session(sess, pheno, asset.clone(), mask, AdamWConfig::default())
        .map_err(|e| format!("pilot trainer admission: {e}"))?;
    if o.teacher_mode {
        export_teacher_replay(output, &trainer, &asset, &steps, &sc, is_prod)?;
    }
    let (replay_seconds, max_e) = evaluate_pilot_replay(&mut trainer, &steps)?;
    let maze_route_nodes = sc.demonstration_route.len();
    let receipt = FoundationPilotReceipt {
        seed,
        founder_seed_base: founder,
        ticks: steps.len(),
        collection_seconds: coll_secs,
        replay_seconds,
        maximum_logit_error: max_e[0],
        maximum_activation_error: max_e[1],
        maximum_activity_ema_error: max_e[2],
        maximum_metabolic_error: max_e[3],
        source_asset_digest: asset.digest().to_string(),
        teacher_mode: o.teacher_mode,
        initial_sampling: Some(sampling),
        consumed_events,
        blocked_actions: blocked,
        demonstration_replay_records: if o.teacher_mode { steps.len() } else { 0 },
        food_position: food_pos,
        initial_food_distance: init_dist,
        final_food_distance: final_dist,
        lesson: sl,
        lesson_completed: done,
        evaluation_observation: Some(eval_obs),
        vocabulary_token: sc.vocabulary_token,
        initial_world_signature: init_world_sig,
        initial_comparison_identity: Some(bound_pol),
        initial_checkpoint_assessment_identity: Some(assess_id),
        food_need_initialization: sc.food_need_initialization,
        silent_request: sc.silent_request,
        request_target: sc.vocabulary_target,
        request_responses: req_resp,
        semantic_prior: rt.semantic_prior_metrics().cloned(),
        heard_word_frames: heard_frames,
        teacher_cue_frames: cue_frames,
        teacher_cue_tokens: sc.teacher_cue_tokens,
        held_food_setup: sc.held_food_setup,
        grab_food_setup: sc.grab_food_setup,
        reachable_food_setup: sc.reachable_food_setup,
        grab_food_acquisitions: grab_acqs,
        food_outcome: food_out,
        food_relocation: food_reloc,
        held_food_consumption_events: held_cons,
        held_food_possession_frames: held_frames,
        held_food_terminal_death_tick: held_death,
        held_food_terminal_biology: held_term_bio,
        vocabulary_target_actions: vocab_acts,
        literal_word_matches: lit_words,
        correct_utterances: corr_utt,
        unprompted_correct_utterances: unprompt_utt,
        speech_opportunities: speech_opps,
        speech_behavior: Some(speech_beh),
        maze_nodes_reached: maze_nodes,
        maze_route_nodes,
    };
    write_json(output.join("pilot.json"), &receipt, true)?;
    Ok(receipt)
}

fn outcome_has_contact(out: &PostActionOutcome, ch: Option<Chan>, ct: Contact) -> bool {
    out.physical.contact == ct
        || out.joint.as_ref().is_some_and(|j| {
            j.channel_outcomes.iter().any(|o| ch.is_none_or(|c| o.channel == c) && o.physical.contact == ct)
        })
}
pub(crate) fn teacher_step_consumed(step: &Step) -> bool {
    outcome_consumed(step.patch.outcome())
}
pub(crate) fn outcome_consumed(outcome: &PostActionOutcome) -> bool {
    outcome_has_contact(outcome, None, Contact::Consumed)
}
fn food_eat_action_nourished(
    a: &ActionCommand,
    b: Option<&MotorCommandBundle>,
    o: &PostActionOutcome,
    t: WorldEntityId,
) -> bool {
    selected_eat_consumed(a, b, o, t) && o.measured_physiology.is_some_and(held_food_body_benefit)
}
fn selected_eat_consumed(
    a: &ActionCommand,
    b: Option<&MotorCommandBundle>,
    o: &PostActionOutcome,
    t: WorldEntityId,
) -> bool {
    let cons = |p: &PhysicalActionOutcome| p.contact == Contact::Consumed && p.target_entity == Some(t);
    if let Some(b) = b {
        b.channels.iter().any(|c| {
            c.channel == Chan::Manipulation
                && c.primitive == Id::EAT
                && c.target.and_then(|x| x.entity) == Some(t)
                && o.joint
                    .as_ref()
                    .is_some_and(|j| j.channel_outcomes.iter().any(|ch| ch.channel == c.channel && cons(&ch.physical)))
        })
    } else {
        a.action_id == Id::EAT && a.target_entity == Some(t) && cons(&o.physical)
    }
}
fn held_food_body_benefit(t: MeasuredPhysiologyTransition) -> bool {
    (t.after.body.energy > t.before.body.energy
        || t.after.homeostasis.drives.hunger < t.before.homeostasis.drives.hunger)
        && t.after.body.health >= t.before.body.health
        && t.after.body.injury <= t.before.body.injury
        && t.after.homeostasis.drives.pain <= t.before.homeostasis.drives.pain
}
pub(crate) fn heard_foundation_teacher_cue(frame: &PerceptionFrame, tokens: &[u16]) -> bool {
    frame
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|h| h.source_kind == UtterSrc::Teacher && tokens.iter().any(|&t| u32::from(t) == h.token_id))
}
fn teacher_step_targets(s: &Step, t: WorldEntityId) -> bool {
    s.frame.candidates().get(s.behavior.representative_index as usize).is_some_and(|c| c.target.entity == Some(t))
}
fn teacher_step_blocked(s: &Step) -> bool {
    teacher_outcome_blocked(s.patch.outcome())
}
pub(crate) fn teacher_outcome_moved(outcome: &PostActionOutcome) -> bool {
    outcome_has_contact(outcome, Some(Chan::Locomotion), Contact::Moved)
}
pub(crate) fn teacher_outcome_blocked(outcome: &PostActionOutcome) -> bool {
    outcome_has_contact(outcome, None, Contact::Blocked)
}
pub(crate) fn grounded_navigation_completed(
    food_consumed: bool,
    observations: impl IntoIterator<Item = (bool, bool, bool)>,
) -> bool {
    let mut it = observations.into_iter();
    let Some((first_vis, mut blk, mut mv)) = it.next() else {
        return false;
    };
    let mut hidden = !first_vis;
    for (v, b, m) in it {
        hidden |= !v;
        blk |= b;
        mv |= m;
    }
    food_consumed && first_vis && hidden && mv && !blk
}

fn move_scenario_object(w: &mut HeadlessWorld, entity: WorldEntityId, pos: Vec3f) -> Result<()> {
    let mut phys = w.entity(entity).ok_or("scenario object is missing")?.grounded_physical;
    w.editor_move_object(entity, pos)?;
    phys.velocity = Vec3f::ZERO;
    w.set_grounded_physical_properties(entity, phys)?;
    Ok(())
}

pub(crate) fn relocate_unheld_foundation_food(
    world: &mut HeadlessWorld,
    target: WorldEntityId,
    position: Vec3f,
) -> Result<bool> {
    let f = world.entity(target).ok_or("food missing")?;
    if f.consumed || f.carried_by.is_some() || world.player_held_object() == Some(target) {
        return Ok(false);
    }
    move_scenario_object(world, target, position)?;
    Ok(true)
}

#[derive(Debug, Clone)]
pub(crate) struct FoundationScenarioSetup {
    pub(crate) food: WorldEntityId,
    pub(crate) food_need_initialization: Option<FoundationFoodNeedInitialization>,
    pub(crate) hazard: WorldEntityId,
    pub(crate) waypoint: WorldEntityId,
    pub(crate) initial_hazard_distance: Option<f32>,
    pub(crate) closing_gate: Option<(WorldEntityId, Vec3f)>,
    pub(crate) maze_walls: Vec<(WorldEntityId, Vec3f)>,
    pub(crate) demonstration_route: Vec<Vec3f>,
    pub(crate) vocabulary_token: Option<u16>,
    pub(crate) teacher_cue_tokens: Vec<u16>,
    pub(crate) held_food_setup: Option<FoundationHeldFoodSetup>,
    pub(crate) grab_food_setup: Option<crate::FoundationGrabFoodSetup>,
    pub(crate) reachable_food_setup: Option<crate::FoundationGrabFoodSetup>,
    pub(crate) vocabulary_target: Option<WorldEntityId>,
    pub(crate) vocabulary_noun: Option<u16>,
    pub(crate) repeat_vocabulary: bool,
    pub(crate) silent_request: bool,
    pub(crate) fixed_speaker_position: Option<Vec3f>,
    pub(crate) training_language_feedback: bool,
    pub(crate) start_tick: u64,
    last_language_praise_tick: Cell<Option<u64>>,
    language_praise_count: Cell<u8>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FoundationCareFoodSubject {
    organism: OrganismId,
    target: WorldEntityId,
    require_held_before: bool,
}

impl FoundationScenarioSetup {
    pub(crate) fn care_food_subject(&self) -> Option<FoundationCareFoodSubject> {
        self.held_food_setup
            .as_ref()
            .map(|s| FoundationCareFoodSubject { organism: s.organism, target: s.target, require_held_before: true })
            .or_else(|| {
                self.reachable_food_setup.as_ref().map(|s| FoundationCareFoodSubject {
                    organism: s.organism,
                    target: s.target,
                    require_held_before: false,
                })
            })
    }
    fn food_setup_org(&self, lesson: Option<Lesson>) -> Option<OrganismId> {
        self.grab_food_setup.as_ref().or(self.reachable_food_setup.as_ref()).map(|s| s.organism).or_else(|| {
            self.held_food_setup.as_ref().filter(|_| lesson == Some(Lesson::EatHeldFood)).map(|s| s.organism)
        })
    }
    fn food_subject(&self, lesson: Option<Lesson>, learner: OrganismId) -> Option<(OrganismId, WorldEntityId)> {
        self.grab_food_setup
            .as_ref()
            .or(self.reachable_food_setup.as_ref())
            .map(|s| (s.organism, s.target))
            .or_else(|| self.held_food_setup.as_ref().map(|s| (s.organism, s.target)))
            .or_else(|| matches!(lesson, Some(Lesson::Feeding | Lesson::RelocatedFood)).then_some((learner, self.food)))
    }
}

impl FoundationCareFoodSubject {
    pub(crate) fn is_held(self, w: &HeadlessWorld) -> bool {
        w.entity(self.target).is_some_and(|f| f.carried_by == Some(self.organism) && !f.consumed)
    }
    pub(crate) fn ownership(self, w: &HeadlessWorld) -> Option<FoodOwnershipSnapshot> {
        food_outcome::ownership(w, self.target)
    }
    pub(crate) fn step_consumed(self, s: &Step, before: Option<FoodOwnershipSnapshot>) -> bool {
        let (a, b, o) = (&s.patch.decision().selected_action, s.patch.selected_bundle(), s.patch.outcome());
        let eligible_before = if self.require_held_before {
            before == Some(FoodOwnershipSnapshot { owner: Some(self.organism), consumed: false })
        } else {
            before.is_some_and(|f| !f.consumed && f.owner.is_none_or(|owner| owner == self.organism))
        };
        eligible_before
            && s.frame.organism_id() == self.organism
            && a.organism_id == self.organism
            && o.organism_id == self.organism
            && b.is_none_or(|b| b.organism_id == self.organism)
            && food_eat_action_nourished(a, b, o, self.target)
    }
}

pub(crate) fn close_foundation_navigation_gate(
    rt: &mut GpuLiveBrainRuntime,
    sc: &FoundationScenarioSetup,
) -> Result<()> {
    expose_foundation_teacher_cue(rt.world_mut(), sc)?;
    if rt.world().tick().raw() >= 2 {
        for &(wall, pos) in &sc.maze_walls {
            if rt.world().entity(wall).is_some_and(|o| o.position != pos) {
                move_scenario_object(rt.world_mut(), wall, pos)?;
            }
        }
    }
    if let Some(tok) = sc.vocabulary_token {
        let now = rt.world().tick().raw();
        if sc.training_language_feedback
            && sc.language_praise_count.get() < 2
            && sc.last_language_praise_tick.get().is_none_or(|at| now.saturating_sub(at) >= 24)
        {
            let (subj, _) = rt.world().organism_entity_ids()[0];
            let ps = rt.sealed_patches();
            let prev = ps.iter().rev().nth(1);
            let spoken = ps
                .last()
                .and_then(|p| {
                    let ev = prev.and_then(|pr| rt.foundation_activity_evidence(pr));
                    grounded_speech_label(
                        p.pre_action().perception(),
                        Some(tok),
                        sc.vocabulary_noun,
                        sc.vocabulary_target,
                        prev,
                        ev,
                        true,
                    )
                })
                .and_then(|l| {
                    l.token.map(|f| {
                        std::iter::once(f).chain(l.continuation.into_iter().take_while(|&v| v != 0)).collect::<Vec<_>>()
                    })
                })
                .is_some_and(|words| {
                    rt.world().audible_utterances().iter().any(|u| {
                        u.speaker_id == Some(subj)
                            && u.source_kind == UtterSrc::Creature
                            && u.emitted_tick.raw() + 1 >= now
                            && u.tokens.iter().map(|w| w.raw()).eq(words.iter().copied())
                    })
                });
            let efam = if (1..=18).contains(&tok) { vocab_family(Some(u32::from(tok))) } else { Fam::Rest };
            let acted = ps.last().is_some_and(|p| {
                p.decision().neural_evidence().ok().is_some_and(|e| {
                    e.action_family == efam
                        && p.pre_action()
                            .perception()
                            .candidates()
                            .get(e.candidate_index as usize)
                            .is_some_and(|c| vocab_cand_ok(c, Some(tok), sc.vocabulary_target, false))
                }) && completed_language_activity(p, rt.foundation_activity_evidence(p), tok, sc.vocabulary_target)
                    && (tok != 9
                        || sc
                            .vocabulary_target
                            .and_then(|id| rt.world().entity(id))
                            .is_some_and(|o| o.carried_by == Some(subj)))
                    && !matches!(p.outcome().physical.contact, Contact::Blocked | Contact::Collision)
            });
            if spoken || acted {
                if let Some(src) =
                    rt.world().entity_id("nursery-teacher").and_then(|id| rt.world().entity(id)).map(|o| o.position)
                {
                    if rt.provide_player_care(subj, src, true).is_ok() {
                        sc.last_language_praise_tick.set(Some(now));
                        sc.language_praise_count.set(sc.language_praise_count.get() + 1);
                    }
                }
            }
        }
        let rep = sc.repeat_vocabulary
            && now.saturating_sub(sc.start_tick).is_multiple_of(24)
            && (!matches!(tok, 8 | 11)
                || sc.vocabulary_target.and_then(|id| rt.world().entity(id)).is_some_and(|o| !o.consumed));
        if !sc.silent_request && (now == sc.start_tick || rep) {
            let (subj, ent) = rt.world().organism_entity_ids()[0];
            let pos = rt.world().entity(ent).ok_or("vocabulary subject missing")?.position;
            let tgt = sc.vocabulary_target.and_then(|id| rt.world().entity(id)).map_or(pos, |o| o.position);
            let mut toks = vec![LanguageTokenId::new(tok)?];
            if (5..=9).contains(&tok) || tok == 13 {
                if let Some(n) = sc.vocabulary_noun {
                    toks.push(LanguageTokenId::new(n)?);
                }
            }
            let (dx, dz) = (tgt.x - pos.x, tgt.z - pos.z);
            let n = dx.hypot(dz).max(0.1);
            let spk =
                sc.fixed_speaker_position.unwrap_or(Vec3f::new(tgt.x - 2.0 * dz / n, tgt.y, tgt.z + 2.0 * dx / n));
            alife_world::speak_in_world(rt.world_mut(), subj, spk, toks)?;
        }
    }
    close_foundation_navigation_gate_in_world(rt.world_mut(), sc)
}

pub(crate) fn close_foundation_navigation_gate_in_world(
    w: &mut HeadlessWorld,
    sc: &FoundationScenarioSetup,
) -> Result<()> {
    if w.tick().raw() >= 2 {
        if let Some((gate, pos)) = sc.closing_gate {
            if w.entity(gate).is_some_and(|o| o.position != pos) {
                move_scenario_object(w, gate, pos)?;
            }
        }
    }
    Ok(())
}

fn configure_care_evaluation_condition(sc: &mut FoundationScenarioSetup, l: Option<Lesson>, silent: bool) {
    sc.silent_request = silent;
    if l == Some(Lesson::Feeding) {
        sc.teacher_cue_tokens = vec![8, 1];
    }
}

pub(crate) fn expose_foundation_teacher_cue(w: &mut HeadlessWorld, sc: &FoundationScenarioSetup) -> Result<()> {
    if sc.silent_request
        || sc.teacher_cue_tokens.is_empty()
        || !w.tick().raw().saturating_sub(sc.start_tick).is_multiple_of(24)
        || w.entity(sc.food).is_none_or(|f| f.consumed)
    {
        return Ok(());
    }
    let (subj, ent) = w.organism_entity_ids()[0];
    w.entity(ent).ok_or("teacher cue subject missing")?;
    let f = w.entity(sc.food).ok_or("teacher cue food missing")?;
    let pos = f.position;
    let toks: &[u16] = if (sc.held_food_setup.is_some() && f.carried_by != Some(subj))
        || (sc.grab_food_setup.is_some() && f.carried_by == Some(subj))
    {
        &[1]
    } else {
        &sc.teacher_cue_tokens
    };
    let ids = toks.iter().copied().map(LanguageTokenId::new).collect::<std::result::Result<Vec<_>, _>>()?;
    alife_world::speak_in_world(w, subj, Vec3f::new(pos.x, pos.y, pos.z + 2.0), ids)?;
    Ok(())
}

fn scenario_random(seed: u64, stream: u64) -> f32 {
    let mut v = seed.wrapping_add(stream.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((v ^ (v >> 31)) >> 40) as u32 as f32) / 16_777_216.0
}

const HELD_FOOD_POSE_ATTEMPTS: u32 = 32;
const HELD_FOOD_POSITION_RADIUS: f32 = 4.0;

fn sample_foundation_held_food_pose(
    w: &HeadlessWorld,
    subj: WorldEntityId,
    food: WorldEntityId,
    seed: u64,
) -> Result<(Vec3f, f32, u32)> {
    let body = w.entity(subj).ok_or("held-food body missing")?;
    let fr = w.entity(food).ok_or("held-food target missing")?.radius;
    let terr = w.terrain().ok_or("held-food terrain missing")?;
    let objs = w.object_snapshots();
    for att in 1..=HELD_FOOD_POSE_ATTEMPTS {
        let s = 1000 + u64::from(att) * 3;
        let x = body.position.x + HELD_FOOD_POSITION_RADIUS * (2.0 * scenario_random(seed, s) - 1.0);
        let z = body.position.z + HELD_FOOD_POSITION_RADIUS * (2.0 * scenario_random(seed, s + 1) - 1.0);
        let yaw = TAU * scenario_random(seed, s + 2) - PI;
        let Some(y) = terr.surface().height(x, z) else {
            continue;
        };
        let (pos, grip) = (Vec3f::new(x, y, z), Vec3f::new(x + 0.5 * yaw.cos(), y, z + 0.5 * yaw.sin()));
        if !terr.walkable(x, z) || terr.resolve_move(pos, grip).is_none() {
            continue;
        }
        let clear = objs.iter().filter(|o| o.id != subj && o.id != food && !o.consumed).all(|o| {
            (o.position.x - x).hypot(o.position.z - z) > body.radius + o.radius + 0.1
                && (o.position.x - grip.x).hypot(o.position.z - grip.z) > fr + o.radius + 0.1
        });
        if clear {
            return Ok((pos, yaw, att));
        }
    }
    Err(format!("held-food pose sampling exhausted {HELD_FOOD_POSE_ATTEMPTS} blocked or invalid ground attempts for seed {seed}").into())
}

fn structured_cmd(
    org: OrganismId,
    id: ActionId,
    kind: ActionKind,
    tgt: ActionTarget,
    int: f32,
) -> Result<ActionCommand> {
    Ok(ActionCommand::structured(
        org,
        id,
        kind,
        tgt,
        Intensity::new(int)?,
        DurationTicks::new(1),
        Confidence::new(0.9)?,
        0,
        None,
        None,
        None,
    )?)
}

fn establish_held(w: &mut HeadlessWorld, t: WorldEntityId, seed: u64) -> Result<FoundationHeldFoodSetup> {
    establish_foundation_food(w, t, seed, true)?.0.ok_or_else(|| "held-food setup did not produce its receipt".into())
}
fn establish_grab(w: &mut HeadlessWorld, t: WorldEntityId, seed: u64) -> Result<crate::FoundationGrabFoodSetup> {
    establish_foundation_food(w, t, seed, false)?.1.ok_or_else(|| "Grab-only setup did not produce its receipt".into())
}

fn establish_foundation_food(
    w: &mut HeadlessWorld,
    target: WorldEntityId,
    seed: u64,
    setup_grab: bool,
) -> Result<(Option<FoundationHeldFoodSetup>, Option<crate::FoundationGrabFoodSetup>)> {
    let (org, ent) = w.organism_entity_ids()[0];
    food_need::advance_healthy_need(w, org)?;
    let f = w.entity(target).ok_or("held-food target missing")?;
    chk(
        f.kind == WorldObjectKind::Food
            && f.carried_by.is_none()
            && !f.consumed
            && f.nutrition > 0.0
            && f.hazard_pain == 0.0,
        "held-food lesson requires safe unconsumed nutritious food",
    )?;
    let (pos, req_yaw, attempts) = sample_foundation_held_food_pose(w, ent, target, seed)?;
    let mut arr = w.clone();
    move_scenario_object(&mut arr, ent, pos)?;
    for _ in 0..10 {
        let yaw = arr.entity(ent).ok_or("held-food body missing")?.body_yaw;
        let d = wrap_angle(req_yaw - yaw);
        if d.abs() <= 0.0001 {
            break;
        }
        let id = if d >= 0.0 { Id::TURN_LEFT } else { Id::TURN_RIGHT };
        let cmd =
            structured_cmd(org, id, ActionKind::Look, ActionTarget::NONE, (d.abs() / 20.0_f32.to_radians()).min(1.0))?;
        let next = Tick::new(arr.tick().raw().checked_add(1).ok_or_else(invalid)?);
        let r = arr.apply_registered_command(&cmd, ent, next)?;
        arr.try_advance_tick()?;
        chk(r.action_result.execution.succeeded, "held-food sampled body turn was physically blocked")?;
    }
    let ryaw = arr.entity(ent).ok_or("held-food body missing")?.body_yaw;
    chk((ryaw - req_yaw).abs() <= 0.0002, "held-food bounded ordinary turns did not realize sampled facing")?;
    move_scenario_object(&mut arr, target, Vec3f::new(pos.x + 0.5 * ryaw.cos(), pos.y, pos.z + 0.5 * ryaw.sin()))?;
    let cmd = structured_cmd(org, Id::GRAB, ActionKind::Hold, ActionTarget::new(Some(target), None), 1.0)?;
    let grab_phys = if setup_grab {
        let next = Tick::new(arr.tick().raw().checked_add(1).ok_or_else(invalid)?);
        let r = arr.apply_registered_command(&cmd, ent, next)?;
        arr.try_advance_tick()?;
        let ex = &r.action_result.execution;
        chk(
            ex.succeeded
                && ex.physical.contact == Contact::Touch
                && arr.entity(target).is_some_and(|x| x.carried_by == Some(org)),
            "held-food legal setup Grab did not establish possession",
        )?;
        Some(ex.physical)
    } else {
        None
    };
    let bio = arr.organism_registry().get(org).ok_or("food learner missing after arrangement")?.biochemistry();
    let msg = if setup_grab {
        "held-food ordinary pose setup did not preserve a healthy awake learner with measurable need"
    } else {
        "Grab-only ordinary arrangement did not preserve healthy measurable need"
    };
    food_need::validate_biochemistry(bio, msg)?;
    let body = arr.entity(ent).ok_or("food body missing after setup")?;
    let food = arr.entity(target).ok_or("food target missing after setup")?;
    let out = if let Some(grab_physical) = grab_phys {
        let s = FoundationHeldFoodSetup {
            target,
            organism: org,
            setup_tick: arr.tick().raw(),
            grab_command: cmd,
            grab_physical,
            initial_energy: bio.body.energy,
            initial_hunger: bio.homeostasis.drives.hunger,
            initial_health: bio.body.health,
            initial_sleeping: bio.body.sleeping,
            sampling_seed: seed,
            sampling_attempts: attempts,
            realized_body_position: Some(body.position),
            realized_body_yaw: Some(body.body_yaw),
            realized_grip_position: Some(food.position),
        };
        (Some(s), None)
    } else {
        chk(food.carried_by.is_none() && !food.consumed, "Grab-only setup requires unowned unconsumed food")?;
        let s = crate::FoundationGrabFoodSetup {
            target,
            organism: org,
            setup_tick: arr.tick().raw(),
            initial_energy: bio.body.energy,
            initial_hunger: bio.homeostasis.drives.hunger,
            initial_health: bio.body.health,
            initial_sleeping: bio.body.sleeping,
            initial_owner: food.carried_by,
            initial_consumed: food.consumed,
            sampling_seed: seed,
            sampling_attempts: attempts,
            realized_body_position: body.position,
            realized_body_yaw: body.body_yaw,
            food_position: food.position,
        };
        (None, Some(s))
    };
    *w = arr;
    Ok(out)
}

pub(crate) fn ground_foundation_training_world(w: &mut HeadlessWorld) -> Result<()> {
    if w.terrain().is_none() {
        let td = alife_world::TerrainData {
            width: 2,
            depth: 2,
            origin_x: -256.0,
            origin_z: -256.0,
            spacing: 512.0,
            heights: vec![0.0; 4],
            obstacles: Vec::new(),
            water_level: None,
        };
        let t = alife_world::WorldTerrain::new(td, alife_world::LocomotionLimits::default())?;
        w.enable_terrain_for_new_game(t, Vec3f::ZERO)?;
    }
    Ok(())
}

pub(crate) fn configure_foundation_scenario_with_food_need(
    world: &mut HeadlessWorld,
    seed: u64,
    lesson: Option<FoundationTeacherLesson>,
    food_position: Option<[f32; 2]>,
    precondition_recovery: bool,
    condition: FoundationFoodNeedCondition,
) -> Result<FoundationScenarioSetup> {
    condition.validate_lesson(lesson)?;
    let mut sc = configure_foundation_scenario(world, seed, lesson, food_position, precondition_recovery)?;
    if condition == FoundationFoodNeedCondition::OrdinaryHealthyAgingV1 {
        sc.food_need_initialization = Some(food_need::initialize(world, condition)?);
        sc.start_tick = world.tick().raw();
    }
    Ok(sc)
}

fn move_labels(w: &mut HeadlessWorld, pos: Vec3f, labels: &[&str]) -> Result<()> {
    for &l in labels {
        if let Some(id) = w.entity_id(l) {
            move_scenario_object(w, id, pos)?;
        }
    }
    Ok(())
}

fn advance_until_drive(
    w: &mut HeadlessWorld,
    org: OrganismId,
    max_ticks: usize,
    read: impl Fn(&BiochemistryState) -> f32,
    tgt: f32,
    err: &'static str,
) -> Result<f32> {
    for _ in 0..max_ticks {
        let v = read(w.organism_registry().get(org).ok_or(err)?.biochemistry());
        if v >= tgt {
            return Ok(v);
        }
        w.try_advance_tick()?;
    }
    Ok(read(w.organism_registry().get(org).ok_or(err)?.biochemistry()))
}

pub(crate) fn configure_foundation_scenario(
    w: &mut HeadlessWorld,
    seed: u64,
    lesson: Option<FoundationTeacherLesson>,
    food_position: Option<[f32; 2]>,
    precondition_recovery: bool,
) -> Result<FoundationScenarioSetup> {
    ground_foundation_training_world(w)?;
    chk(
        food_position.is_none() || lesson == Some(Lesson::Feeding),
        "custom food placement is only supported for feeding lessons",
    )?;
    let food = w.entity_id("food-01").ok_or("teacher world has no food")?;
    w.set_food_variety(food, FoodVariety::from_seed(seed / 12))?;
    let hazard = w.entity_id("hazard-01").ok_or("teacher world has no hazard")?;
    let waypoint = w.entity_id("obstacle-02").ok_or("teacher world has no second obstacle")?;
    let o = w.entity(w.organism_entity_ids()[0].1).ok_or("scenario founder is missing")?.position;
    let v3 = Vec3f::new;
    let rnd = |k| scenario_random(seed, k);
    let away = v3(o.x - 30.0, o.y, o.z + 20.0);
    move_labels(w, v3(o.x - 80.0, o.y, o.z - 80.0), &["meadow-ball", "meadow-activity-toy"])?;
    let (mut closing_gate, mut maze_walls, mut demonstration_route) = (None, Vec::new(), Vec::new());
    let (mut vocabulary_target, mut vocabulary_noun, mut vocabulary_token) = (None, None, None);
    match lesson {
        Some(Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::GrabFood) => {
            move_labels(w, away, &["obstacle-01", "obstacle-02", "hazard-01", "food-02"])?;
        }
        Some(Lesson::Feeding | Lesson::VisionSearch | Lesson::RelocatedFood) => {
            let (a, d) = (TAU * rnd(0), 2.2 + 1.4 * rnd(1));
            let [x, z] = food_position.unwrap_or([o.x + d * a.cos(), o.z + d * a.sin()]);
            move_scenario_object(w, food, v3(x, 0.0, z))?;
            if lesson == Some(Lesson::RelocatedFood) {
                move_labels(w, away, &["obstacle-01", "obstacle-02", "hazard-01", "food-02"])?;
            }
        }
        Some(Lesson::HazardAvoidance) => {
            move_scenario_object(w, food, v3(o.x - 5.0 - rnd(2), 0.0, o.z + 1.4 * (rnd(3) - 0.5)))?;
            move_scenario_object(w, hazard, v3(5.0, 0.0, (seed % 3) as f32 - 1.0))?;
        }
        Some(Lesson::ObstacleNavigation) => {
            let a = (rnd(4) - 0.5) * 2.6;
            let (fwd, lat) = ([a.cos(), a.sin()], [-a.sin(), a.cos()]);
            let side = if seed & 2 == 0 { -1.0 } else { 1.0 };
            let (fd, fl, bd) = (6.2 + 0.7 * rnd(5), rnd(6) - 0.5, 4.0 + 0.2 * rnd(7));
            let pos = |x: f32, y: f32| v3(o.x + x * fwd[0] + y * lat[0], 0.0, o.z + x * fwd[1] + y * lat[1]);
            let blk = w.entity_id("obstacle-01").ok_or("teacher world has no first obstacle")?;
            move_scenario_object(w, food, pos(fd, fl))?;
            move_scenario_object(w, blk, pos(bd, side * 7.0))?;
            closing_gate = Some((blk, pos(bd, fl * bd / fd)));
            move_scenario_object(w, waypoint, pos(0.0, side * 6.4))?;
            move_scenario_object(w, hazard, pos(-8.0, 7.0))?;
        }
        Some(Lesson::Recovery) => {
            move_scenario_object(w, food, v3(o.x + 1.5 + rnd(8), 0.0, o.z + 2.0 * (rnd(9) - 0.5)))?;
        }
        Some(Lesson::MazeNavigation) => {
            move_labels(w, away, &["obstacle-01", "obstacle-02", "hazard-01"])?;
            let layout = maze::configure(w, seed, o, food)?;
            maze_walls = layout.walls;
            demonstration_route = layout.demonstration_route;
        }
        Some(Lesson::VocabularyReception | Lesson::VocabularyProduction) => {
            let words = FOUNDATION_LESSON_VOCABULARY;
            vocabulary_token = Some(words[(seed % words.len() as u64) as usize]);
            if let Some(wd @ 15..=17) = vocabulary_token {
                w.set_food_variety(food, FoodVariety::from_seed(u64::from(wd - 15)))?;
            }
            move_scenario_object(w, food, v3(o.x + 1.5, o.y, o.z))?;
            let movable = matches!(vocabulary_token, Some(9 | 14))
                || (vocabulary_token != Some(18) && (seed / 18).is_multiple_of(2));
            let toy = w.spawn_toy("vocabulary-toy", v3(o.x + 1.5, o.y, o.z + 2.0), movable)?;
            let next_id = w.organism_entity_ids().iter().map(|(id, _)| id.raw()).max().unwrap_or(0) + 1;
            let cr =
                w.spawn_social_agent("vocabulary-creature", OrganismId(next_id), v3(o.x + 3.0, o.y, o.z - 2.0), 0.75)?;
            move_scenario_object(w, waypoint, v3(o.x + 3.0, o.y, o.z + 3.0))?;
            move_labels(w, away, &["obstacle-01"])?;
            move_scenario_object(w, hazard, v3(o.x - 30.0, o.y, o.z - 20.0))?;
            let targets = [food, toy, cr, waypoint];
            for (i, &ent) in targets.iter().enumerate() {
                let a = (-75.0 + 50.0 * ((i + ((seed / 10) % 4) as usize) % 4) as f32 + (rnd(19) - 0.5) * 40.0)
                    .to_radians();
                move_scenario_object(w, ent, v3(o.x + 3.0 * a.cos(), o.y, o.z + 3.0 * a.sin()))?;
            }
            let fp = w.entity(food).ok_or("vocabulary food missing")?.position;
            let fb = (fp.z - o.z).atan2(fp.x - o.x) + 25.0_f32.to_radians();
            if let Some(other) = w.entity_id("food-02") {
                let var = match vocabulary_token {
                    Some(wd @ 15..=17) => u64::from(wd - 15),
                    _ => seed / 12,
                };
                w.set_food_variety(other, FoodVariety::from_seed(var + 1))?;
                move_scenario_object(w, other, v3(o.x + 3.8 * fb.cos(), o.y, o.z + 3.8 * fb.sin()))?;
            }
            let tp = w.entity(toy).ok_or("vocabulary toy missing")?.position;
            let tb = (tp.z - o.z).atan2(tp.x - o.x) - 25.0_f32.to_radians();
            w.spawn_toy("vocabulary-other-toy", v3(o.x + 3.8 * tb.cos(), o.y, o.z + 3.8 * tb.sin()), !movable)?;
            let noun = match vocabulary_token {
                Some(n @ 1..=4) => n,
                Some(9 | 13 | 14 | 18) => 2,
                Some(5..=7) => 1 + ((seed / 10) % 4) as u16,
                _ => 1,
            };
            vocabulary_noun = Some(match noun {
                1 => 15 + ((seed / 12) % 3) as u16,
                2 => {
                    if movable {
                        14
                    } else {
                        18
                    }
                }
                _ => noun,
            });
            let tgt = targets[noun as usize - 1];
            vocabulary_target = Some(tgt);
            if vocabulary_token == Some(7) {
                let p = w.entity(tgt).ok_or("retreat target missing")?.position;
                let s = (2.5 + rnd(23) * 0.2) / 3.0;
                move_scenario_object(w, tgt, v3(o.x + (p.x - o.x) * s, p.y, o.z + (p.z - o.z) * s))?;
            }
        }
        None => {}
    }
    if precondition_recovery && (lesson == Some(Lesson::Recovery) || vocabulary_token == Some(12)) {
        let org = w.organism_entity_ids()[0].0;
        let req = 0.12 + (seed % 4) as f32 * 0.025;
        let fat =
            advance_until_drive(w, org, 7_200, |b| b.homeostasis.drives.fatigue, req, "recovery organism is missing")?;
        if fat < req {
            return Err(format!(
                "ordinary world aging produced fatigue {fat:.6}, below lesson target {req:.6} after 7200 ticks"
            )
            .into());
        }
    }
    if precondition_recovery && vocabulary_token == Some(11) {
        let org = w.organism_entity_ids()[0].0;
        let h = advance_until_drive(w, org, 2400, |b| b.homeostasis.drives.hunger, 0.12, "hunger organism missing")?;
        chk(h >= 0.12, "ordinary biology did not produce a measurable hunger need")?;
    }
    let initial_hazard_distance = if lesson == Some(Lesson::HazardAvoidance) {
        let s = w.entity(w.organism_entity_ids()[0].1).ok_or("evaluation organism is missing")?.position;
        let h = w.entity(hazard).ok_or("evaluation hazard is missing")?.position;
        Some((s.x - h.x).hypot(s.z - h.z))
    } else {
        None
    };
    let held_food_setup = (lesson == Some(Lesson::EatHeldFood)).then(|| establish_held(w, food, seed)).transpose()?;
    let grab_food_setup = (lesson == Some(Lesson::GrabFood)).then(|| establish_grab(w, food, seed)).transpose()?;
    let reachable_food_setup =
        (lesson == Some(Lesson::EatReachableFood)).then(|| establish_grab(w, food, seed)).transpose()?;
    let teacher_cue_tokens = if grab_food_setup.is_some() {
        vec![9, 1]
    } else if held_food_setup.is_some() || reachable_food_setup.is_some() {
        vec![8, 1]
    } else {
        Vec::new()
    };
    let food_need_initialization = matches!(lesson, Some(Lesson::Feeding | Lesson::RelocatedFood))
        .then(|| food_need::initialize(w, FoundationFoodNeedCondition::NewbornV1))
        .transpose()?;
    Ok(FoundationScenarioSetup {
        food,
        food_need_initialization,
        hazard,
        waypoint,
        initial_hazard_distance,
        closing_gate,
        maze_walls,
        demonstration_route,
        vocabulary_token,
        teacher_cue_tokens,
        held_food_setup,
        grab_food_setup,
        reachable_food_setup,
        vocabulary_target,
        vocabulary_noun,
        repeat_vocabulary: true,
        silent_request: false,
        fixed_speaker_position: None,
        training_language_feedback: !is_manip(lesson),
        start_tick: w.tick().raw(),
        last_language_praise_tick: Cell::new(None),
        language_praise_count: Cell::new(0),
    })
}

fn dist3(a: Vec3f, b: Vec3f) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}
fn held_food_learner_distance(w: &HeadlessWorld, food: WorldEntityId, learner: OrganismId) -> Option<f32> {
    let rec = w.organism_registry().get(learner)?;
    if !rec.lifecycle().is_alive() {
        return None;
    }
    let body = w.entity(rec.world_entity_id())?;
    if body.organism_id != Some(learner) {
        return None;
    }
    Some(dist3(w.entity(food)?.position, body.position))
}
fn teacher_food_distance(rt: &GpuLiveBrainRuntime) -> Result<f32> {
    let w = rt.world();
    let f =
        w.entity(w.entity_id("food-01").ok_or("teacher world has no food")?).ok_or("teacher food is missing")?.position;
    let o = w
        .entity(w.organism_entity_ids().into_iter().next().ok_or("teacher world has no organism")?.1)
        .ok_or("teacher organism is missing")?
        .position;
    Ok(dist3(f, o))
}
fn compare_replay_values(tick: usize, label: &str, act: &[f32], exp: &[f32]) -> Result<f32> {
    chk_v(act.len() == exp.len())?;
    let mut max = 0.0_f32;
    for (i, (&a, &e)) in act.iter().zip(exp).enumerate() {
        let err = (a - e).abs();
        if !a.is_finite() || !e.is_finite() || err > 1.0e-4 + 1.0e-4 * e.abs() {
            return Err(format!("tick {tick}: {label}[{i}] mismatch {a} vs {e}").into());
        }
        max = max.max(err);
    }
    Ok(max)
}
fn verify_replay_tick(tick: usize, step: &Step, r: &TrainingReplayEvaluation) -> Result<[f32; 4]> {
    let act_e = compare_replay_values(
        tick,
        "activation",
        &r.final_activations[tick],
        &snapshot_activation(&step.after_inference)?,
    )?;
    let obs = &step.behavior.logits;
    chk_v(r.candidate_logits[tick].len() == obs.len())?;
    let sup = step.behavior.motor_masks.iter().fold(step.behavior.representative_mask, |m, c| m | c);
    let mut log_e = 0.0_f32;
    for (ci, (&a, &e)) in r.candidate_logits[tick].iter().zip(obs).enumerate() {
        if !e.is_finite() {
            chk(sup & (1u32 << ci) == 0, "nonfinite production logit is in sampled policy support")?;
            continue;
        }
        let err = (a - e).abs();
        log_e = log_e.max(err);
        if !a.is_finite() || err > 1e-4 + 1e-4 * e.abs() {
            return Err(format!(
                "tick {tick} candidate {ci} {:?}: logit mismatch {a} vs {e}; max activation error={act_e}, bank={}, generation={}",
                step.frame.candidates()[ci].family, step.before.active_weight_bank, step.before.active_weight_generation
            ).into());
        }
    }
    let (ema, meta) = split_homeostasis(&step.after_inference)?;
    let ema_e = compare_replay_values(tick, "activity EMA", &r.final_activity_ema[tick], &ema)?;
    let meta_e = compare_replay_values(tick, "metabolic load", &r.final_metabolic_load[tick], &meta)?;
    Ok([log_e, act_e, ema_e, meta_e])
}
pub fn verify_foundation_replay_step(trainer: &mut FoundationTrainer, step: &Step) -> Result<()> {
    let seq = foundation_replay_sequence(std::slice::from_ref(step), 0)?;
    let r = trainer.evaluate_replay(&seq)?;
    verify_replay_tick(0, step, &r)?;
    Ok(())
}

pub const FOUNDATION_REPLAY_HOST_LIMIT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const FOUNDATION_REPLAY_DISK_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const FOUNDATION_REPLAY_RECORD_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
const FOUNDATION_REPLAY_SCHEMA: u32 = 2;

fn deserialize_replay_schema<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    let s = <u32 as serde::Deserialize>::deserialize(d)?;
    if s != FOUNDATION_REPLAY_SCHEMA {
        return Err(serde::de::Error::custom(format!(
            "unsupported compact replay schema {s}; expected {FOUNDATION_REPLAY_SCHEMA}; regenerate the recorded corpus"
        )));
    }
    Ok(s)
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplaySource {
    pub source_revision: String,
    pub policy_version: u64,
    pub actor_checkpoint_digest: Blake3Digest,
    pub foundation_asset_digest: Blake3Digest,
    pub phenotype_hash: PhenotypeHash,
    pub compiler_inputs_digest: [u64; 4],
}

pub(crate) fn foundation_replay_source(
    p: &BrainPhenotype,
    asset: &FoundationWeightAsset,
    policy_version: u64,
    actor_ckpt: &[u8],
) -> Result<ReplaySrc> {
    static REV: OnceLock<String> = OnceLock::new();
    let rev = if let Some(c) = REV.get() {
        c.clone()
    } else {
        let out = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output()?;
        chk(out.status.success(), "could not identify training source revision")?;
        let s = String::from_utf8(out.stdout)?.trim().to_owned();
        chk(!s.is_empty(), "could not identify training source revision")?;
        let _ = REV.set(s.clone());
        s
    };
    Ok(ReplaySrc {
        source_revision: rev,
        policy_version,
        actor_checkpoint_digest: Blake3Digest::from_bytes(*blake3::hash(actor_ckpt).as_bytes()),
        foundation_asset_digest: asset.digest(),
        phenotype_hash: p.phenotype_hash(),
        compiler_inputs_digest: p.compiler_inputs_digest(),
    })
}

#[derive(Debug, Clone, Copy)]
pub struct FoundationReplayBudget {
    pub host_limit_bytes: u64,
}
impl Default for FoundationReplayBudget {
    fn default() -> Self {
        Self { host_limit_bytes: FOUNDATION_REPLAY_HOST_LIMIT_BYTES }
    }
}
impl FoundationReplayBudget {
    pub fn check_additional(self, bytes: u64) -> Result<()> {
        chk(
            self.host_limit_bytes > 0 && self.host_limit_bytes <= FOUNDATION_REPLAY_HOST_LIMIT_BYTES,
            "replay host limit must be positive and at most 8 GiB",
        )?;
        let need = replay_process_bytes()?.checked_add(bytes).and_then(|n| n.checked_add(64 * 1024 * 1024));
        chk(
            need.is_some_and(|n| n <= self.host_limit_bytes),
            "replay allocation would exceed the host memory ceiling; shorten the replay window",
        )
    }
}

#[cfg(windows)]
fn replay_process_bytes() -> Result<u64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    // SAFETY: zero-initialized plain Windows ABI struct with cb set before API call.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: valid process pseudo-handle and writable struct pointer.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(c.WorkingSetSize.max(c.PagefileUsage) as u64)
}
#[cfg(not(windows))]
fn replay_process_bytes() -> Result<u64> {
    Err("bounded production replay currently requires the Windows process-memory query".into())
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ReplayContinuity {
    organism_id: u64,
    slot: u32,
    slot_generation: u32,
    dispatch_generation: u64,
    activation_side: u8,
    weight_generation: u64,
    weight_bank: u8,
    recurrent_digest: [u8; 32],
    weight_digest: [u8; 32],
    dendrites_digest: [u8; 32],
}

fn dendritic_branches_digest(b: &DendriticBranchSet) -> Result<[u8; 32]> {
    thread_local! {
        static LAST: RefCell<Option<(DendriticBranchSet, [u8; 32])>> = const { RefCell::new(None) };
    }
    if let Some(d) = LAST.with(|s| s.borrow().as_ref().and_then(|(p, d)| dendritic_exact_eq(p, b).then_some(*d))) {
        return Ok(d);
    }
    let mut h = blake3::Hasher::new();
    serde_json::to_writer(&mut h, b)?;
    let d = *h.finalize().as_bytes();
    LAST.with(|s| *s.borrow_mut() = Some((b.clone(), d)));
    Ok(d)
}
fn dendritic_exact_eq(a: &DendriticBranchSet, b: &DendriticBranchSet) -> bool {
    a.branches().len() == b.branches().len()
        && a.branches().iter().zip(b.branches()).all(|(a, b)| {
            a.target == b.target
                && a.threshold.to_bits() == b.threshold.to_bits()
                && a.output_gain.to_bits() == b.output_gain.to_bits()
                && a.inputs.len() == b.inputs.len()
                && a.inputs
                    .iter()
                    .zip(&b.inputs)
                    .all(|(x, y)| x.source == y.source && x.weight.to_bits() == y.weight.to_bits())
        })
}
fn hash_words_le(h: &mut blake3::Hasher, words: &[u32]) {
    #[cfg(target_endian = "little")]
    h.update(bytemuck::cast_slice(words));
    #[cfg(not(target_endian = "little"))]
    for w in words {
        h.update(&w.to_le_bytes());
    }
}

impl ReplayContinuity {
    fn from_digests(s: &Snap, rec: [u8; 32], wt: [u8; 32], den: [u8; 32]) -> Self {
        Self {
            organism_id: s.handle.organism_id().raw(),
            slot: s.handle.slot(),
            slot_generation: s.handle.generation(),
            dispatch_generation: s.logical_dispatch_generation,
            activation_side: s.active_activation_side,
            weight_generation: s.active_weight_generation,
            weight_bank: s.active_weight_bank,
            recurrent_digest: rec,
            weight_digest: wt,
            dendrites_digest: den,
        }
    }
    fn rec_digest(s: &Snap) -> Result<[u8; 32]> {
        let mut h = blake3::Hasher::new();
        hash_words_le(&mut h, act_words(s)?);
        hash_words_le(&mut h, homeo_words(s)?);
        Ok(*h.finalize().as_bytes())
    }
    fn capture(s: &Snap) -> Result<Self> {
        let rec = Self::rec_digest(s)?;
        let (l, f) = active_weights(s)?;
        let mut w = blake3::Hasher::new();
        hash_words_le(&mut w, l);
        hash_words_le(&mut w, f);
        Ok(Self::from_digests(s, rec, *w.finalize().as_bytes(), dendritic_branches_digest(&s.v11.dendritic_branches)?))
    }
    fn capture_step_pair(b: &Snap, a: &Snap) -> Result<(Self, Self)> {
        let before = Self::capture(b)?;
        let ((bl, bf), (al, af)) = (active_weights(b)?, active_weights(a)?);
        let after = if bl == al && bf == af && dendritic_exact_eq(&b.v11.dendritic_branches, &a.v11.dendritic_branches)
        {
            Self::from_digests(a, Self::rec_digest(a)?, before.weight_digest, before.dendrites_digest)
        } else {
            Self::capture(a)?
        };
        Ok((before, after))
    }
    fn validate_next(&self, n: &Self) -> Result<()> {
        let ok = self.organism_id == n.organism_id
            && self.slot == n.slot
            && self.slot_generation == n.slot_generation
            && self.dispatch_generation == n.dispatch_generation
            && self.activation_side == n.activation_side
            && self.recurrent_digest == n.recurrent_digest
            && self.dendrites_digest == n.dendrites_digest
            && n.weight_generation >= self.weight_generation
            && (n.weight_generation != self.weight_generation
                || (n.weight_bank == self.weight_bank && n.weight_digest == self.weight_digest));
        chk(ok, "replay discontinuity: start an explicit segment after sleep/reset/state change")
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplayRecord {
    #[serde(deserialize_with = "deserialize_replay_schema")]
    schema: u32,
    pub source: FoundationReplaySource,
    pub record_index: u64,
    pub segment: u64,
    pub tick: u64,
    pub organism_id: u64,
    pub sequence: TrainingSequence,
    pub behavior: GpuTrainingRolloutReceipt,
    #[serde(with = "replay_patch_json")]
    pub patch: ExperiencePatch,
    before: ReplayContinuity,
    after: ReplayContinuity,
}

mod replay_patch_json {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(p: &alife_core::ExperiencePatch, s: S) -> Result<S::Ok, S::Error> {
        serde_json::to_vec(p).map_err(serde::ser::Error::custom)?.serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<alife_core::ExperiencePatch, D::Error> {
        serde_json::from_slice(&Vec::<u8>::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplayRecordRef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cohort: Option<FoundationCohortReplayLocation>,
    pub record_index: u64,
    pub segment: u64,
    pub tick: u64,
    pub encoded_bytes: u64,
    pub digest: [u8; 32],
}
impl FoundationReplayRecordRef {
    pub fn file_name(&self) -> String {
        format!("replay-{:012}.bin.zst", self.record_index)
    }
}

pub struct FoundationReplayWriter {
    directory: PathBuf,
    source: ReplaySrc,
    phenotype: BrainPhenotype,
    verified_phenotype_arc: Option<Arc<BrainPhenotype>>,
    upload: GpuPhenotypeUpload,
    recurrent_synapse_count: usize,
    max_non_speech_decoder_lane: Option<usize>,
    budget: Budget,
    next_index: u64,
    written_bytes: u64,
    segment: u64,
    previous: Option<(u64, ReplayContinuity, GpuBrainSlot)>,
}

impl FoundationReplayWriter {
    pub fn new(
        dir: &Path,
        src: ReplaySrc,
        p: BrainPhenotype,
        asset: &FoundationWeightAsset,
        budget: Budget,
    ) -> Result<Self> {
        asset.validate_against(&p)?;
        let ok = !src.source_revision.is_empty()
            && src.source_revision.len() <= 128
            && src.foundation_asset_digest == asset.digest()
            && src.phenotype_hash == p.phenotype_hash()
            && src.compiler_inputs_digest == p.compiler_inputs_digest()
            && p.synapses().iter().zip(asset.weights()).all(|(s, w)| s.genetic_weight().to_bits() == w.to_bits());
        chk(ok, "replay source is not the exact frozen actor phenotype")?;
        budget.check_additional((p.synapses().len() as u64).saturating_mul(256))?;
        std::fs::create_dir_all(dir)?;
        chk(
            std::fs::read_dir(dir)?.next().is_none(),
            "replay writer requires a new empty life directory; existing records are never overwritten",
        )?;
        let (upload, rec_n, max_l) =
            (GpuPhenotypeUpload::try_from(&p)?, recurrent_synapse_count(&p), max_non_speech_decoder_lane(&p));
        Ok(Self {
            directory: dir.to_path_buf(),
            source: src,
            phenotype: p,
            verified_phenotype_arc: None,
            upload,
            recurrent_synapse_count: rec_n,
            max_non_speech_decoder_lane: max_l,
            budget,
            next_index: 0,
            written_bytes: 0,
            segment: 0,
            previous: None,
        })
    }

    pub fn start_segment(&mut self) -> Result<()> {
        self.segment = self.segment.checked_add(1).ok_or_else(invalid)?;
        self.previous = None;
        Ok(())
    }
    pub fn append(&mut self, step: &Step) -> Result<RecRef> {
        let dir = self.directory.clone();
        self.append_with(step, |r| write_replay_record(&dir, r))
    }
    pub(crate) fn append_cohort(&mut self, step: &Step, cohort: &mut CohortReplayWriter) -> Result<RecRef> {
        let res = self.append_with(step, |r| cohort.append(r));
        if res.is_err() {
            cohort.poison();
        }
        res
    }

    fn append_with(&mut self, step: &Step, write: impl FnOnce(&Rec) -> Result<(RecRef, u64)>) -> Result<RecRef> {
        let b_ok = self.verified_phenotype_arc.as_ref().is_some_and(|a| Arc::ptr_eq(a, &step.before.phenotype))
            || step.before.phenotype.as_ref() == &self.phenotype;
        let a_ok = (b_ok && Arc::ptr_eq(&step.after_inference.phenotype, &step.before.phenotype))
            || step.after_inference.phenotype.as_ref() == &self.phenotype;
        chk(b_ok && a_ok, "frozen genetic actor changed within a replay life")?;
        self.verified_phenotype_arc.get_or_insert_with(|| step.before.phenotype.clone());
        let scratch = (step.before.mutable_words.len() as u64)
            .checked_add(step.after_inference.mutable_words.len() as u64)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(invalid)?;
        self.budget.check_additional(scratch)?;
        let seq = foundation_replay_sequence_with_invariants(
            std::slice::from_ref(step),
            0,
            &self.upload,
            self.recurrent_synapse_count,
            self.max_non_speech_decoder_lane,
        )?;
        chk(
            OutcomeCreditPacket::from_sealed_patch(&step.patch)? == step.outcome_credit,
            "capture outcome credit differs from its sealed world patch",
        )?;
        let (before, after) = ReplayContinuity::capture_step_pair(&step.before, &step.after_inference)?;
        if let Some((tk, prev, slot)) = &self.previous {
            chk(
                tk.checked_add(1) == Some(step.frame.tick().raw()) && *slot == step.before.brain_slot,
                "replay tick/allocation gap requires an explicit new segment",
            )?;
            prev.validate_next(&before)?;
        }
        let rec = Rec {
            schema: FOUNDATION_REPLAY_SCHEMA,
            source: self.source.clone(),
            record_index: self.next_index,
            segment: self.segment,
            tick: step.frame.tick().raw(),
            organism_id: step.frame.organism_id().raw(),
            sequence: seq,
            behavior: step.behavior.clone(),
            patch: step.patch.clone(),
            before,
            after: after.clone(),
        };
        rec.validate_with_options(&self.source, &self.phenotype, true)?;
        chk(self.written_bytes < FOUNDATION_REPLAY_DISK_LIMIT_BYTES, "compact replay reached its 4 GiB disk ceiling")?;
        let (rf, raw_bytes) = write(&rec)?;
        let nb = self.written_bytes.checked_add(rf.encoded_bytes).ok_or_else(invalid)?;
        if nb > FOUNDATION_REPLAY_DISK_LIMIT_BYTES {
            if rf.cohort.is_none() {
                alife_storage::remove_file(self.directory.join(rf.file_name()))?;
            }
            return Err("compact replay would exceed its 4 GiB disk ceiling".into());
        }
        self.previous = Some((rec.tick, after, step.after_inference.brain_slot.clone()));
        self.next_index = self.next_index.checked_add(1).ok_or_else(invalid)?;
        self.written_bytes = nb;
        cache_verified_replay_record(&rf, raw_bytes, self.budget, || rec);
        Ok(rf)
    }
}

type CacheKey = ([u8; 32], u64);
const CACHE_LIMIT: u64 = 256 * 1024 * 1024;
const CACHE_ENTRIES: usize = 512;

struct ReplayRecordCache<T> {
    entries: VecDeque<(CacheKey, T, u64)>,
    charged: u64,
    byte_limit: u64,
    entry_limit: usize,
}
impl<T: Clone> ReplayRecordCache<T> {
    fn new(byte_limit: u64, entry_limit: usize) -> Self {
        Self { entries: VecDeque::new(), charged: 0, byte_limit, entry_limit }
    }
    fn insert(&mut self, key: CacheKey, val: T, charge: u64) {
        if charge > self.byte_limit || self.entry_limit == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == key) {
            self.charged -= self.entries.remove(pos).expect("checked cache index").2;
        }
        while self.entries.len() >= self.entry_limit || self.charged > self.byte_limit - charge {
            let Some((_, _, old)) = self.entries.pop_front() else {
                break;
            };
            self.charged -= old;
        }
        self.charged += charge;
        self.entries.push_back((key, val, charge));
    }
    fn get(&mut self, key: &CacheKey) -> Option<T> {
        let pos = self.entries.iter().position(|(k, _, _)| k == key)?;
        let e = self.entries.remove(pos)?;
        let v = e.1.clone();
        self.entries.push_back(e);
        Some(v)
    }
}

fn replay_cache() -> &'static Mutex<ReplayRecordCache<Rec>> {
    static C: OnceLock<Mutex<ReplayRecordCache<Rec>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(ReplayRecordCache::new(CACHE_LIMIT, CACHE_ENTRIES)))
}

// Charge the exact uncompressed length observed by the encoder or decoder.
fn cache_verified_replay_record(rf: &RecRef, raw: u64, budget: Budget, record: impl FnOnce() -> Rec) {
    let charge = raw.saturating_mul(8).saturating_add(std::mem::size_of::<Rec>() as u64);
    if charge <= CACHE_LIMIT && budget.check_additional(charge).is_ok() {
        let record = record();
        if let Ok(mut cache) = replay_cache().lock() {
            cache.insert((rf.digest, rf.encoded_bytes), record, charge);
        }
    }
}
fn rec_matches_ref(r: &Rec, rf: &RecRef) -> bool {
    rf.cohort.as_ref().is_none_or(|l| l.organism_id == r.organism_id)
        && r.record_index == rf.record_index
        && r.segment == rf.segment
        && r.tick == rf.tick
}
fn get_cached_record(rf: &RecRef, exp: &ReplaySrc, p: &BrainPhenotype) -> Option<Rec> {
    let r = replay_cache().lock().ok()?.get(&(rf.digest, rf.encoded_bytes))?;
    (r.schema == FOUNDATION_REPLAY_SCHEMA
        && &r.source == exp
        && r.source.phenotype_hash == p.phenotype_hash()
        && r.source.compiler_inputs_digest == p.compiler_inputs_digest()
        && rec_matches_ref(&r, rf))
    .then_some(r)
}

impl FoundationReplayRecord {
    fn validate(&self, exp: &ReplaySrc, p: &BrainPhenotype) -> Result<()> {
        self.validate_with_options(exp, p, false)
    }
    fn validate_with_options(&self, exp: &ReplaySrc, p: &BrainPhenotype, preval: bool) -> Result<()> {
        let (beh, pre) = (&self.behavior, self.patch.pre_action().perception());
        let id_ok = self.schema == FOUNDATION_REPLAY_SCHEMA
            && &self.source == exp
            && self.source.phenotype_hash == p.phenotype_hash()
            && self.source.compiler_inputs_digest == p.compiler_inputs_digest()
            && pre.sensor_profile() == p.sensor_profile()
            && self.sequence.ticks.len() == 1
            && self.sequence.burn_in_ticks == 0
            && self.tick == beh.tick
            && self.organism_id == beh.organism_id
            && self.organism_id == self.before.organism_id
            && self.organism_id == self.after.organism_id
            && pre.frame_digest() == beh.frame_digest
            && pre.tick().raw() == self.tick
            && pre.organism_id().raw() == self.organism_id
            && self.before.weight_generation == beh.active_weight_generation
            && self.after.weight_generation == self.before.weight_generation
            && self.after.weight_bank == self.before.weight_bank
            && self.after.weight_digest == self.before.weight_digest
            && self.after.dispatch_generation == beh.dispatch_generation
            && self.after.activation_side
                == (self.before.activation_side ^ (self.sequence.ticks[0].microstep_count as u8 & 1));
        chk(id_ok, "replay record identity/continuity contract mismatch")?;
        if !preval {
            self.sequence.validate_for(p)?;
        }
        let mut h = blake3::Hasher::new();
        #[cfg(target_endian = "little")]
        h.update(bytemuck::cast_slice(&self.sequence.initial.activations));
        #[cfg(not(target_endian = "little"))]
        for v in &self.sequence.initial.activations {
            h.update(&v.to_bits().to_le_bytes());
        }
        let (mut buf, mut len) = ([0u8; 512], 0usize);
        for (a, m) in self.sequence.initial.activity_ema.iter().zip(&self.sequence.initial.metabolic_load) {
            buf[len..len + 4].copy_from_slice(&a.to_bits().to_le_bytes());
            buf[len + 4..len + 8].copy_from_slice(&m.to_bits().to_le_bytes());
            len += 8;
            if len == buf.len() {
                h.update(&buf);
                len = 0;
            }
        }
        if len > 0 {
            h.update(&buf[..len]);
        }
        chk(
            h.finalize().as_bytes() == &self.before.recurrent_digest
                && dendritic_branches_digest(&self.sequence.initial.dendrites)? == self.before.dendrites_digest,
            "decoded replay initial state differs from the captured boundary",
        )?;
        if !preval {
            self.patch.validate_contract()?;
        }
        beh.sampling.validate()?;
        if !preval {
            OutcomeCreditPacket::from_sealed_patch(&self.patch)?;
        }
        let tick = &self.sequence.ticks[0];
        let n = tick.candidates.len();
        chk_v(
            (1..=32).contains(&n)
                && beh.logits.len() == n
                && beh.forced_motor_slots.len() == n
                && (24..=54).contains(&beh.decoder_input_stride)
                && beh.decoder_inputs.len() == n * beh.decoder_input_stride
                && pre.candidates().len() == n
                && beh.logits.iter().chain(&beh.factor_log_probabilities).all(|x| x.is_finite())
                && beh.policy_joint_log_probability.is_finite(),
        )?;
        for (i, c) in tick.candidates.iter().enumerate() {
            let s = i * beh.decoder_input_stride;
            let eq = c.family == pre.candidates()[i].family
                && c.decoder_inputs[..beh.decoder_input_stride] == beh.decoder_inputs[s..s + beh.decoder_input_stride];
            chk(eq, "replay candidate inputs differ from GPU behavior evidence")?;
        }
        if beh.behavior == BehKind::OnPolicy {
            beh.on_policy_log_probability()?;
        } else {
            chk(
                beh.joint_log_probability.is_none() && beh.sampling.demonstrator.is_some(),
                "demonstration record cannot claim on-policy behavior likelihood",
            )?;
        }
        Ok(())
    }
}

struct ReplayDigestWriter<W> {
    inner: W,
    hasher: blake3::Hasher,
    bytes: u64,
}
impl<W: Write> Write for ReplayDigestWriter<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.bytes.saturating_add(b.len() as u64) > FOUNDATION_REPLAY_RECORD_LIMIT_BYTES {
            return Err(std::io::Error::other("compact replay record exceeds file limit"));
        }
        let n = self.inner.write(b)?;
        self.hasher.update(&b[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn encode_replay_record<W: Write>(out: &mut W, rec: &Rec) -> Result<(u64, [u8; 32], u64)> {
    let mut w = ReplayDigestWriter { inner: out, hasher: blake3::Hasher::new(), bytes: 0 };
    let mut enc = zstd::stream::write::Encoder::new(&mut w, 3)?;
    let raw = bincode::serde::encode_into_std_write(rec, &mut enc, bincode::config::standard())? as u64;
    enc.finish()?;
    let d = *w.hasher.finalize().as_bytes();
    Ok((w.bytes, d, raw))
}

fn write_replay_record(dir: &Path, rec: &Rec) -> Result<(RecRef, u64)> {
    let mut rf = RecRef {
        cohort: None,
        record_index: rec.record_index,
        segment: rec.segment,
        tick: rec.tick,
        encoded_bytes: 0,
        digest: [0; 32],
    };
    let (dst, tmp) = (dir.join(rf.file_name()), dir.join(format!("replay-{:012}.pending", rec.record_index)));
    chk(!dst.exists(), "replay record already exists")?;
    let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let res = (|| -> Result<_> {
        let mut w = BufWriter::with_capacity(64 * 1024, alife_storage::writer(&tmp, f)?);
        let (bytes, digest, raw) = encode_replay_record(&mut w, rec)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        rf.encoded_bytes = bytes;
        rf.digest = digest;
        drop(w);
        alife_storage::rename(&tmp, &dst)?;
        Ok((rf, raw))
    })();
    if res.is_err() {
        let _ = alife_storage::remove_file(tmp);
    }
    res
}

fn read_verified_replay_bytes(reader: impl Read, len: u64, digest: &[u8; 32]) -> Result<Vec<u8>> {
    chk_v(len > 0 && len <= FOUNDATION_REPLAY_RECORD_LIMIT_BYTES)?;
    let mut b = Vec::with_capacity(len as usize);
    reader.take(len + 1).read_to_end(&mut b)?;
    chk(b.len() as u64 == len, "replay file length mismatch")?;
    chk(blake3::hash(&b).as_bytes() == digest, "replay file digest mismatch")?;
    Ok(b)
}

fn open_cohort(dir: &Path, exp: &ReplaySrc, is_coh: bool) -> Result<Option<cohort_replay::CohortReplayReader>> {
    if is_coh {
        Ok(Some(cohort_replay::CohortReplayReader::open(dir.parent().ok_or("missing cohort parent")?, exp)?))
    } else {
        Ok(None)
    }
}

pub fn load_foundation_replay_record(
    dir: &Path,
    rf: &RecRef,
    exp: &ReplaySrc,
    p: &BrainPhenotype,
    b: Budget,
) -> Result<Rec> {
    let mut coh = open_cohort(dir, exp, rf.cohort.is_some())?;
    load_record_with_cohort(dir, rf, exp, p, b, coh.as_mut())
}

fn load_record_with_cohort(
    dir: &Path,
    rf: &RecRef,
    exp: &ReplaySrc,
    p: &BrainPhenotype,
    b: Budget,
    coh: Option<&mut cohort_replay::CohortReplayReader>,
) -> Result<Rec> {
    chk_v(rf.encoded_bytes > 0 && rf.encoded_bytes <= FOUNDATION_REPLAY_RECORD_LIMIT_BYTES)?;
    b.check_additional(
        rf.encoded_bytes
            .checked_mul(8)
            .and_then(|n| n.checked_add(FOUNDATION_REPLAY_RECORD_LIMIT_BYTES))
            .ok_or_else(invalid)?,
    )?;
    let bytes = if rf.cohort.is_some() {
        coh.ok_or("cohort reference requires its sealed index")?.read(rf)?
    } else {
        let f = std::fs::File::open(dir.join(rf.file_name()))?;
        chk(f.metadata()?.len() == rf.encoded_bytes, "replay file length mismatch")?;
        read_verified_replay_bytes(f, rf.encoded_bytes, &rf.digest)?
    };
    if let Some(c) = get_cached_record(rf, exp, p) {
        return Ok(c);
    }
    let limit = FOUNDATION_REPLAY_RECORD_LIMIT_BYTES + 1;
    let mut dec = zstd::stream::read::Decoder::new(bytes.as_slice())?.take(limit);
    let rec: Rec =
        bincode::serde::decode_from_std_read(&mut dec, bincode::config::standard().with_limit::<268435456>())?;
    rec.validate(exp, p)?;
    chk_v(rec_matches_ref(&rec, rf))?;
    cache_verified_replay_record(rf, limit - dec.limit(), b, || rec.clone());
    Ok(rec)
}

pub struct FoundationReplayWindow {
    pub sequence: TrainingSequence,
    pub behavior: Vec<GpuTrainingRolloutReceipt>,
    pub patches: Vec<ExperiencePatch>,
    pub first_tick: u64,
    pub segment: u64,
}

pub fn load_foundation_replay_window(
    dir: &Path,
    refs: &[RecRef],
    burn_in_ticks: usize,
    exp: &ReplaySrc,
    p: &BrainPhenotype,
    b: Budget,
) -> Result<FoundationReplayWindow> {
    chk_v(!refs.is_empty() && refs.len() <= alife_training::MAX_TRAINING_SEQUENCE_TICKS && burn_in_ticks < refs.len())?;
    let tot = refs.iter().try_fold(0u64, |s, r| s.checked_add(r.encoded_bytes).ok_or_else(invalid))?;
    b.check_additional(tot.checked_mul(8).ok_or_else(invalid)?)?;
    let mut coh = open_cohort(dir, exp, refs[0].cohort.is_some())?;
    chk(refs.iter().all(|r| r.cohort.is_some() == coh.is_some()), "replay window mixes cohort and standalone storage")?;
    let mut it = refs.iter();
    let first = load_record_with_cohort(dir, it.next().ok_or_else(invalid)?, exp, p, b, coh.as_mut())?;
    let mut win = FoundationReplayWindow {
        sequence: first.sequence,
        behavior: vec![first.behavior],
        patches: vec![first.patch],
        first_tick: first.tick,
        segment: first.segment,
    };
    let (mut prev, mut tick, mut idx) = (first.after, first.tick, first.record_index);
    for rf in it {
        chk(
            rf.segment == win.segment
                && tick.checked_add(1) == Some(rf.tick)
                && idx.checked_add(1) == Some(rf.record_index),
            "replay window crosses a gap or segment boundary",
        )?;
        let r = load_record_with_cohort(dir, rf, exp, p, b, coh.as_mut())?;
        prev.validate_next(&r.before)?;
        win.sequence.ticks.extend(r.sequence.ticks);
        win.behavior.push(r.behavior);
        win.patches.push(r.patch);
        prev = r.after;
        tick = r.tick;
        idx = r.record_index;
    }
    win.sequence.burn_in_ticks = burn_in_ticks;
    win.sequence.validate_for(p)?;
    Ok(win)
}

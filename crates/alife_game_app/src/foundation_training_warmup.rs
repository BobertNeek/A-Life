//! Source-bound demonstration warm-up on the ordinary recurrent GPU trainer.
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use alife_core::{
    ArchiveLearnedCapturePolicy as CapPolicy, Blake3Digest, BrainPhenotype, BrainScaleTier, FoundationWeightAsset,
    ScaffoldContractError, TrainingStageManifest,
};
use alife_gpu_backend::{
    GpuClosedLoopBackend, GpuRuntimeProfile, GpuTrainingRolloutReceipt, GpuTrainingSamplingConfig,
};
use alife_training::{
    train_recurrent_imitation_with_diagnostics, AdamWConfig, FoundationTrainer, ImitationExample, ImitationTarget,
    ImitationTrainingWindow, PpoTrainingState, ReplaySpeechPayloadDiagnostics, StageTrainableMask, TrainingError,
};
use alife_world::{create_canonical_new_game_with_n2048_candidate, CanonicalNewGameConfig as NewGameCfg};

use crate::{
    foundation_training::{diagnostics, ground_foundation_training_world, DemonstrationSpeechLabels},
    initial_n2048_care_asset, load_foundation_replay_window, FoundationLessonBudget, FoundationPilotReceipt,
    FoundationReplayBudget, FoundationReplayRecordRef, FoundationReplaySource, FoundationTeacherLesson as Lesson,
    GpuLiveBrainRuntime,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type RecRef = FoundationReplayRecordRef;
type ReplaySrc = FoundationReplaySource;

const WARMUP_LESSONS: [Lesson; 10] = [
    Lesson::Feeding,
    Lesson::HazardAvoidance,
    Lesson::ObstacleNavigation,
    Lesson::Recovery,
    Lesson::VisionSearch,
    Lesson::MazeNavigation,
    Lesson::VocabularyReception,
    Lesson::VocabularyProduction,
    Lesson::EatHeldFood,
    Lesson::GrabFood,
];

#[derive(Debug, serde::Deserialize)]
struct DemonstrationManifest {
    founder_seed_base: u64,
    pilots: Vec<String>,
    #[serde(default)]
    source_asset: Option<PathBuf>,
    #[serde(default)]
    category_counts: Option<Vec<usize>>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationWarmupReceipt {
    pub founder_seed_base: u64,
    pub demonstration_count: usize,
    pub demonstration_records: usize,
    pub category_counts: Vec<usize>,
    pub source_asset_digest: String,
    pub trained_asset_digest: String,
    pub actor_optimizer_step: u32,
    #[serde(default)]
    pub epochs: u32,
    #[serde(default)]
    pub speech_loss_normalization: String,
    #[serde(default)]
    pub episode_loss_normalization: String,
    pub losses: Vec<f32>,
    #[serde(default)]
    pub speech_payload_losses: Option<Vec<ReplaySpeechPayloadDiagnostics>>,
    #[serde(default)]
    pub corpus_lesson_budgets: Option<Vec<FoundationLessonBudget>>,
    pub next_cohort_optimizer_rebound: bool,
}

fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
fn asset_digest(a: &FoundationWeightAsset) -> String {
    a.digest().bytes().iter().map(|b| format!("{b:02x}")).collect()
}
fn read_json<T: serde::de::DeserializeOwned>(p: PathBuf) -> Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(p)?)?)
}

fn lesson_index(l: Lesson) -> usize {
    match l {
        Lesson::Feeding | Lesson::RelocatedFood => 0,
        Lesson::HazardAvoidance => 1,
        Lesson::ObstacleNavigation => 2,
        Lesson::Recovery => 3,
        Lesson::VisionSearch => 4,
        Lesson::MazeNavigation => 5,
        Lesson::VocabularyReception => 6,
        Lesson::VocabularyProduction => 7,
        Lesson::EatHeldFood | Lesson::EatReachableFood => 8,
        Lesson::GrabFood => 9,
    }
}

#[derive(Debug, Clone, Copy)]
struct Span {
    demo: usize,
    burn_start: usize,
    start: usize,
    end: usize,
    weight: f32,
}

fn imitation_spans(lessons: &[(Lesson, usize)]) -> Vec<Span> {
    let mut cats = [const { Vec::new() }; WARMUP_LESSONS.len()];
    for (i, &(l, _)) in lessons.iter().enumerate() {
        cats[lesson_index(l)].push(i);
    }
    let mut order = Vec::with_capacity(lessons.len());
    for round in 0..cats.iter().map(Vec::len).max().unwrap_or(0) {
        for cat in &cats {
            if let Some(&d) = cat.get(round) {
                order.push(d);
            }
        }
    }
    let mut spans = Vec::new();
    for start in (0..lessons.iter().map(|(_, n)| *n).max().unwrap_or(0)).step_by(256) {
        for &demo in &order {
            let len = lessons[demo].1;
            if start < len {
                let end = (start + 256).min(len);
                let weight = (end - start) as f32 / len as f32;
                spans.push(Span { demo, burn_start: start.saturating_sub(128), start, end, weight });
            }
        }
    }
    spans
}

fn imitation_example(b: &GpuTrainingRolloutReceipt) -> Result<ImitationExample> {
    let rep = b.representative_index;
    let forced = b.forced_motor_slots[usize::from(rep)];
    let mut motors = [None; 6];
    for (slot, t) in motors.iter_mut().enumerate() {
        let idx = b.motor_indices[slot];
        if idx != u16::MAX && forced != slot as u8 {
            *t = Some(1u32 << idx);
        }
    }
    let ex = ImitationExample {
        candidate_count: u16::try_from(b.forced_motor_slots.len())?,
        representative_mask: b.representative_mask,
        motor_masks: b.motor_masks,
        forced_slots: b.forced_motor_slots.iter().copied().map(Some).collect(),
        target: ImitationTarget { representative: Some(1u32 << rep), motors },
    };
    ex.validate()?;
    Ok(ex)
}

fn boot_cohort(
    backend: GpuClosedLoopBackend,
    cfg: &NewGameCfg,
    asset: &FoundationWeightAsset,
    lineage: PathBuf,
    label: &str,
    seed: u32,
) -> Result<(GpuLiveBrainRuntime, Option<BrainPhenotype>)> {
    let mut game = create_canonical_new_game_with_n2048_candidate(cfg, asset)?;
    ground_foundation_training_world(&mut game.world)?;
    game.world.set_age_death_disabled_for_new_game(true)?;
    let smp = GpuTrainingSamplingConfig { seed, counter: 0, temperature: 1.0, demonstrator: None };
    let mut rt = GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        game.world,
        cfg.founder_seed_base,
        BrainScaleTier::Standard2048,
        cfg.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(lineage),
        label,
        CapPolicy::GeneticOnly,
        smp,
    )?;
    rt.tick()?;
    let ph = rt.take_foundation_training_steps().first().map(|s| s.before.phenotype.as_ref().clone());
    Ok((rt, ph))
}

pub fn run_foundation_imitation_warmup(
    output: &Path,
    manifest_path: &Path,
    epochs: u32,
) -> Result<FoundationWarmupReceipt> {
    let man: DemonstrationManifest = read_json(manifest_path.to_path_buf())?;
    let ok = man.founder_seed_base != 0 && (1..=128).contains(&man.pilots.len()) && (1..=160).contains(&epochs);
    chk(ok, "warm-up requires 1-128 lessons and one nonzero founder seed")?;
    crate::foundation_training_output::in_new_directory(
        output,
        || run_warmup_inner(output, manifest_path, epochs, man),
        |err| {
            let _ = std::fs::write(output.join("failure.txt"), err.to_string());
        },
    )
}

fn run_warmup_inner(
    output: &Path,
    manifest_path: &Path,
    epochs: u32,
    man: DemonstrationManifest,
) -> Result<FoundationWarmupReceipt> {
    let root = manifest_path.parent().ok_or("manifest has no parent directory")?;
    let fnd = man.founder_seed_base;
    let src_asset = match &man.source_asset {
        Some(p) => FoundationWeightAsset::decode_canonical(&std::fs::read(root.join(p))?)?,
        None => initial_n2048_care_asset(fnd)?,
    };
    let mut cfg = NewGameCfg::phase3(fnd, 1)?;
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.founder_seed_base = fnd;
    cfg.sensor_profile = src_asset.manifest().sensor_profile();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let (rt, ph) =
        boot_cohort(backend, &cfg, &src_asset, output.join("lineage"), "n2048-imitation-warmup", fnd as u32)?;
    let ph = ph.ok_or("warm-up source cohort did not capture a decision")?;
    let mask = StageTrainableMask::all(&ph)?;
    let sess = alife_runtime::GpuAuthoritativeSession::new(
        rt.new_staging_like_live()?,
        alife_runtime::GpuSessionConsumerKind::Training,
    );
    let mut trainer =
        FoundationTrainer::from_session(sess, ph.clone(), src_asset.clone(), mask, AdamWConfig::default())?;
    let init_ckpt = serde_json::to_vec(&trainer.checkpoint()?)?;
    let ckpt_d = Blake3Digest::from_bytes(*blake3::hash(&init_ckpt).as_bytes());
    let src_hex = asset_digest(&src_asset);
    let mut cat_counts = vec![0usize; WARMUP_LESSONS.len()];
    let mut budgets: Vec<_> = WARMUP_LESSONS.into_iter().map(FoundationLessonBudget::new).collect();
    let (mut seeds, mut demos, mut lessons) =
        (HashSet::new(), Vec::with_capacity(32), Vec::with_capacity(man.pilots.len()));
    let (mut rec_n, mut exp_src) = (0, None::<ReplaySrc>);
    for entry in &man.pilots {
        let dir = root.join(entry);
        let r: FoundationPilotReceipt = read_json(dir.join("pilot.json"))?;
        let lesson = r.lesson.ok_or("warm-up pilot has no lesson")?;
        let ok = r.teacher_mode
            && r.lesson_completed == Some(true)
            && r.founder_seed_base == fnd
            && r.source_asset_digest == src_hex
            && r.ticks != 0
            && r.demonstration_replay_records == r.ticks
            && seeds.insert(r.seed);
        chk(ok, "warm-up pilot identity or measured outcome mismatch")?;
        let idx = lesson_index(lesson);
        cat_counts[idx] += 1;
        let src: ReplaySrc = read_json(dir.join("replay-source.json"))?;
        let bound = src.policy_version == 0
            && src.actor_checkpoint_digest == ckpt_d
            && src.foundation_asset_digest == src_asset.digest()
            && src.phenotype_hash == ph.phenotype_hash()
            && src.compiler_inputs_digest == ph.compiler_inputs_digest()
            && exp_src.as_ref().is_none_or(|e| e == &src)
            && std::fs::read(dir.join("actor-checkpoint.json"))? == init_ckpt;
        chk(bound, "warm-up pilot is not bound to the same frozen actor")?;
        exp_src.get_or_insert(src.clone());
        let refs: Vec<RecRef> = read_json(dir.join("replay-manifest.json"))?;
        chk(refs.len() == r.ticks, "warm-up pilot replay length mismatch")?;
        rec_n += refs.len();
        let lbls: DemonstrationSpeechLabels = read_json(dir.join("speech-labels.json"))?;
        let l_ok = lbls.source == src
            && lbls.record_digests == refs.iter().map(|x| x.digest).collect::<Vec<_>>()
            && lbls.targets.len() == refs.len();
        chk(l_ok, "speech labels are not bound to the captured demonstration")?;
        lessons.push((lesson, refs.len()));
        budgets[idx].observe_labels(&lbls.targets);
        demos.push((dir.join("replay"), refs, lbls.targets));
    }
    if let Some(exp) = &man.category_counts {
        let ok = cat_counts.len() == WARMUP_LESSONS.len()
            && (8..=WARMUP_LESSONS.len()).contains(&exp.len())
            && exp.as_slice() == &cat_counts[..exp.len()]
            && cat_counts[exp.len()..].iter().all(|&c| c == 0);
        chk(ok, "warm-up category counts differ from the manifest")?;
    }
    let exp_src = exp_src.ok_or("warm-up has no replay source")?;
    let budget = FoundationReplayBudget::default();
    let spans = imitation_spans(&lessons);
    for s in &spans {
        let b = &mut budgets[lesson_index(lessons[s.demo].0)];
        b.loss_windows += 1;
        b.burn_in_replay_rows += s.start - s.burn_start;
        b.episode_loss_budget += f64::from(s.weight);
    }
    let (mut measured, mut state) = (vec![false; spans.len()], PpoTrainingState::default());
    let diag =
        train_recurrent_imitation_with_diagnostics(&mut trainer, &mut state, spans.len(), 8, epochs, 1.0, 1.0, |i| {
            let Span { demo, burn_start, start, end, weight } = spans[i];
            let (dir, refs, tgts) = &demos[demo];
            let burn = start - burn_start;
            let rep = load_foundation_replay_window(dir, &refs[burn_start..end], burn, &exp_src, &ph, budget).map_err(
                |e| {
                    eprintln!(
                        "warm-up replay load: demo={demo}, records={burn_start}..{end}, burn_in={burn}, error={e}"
                    );
                    TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
                },
            )?;
            if !measured[i] {
                let sel = rep.behavior[burn..]
                    .iter()
                    .filter(|b| {
                        diagnostics::vocalize_action_evidence(
                            &b.forced_motor_slots,
                            b.representative_index,
                            &b.motor_indices,
                            b.representative_mask | b.motor_masks[3],
                        )
                        .1
                    })
                    .count();
                budgets[lesson_index(lessons[demo].0)].selected_vocalize_rows += sel;
                measured[i] = true;
            }
            let examples =
                rep.behavior[burn..].iter().map(imitation_example).collect::<Result<Vec<_>>>().map_err(|e| {
                    eprintln!("warm-up imitation targets: demo={demo}, records={start}..{end}, error={e}");
                    TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
                })?;
            let speech_targets =
                tgts[burn_start..end].iter().enumerate().map(|(k, &t)| if k < burn { None } else { t }).collect();
            Ok(ImitationTrainingWindow { sequence: rep.sequence, examples, episode_weight: weight, speech_targets })
        })?;
    let val = state.checkpoint(trainer.session())?;
    let trained = trainer.export_candidate(TrainingStageManifest::new(1, 1, 1))?;
    std::fs::write(output.join("trained.alife-foundation"), trained.encode_canonical()?)?;
    let (_, next_ph) = boot_cohort(
        rt.new_staging_like_live()?,
        &cfg,
        &trained,
        output.join("next-lineage"),
        "n2048-imitation-warmup-next",
        (fnd as u32).wrapping_add(1),
    )?;
    trainer
        .rebind_for_next_cohort(next_ph.ok_or("warm-up asset did not admit to the next cohort")?, trained.clone())?;
    let actor = trainer.checkpoint()?;
    std::fs::write(output.join("actor-checkpoint.json"), serde_json::to_vec(&actor)?)?;
    std::fs::write(output.join("value-checkpoint.json"), serde_json::to_vec(&val)?)?;
    let receipt = FoundationWarmupReceipt {
        founder_seed_base: fnd,
        demonstration_count: demos.len(),
        demonstration_records: rec_n,
        category_counts: cat_counts,
        source_asset_digest: src_hex,
        trained_asset_digest: asset_digest(&trained),
        actor_optimizer_step: actor.optimizer_step,
        epochs,
        speech_loss_normalization: "equal positive/silence budgets per replay window; normalized active outputs".into(),
        episode_loss_normalization: "loss-row fraction per demonstration; category/window round-robin; fixed full-batch gradient divisor; losses are actual-weight batch means".into(),
        losses: diag.action_losses,
        speech_payload_losses: Some(diag.speech_payload_losses),
        corpus_lesson_budgets: Some(budgets),
        next_cohort_optimizer_rebound: true,
    };
    std::fs::write(output.join("warmup.json"), serde_json::to_vec_pretty(&receipt)?)?;
    Ok(receipt)
}
